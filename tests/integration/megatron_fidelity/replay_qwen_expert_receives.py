"""Replay only remote TP1 EP2 receives while checking every local collective operand."""

import argparse
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys

from inspect_qwen_expert_peer_values import expert_groups
from qwen_expert_replay import EXCHANGES, load_native_pair, native_exchanges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    directory = options.native_expert_audit_directory.resolve()
    directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    ready = json.loads(options.native_expert_ready.read_text())
    if not ready["passed"] or ready["step"] != 0:
        raise ValueError("This diagnostic requires the complete native step0 expert assembly checks")
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    import torch
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.profiler.utils as fake_work
    from megatron.profiler.cmd import CMD
    from megatron.core.tensor_parallel import mappings
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.training.utils import unwrap_model
    import audit_old_dense_work as capture

    first = json.loads((directory / "rank0.json").read_text())
    audits = {rank: json.loads((directory / ("rank" + str(rank) + ".json")).read_text())
              for rank in range(int(first["arguments"]["world_size"]))}
    expected = {(rank, row["layer"], row["microbatch"]) for rank, audit in audits.items()
                for row in audit["steps"][0]["moe"]}
    checked = [(row["rank"], row["layer"], row["microbatch"]) for row in ready["boundaries"]]
    if len(checked) != len(expected) or set(checked) != expected:
        raise ValueError("CPU readiness does not cover every native rank/layer/microbatch")
    groups, group_hash = expert_groups(Path(audits[0]["source"]), audits[0]["arguments"])
    if groups != ready["expert_groups"] or group_hash != ready["rank_generator_sha256"]:
        raise ValueError("Native expert groups changed since CPU validation")
    rank, members, snapshots, experts = None, None, None, None
    current = None
    original_forward = fake_work.sim_forward_step
    original_setup = training.setup_model_and_optimizer
    original_exchange = mappings._profiled_all_to_all_single
    report = {"scope": "Strict remote expert receive diagnostic; DP reductions and timing remain separate.",
              "completed": False, "exchanges": [], "rejected": None,
              "native_audit_directory": str(directory), "cpu_ready": str(options.native_expert_ready),
              "cpu_ready_sha256": hashlib.sha256(options.native_expert_ready.read_bytes()).hexdigest()}

    @wraps(original_forward)
    def forward(*args, **kwargs):
        nonlocal snapshots, experts
        resolved = get_args()
        if resolved.current_iter != 0:
            raise ValueError("This qualified diagnostic covers native step0 only")
        if snapshots is None:
            snapshots, experts = load_native_pair(audits, members, 0)
        return original_forward(*args, **kwargs)

    def begin(module, inputs, label):
        nonlocal current
        key = (label, get_args().current_microbatch)
        if key not in snapshots[rank]:
            raise ValueError("Fake MoE layer/microbatch is absent from native")
        with CMD.replay_io_range(get_args()):
            records = {peer: snapshots[peer][key] for peer in members}
            flows = native_exchanges(records, members, {peer: experts[peer][key] for peer in members})[rank]
        current = {"key": key, "flows": flows, "ordinal": 0}
        return current

    def install(layer, label):
        context = None

        def before(module, inputs):
            nonlocal context
            context = begin(module, inputs, label)

        def after(module, inputs, output):
            saved = context
            if saved["ordinal"] != 2:
                raise ValueError("Fake MoE forward did not issue its two native expert exchanges")

            def backward(gradient):
                nonlocal current
                current = saved
                if current["ordinal"] != 2:
                    raise ValueError("Fake MoE backward repeated a native boundary")
                return gradient
            output[0].register_hook(backward)

        layer.register_forward_pre_hook(before)
        layer.register_forward_hook(after)

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal rank, members
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if (not resolved.is_scaling_mode or resolved.fake_tp != 1 or resolved.fake_exp != 2
                or resolved.overlap_grad_reduce):
            raise ValueError("This expert receive diagnostic requires the measured fake TP1/EP2, overlap-off case")
        rank = resolved.fake_current_rank_id
        members = next(group for group in groups if rank in group)
        report["rank"] = rank
        report["members"] = members
        for chunk_index, chunk in enumerate(unwrap_model(model)):
            for name, layer in chunk.named_modules():
                if isinstance(layer, MoELayer):
                    install(layer, str(chunk_index) + "." + name)
        return model, optimizer, scheduler

    @wraps(original_exchange)
    def exchange(input_, output_split_sizes, input_split_sizes, group, group_type, is_scaling_mode=False):
        if group_type != "exp" or not is_scaling_mode:
            return original_exchange(input_, output_split_sizes, input_split_sizes, group, group_type, is_scaling_mode)
        if current is None or current["ordinal"] >= len(EXCHANGES):
            raise ValueError("Fake expert collective is outside a native MoE boundary")
        name = EXCHANGES[current["ordinal"]]
        flow = current["flows"][name]
        check = {"layer": current["key"][0], "microbatch": current["key"][1], "exchange": name}
        with CMD.replay_io_range(get_args()):
            local = input_.detach().cpu()
            check["splits_exact"] = (list(input_split_sizes) == flow["input_splits"]
                                     and list(output_split_sizes) == flow["output_splits"])
            check["local_input_exact"] = local.dtype == flow["input"].dtype and torch.equal(local, flow["input"])
            if not check["splits_exact"] or not check["local_input_exact"]:
                if local.shape == flow["input"].shape:
                    delta = (local.double() - flow["input"].double()).abs()
                    check["different_elements"] = int(torch.count_nonzero(delta))
                    check["max_absolute_difference"] = float(delta.max()) if delta.numel() else 0.0
                report["rejected"] = check
                raise ValueError("Fake local expert send differs from native; remote replay refused: " + str(check))
        output = original_exchange(input_, output_split_sizes, input_split_sizes, group, group_type, is_scaling_mode)
        with CMD.replay_io_range(get_args()):
            local_index = members.index(rank)
            peer_index = 1 - local_index
            count = flow["output_splits"][peer_index]
            receive_offset = sum(flow["output_splits"][:peer_index])
            send_offset = sum(flow["peer_input_splits"][:local_index])
            output.narrow(0, receive_offset, count).copy_(
                flow["peer_input"].narrow(0, send_offset, count).to(device=output.device))
            check["receive_exact"] = torch.equal(output.detach().cpu(), flow["output"])
            check["peer_rows"] = count
            if not check["receive_exact"]:
                report["rejected"] = check
                raise ValueError("Local-plus-peer expert receive differs from its native sender assembly")
            report["exchanges"].append(check)
        current["ordinal"] += 1
        return output

    fake_work.sim_forward_step = forward
    training.setup_model_and_optimizer = setup
    mappings._profiled_all_to_all_single = exchange
    sys.argv = [str(Path(capture.__file__)), *remaining]
    try:
        capture.main()
        expected = len(snapshots[rank]) * len(EXCHANGES)
        if len(report["exchanges"]) != expected:
            raise ValueError("Fake did not consume every native step0 expert exchange")
        report["completed"] = True
    finally:
        destination = Path(remaining[remaining.index("--output-directory") + 1])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "expert_receive_replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
