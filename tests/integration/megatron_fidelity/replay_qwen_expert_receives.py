"""Replay only remote TP1 EP2 receives while checking every local collective operand."""

import argparse
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys

from dense_reduction_replay import DenseReductionReplay
from inspect_qwen_expert_peer_values import expert_groups
from qwen_expert_replay import EXCHANGES, load_native_pair, native_exchanges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, required=True)
    parser.add_argument("--native-reduction-input-directory", type=Path)
    parser.add_argument("--native-reduction-ring-schedule", type=Path)
    options, remaining = parser.parse_known_args()
    if (options.native_reduction_input_directory is None) != (options.native_reduction_ring_schedule is None):
        parser.error("Qwen reduction replay requires both native operands and a qualified ring schedule")
    ring_schedule = (json.loads(options.native_reduction_ring_schedule.read_text())
                     if options.native_reduction_ring_schedule is not None else None)
    if options.native_reduction_input_directory is not None:
        options.native_reduction_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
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
    from megatron.core.distributed.param_and_grad_buffer import Bucket
    from megatron.profiler.parallel_group_manager import ParallelGroupManager
    from megatron.profiler.rank_manager import RankManager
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
    reduction = None
    logical_rank = None
    model_parallel_group = None
    bucket_members = {}
    reduction_steps = []
    original_reduce = torch.distributed.all_reduce
    original_bucket_sync = Bucket.start_grad_sync
    original_forward = fake_work.sim_forward_step
    original_setup = training.setup_model_and_optimizer
    original_exchange = mappings._profiled_all_to_all_single
    report = {"scope": "Strict remote expert receive diagnostic; DP reductions and timing remain separate.",
              "completed": False, "exchanges": [], "rejected": None,
              "native_audit_directory": str(directory), "cpu_ready": str(options.native_expert_ready),
              "cpu_ready_sha256": hashlib.sha256(options.native_expert_ready.read_bytes()).hexdigest()}

    @wraps(original_forward)
    def forward(*args, **kwargs):
        nonlocal snapshots, experts, reduction
        resolved = get_args()
        if resolved.current_iter != 0:
            raise ValueError("This qualified diagnostic covers native step0 only")
        if snapshots is None:
            snapshots, experts = load_native_pair(audits, members, 0)
            if ring_schedule is not None:
                reduction = DenseReductionReplay(options.native_reduction_input_directory, rank, 0,
                                                 ring_schedule=ring_schedule)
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

    def reduce(tensor, op, ranks):
        with CMD.replay_io_range(get_args()):
            reduction.all_reduce(tensor, op, ranks)

    @wraps(original_bucket_sync)
    def start_grad_sync(self, *args, **kwargs):
        result = original_bucket_sync(self, *args, **kwargs)
        if reduction is not None:
            reduce(self.grad_data, "SUM", bucket_members[id(self)])
        return result

    @wraps(original_reduce)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if reduction is not None and group is model_parallel_group and tensor.numel() == 1:
            if async_op:
                raise ValueError("Qualified optimizer scalar replay requires synchronous collectives")
            reduce(tensor, str(op).split(".")[-1], logical_rank.mp_groups)
            return None
        return original_reduce(tensor, op=op, group=group, async_op=async_op)

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal rank, members, logical_rank, model_parallel_group
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if (not resolved.is_scaling_mode or resolved.fake_tp != 1 or resolved.fake_exp != 2
                or resolved.overlap_grad_reduce):
            raise ValueError("This expert receive diagnostic requires the measured fake TP1/EP2, overlap-off case")
        rank = resolved.fake_current_rank_id
        members = next(group for group in groups if rank in group)
        report["rank"] = rank
        report["members"] = members
        if ring_schedule is not None:
            logical_groups = ParallelGroupManager(local_size=resolved.fake_local_rank,
                world_size=resolved.fake_world_size, pp_size=resolved.fake_pp,
                tp_size=resolved.fake_tp, exp_size=resolved.fake_exp).get_all_groups()
            logical_rank = RankManager(resolved, logical_groups).get_rank_zoos()[rank]
            for chunk in model:
                for buffer in chunk.buffers:
                    for bucket in buffer.buckets:
                        bucket_members[id(bucket)] = logical_rank.dp_groups
                for buffer in chunk.expert_parallel_buffers:
                    for bucket in buffer.buckets:
                        bucket_members[id(bucket)] = logical_rank.dp_modulo_exp_groups
            model_parallel_group = optimizer.get_model_parallel_group()
            original_step = optimizer.step

            @wraps(original_step)
            def optimizer_step(*step_args, **step_kwargs):
                result = original_step(*step_args, **step_kwargs)
                reduction_steps.append({"step": 0, "collectives": reduction.finish()})
                return result
            optimizer.step = optimizer_step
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
    if ring_schedule is not None:
        Bucket.start_grad_sync = start_grad_sync
        torch.distributed.all_reduce = all_reduce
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
        if ring_schedule is not None:
            reduction_report = {"scope": "Exact reduction replay for the first matched Qwen step; not timing acceptance.",
                "completed": report["completed"], "steps": reduction_steps,
                "native_operands": str(options.native_reduction_input_directory),
                "ring_schedule_sha256": hashlib.sha256(options.native_reduction_ring_schedule.read_bytes()).hexdigest()}
            (destination / "reduction_replay.json").write_text(json.dumps(reduction_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
