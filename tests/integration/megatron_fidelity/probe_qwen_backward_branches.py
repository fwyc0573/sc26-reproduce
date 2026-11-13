"""Separate local MoE backward branches on qualified native Qwen operands."""

import argparse
from functools import wraps
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from observe_qwen_expert_backward import tensor_comparison


def backward_branches(scores_from_input, permute, tokens, indices, dispatch_gradient,
                      score_gradient, repetitions, deterministic):
    """Compare common-input backward with independently evaluated branch gradients."""
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    samples = []
    references = None
    try:
        for _ in range(repetitions):
            common = tokens.detach().clone().requires_grad_(True)
            scores = scores_from_input(common)
            dispatch, _ = permute(common.reshape(-1, common.shape[-1]), indices,
                                  topk=indices.shape[1])
            combined = torch.autograd.grad((dispatch, scores), common,
                grad_outputs=(dispatch_gradient, score_gradient))[0]
            expert_input = tokens.detach().clone().requires_grad_(True)
            router_input = tokens.detach().clone().requires_grad_(True)
            dispatch, _ = permute(expert_input.reshape(-1, expert_input.shape[-1]), indices,
                                  topk=indices.shape[1])
            scores = scores_from_input(router_input)
            expert, router = torch.autograd.grad((dispatch, scores), (expert_input, router_input),
                grad_outputs=(dispatch_gradient, score_gradient))
            current = {name: value.detach().cpu() for name, value in
                (("expert", expert), ("router", router), ("combined", combined),
                 ("branch_sum", expert + router), ("scores", scores))}
            if references is None:
                references = current
            samples.append({"repeat": len(samples),
                "repeat_comparisons": {name: tensor_comparison(current[name], references[name])
                                       for name in ("expert", "router", "combined")},
                "combined_vs_branch_sum": tensor_comparison(current["combined"], current["branch_sum"])})
    finally:
        torch.use_deterministic_algorithms(previous)
    return {"deterministic": deterministic, "repetitions": repetitions, "samples": samples,
            "all_repeated_exact": {name: all(row["repeat_comparisons"][name]["exact"] for row in samples)
                                   for name in ("expert", "router", "combined")}}, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, required=True)
    parser.add_argument("--observed-fake-directory", type=Path, required=True)
    parser.add_argument("--observed-layer", required=True)
    parser.add_argument("--observed-microbatch", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    if options.repetitions < 2:
        raise ValueError("Branch repeatability requires at least two repetitions")
    for path in (options.native_expert_audit_directory, options.observed_fake_directory):
        path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    output_directory = Path(remaining[remaining.index("--output-directory") + 1])
    output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    import torch
    import audit_old_dense_work as capture
    import megatron.training.training as training
    from megatron.training import get_args
    from megatron.training.utils import unwrap_model
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler, permute
    from qwen_expert_replay import load_native_pair, native_exchanges

    ready = json.loads(options.native_expert_ready.read_text())
    if not ready["passed"] or ready["step"] != 0:
        raise ValueError("Native operands require completed CPU assembly validation")
    original_setup = training.setup_model_and_optimizer
    report = {"scope": "Local MoE backward branch diagnosis only; strict replay, model state and timing remain separate.",
              "execution_completed": False, "layer": options.observed_layer,
              "microbatch": options.observed_microbatch, "modes": []}

    class LocalBackwardComplete(Exception):
        """End this probe after actual model initialization and the selected local backward."""

    @wraps(original_setup)
    def setup(*args, **kwargs):
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if (not resolved.is_scaling_mode or resolved.fake_tp != 1 or resolved.fake_exp != 2
                or resolved.overlap_grad_reduce):
            raise ValueError("This probe requires the measured fake TP1/EP2 overlap-off case")
        rank = resolved.fake_current_rank_id
        members = next(group for group in ready["expert_groups"] if rank in group)
        audits = {peer: json.loads((options.native_expert_audit_directory / ("rank" + str(peer) + ".json")).read_text())
                  for peer in members}
        key = (options.observed_layer, options.observed_microbatch)
        checked = {(row["rank"], row["layer"], row["microbatch"]) for row in ready["boundaries"]
                   if all(row[name] for name in ("dispatch_exact", "combine_exact", "combine_gradient_exact"))}
        if not {(peer, *key) for peer in members}.issubset(checked):
            raise ValueError("CPU readiness does not cover this native MoE boundary")
        snapshots, experts = load_native_pair(audits, members, 0)
        records = {peer: snapshots[peer][key] for peer in members}
        flows = native_exchanges(records, members, {peer: experts[peer][key] for peer in members})[rank]
        native = records[rank]
        del snapshots
        chunk_number, module_name = options.observed_layer.split(".", 1)
        layer = dict(unwrap_model(model)[int(chunk_number)].named_modules())[module_name]
        parameter_name = module_name + ".router.weight"
        native_weight = next(row for row in audits[rank]["parameter_shapes"] if row["name"] == parameter_name)
        actual_weight = capture.tensor_identity(layer.router.weight)
        if any(actual_weight[name] != native_weight[name] for name in ("shape", "dtype", "sha256")):
            raise ValueError("Initialized router weight differs from the native initial parameter")
        observed_report = json.loads((options.observed_fake_directory / "observed_moe_gradients.json").read_text())
        if (not observed_report["qualified_observation"] or observed_report["rank"] != rank
                or (observed_report["layer"], observed_report["microbatch"]) != key):
            raise ValueError("Retained fake observation does not match this boundary")
        observed = torch.load(options.observed_fake_directory / "observed_moe_gradients.pt",
                              map_location="cpu", weights_only=True)
        for name in ("input", "routing_indices", "routing_scores_gradient", "dispatched_input_gradient"):
            if not torch.equal(native[name], observed[name]):
                raise ValueError("Local backward operands differ at " + name)
        tokens = native["input"].cuda()
        indices = native["routing_indices"].cuda()
        dispatch_gradient = flows["backward_dispatch"]["output"].cuda()
        score_gradient = native["routing_scores_gradient"].cuda()
        microbatches = audits[rank]["steps"][0]["forward_count"]
        native_loss_scale = audits[rank]["steps"][0]["optimizer"]["loss_scale"]
        if float(optimizer.get_loss_scale()) != native_loss_scale:
            raise ValueError("Loss scaling differs from the native step")
        previous_scale = MoEAuxLossAutoScaler.main_loss_backward_scale
        MoEAuxLossAutoScaler.set_loss_scale(optimizer.get_loss_scale() / microbatches)

        def scores_from_input(value):
            logits = layer.router.apply_z_loss(layer.router.gating(value).view(-1, layer.config.num_moe_experts))
            return layer.router.compute_scores_from_logits_and_indices(logits, indices,
                seq_length=value.shape[0], batch_size=value.shape[1])

        report.update(rank=rank, members=members, python=sys.version, torch=torch.__version__,
            cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
            nvidia_smi=subprocess.check_output(["nvidia-smi", "-L"], text=True),
            router_weight_sha256=actual_weight["sha256"], microbatches=microbatches,
            loss_scale=native_loss_scale, aux_loss_backward_scale=float(MoEAuxLossAutoScaler.main_loss_backward_scale),
            native_ready=str(options.native_expert_ready),
            native_ready_sha256=hashlib.sha256(options.native_expert_ready.read_bytes()).hexdigest(),
            observed_fake_directory=str(options.observed_fake_directory))
        references = {}
        try:
            for deterministic in (False, True):
                result, values = backward_branches(scores_from_input, permute, tokens, indices,
                    dispatch_gradient, score_gradient, options.repetitions, deterministic)
                result["native_scores"] = tensor_comparison(values["scores"], native["routing_scores"])
                result["native_input_gradient"] = tensor_comparison(values["combined"], native["input_gradient"])
                result["observed_fake_input_gradient"] = tensor_comparison(values["combined"], observed["input_gradient"])
                report["modes"].append(result)
                references[str(deterministic)] = values
                print("QWEN_LOCAL_BACKWARD_BRANCHES", deterministic, result["all_repeated_exact"], flush=True)
        finally:
            MoEAuxLossAutoScaler.set_loss_scale(previous_scale)
        report["mode_comparisons"] = {name: tensor_comparison(references["False"][name], references["True"][name])
                                     for name in ("expert", "router", "combined")}
        report["qualified_operands"] = all(row["native_scores"]["exact"] for row in report["modes"])
        report["execution_completed"] = True
        output_directory.mkdir(parents=True, exist_ok=False)
        with (output_directory / "backward_branch_tensors.pt").open("xb") as output:
            torch.save(references, output)
        for destination in (output_directory / "backward_branches.json", options.local_report):
            with destination.open("x") as output:
                output.write(json.dumps(report, indent=2) + "\n")
        raise LocalBackwardComplete()

    training.setup_model_and_optimizer = setup
    sys.argv = [str(Path(capture.__file__)), *remaining]
    try:
        try:
            capture.main()
        except LocalBackwardComplete:
            if not report["execution_completed"]:
                raise
    finally:
        training.setup_model_and_optimizer = original_setup
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
