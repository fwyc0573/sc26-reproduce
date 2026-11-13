"""Measure production permutation backward repeatability on native Qwen operands."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def repeat_backward(permute, tokens, indices, gradient, repetitions, deterministic):
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    gradients = []
    try:
        for _ in range(repetitions):
            leaf = tokens.detach().clone().requires_grad_(True)
            output, order = permute(leaf, indices, topk=indices.shape[1])
            if not torch.equal(output.detach(), tokens[order // indices.shape[1]]):
                raise ValueError("Production permutation changed its forward operand")
            gradients.append(torch.autograd.grad(output, leaf, grad_outputs=gradient)[0].detach().cpu())
    finally:
        torch.use_deterministic_algorithms(previous)
    reference = gradients[0]
    comparisons = []
    for value in gradients[1:]:
        delta = (value.double() - reference.double()).abs()
        comparisons.append({"exact": torch.equal(value, reference),
                            "different_elements": int(torch.count_nonzero(delta)),
                            "max_absolute_difference": float(delta.max())})
    return {"deterministic": deterministic, "repetitions": repetitions,
            "all_exact": all(row["exact"] for row in comparisons),
            "comparisons": comparisons}, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--layer", required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    if options.repetitions < 2:
        raise ValueError("Backward repeatability requires at least two repetitions")
    for path in (options.native_expert_audit_directory, options.cloud_directory):
        path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import torch
    from megatron.core.transformer.moe.moe_utils import permute
    from qwen_expert_replay import load_native_pair, native_exchanges

    ready = json.loads(options.native_expert_ready.read_text())
    if not ready["passed"] or ready["step"] != 0:
        raise ValueError("Native expert operands must have complete CPU readiness")
    members = next(group for group in ready["expert_groups"] if options.rank in group)
    audits = {rank: json.loads((options.native_expert_audit_directory / ("rank" + str(rank) + ".json")).read_text())
              for rank in members}
    key = (options.layer, options.microbatch)
    required = {(rank, *key) for rank in members}
    checked = {(row["rank"], row["layer"], row["microbatch"]) for row in ready["boundaries"]
               if all(row[name] for name in ("dispatch_exact", "combine_exact", "combine_gradient_exact"))}
    if not required.issubset(checked):
        raise ValueError("Selected native boundary has not passed its exact assembly checks")
    snapshots, experts = load_native_pair(audits, members, ready["step"])
    records = {rank: snapshots[rank][key] for rank in members}
    flows = native_exchanges(records, members, {rank: experts[rank][key] for rank in members})
    row = records[options.rank]
    tokens = row["input"].reshape(-1, row["input"].shape[-1]).cuda()
    indices = row["routing_indices"].cuda()
    gradient = flows[options.rank]["backward_dispatch"]["output"].cuda()
    if tokens.dtype != torch.bfloat16 or gradient.dtype != tokens.dtype:
        raise ValueError("This measured Qwen boundary must preserve its native BF16 operands")
    if gradient.shape != (indices.numel(), tokens.shape[-1]):
        raise ValueError("Native permutation gradient does not match the top-k output layout")
    options.cloud_directory.mkdir(parents=True, exist_ok=False)
    source = Path(sys.modules[permute.__module__].__file__)
    report = {"scope": "Production permutation backward repeatability only; no model, state or timing acceptance.",
              "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(), "nvidia_smi": subprocess.check_output(["nvidia-smi", "-L"], text=True),
              "rank": options.rank, "members": members, "layer": options.layer, "microbatch": options.microbatch,
              "native_step": ready["step"], "token_shape": list(tokens.shape), "gradient_shape": list(gradient.shape),
              "dtype": str(tokens.dtype), "topk": indices.shape[1],
              "native_ready": str(options.native_expert_ready),
              "native_ready_sha256": hashlib.sha256(options.native_expert_ready.read_bytes()).hexdigest(),
              "permute_source": str(source), "permute_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "modes": []}
    references = []
    for deterministic in (False, True):
        result, reference = repeat_backward(permute, tokens, indices, gradient, options.repetitions, deterministic)
        report["modes"].append(result)
        references.append(reference)
        print("PERMUTATION_BACKWARD_REPEATABILITY", deterministic, result["all_exact"], flush=True)
    delta = (references[0].double() - references[1].double()).abs()
    report["mode_difference"] = {"exact": torch.equal(*references),
                                 "different_elements": int(torch.count_nonzero(delta)),
                                 "max_absolute_difference": float(delta.max())}
    report["execution_completed"] = True
    text = json.dumps(report, indent=2) + "\n"
    for path in (options.cloud_directory / "permutation_backward.json", options.local_report):
        with path.open("x") as output:
            output.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
