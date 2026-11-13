"""Retain fake MoE gradients before the existing strict native-send refusal."""

import argparse
from functools import wraps
import json
from pathlib import Path
import sys


def tensor_comparison(actual, expected):
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"exact": False, "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape), "actual_dtype": str(actual.dtype),
                "expected_dtype": str(expected.dtype)}
    delta = actual.double() - expected.double()
    norm = float(expected.double().norm())
    return {"exact": torch.equal(actual, expected),
            "different_elements": int(torch.count_nonzero(delta)),
            "max_absolute_difference": float(delta.abs().max()),
            "actual_norm": float(actual.double().norm()), "expected_norm": norm,
            "relative_l2_error": float(delta.norm()) / norm if norm else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-layer", required=True)
    parser.add_argument("--observed-microbatch", type=int, required=True)
    options, remaining = parser.parse_known_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import torch
    import audit_old_dense_work as capture
    import replay_qwen_expert_receives as replay
    from qwen_expert_replay import load_native_pair

    directory = Path(remaining[remaining.index("--native-expert-audit-directory") + 1])
    ready = json.loads(Path(remaining[remaining.index("--native-expert-ready") + 1]).read_text())
    rank = int(remaining[remaining.index("--fake-current-rank-id") + 1])
    members = next(group for group in ready["expert_groups"] if rank in group)
    audits = {peer: json.loads((directory / ("rank" + str(peer) + ".json")).read_text()) for peer in members}
    snapshots, _ = load_native_pair(audits, members, 0)
    key = (options.observed_layer, options.observed_microbatch)
    expected = snapshots[rank][key]
    del snapshots
    retained = []
    original_observation = capture.observe_module_work

    @wraps(original_observation)
    def observe(model, current_step, moe_layer_type, moe_tensors=None):
        if moe_tensors is not None:
            raise ValueError("This entrypoint must observe the fake receive diagnostic only")
        return original_observation(model, current_step, moe_layer_type, retained)

    capture.observe_module_work = observe
    sys.argv = [str(Path(replay.__file__)), *remaining]
    try:
        replay.main()
    finally:
        capture.observe_module_work = original_observation
        replay_error = sys.exc_info()[1]
        try:
            records = [row for row in retained if (row["layer"], row["microbatch"]) == key]
            report = {"scope": "Actual backward-boundary observation; strict replay still refuses mismatched local sends.",
                      "rank": rank, "layer": key[0], "microbatch": key[1],
                      "observed_boundary_count": len(records), "qualified_observation": False,
                      "comparisons": {},
                      "python": sys.version, "torch": torch.__version__}
            destination = Path(remaining[remaining.index("--output-directory") + 1])
            destination.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
            destination.mkdir(parents=True, exist_ok=True)
            if replay_error is not None:
                report["replay_error"] = {"type": type(replay_error).__name__, "message": str(replay_error)}
            if len(records) == 1:
                actual = records[0]
                report["comparisons"] = {name: tensor_comparison(value, expected[name])
                                         for name, value in actual.items() if torch.is_tensor(value)}
                report["missing_native_gradients"] = sorted(name for name in expected
                    if name.endswith("_gradient") and name not in actual)
                report["qualified_observation"] = not report["missing_native_gradients"]
                with (destination / "observed_moe_gradients.pt").open("xb") as output:
                    torch.save(actual, output)
            else:
                report["observation_error"] = "The selected fake MoE boundary was not observed exactly once"
            with (destination / "observed_moe_gradients.json").open("x") as output:
                output.write(json.dumps(report, indent=2) + "\n")
            print("QWEN_MOE_GRADIENT_OBSERVATION", json.dumps(report), flush=True)
            if len(records) != 1 and replay_error is None:
                raise ValueError(report["observation_error"])
        except Exception as observation_error:
            if replay_error is None:
                raise
            print("QWEN_MOE_GRADIENT_OBSERVATION_ERROR", type(observation_error).__name__,
                  str(observation_error), file=sys.stderr, flush=True)



if __name__ == "__main__":
    main()
