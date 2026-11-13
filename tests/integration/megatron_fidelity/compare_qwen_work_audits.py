"""Compare retained native and fake Qwen work before accepting compute timings."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from compare_dense_work_audits import gradients, identity
from inspect_qwen_work_values import has_zero_identity


def compare_rank(native, fake, warmup_steps):
    steps = []
    for ordinal, (expected, actual) in enumerate(zip(native["steps"], fake["steps"])):
        reference = {(row["layer"], row["microbatch"]): row for row in expected["moe"]}
        candidate = {(row["layer"], row["microbatch"]): row for row in actual["moe"]}
        if len(reference) != len(expected["moe"]) or len(candidate) != len(actual["moe"]):
            raise ValueError("The MoE audit repeats a layer/microbatch identity")
        records = []
        for key in reference.keys() & candidate.keys():
            left, right = reference[key], candidate[key]
            checks = {name: identity(left[name]) == identity(right[name]) for name in
                      ("input", "routing_indices", "routing_scores", "local_expert_indices",
                       "tokens_per_expert", "dispatched_input", "expert_output", "output")}
            records.append({"layer": key[0], "microbatch": key[1], "checks": checks,
                            "native_zero": {name: has_zero_identity(left[name]) for name in
                                            ("input", "dispatched_input", "expert_output", "output")},
                            "fake_zero": {name: has_zero_identity(right[name]) for name in
                                          ("input", "dispatched_input", "expert_output", "output")}})
        records.sort(key=lambda row: (row["microbatch"], row["layer"]))
        checks = {name: expected[name] == actual[name] for name in
                  ("forward_count", "backward_count", "finalization_count", "optimizer_count")}
        checks.update({"batches": identity(expected["batches"]) == identity(actual["batches"]),
                       "pipeline": identity(expected["pipeline"]) == identity(actual["pipeline"]),
                       "module_layouts": expected["module_calls"] == actual["module_calls"],
                       "moe_record_identities": reference.keys() == candidate.keys(),
                       "moe_values": bool(records) and all(all(row["checks"].values()) for row in records)})
        boundaries = {name: gradients(expected[name], actual[name]) for name in
                      ("pre_dp_grads", "post_dp_grads", "grads_before_optimizer")}
        state = {name: identity(expected[name]) == identity(actual[name]) for name in
                 ("optimizer_state", "model_weights_after_optimizer", "scheduler_before_step")}
        steps.append({"ordinal": ordinal, "measured": ordinal >= warmup_steps,
                      "checks": checks, "moe": records, "gradients": boundaries, "state": state,
                      "native_optimizer": expected["optimizer"], "fake_optimizer": actual["optimizer"]})
    return {"rank": native["logical_rank"],
            "native_completed": bool(native.get("execution_completed")),
            "fake_completed": bool(fake.get("execution_completed")),
            "step_counts_match": len(native["steps"]) == len(fake["steps"]),
            "initial_parameters": gradients(native["parameter_shapes"], fake["parameter_shapes"]),
            "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work", type=Path, required=True)
    parser.add_argument("--fake-work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    native = json.loads(options.native_work.read_text())
    fake = json.loads(options.fake_work.read_text())
    if not native.get("execution_completed") or not fake.get("execution_completed"):
        raise ValueError("Both retained executions must have completed")
    if (native["warmup_steps"], native["measured_steps"]) != (fake["warmup_steps"], fake["measured_steps"]):
        raise ValueError("Native and fake step windows differ")
    available = {(item["case"], row["rank"]): Path(row["raw_audit"])
                 for item in native["commands"] for row in item["ranks"]}
    candidates = {(item["case"], item["rank"]): item["audit"] for item in fake["commands"]}
    if len(candidates) != len(fake["commands"]) or not candidates.keys() <= available.keys():
        raise ValueError("Fake case/rank identities are repeated or absent from native")
    report = {"scope": "Retained work/value diagnosis only; incomplete fake coverage and no timing acceptance.",
              "python": sys.version, "warmup_steps": native["warmup_steps"],
              "measured_steps": native["measured_steps"], "ranks": [],
              "missing_fake": [{"case": case, "rank": rank} for case, rank in sorted(available.keys() - candidates.keys())],
              "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                         (options.native_work, options.fake_work)},
              "query_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for case, rank in sorted(candidates):
        path = available[case, rank]
        result = compare_rank(json.loads(path.read_text()), candidates[case, rank], native["warmup_steps"])
        result.update(case=case, native_audit=str(path), native_audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report["ranks"].append(result)
    report["diagnostic_completed"] = True
    options.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    text = json.dumps(report, indent=2) + "\n"
    with options.output.open("x") as output:
        output.write(text)
    with options.local_report.open("x") as output:
        output.write(text)
    print("QWEN_NATIVE_FAKE_WORK_DIAGNOSIS", len(report["ranks"]), "ranks", flush=True)


if __name__ == "__main__":
    main()
