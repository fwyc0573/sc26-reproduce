"""Compare recorded dense pipeline values and gradients at explicit training boundaries."""

import argparse
import json
from pathlib import Path


def identity(value):
    if isinstance(value, list):
        return [identity(item) for item in value]
    if isinstance(value, dict):
        return {key: identity(item) for key, item in value.items() if key != "raw_sha256"}
    return value


def gradients(reference, candidate):
    expected = {row["name"]: identity(row) for row in reference}
    actual = {row["name"]: identity(row) for row in candidate}
    return {"reference_count": len(expected), "candidate_count": len(actual),
            "missing": sorted(expected.keys() - actual.keys()),
            "extra": sorted(actual.keys() - expected.keys()),
            "mismatches": [name for name in sorted(expected.keys() & actual.keys())
                           if expected[name] != actual[name]],
            "exact": expected == actual}


def compare(native_reports, fake_reports):
    native = {report["logical_rank"]: report for report in native_reports.values()
              if "logical_rank" in report}
    fake = {report["logical_rank"]: report for report in fake_reports.values()
            if "logical_rank" in report}
    report = {"scope": "Work identity and boundary diagnosis; not timing acceptance.",
              "missing_fake_ranks": sorted(native.keys() - fake.keys()), "ranks": {}}
    for rank in sorted(native.keys() & fake.keys()):
        reference, candidate = native[rank], fake[rank]
        result = {"native_completed": reference.get("execution_completed", False),
                  "fake_completed": candidate.get("execution_completed", False),
                  "native_step_count": len(reference["steps"]),
                  "fake_step_count": len(candidate["steps"]),
                  "native_gradient_scaling_factors": reference["gradient_scaling_factors"],
                  "fake_gradient_scaling_factors": candidate["gradient_scaling_factors"], "steps": []}
        for index, (expected, actual) in enumerate(zip(reference["steps"], candidate["steps"])):
            candidate_boundary = ("pre_dp_grads" if "pre_dp_grads" in actual
                                  else "grads_before_optimizer")
            result["steps"].append({
                "step": index,
                "forward_count_match": expected["forward_count"] == actual["forward_count"],
                "backward_count_match": expected["backward_count"] == actual["backward_count"],
                "batch_values_exact": identity(expected["batches"]) == identity(actual["batches"]),
                "pipeline_values_exact": identity(expected["pipeline"]) == identity(actual["pipeline"]),
                "fake_pre_dp_boundary_available": "pre_dp_grads" in actual,
                "native_pre_dp_vs_fake_" + candidate_boundary:
                    gradients(expected["pre_dp_grads"], actual[candidate_boundary]),
                "pre_optimizer_gradients": gradients(expected["grads_before_optimizer"],
                                                      actual["grads_before_optimizer"]),
                "native_optimizer": expected["optimizer"], "fake_optimizer": actual["optimizer"],
            })
        report["ranks"][rank] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-evidence", type=Path, required=True)
    parser.add_argument("--fake-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    reference = json.loads(options.native_evidence.read_text())["reports"]
    candidate = json.loads(options.fake_evidence.read_text())["reports"]
    report = compare(reference, candidate)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    for rank, result in report["ranks"].items():
        for step in result["steps"]:
            key = next(name for name in step if name.startswith("native_pre_dp_vs_fake_"))
            print("rank", rank, "step", step["step"], "pipeline", step["pipeline_values_exact"],
                  key, step[key]["exact"], "pre_optimizer", step["pre_optimizer_gradients"]["exact"])
    print("missing_fake_ranks", report["missing_fake_ranks"])


if __name__ == "__main__":
    main()
