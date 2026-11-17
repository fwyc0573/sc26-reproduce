"""Diagnose target Qwen reduction groups and fixed FP32 addition hypotheses."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity
from dense_reduction_replay import four_member_sums, simple_ring_sum
from qualify_target_dense_operands import input_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    business_path = native / "business.json"
    business = json.loads(business_path.read_text())
    assert business["execution_completed"] and business["qualified_native_operands"]
    report = {"scope": "Read-only original-input diagnosis; no qualification or timing acceptance.",
              "native_business_sha256": hashlib.sha256(business_path.read_bytes()).hexdigest(),
              "torch": torch.__version__, "cases": []}
    for case in business["commands"]:
        counts = Counter()
        unsupported = []
        first = {}
        for row in case["ranks"]:
            audit_path = Path(row["report"])
            assert hashlib.sha256(audit_path.read_bytes()).hexdigest() == row["report_sha256"]
            audit = json.loads(audit_path.read_text())
            for step, entry in enumerate(audit["steps"]):
                manifest = json.loads(Path(entry["native_reduction_inputs"]).read_text())
                assert manifest["completed"]
                for record in manifest["records"]:
                    key = (tuple(record["members"]), record["op"], tuple(record["input_identity"]["shape"]), record["input_identity"]["dtype"])
                    counts[key] += 1
                    if len(record["members"]) not in (1, 2, 4) and len(unsupported) < 8:
                        unsupported.append(record)
                    if row["rank"] in (0, 1, 2, 3) and step == 0 and record["ordinal"] == 0:
                        first[row["rank"]] = record
        result = {"case": case["case"], "groups": [{"members": list(k[0]), "op": k[1], "shape": list(k[2]), "dtype": k[3], "records": n} for k, n in counts.items()], "unsupported_examples": unsupported}
        report["cases"].append(result)
        print("TARGET_REDUCTION_GROUPS", case["case"], json.dumps(result), flush=True)
        if case["case"] == "expert_replicas":
            inputs = []
            for rank in range(4):
                record = first[rank]
                path = Path(record["path"])
                assert path.stat().st_size == record["bytes"]
                payload = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                assert input_identity(payload["input"], options.chunk_elements) == record["input_identity"]
                inputs.append(payload["input"])
            expected = identity(first[0]["output_identity"])
            assert all(identity(record["output_identity"]) == expected for record in first.values())
            ring = json.loads(options.ring_schedule.read_text())
            schedule = dict(ring["parameters"], cycle=ring["groups"][0]["cycle"])
            observed = identity(tensor_identity(simple_ring_sum(inputs, schedule)))
            result["original_fixed_ring_matches"] = observed == expected
            result["original_fixed_ring_identity"] = observed
            result["native_output_identity"] = expected
            print("TARGET_RING_REPRODUCTION", result["original_fixed_ring_matches"], flush=True)
            digests = {}
            flat = [v.reshape(-1) for v in inputs]
            for start in range(0, flat[0].numel(), options.chunk_elements):
                for name, value in four_member_sums([v[start:start + options.chunk_elements] for v in flat]):
                    value[value == 0] = 0
                    digests.setdefault(name, hashlib.sha256()).update(value.view(torch.uint8).numpy().tobytes())
            result["fixed_tree_matches"] = [name for name, digest in digests.items() if digest.hexdigest() == expected["sha256"]]
            print("TARGET_FIXED_TREE_MATCHES", result["fixed_tree_matches"], flush=True)
    report["execution_completed"] = True
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
