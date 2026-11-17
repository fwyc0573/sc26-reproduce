"""Verify completed cloud publications and inspect actual reduction diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity
from dense_reduction_replay import four_member_sums, peer_collective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--probe-directory", type=Path, required=True)
    parser.add_argument("--publications", type=Path, required=True)
    parser.add_argument("--publication-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    publications = []
    for row in json.loads(options.publications.read_text()):
        path = Path(row["cloud"])
        path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != row["sha256"]:
            raise ValueError("Canonical cloud publication differs from local evidence: " + str(path))
        publications.append(dict(row, exact=True))
    options.publication_report.write_text(json.dumps({"execution_completed": True,
        "passed": True, "publications": publications}, indent=2) + "\n")
    report = {"execution_completed": False, "publications": publications,
        "nccl_log_lines": {}, "two_element_sums": [],
        "scope": "Canonical identity and original expert arithmetic diagnosis; no model/state/timing acceptance."}
    for path in sorted(options.probe_directory.glob("nccl.*.log")):
        report["nccl_log_lines"][path.name] = [line.rstrip() for line in path.read_text().splitlines()
            if any(word in line for word in ("Channel", "Trees", "Ring", "AllReduce", "algorithm", "nChannels", "Algo", "threadThresholds", "coll channels"))]
    business = json.loads((options.native_directory / "business.json").read_text())
    case = next(row for row in business["commands"] if row["case"] == "expert_replicas")
    native = Path(case["directory"])
    probe = json.loads((options.probe_directory / "summary.json").read_text())
    members = probe["ranks"][0]["cases"][-1]["original_members"]
    records = {}
    for rank in members:
        audit = json.loads((native / "samples/audit" / f"rank{rank}.json").read_text())
        for step, entry in enumerate(audit["steps"]):
            records[rank, step] = json.loads(Path(entry["native_reduction_inputs"]).read_text())["records"]
    common = None
    for step in range(case["steps"]):
        reference = records[members[0], step]
        ordinal = next(i for i, row in enumerate(reference)
            if row["members"] == members and row["op"] == "SUM" and row["input_identity"]["shape"] == [2])
        peers = [peer_collective(reference, ordinal, records[rank, step]) for rank in members]
        values = [torch.load(row["path"], mmap=True, map_location="cpu", weights_only=True)["input"] for row in peers]
        if any(tensor_identity(value) != row["input_identity"] for value, row in zip(values, peers, strict=True)):
            raise ValueError("Original two-element SUM operand changed")
        expected = identity(peers[0]["output_identity"])
        matches = [name for name, value in four_member_sums(values) if identity(tensor_identity(value)) == expected]
        common = matches if common is None else [name for name in common if name in matches]
        report["two_element_sums"].append({"step": step, "members": members,
            "original_inputs_exact": True, "matching_trees": matches})
    report["common_two_element_trees"] = common
    report["execution_completed"] = True
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
    print("TARGET_NCCL_DIAGNOSIS", len(report["nccl_log_lines"]), common, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
