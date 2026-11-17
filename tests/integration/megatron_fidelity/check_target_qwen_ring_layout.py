"""Test source-derived ring arithmetic against retained actual NCCL outputs."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity
from dense_reduction_replay import peer_collective, simple_ring_sum
from diagnose_target_qwen_layout import channel_ring_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--probe-directory", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    native = options.native_directory / "expert_replicas"
    ring = json.loads(options.ring_schedule.read_text())
    probe = json.loads((options.probe_directory / "summary.json").read_text())
    report = {"execution_completed": False, "groups": [],
        "scope": "Observed RING/SIMPLE16-channel diagnostic arithmetic; no original qualification or timing acceptance."}
    for row in probe["ranks"][0]["cases"]:
        if row["mode"] != "standalone":
            continue
        members = row["original_members"]
        records = {}
        for rank in members:
            audit = json.loads((native / "samples/audit" / f"rank{rank}.json").read_text())
            records[rank] = json.loads(Path(audit["steps"][row["step"]]["native_reduction_inputs"]).read_text())["records"]
        peers = [peer_collective(records[members[0]], row["ordinal"], records[rank]) for rank in members]
        inputs = [torch.load(record["path"], mmap=True, map_location="cpu", weights_only=True)["input"] for record in peers]
        if any(identity(tensor_identity(value)) != identity(record["input_identity"])
               for value, record in zip(inputs, peers, strict=True)):
            raise ValueError("Original ring input identity changed")
        observed = torch.load(row["output_path"], mmap=True, map_location="cpu", weights_only=True)
        if identity(tensor_identity(observed)) != row["actual"]:
            raise ValueError("Retained actual NCCL diagnostic output changed")
        cycle = next(group["cycle"] for group in ring["groups"] if group["members"] == members)
        schedule = dict(ring["parameters"], cycle=cycle)
        result = {"members": members, "actual": row["actual"], "original_native": row["expected"],
            "parameters": schedule, "hypotheses": []}
        for name, actual in (("legacy_global", simple_ring_sum(inputs, schedule)),
                ("channel_local", channel_ring_sum(inputs, schedule["channels"], schedule["chunk_elements"], cycle))):
            actual_identity = identity(tensor_identity(actual))
            mismatches = (actual != observed).nonzero().flatten()
            check = {"name": name, "identity": actual_identity, "diagnostic_exact": actual_identity == row["actual"],
                "original_native_exact": actual_identity == row["expected"], "differing_values": mismatches.numel(),
                "first_differing_indices": mismatches[:16].tolist()}
            result["hypotheses"].append(check)
            print("TARGET_RING_LAYOUT", members, name, check, flush=True)
        result["fixed_cycle_hypotheses"] = []
        for tail in permutations(range(1, len(members))):
            candidate = (0, *tail)
            value = channel_ring_sum(inputs, schedule["channels"], schedule["chunk_elements"], candidate)
            actual_identity = identity(tensor_identity(value))
            check = {"cycle": list(candidate), "identity": actual_identity,
                "original_native_exact": actual_identity == row["expected"]}
            result["fixed_cycle_hypotheses"].append(check)
            print("TARGET_RING_CYCLE", members, candidate, check["original_native_exact"], flush=True)
        report["groups"].append(result)
    report["execution_completed"] = True
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
