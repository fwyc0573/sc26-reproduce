"""Verify a fixed ring schedule from native operands without reading reduced tensors or masks."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from dense_reduction_replay import DenseReductionReplay


def verify_group(group, payloads, schedule):
    import torch

    results = []
    for rank in group["members"]:
        record = next(row for row in payloads if row["case"] == group["case"]
            and row["step"] == group["step"] and row["ordinal"] == group["ordinal"] and row["rank"] == rank)
        local = torch.load(record["path"], map_location="cpu", weights_only=True)["input"]
        replay = DenseReductionReplay(schedule["native_input_directory"], rank, group["step"],
                                      ring_schedule=schedule)
        replay.ordinal = group["ordinal"]
        replay.all_reduce(local, group["op"], group["members"])
        results.append(dict(rank=rank, **replay.results[0]))
    return {"case": group["case"], "step": group["step"], "ordinal": group["ordinal"],
            "members": group["members"], "elements": group["shape"][0], "comparisons": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-report", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    options = parser.parse_args()
    import torch

    torch.set_num_threads(options.threads)
    ready = json.loads(options.ready_report.read_text())
    schedule = json.loads(options.ring_schedule.read_text())
    if (not ready["execution_completed"] or not ready["two_member_groups_exact"]
            or schedule["ready_sha256"] != hashlib.sha256(options.ready_report.read_bytes()).hexdigest()):
        raise ValueError("Ring verification requires the exact qualified native operand report")
    groups = [verify_group(group, ready["payloads"], schedule)
              for group in ready["groups"] if len(group["members"]) == 4]
    report = {"scope": "Fixed arithmetic reconstruction from qualified operands; no physical protocol or fake-state/timing acceptance.",
              "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "torch": torch.__version__, "threads": options.threads, "groups": groups,
              "ready_sha256": hashlib.sha256(options.ready_report.read_bytes()).hexdigest(),
              "schedule_sha256": hashlib.sha256(options.ring_schedule.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "two_member_evidence_reused": True,
              "all_outputs_exact": bool(groups) and all(row["output_exact"] for group in groups
                                                        for row in group["comparisons"]),
              "execution_completed": True}
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_RING_RECONSTRUCTION", report["all_outputs_exact"],
          sum(len(group["comparisons"]) for group in groups), flush=True)


if __name__ == "__main__":
    main()
