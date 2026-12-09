"""Execute one Dense preparation rank through the existing capture validator."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from prepare_target_dense_timing import check_plan
from run_target_dense_timing_matrix import run_commands
import target_dense_timing_matrix as timing


def run(plan, runner=None):
    check_plan(plan)
    report = {"case": "dense", "rank": plan["rank"], "marker": plan["marker"],
        "plan_sha256": timing.sha256(plan["plan_path"]), "passed": False, "execution_completed": False,
        "commands": [dict(row, verdict="NOT_RUN", returncode=None) for row in plan["commands"]]}
    path = Path(plan["local_report"])
    timing.write_json(path, report, exclusive=True)

    def save():
        timing.write_json(path, report)

    try:
        report["worker"] = {"job": os.environ["KUBEBRAIN_RJOB_NAME"], "replica": os.environ["KUBEBRAIN_REPLICA_NAME"],
                            "node": os.environ["KUBEBRAIN_NODE_NAME"], "nvidia_smi": subprocess.check_output(
                                ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).strip()}
        save()
        code = run_commands(plan["commands"], report, save, operand_task=Path(plan["plan_path"]).parent,
                            **({"runner": runner} if runner is not None else {}))
    finally:
        report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
        report["passed"] = report["passed"] and report["source_hashes_unchanged"]
        report["execution_completed"] = report["execution_completed"] and report["source_hashes_unchanged"]
        save()
    return code if report["passed"] else (code or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    timing.require(plan["plan_path"] == str(args.plan.resolve()), "Foreign Dense preparation plan path")
    return run(plan)


if __name__ == "__main__":
    raise SystemExit(main())
