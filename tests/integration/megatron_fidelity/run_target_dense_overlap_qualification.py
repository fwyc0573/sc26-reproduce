"""Execute source-frozen CPU qualification for Dense overlap operands."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import target_dense_timing_matrix as timing
from target_timing_cases import recorded_window, check_operand_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    options = parser.parse_args()
    plan = json.loads(options.plan.read_text())
    case = recorded_window(plan)
    receipt_path = Path(plan["qualification_submission"])
    receipt = json.loads(receipt_path.read_text())
    timing.require(timing.sha256(options.plan) == receipt["matrix_sha256"],
                   "Qualification plan/receipt binding changed")
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()),
                   "Qualification source freeze changed before worker start")
    native = Path(plan["native_directory"])
    native.relative_to(timing.CLOUD)
    cloud = Path(plan["cloud_directory"])
    cloud.relative_to(timing.CLOUD)
    business = native / "business.json"
    timing.require(timing.sha256(business) == plan["native_business_sha256"],
                   "Published native overlap operands changed")
    timing.require(timing.sha256(plan["cpu_qualification"]) == plan["cpu_qualification_sha256"],
                   "Native CPU qualification changed")
    timing.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                   "CPU operand qualification must not expose a GPU")
    cloud.mkdir(parents=True, exist_ok=False)
    local_report = Path(plan["qualification_report"])
    local_report.parent.mkdir(parents=True, exist_ok=True)
    log_path = cloud / "qualification.log"
    report = {"case": plan["case"], "execution_completed": False,
        "source_hashes_unchanged": False, "command": plan["command"],
        "native_business_sha256": plan["native_business_sha256"],
        "cpu_qualification_sha256": plan["cpu_qualification_sha256"],
        "worker_node": os.environ.get("KUBEBRAIN_NODE_NAME"), "python": sys.version}
    try:
        with log_path.open("x") as log:
            completed = subprocess.run(plan["command"], cwd=timing.ROOT,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), stdout=log, stderr=subprocess.STDOUT)
        report["returncode"] = completed.returncode
        timing.require(completed.returncode == 0, "Native operand qualification failed; inspect qualification.log")
        qualified = json.loads(local_report.read_text())
        check_operand_identity(case, qualified, plan)
        timing.require(qualified["passed"] and qualified["execution_completed"]
            and qualified["case"] == plan["case"]
            and qualified["native_business_sha256"] == plan["native_business_sha256"]
            and qualified["total_rank_steps"] == case.steps * case.world,
            "CPU qualifier did not publish complete source-bound overlap evidence")
        digest = timing.sha256(local_report)
        timing.require(timing.sha256(cloud / "qualification.json") == digest,
                       "Cloud qualification report differs from the local release output")
        report.update(execution_completed=True, passed=True,
            qualification_sha256=digest,
            input_only_reductions=qualified["input_only_reductions"],
            pipeline_operands=qualified["pipeline_operands"])
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
        if not report["source_hashes_unchanged"]:
            report["execution_completed"] = False
        timing.write_json(cloud / "worker.json", report)
    timing.require(report["execution_completed"] and report["source_hashes_unchanged"],
                   "Qualification source freeze changed during execution")
    print("TARGET_DENSE_OVERLAP_OPERANDS_QUALIFIED", report["input_only_reductions"],
          report["pipeline_operands"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
