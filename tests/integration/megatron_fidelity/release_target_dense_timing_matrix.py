"""Independently verify a terminal timing owner before releasing its source freeze."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from submit_target_dense_timing_matrix import container_evidence, inspect_job
import target_dense_timing_matrix as timing
from target_timing_cases import CASES, get_case


def verify_release(client, receipt, owner_exit_code, reader=inspect_job):
    job, replicas = reader(client, receipt["name"], replicas=True)
    phase = job["status"]["phase"]
    timing.require(phase in timing.TERMINAL_PHASES and receipt["terminal"]["phase"] == phase,
                   "Live/saved terminal phases do not agree")
    containers = [container for row in replicas for container in row["status"].get("containerStatuses", [])]
    timing.require(len(containers) == 1 and all(container.get("restartCount") == 0
                   and "terminated" in container.get("state", {}) for container in containers),
                   "Timing container is not terminal with zero restarts")
    codes = [container["state"]["terminated"]["exitCode"] for container in containers]
    timing.require(all((code == 0) == (owner_exit_code == 0) for code in codes)
                   and (phase == "Succeeded") == (owner_exit_code == 0), "Owner/container exit verdicts disagree")
    spec = json.dumps(job["spec"])
    timing.require(receipt["image"] in spec and receipt["expected_nfs"] in spec, "Frozen image/NFS mount not found")
    timing.require(receipt["source_hashes_unchanged"] and all(timing.verify_hashes(receipt["source_sha256"]).values())
                   and timing.sha256(receipt["matrix"]) == receipt["matrix_sha256"], "Source/matrix freeze changed")
    return {"name": receipt["name"], "uid": job["metadata"]["uid"], "live_phase": phase,
            "owner_exit_code": owner_exit_code, "source_count": len(receipt["source_sha256"]),
            "source_mount_verified": True, "image_verified": True, **container_evidence(replicas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--marker")
    parser.add_argument("--rank", type=int, choices=range(8), required=True)
    parser.add_argument("--owner-exit-code", type=int, required=True)
    options = parser.parse_args()
    timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use the StepMind RJob environment")
    from steptron.utils.stepmind import get_rjob_client

    case = get_case(options.case)
    timing.require(options.rank in range(case.world), "Rank outside case")
    marker = options.marker or case.marker
    path = timing.TASK / f"{case.prefix}_timing_submission_{marker}_rank{options.rank}.json"
    receipt = json.loads(path.read_text())
    evidence = verify_release(get_rjob_client(), receipt, options.owner_exit_code)
    business = json.loads((timing.TASK / f"{case.prefix}_timing_business_{marker}_rank{options.rank}.json").read_text())
    if options.owner_exit_code == 0:
        timing.require(business["passed"] and business["execution_completed"] and len(business["commands"]) == 12
                       and all(row["verdict"] == "PASS" for row in business["commands"]), "Complete rank business PASS required")
    now = datetime.now(timezone.utc).isoformat()
    receipt.update(freeze_released=True, owner_exit_code=options.owner_exit_code, source_release_checked_at=now,
                   source_release_evidence=evidence)
    timing.write_json(path, receipt)
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
