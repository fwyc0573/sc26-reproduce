"""Recover historical Phase M strict artifact evidence without releasing its owner."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

from prepare_phase_m_allocation_measurement import _semantic_facts
import target_dense_fake_work  # Load the existing strict comparison contract before pinning it.
import target_dense_timing_matrix as timing
from target_timing_cases import worker_recipe
from target_timing_release import ref, utc


CASES = (
    ("expert_replicas", "20261207m1expert2", "exp-1207-161329-941694"),
    ("tensor_parallel", "20261207m1tp1", "exp-1207-161848-832997"),
    ("expert_replicas_overlap", "20261207m2qov3", "exp-1207-162022-977525"),
)
PERSONAL_CLOUD = Path("/mnt/codesign-exp/ycfeng")
RECOVERY_NAME = "phase_m_strict_artifact_recovery_20261208"


def read(path):
    return json.loads(Path(path).read_bytes())


def source_drift(pins):
    changed = []
    for name, expected in pins.items():
        path = Path(name)
        actual = timing.sha256(path) if path.is_file() else None
        if actual != expected:
            changed.append({"path": name, "original_sha256": expected, "current_sha256": actual})
    return {"pinned_files": len(pins), "unchanged_files": len(pins) - len(changed),
            "changed_or_missing": changed,
            "scope": "Current source readback; does not replace the original worker source recheck."}


def validator_sources():
    paths = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and Path(name).suffix == ".py" and Path(name).resolve().is_relative_to(timing.ROOT):
            paths.add(Path(name).resolve())
    return {str(path): timing.sha256(path) for path in sorted(paths)}


def originals(task, case, marker, owner):
    stem = Path(task) / f"phase_m_allocation_measurement_{case}_{marker}_rank0_strict"
    paths = {key: Path(str(stem) + suffix) for key, suffix in (
        ("plan", "_plan.json"), ("receipt", "_submission.json"),
        ("report", "_business.json"), ("journal", "_observations.jsonl"))}
    docs = {key: read(path) for key, path in paths.items() if key != "journal"}
    plan, receipt, report = (docs[key] for key in ("plan", "receipt", "report"))
    refs = {key: ref(path) for key, path in paths.items()}
    identity = {"case": case, "marker": marker, "rank": 0, "unit": "strict"}
    timing.require(all(all(doc.get(key) == value for key, value in identity.items())
                       for doc in (plan, receipt, report)), "Foreign original strict identity")
    timing.require(plan["plan_path"] == str(paths["plan"])
                   and plan["receipt_path"] == str(paths["receipt"])
                   and plan["local_report"] == str(paths["report"])
                   and plan["observation_path"] == str(paths["journal"]), "Original record paths differ")
    timing.require(receipt.get("name") == owner and receipt.get("uid")
                   and report.get("owner", {}).get("name") == owner
                   and report["owner"].get("uid") == receipt["uid"], "Foreign original worker owner")
    timing.require(receipt.get("matrix_sha256") == refs["plan"]["sha256"]
                   and report.get("plan_sha256") == refs["plan"]["sha256"]
                   and receipt.get("source_sha256") == plan.get("source_sha256")
                   and bool(plan.get("source_sha256")), "Original plan binding differs")
    timing.require(receipt.get("freeze_released") is False
                   and receipt.get("owner_exit_code") == 0
                   and receipt.get("terminal", {}).get("phase") == "Succeeded"
                   and receipt["terminal"].get("replica_exit_codes") == [0]
                   and receipt["terminal"].get("restart_counts") == [0],
                   "Original owner is not an unreleased successful diagnostic")
    replicas = receipt["terminal"].get("replicas", [])
    timing.require(len(replicas) == 1 and report["owner"].get("replica") == replicas[0]["name"],
                   "Original replica binding differs")
    containers = replicas[0].get("status", {}).get("containerStatuses", [])
    timing.require(len(containers) == 1 and containers[0].get("restartCount") == 0
                   and containers[0].get("state", {}).get("terminated", {}).get("exitCode") == 0,
                   "Original stored container was not successful")
    for doc in (plan, receipt, report):
        timing.require(doc.get("formal_eligible") is False and doc.get("formal_accuracy_passed") is False,
                       "Recovery is restricted to historical diagnostics")
    timing.require(report.get("passed") is True and report.get("execution_completed") is True
                   and report.get("source_hashes_unchanged") is True,
                   "Original worker did not publish successful completion")
    events = [json.loads(line) for line in paths["journal"].read_text().splitlines()]
    complete = events[-1]
    timing.require(complete.get("kind") == "worker_report_complete" and complete.get("passed") is True
                   and complete.get("plan_sha256") == refs["plan"]["sha256"]
                   and complete.get("report") == refs["report"], "Worker journal does not bind the final report")
    timing.require("summary" not in complete, "This recovery only covers owners without a worker summary")
    timing.require(plan.get("unit") == "strict" and len(plan.get("commands", [])) == 1
                   and len(report.get("commands", [])) == 1, "Expected exactly one original strict command")
    row, result = plan["commands"][0], report["commands"][0]
    timing.require(row.get("tag") == "strict" and receipt.get("commands") == plan["commands"]
                   and all(result.get(key) == value for key, value in row.items())
                   and result.get("verdict") == "PASS" and result.get("returncode") == 0,
                   "Original strict command did not pass or differs from its plan")
    cloud = Path(plan["cloud_directory"])
    timing.require(cloud.is_absolute() and cloud.is_relative_to(PERSONAL_CLOUD)
                   and ".." not in cloud.parts, "Original cloud directory escapes the personal subtree")
    expected = {"log": cloud / "capture/strict.log", "rank_business": cloud / "capture/samples/business.json",
                "audit": cloud / "capture/samples/audit/rank0.json"}
    artifacts = result.get("artifacts", {})
    timing.require(set(artifacts) == set(expected), "Unexpected original artifact set")
    for name, path in expected.items():
        entry = artifacts[name]
        timing.require(row.get(name) == str(path) and entry.get("path") == str(path)
                       and timing.re.fullmatch(r"[a-f0-9]{64}", entry.get("sha256", "")),
                       "Artifact differs from the exact frozen row path or digest")
    timing.require(result.get("rank_business_sha256") == artifacts["rank_business"]["sha256"],
                   "Original rank business digest is not bound")
    runtime = report["placement"]["runtime"]
    timing.require(runtime["interpreter"] == row["command"][0]
                   and receipt.get("recipe") == plan["recipe"]
                   and receipt.get("expected_nfs", "").endswith(":/data/ycfeng:/data/ycfeng"),
                   "Successful runtime or complete local source mount is not recorded")
    return {"case": case, "marker": marker, "owner": owner, "originals": refs}, plan, receipt, report


def preflight(task):
    records = [originals(task, *identity) for identity in CASES]
    runtimes = [report["placement"]["runtime"] for _, _, _, report in records]
    timing.require(all(runtime == runtimes[0] for runtime in runtimes), "Original runtime recipes differ")
    runtime = runtimes[0]
    interpreter = Path(runtime["interpreter"])
    timing.require(interpreter.is_file() and interpreter.resolve().is_relative_to(Path("/data/ycfeng"))
                   and sys.executable == str(interpreter) and platform.python_version() == runtime["python"],
                   "Preflight must use the successful mounted interpreter and Python version")
    return {"schema": "phase-m-strict-artifact-recovery-preflight-v1", "created_at": utc(),
            "formal_eligible": False, "original_runtime": runtime,
            "interpreter_target": str(interpreter.resolve()),
            "records": [{**record, "source_drift": source_drift(plan["source_sha256"])}
                        for record, plan, _, _ in records],
            "validator_source_sha256": validator_sources(),
            "recipe": worker_recipe(records[0][2], "/workspace/tmp/phase-m-strict-artifact-recovery-20261208",
                                     PERSONAL_CLOUD / RECOVERY_NAME, cpu=4)}


def verify_one(task, expected):
    record, plan, receipt, report = originals(task, expected["case"], expected["marker"], expected["owner"])
    timing.require(record["originals"] == expected["originals"], "Original records changed after preflight")
    row, result = plan["commands"][0], report["commands"][0]
    artifacts = []
    for name in ("log", "rank_business", "audit"):
        path = Path(row[name])
        timing.require(path.resolve().is_relative_to(PERSONAL_CLOUD), "Raw artifact escapes the personal subtree")
        digest = timing.sha256(path)
        timing.require(digest == result["artifacts"][name]["sha256"], "Raw artifact hash mismatch: " + str(path))
        size = path.stat().st_size
        if "bytes" in result["artifacts"][name]:
            timing.require(size == result["artifacts"][name]["bytes"], "Raw artifact byte count mismatch")
        artifacts.append({"name": name, "path": str(path), "sha256": digest, "bytes": size,
                          "matches_original_worker_ref": True})
    semantic = _semantic_facts(plan, row, result)
    timing.require(semantic["audit_window"]["steps"] == list(range(15)), "Strict audit iterations differ")
    for entry in artifacts:
        timing.require(timing.sha256(entry["path"]) == entry["sha256"], "Artifact changed during semantic validation")
    drift = source_drift(plan["source_sha256"])
    timing.require(all(ref(value["path"]) == value for value in record["originals"].values()),
                   "Original records changed during recovery")
    return {"schema": "phase-m-strict-artifact-recovery-v1", "verified_at": utc(), **record,
            "passed": True, "scope": "diagnostic-historical-raw-artifact-readback",
            "formal_eligible": False, "formal_accuracy_passed": False, "formal_timing_fidelity": False,
            "original_freeze_released": receipt["freeze_released"], "original_records_preserved": True,
            "original_release_error": receipt.get("release_error"),
            "original_terminal_evidence": "Stored original receipt only; not a fresh platform query",
            "original_worker_summary_created": False, "artifacts": artifacts, "strict_semantic": semantic,
            "current_source_drift": drift,
            "verification_limits": ["Rank 0 only; no all-rank, elapsed-time or simulator accuracy acceptance.",
                                    "Current strict validator is rerun against historical raw artifacts; source drift is disclosed.",
                                    "No original owner release or replacement worker summary is produced."]}


def recover(task, preflight_path, expected_sha256, output):
    timing.require(timing.sha256(preflight_path) == expected_sha256, "Recovery preflight digest differs")
    prepared = read(preflight_path)
    timing.require(prepared.get("schema") == "phase-m-strict-artifact-recovery-preflight-v1"
                   and prepared.get("formal_eligible") is False, "Foreign recovery preflight")
    timing.require([(r["case"], r["marker"], r["owner"]) for r in prepared["records"]] == list(CASES),
                   "Recovery must cover exactly the three original owners")
    timing.require(sys.executable == prepared["original_runtime"]["interpreter"]
                   and platform.python_version() == prepared["original_runtime"]["python"], "Worker interpreter differs")
    pins = prepared["validator_source_sha256"]
    timing.require(pins == validator_sources(), "Recovery validator sources changed after preflight")
    results = []
    for record in prepared["records"]:
        try:
            result = verify_one(task, record)
        except Exception as error:
            result = {**record, "passed": False, "formal_eligible": False, "original_freeze_released": False,
                      "error_type": type(error).__name__, "error": str(error)}
        path = output / f"{record['case']}_artifact_recovery.json"
        timing.write_json(path, result, exclusive=True)
        results.append({"case": record["case"], "owner": record["owner"], "passed": result["passed"], **ref(path)})
        print(json.dumps(results[-1]), flush=True)
    timing.require(pins == validator_sources(), "Recovery validator sources changed during validation")
    summary = {"schema": "phase-m-strict-artifact-recovery-run-v1", "finished_at": utc(),
               "passed": all(r["passed"] for r in results), "gpu": 0, "formal_eligible": False,
               "preflight": ref(preflight_path), "validator_source_sha256": pins,
               "worker": {"name": os.environ.get("KUBEBRAIN_RJOB_NAME"),
                          "replica": os.environ.get("KUBEBRAIN_REPLICA_NAME"),
                          "node": os.environ.get("KUBEBRAIN_NODE_NAME"),
                          "interpreter": sys.executable, "python": platform.python_version()}, "cases": results}
    timing.write_json(output / "artifact_verification.json", summary, exclusive=True)
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-directory", type=Path, default=timing.TASK)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-file", type=Path)
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    task, output = args.task_directory.resolve(), args.output_directory.resolve()
    timing.require(output.parent == task and output.name == RECOVERY_NAME, "Use the separate recovery evidence directory")
    if args.preflight:
        prepared = preflight(task)
        output.mkdir(exist_ok=False)
        timing.write_json(output / "preflight.json", prepared, exclusive=True)
        print(json.dumps({"preflight": ref(output / "preflight.json"), "gpu": 0, "cases": len(prepared["records"])}))
        return 0
    timing.require(args.preflight_file is not None and args.preflight_sha256, "Frozen preflight is required")
    return recover(task, args.preflight_file, args.preflight_sha256, output)


if __name__ == "__main__":
    raise SystemExit(main())
