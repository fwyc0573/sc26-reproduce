"""Fault injection for historical strict artifact readback without owner release."""

from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(directory))
    verifier = importlib.import_module("verify_phase_m_strict_artifacts")
    cloud = tmp_path / "cloud"
    monkeypatch.setattr(verifier, "PERSONAL_CLOUD", cloud)
    task = tmp_path / "task"
    task.mkdir()
    case, marker, owner = verifier.CASES[0]
    stem = task / f"phase_m_allocation_measurement_{case}_{marker}_rank0_strict"
    paths = {key: Path(str(stem) + suffix) for key, suffix in (
        ("plan", "_plan.json"), ("receipt", "_submission.json"),
        ("report", "_business.json"), ("journal", "_observations.jsonl"))}
    command = {"tag": "strict", "command": [sys.executable],
               "log": str(cloud / "capture/strict.log"),
               "rank_business": str(cloud / "capture/samples/business.json"),
               "audit": str(cloud / "capture/samples/audit/rank0.json")}
    initial_fields, step_fields = verifier.target_dense_fake_work.comparison_fields(verifier.timing.get_case(case))
    business = {"case": case, "rank": 0, "passed": True, "execution_completed": True,
                "recorded_state_steps": 15,
                "comparison": {"exact": True, "initial_fields_equal": dict.fromkeys(initial_fields, True),
                               "steps": [{"ordinal": i, "exact": True,
                                          "fields_equal": dict.fromkeys(step_fields, True)} for i in range(15)]}}
    audit = {"logical_rank": 0, "execution_completed": True,
             "steps": [{"iteration": i} for i in range(15)]}
    for key, content in (("rank_business", business), ("audit", audit)):
        path = Path(command[key]); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    Path(command["log"]).write_text("Original strict child completed.\n")
    source = tmp_path / "capture.py"
    source.write_text("# Original capture source.\n")
    common = {"case": case, "marker": marker, "rank": 0, "unit": "strict",
              "formal_eligible": False, "formal_accuracy_passed": False}
    plan = {**common, "plan_path": str(paths["plan"]), "receipt_path": str(paths["receipt"]),
            "local_report": str(paths["report"]), "observation_path": str(paths["journal"]),
            "recipe": "set -e\n", "cloud_directory": str(cloud), "commands": [command],
            "source_sha256": {str(source): verifier.timing.sha256(source)}}
    paths["plan"].write_text(json.dumps(plan))
    plan_sha = verifier.timing.sha256(paths["plan"])
    artifacts = {name: verifier.ref(command[name]) for name in ("log", "rank_business", "audit")}
    result = {**command, "verdict": "PASS", "returncode": 0, "artifacts": artifacts,
              "rank_business_sha256": artifacts["rank_business"]["sha256"], "strict_business": business,
              "audit_window": {"logical_rank": 0, "execution_completed": True, "steps": list(range(15))}}
    report = {**common, "passed": True, "execution_completed": True, "source_hashes_unchanged": True,
              "plan_sha256": plan_sha, "owner": {"name": owner, "uid": "original-owner", "replica": owner + "-rank0"},
              "placement": {"runtime": {"interpreter": sys.executable}}, "commands": [result]}
    receipt = {**deepcopy(plan), "name": owner, "uid": "original-owner", "matrix_sha256": plan_sha,
               "freeze_released": False, "owner_exit_code": 0, "expected_nfs": "host:/data/ycfeng:/data/ycfeng",
               "terminal": {"phase": "Succeeded", "replica_exit_codes": [0], "restart_counts": [0],
                            "replicas": [{"name": owner + "-rank0", "status": {"containerStatuses": [
                                {"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}]}}]}}
    paths["receipt"].write_text(json.dumps(receipt))

    def publish():
        paths["report"].write_text(json.dumps(report))
        complete = {"kind": "worker_report_complete", "passed": True,
                    "plan_sha256": plan_sha, "report": verifier.ref(paths["report"])}
        paths["journal"].write_text(json.dumps(complete) + "\n")
        return verifier.originals(task, case, marker, owner)[0]

    expected = publish()
    return verifier, task, expected, command, report, source, publish, paths


def test_reads_all_raw_artifacts_and_preserves_original_records(recovery):
    verifier, task, expected, command, report, source, publish, paths = recovery
    before = {name: path.read_bytes() for name, path in paths.items()}
    result = verifier.verify_one(task, expected)
    assert result["passed"] is True
    assert len(result["artifacts"]) == 3
    assert result["strict_semantic"]["audit_window"]["steps"] == list(range(15))
    assert result["formal_eligible"] is False and result["original_freeze_released"] is False
    assert result["original_worker_summary_created"] is False
    assert before == {name: path.read_bytes() for name, path in paths.items()}


@pytest.mark.parametrize("artifact", ["log", "rank_business", "audit"])
def test_rejects_corrupt_raw_artifact(recovery, artifact):
    verifier, task, expected, command, *_ = recovery
    Path(command[artifact]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Raw artifact hash mismatch"):
        verifier.verify_one(task, expected)


def test_rejects_missing_raw_artifact(recovery):
    verifier, task, expected, command, *_ = recovery
    Path(command["audit"]).unlink()
    with pytest.raises(FileNotFoundError):
        verifier.verify_one(task, expected)


def test_rejects_semantically_invalid_audit_even_with_matching_hash(recovery):
    verifier, task, expected, command, report, source, publish, _ = recovery
    audit = verifier.read(command["audit"])
    audit["logical_rank"] = 1
    Path(command["audit"]).write_text(json.dumps(audit))
    report["commands"][0]["artifacts"]["audit"] = verifier.ref(command["audit"])
    expected = publish()
    with pytest.raises(ValueError, match="Incomplete strict rank audit"):
        verifier.verify_one(task, expected)


def test_discloses_source_drift_without_rewriting_original_pins(recovery):
    verifier, task, expected, command, report, source, publish, paths = recovery
    original = paths["plan"].read_bytes()
    source.write_text("# Changed capture source.\n")
    result = verifier.verify_one(task, expected)
    assert result["passed"] is True and result["formal_eligible"] is False
    assert result["current_source_drift"]["unchanged_files"] == 0
    assert result["current_source_drift"]["changed_or_missing"][0]["path"] == str(source)
    assert paths["plan"].read_bytes() == original


def test_rejects_changed_original_after_preflight(recovery):
    verifier, task, expected, command, report, source, publish, paths = recovery
    receipt = verifier.read(paths["receipt"])
    receipt["additional_field"] = "changed"
    paths["receipt"].write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Original records changed after preflight"):
        verifier.verify_one(task, expected)


def test_rejects_cloud_symlink_escape(recovery, tmp_path):
    verifier, task, expected, command, *_ = recovery
    path = Path(command["log"])
    outside = tmp_path / "outside.log"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes the personal subtree"):
        verifier.verify_one(task, expected)
