"""Focused tests for Qwen native/fake receipt release fail-closed behavior."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"
NATIVE_PATH = INTEGRATION / "submit_target_qwen_native_work.py"
FAKE_PATH = INTEGRATION / "submit_target_qwen_fake_work.py"


def load_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))

    class Workers:
        wait = None

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    stubs = {
        "steptron.exp.base_exp": {"ResourceConfig": Config},
        "steptron.utils.stepmind": {
            "RJob": object, "get_rjob_client": lambda: None, "spawn_tasks": None,
        },
        "steptron.utils.stepmind_control": {"RJobWorkers": Workers},
        "submit_qwen_parallel_capture": {"inspect": None},
        "submit_target_qwen_operands": {"completed_native": None},
    }
    for name, attributes in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    native = load("submit_target_qwen_native_work", NATIVE_PATH)
    fake = load("submit_target_qwen_fake_work", FAKE_PATH)
    return native, fake


def platform_result(report, *, phase="Succeeded", exit_code=0, restart_count=0):
    replicas = [{"name": "qwen-replica", "status": {"containerStatuses": [{
        "name": "default",
        "restartCount": restart_count,
        "state": {"terminated": {"exitCode": exit_code}},
    }]}}]
    job = {"metadata": {"uid": "qwen-uid", "labels": {
        "kubebrain.brainpp.cn/creator": "i-fengyicheng",
    }}, "status": {"phase": phase}, "spec": {
        "image": "company.invalid/qwen",
        "mount": "192.0.2.1:/data/ycfeng:/data/ycfeng",
        "cloud": "/mnt/codesign-exp",
    }}
    return job, replicas


def native_report(tmp_path, *, execution_completed=True):
    path = tmp_path / "native-business.json"
    path.write_text(json.dumps({
        "execution_completed": execution_completed,
        "qualified_native_operands": execution_completed,
        "commands": [{"case": "tensor_parallel", "returncode": 0, "world_size": 8,
                      "steps": 15, "ranks": [
                          {"rank": rank, "steps": [{"ordinal": step} for step in range(15)]}
                          for rank in range(8)
                      ]}],
        "total_rank_steps": 120,
    }))
    return path


def execution_source_pins(tmp_path):
    source = tmp_path / "execution-source.py"
    source.write_text("# CPU fixture for execution source digest verification.\n")
    return {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}


def native_receipt(tmp_path, work_report):
    return {
        "name": "qwen-owner", "image": "company.invalid/qwen",
        "expected_nfs": "192.0.2.1:/data/ycfeng:/data/ycfeng",
        "source_sha256": execution_source_pins(tmp_path), "case": "tensor_parallel",
        "work_report": str(work_report),
    }


def test_native_release_writes_evidence_only_after_all_checks(monkeypatch, tmp_path):
    native, _ = load_modules(monkeypatch)
    report = native_receipt(tmp_path, native_report(tmp_path))
    result = native.finalize_receipt(
        report, object(), 0,
        reader=lambda client, name: platform_result(report),
    )
    assert result is True
    assert report["owner_exit_code"] == 0
    assert report["freeze_released"] is True
    assert report["source_release_evidence"]["business_sha256"]
    assert report["source_release_evidence"]["replica_exit_codes"] == [0]


@pytest.mark.parametrize("fault", [
    {"phase": "Failed"},
    {"exit_code": 17},
    {"restart_count": 1},
])
def test_native_release_failures_persist_nonzero_and_stay_frozen(monkeypatch, tmp_path, fault):
    native, _ = load_modules(monkeypatch)
    report = native_receipt(tmp_path, native_report(tmp_path))
    result = native.finalize_receipt(
        report, object(), 0,
        reader=lambda client, name: platform_result(report, **fault),
    )
    assert result is False
    assert report["owner_exit_code"] != 0
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report
    assert report["release_error"]["type"] == "ValueError"


def test_native_release_source_change_is_fail_closed(monkeypatch, tmp_path):
    native, _ = load_modules(monkeypatch)
    report = native_receipt(tmp_path, native_report(tmp_path))
    source = Path(next(iter(report["source_sha256"])))
    source.write_text("# Changed execution source.\n")
    result = native.finalize_receipt(
        report, object(), 0,
        reader=lambda client, name: platform_result(report),
    )
    assert result is False
    assert report["owner_exit_code"] != 0
    assert report["source_hashes_unchanged"] is False
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report


def test_native_verify_hashes_rejects_empty_execution_manifest(monkeypatch):
    native, _ = load_modules(monkeypatch)
    with pytest.raises(ValueError, match="execution source manifest is empty"):
        native.verify_hashes({})


def test_native_release_empty_execution_manifest_stays_frozen(monkeypatch, tmp_path):
    native, _ = load_modules(monkeypatch)
    report = native_receipt(tmp_path, native_report(tmp_path))
    report["source_sha256"] = {}
    assert native.finalize_receipt(
        report, object(), 0, reader=lambda client, name: platform_result(report),
    ) is False
    assert report["freeze_released"] is False
    assert report["source_hashes_unchanged"] is False
    assert "source_release_evidence" not in report
    assert "execution source manifest is empty" in report["release_error"]["message"]


@pytest.mark.parametrize("fault", ("duplicate", "missing", "out_of_range", "boolean", "zero_world"))
def test_native_release_rejects_invalid_rank_coverage(monkeypatch, tmp_path, fault):
    native, _ = load_modules(monkeypatch)
    path = native_report(tmp_path)
    business = json.loads(path.read_text())
    command = business["commands"][0]
    if fault == "duplicate":
        command["ranks"][1]["rank"] = 0
    elif fault == "missing":
        command["ranks"][1].pop("rank")
    elif fault == "out_of_range":
        command["ranks"][1]["rank"] = command["world_size"]
    elif fault == "boolean":
        command["ranks"][0]["rank"] = False
    else:
        command.update(world_size=0, ranks=[])
        business["total_rank_steps"] = 0
    path.write_text(json.dumps(business))
    report = native_receipt(tmp_path, path)
    assert native.finalize_receipt(
        report, object(), 0, reader=lambda client, name: platform_result(report),
    ) is False
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report
    assert "rank" in report["release_error"]["message"]


def test_native_release_worker_report_failure_is_fail_closed(monkeypatch, tmp_path):
    native, _ = load_modules(monkeypatch)
    report = native_receipt(tmp_path, native_report(tmp_path, execution_completed=False))
    result = native.finalize_receipt(
        report, object(), 0,
        reader=lambda client, name: platform_result(report),
    )
    assert result is False
    assert report["owner_exit_code"] != 0
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report


def fake_receipt(tmp_path, native_path, qualification_path, local_path, rank_business_path, owner_path):
    native_digest = hashlib.sha256(native_path.read_bytes()).hexdigest()
    qualification_digest = hashlib.sha256(qualification_path.read_bytes()).hexdigest()
    rank_digest = hashlib.sha256(rank_business_path.read_bytes()).hexdigest()
    local_path.write_text(json.dumps({
        "execution_completed": True, "passed": True, "returncode": 0,
        "case": "tensor_parallel", "rank": 0, "state_steps": 2,
        "rank_business": str(rank_business_path), "rank_business_sha256": rank_digest,
    }))
    return {
        "name": "qwen-fake-owner", "image": "company.invalid/qwen",
        "expected_nfs": "192.0.2.1:/data/ycfeng:/data/ycfeng",
        "source_sha256": execution_source_pins(tmp_path),
        "case": "tensor_parallel", "rank": 0, "expected_steps": 2,
        "native_work_report": str(native_path), "qualification_report": str(qualification_path),
        "native_business_sha256": native_digest, "qualification_sha256": qualification_digest,
        "native_directory": "/mnt/codesign-exp/ycfeng/native",
        "qualification_submission": str(owner_path),
        "local_report": str(local_path),
    }


def test_fake_release_binds_inputs_and_worker_business(monkeypatch, tmp_path):
    _, fake = load_modules(monkeypatch)
    native_path = native_report(tmp_path)
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(json.dumps({
        "passed": True, "execution_completed": True, "case": "tensor_parallel",
        "ranks": 8, "steps": 15, "total_rank_steps": 120,
        "native_directory": "/mnt/codesign-exp/ycfeng/native",
        "native_business_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
    }))
    owner_path = tmp_path / "qualification-owner.json"
    owner_path.write_text(json.dumps({
        "case": "tensor_parallel", "qualification_report": str(qualification_path),
        "qualification_sha256": hashlib.sha256(qualification_path.read_bytes()).hexdigest(),
        "freeze_released": True, "owner_exit_code": 0,
        "terminal": {"phase": "Succeeded"}, "source_hashes_unchanged": True,
        "source_release_evidence": {"fixture": "qwen"},
    }))
    rank_business = tmp_path / "rank-business.json"
    rank_business.write_text(json.dumps({"passed": True}))
    local = tmp_path / "fake-business.json"
    report = fake_receipt(tmp_path, native_path, qualification_path, local, rank_business, owner_path)
    result = fake.finalize_receipt(report, object(), 0,
                                   reader=lambda client, name: platform_result(report))
    assert result is True
    assert report["owner_exit_code"] == 0
    assert report["freeze_released"] is True
    assert report["source_release_evidence"]["qualification_sha256"] == report["qualification_sha256"]
    assert report["source_release_evidence"]["rank_business_sha256"]


def test_fake_release_qualification_binding_change_is_fail_closed(monkeypatch, tmp_path):
    _, fake = load_modules(monkeypatch)
    native_path = native_report(tmp_path)
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(json.dumps({
        "passed": True, "execution_completed": True, "case": "tensor_parallel",
        "ranks": 8, "steps": 15, "total_rank_steps": 120,
        "native_directory": "/mnt/codesign-exp/ycfeng/native",
        "native_business_sha256": "wrong-digest",
    }))
    owner_path = tmp_path / "qualification-owner.json"
    owner_path.write_text(json.dumps({
        "case": "tensor_parallel", "qualification_report": str(qualification_path),
        "qualification_sha256": hashlib.sha256(qualification_path.read_bytes()).hexdigest(),
        "freeze_released": True, "owner_exit_code": 0,
        "terminal": {"phase": "Succeeded"}, "source_hashes_unchanged": True,
        "source_release_evidence": {"fixture": "qwen"},
    }))
    local = tmp_path / "fake-business.json"
    rank_business = tmp_path / "rank-business.json"
    rank_business.write_text(json.dumps({"passed": True}))
    report = fake_receipt(tmp_path, native_path, qualification_path, local, rank_business, owner_path)
    result = fake.finalize_receipt(report, object(), 0,
                                   reader=lambda client, name: platform_result(report))
    assert result is False
    assert report["owner_exit_code"] != 0
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report


def test_fake_release_missing_local_report_is_fail_closed(monkeypatch, tmp_path):
    _, fake = load_modules(monkeypatch)
    native_path = native_report(tmp_path)
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(json.dumps({
        "passed": True, "execution_completed": True, "case": "tensor_parallel",
        "ranks": 8, "steps": 15, "total_rank_steps": 120,
        "native_directory": "/mnt/codesign-exp/ycfeng/native",
        "native_business_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
    }))
    owner_path = tmp_path / "qualification-owner.json"
    owner_path.write_text(json.dumps({
        "case": "tensor_parallel", "qualification_report": str(qualification_path),
        "qualification_sha256": hashlib.sha256(qualification_path.read_bytes()).hexdigest(),
        "freeze_released": True, "owner_exit_code": 0,
        "terminal": {"phase": "Succeeded"}, "source_hashes_unchanged": True,
        "source_release_evidence": {"fixture": "qwen"},
    }))
    local = tmp_path / "missing-fake-business.json"
    rank_business = tmp_path / "rank-business.json"
    rank_business.write_text(json.dumps({"passed": True}))
    report = fake_receipt(tmp_path, native_path, qualification_path, local, rank_business, owner_path)
    local.unlink()
    result = fake.finalize_receipt(report, object(), 0,
                                   reader=lambda client, name: platform_result(report))
    assert result is False
    assert report["owner_exit_code"] != 0
    assert report["freeze_released"] is False
    assert "source_release_evidence" not in report
