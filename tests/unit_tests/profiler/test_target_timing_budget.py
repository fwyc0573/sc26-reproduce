"""CPU checks for staged resource approval and reservation accounting."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import importlib
import json
import sys
import threading

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def staged_budget(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    timing = importlib.import_module("target_dense_timing_matrix")
    admission = importlib.import_module("target_timing_admission")
    approvals = importlib.import_module("target_timing_resource_approvals")
    task = tmp_path / "task"
    receipts = tmp_path / "receipts"
    task.mkdir()
    receipts.mkdir()
    mounts = ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
    resources = {"cpu": 8, "gpu": 1, "memory_mi": 128000, "replicas": 1,
                 "positive_tags": ["H800"], "mounts": mounts, "image": "test-image@sha256:" + "a" * 64}
    plan = {"schema_version": 4, "case": "dense_te_cp1_s4096_pp4_det", "marker": "budget-test",
            "resource_stage": "replay_unit", "cloud_directory": "/mnt/codesign-exp/ycfeng/budget-test",
            "source_sha256": {"/source/runner.py": "b" * 64}, "resources": {**resources,
                "aggregate_gpu_limit": 8}, "policy": {"runtime": {"image": resources["image"]}},
            "units": {"rank0/off": {"minutes": 10}, "rank1/off": {"minutes": 11},
                      "rank0/strict": {"minutes": 12}}}
    approval_path = task / "approved_budget.json"

    def document(*, changed=None):
        rows = {key: {"resources": deepcopy(resources), "attempts": [0], "max_elapsed_minutes": minutes,
                      "expected_artifact_bytes": 100, "cloud_directory": plan["cloud_directory"]}
                for key, minutes in (("rank0/off", 10), ("rank1/off", 11), ("rank0/strict", 12))}
        result = {"schema": admission.STAGED_BUDGET_SCHEMA,
                  "approval_reference": "user decision in task requirements",
                  "approved_at": "2026-12-04T00:00:00Z", "stage": "replay_unit",
                  "case": plan["case"], "marker": plan["marker"],
                  "plan_sha256": admission.canonical_sha256(plan),
                  "contract_sha256": admission.plan_contract_sha256(plan),
                  "source_sha256": deepcopy(plan["source_sha256"]),
                  "cloud_directory": plan["cloud_directory"], "resources": deepcopy(resources),
                  "max_concurrent_gpu": 2, "max_submission_count": 3,
                  "max_gpu_minutes": 33, "max_cpu_minutes": 264, "max_storage_bytes": 300,
                  "retention_policy": "retain task evidence and approved outputs",
                  "stop_condition": "stop at the allocation elapsed cap",
                  "replacement_authorized": False, "allocations": rows}
        if changed is not None:
            changed(result)
        approval_path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
        digest = timing.sha256(approval_path)
        monkeypatch.setattr(approvals, "STAGED_BUDGET_APPROVALS", {digest: str(approval_path)})
        return result, digest

    monkeypatch.setattr(approvals, "STAGED_BUDGET_APPROVALS", {})
    return SimpleNamespace(timing=timing, admission=admission, approvals=approvals, task=task,
                           receipts=receipts, plan=plan, resources=resources,
                           approval_path=approval_path, document=document)


def test_staged_budget_matches_exact_plan_and_rejects_self_nomination(staged_budget):
    state = staged_budget
    result, digest = state.document()
    authorization = state.admission.require_staged_budget(
        state.plan, "replay_unit", "rank0/off", 0, state.task)
    assert authorization["approval_sha256"] == digest
    assert authorization["resources"] == state.admission.plan_resource_identity(state.plan, "replay_unit")
    assert authorization["max_elapsed_minutes"] == 10

    state.approvals.STAGED_BUDGET_APPROVALS = {}
    with pytest.raises(ValueError, match="No unique registered staged budget"):
        state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)


def test_staged_budget_refuses_changed_plan_stage_case_marker_unit_and_attempt(staged_budget):
    state = staged_budget
    state.document()
    changed = deepcopy(state.plan)
    changed["source_sha256"]["/source/runner.py"] = "c" * 64
    with pytest.raises(ValueError, match="No unique registered staged budget"):
        state.admission.require_staged_budget(changed, "replay_unit", "rank0/off", 0, state.task)
    changed = deepcopy(state.plan)
    changed["resource_stage"] = "native_timing"
    with pytest.raises(ValueError, match="Prepared plan resource stage differs"):
        state.admission.require_staged_budget(changed, "replay_unit", "rank0/off", 0, state.task)
    with pytest.raises(ValueError, match="Requested replay allocation is absent"):
        state.admission.require_staged_budget(state.plan, "replay_unit", "whole", 0, state.task)
    for stage, allocation, attempt, match in (
        ("native_timing", "rank0/off", 0, "Prepared plan resource stage differs"),
        ("replay_unit", "rank8/off", 0, "Requested replay allocation is absent"),
        ("replay_unit", "rank0/off", 1, "not explicitly approved"),
    ):
        with pytest.raises(ValueError, match=match):
            state.admission.require_staged_budget(state.plan, stage, allocation, attempt, state.task)

    result, _ = state.document()
    result["case"] = "foreign-case"
    state.approval_path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    state.approvals.STAGED_BUDGET_APPROVALS = {state.timing.sha256(state.approval_path): str(state.approval_path)}
    with pytest.raises(ValueError, match="stage, case or marker"):
        state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)

    result, _ = state.document()
    result["marker"] = "foreign-marker"
    state.approval_path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    state.approvals.STAGED_BUDGET_APPROVALS = {state.timing.sha256(state.approval_path): str(state.approval_path)}
    with pytest.raises(ValueError, match="stage, case or marker"):
        state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)


def test_staged_budget_refuses_inventory_over_total_limits(staged_budget):
    state = staged_budget
    for field, value in (("max_gpu_minutes", 32), ("max_cpu_minutes", 263), ("max_storage_bytes", 299)):
        state.document(changed=lambda doc, field=field, value=value: doc.update({field: value}))
        with pytest.raises(ValueError, match="inventory exceeds its total budget"):
            state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)


def _receipt(path, authorization, *, name=None, uid=None, terminal=None):
    reservation = dict(authorization)
    reservation["reserved_at"] = "2026-12-04T00:00:00+00:00"
    result = {"staged_budget_reservation": reservation}
    if name is not None:
        result.update(name=name, uid=uid, gpu=authorization["gpu"])
    if terminal is not None:
        result["terminal"] = {"phase": terminal}
    path.write_text(json.dumps(result))
    return path


def test_staged_reservation_counts_running_jobs_by_platform_uid(staged_budget):
    state = staged_budget
    state.document(changed=lambda doc: doc.update(max_concurrent_gpu=1))
    first = state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)
    _receipt(state.receipts / "one_submission.json", first, name="job-one", uid="uid-one", terminal="Succeeded")

    def reader(client, name, replicas=False):
        assert name == "job-one"
        return {"metadata": {"uid": "uid-one"}, "status": {"phase": "Running"}}, []

    with pytest.raises(ValueError, match="Staged concurrent GPU budget exhausted"):
        state.admission.reserve_staged_budget(state.plan, "replay_unit", "rank1/off", 0,
            [state.receipts], state.task, client=object(), reader=reader)


def test_staged_reservation_releases_only_after_platform_terminal_status(staged_budget):
    state = staged_budget
    state.document(changed=lambda doc: doc.update(max_concurrent_gpu=1))
    first = state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)
    _receipt(state.receipts / "one_submission.json", first, name="job-one", uid="uid-one", terminal="Running")

    def reader(client, name, replicas=False):
        return {"metadata": {"uid": "uid-one"}, "status": {"phase": "Succeeded"}}, []

    second = state.admission.reserve_staged_budget(state.plan, "replay_unit", "rank1/off", 0,
        [state.receipts], state.task, client=object(), reader=reader)
    assert second["allocation_id"] == "rank1/off"


def test_staged_reservation_refuses_duplicate_and_corrupt_receipts(staged_budget):
    state = staged_budget
    state.document()
    first = state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)
    _receipt(state.receipts / "one_submission.json", first)
    _receipt(state.receipts / "two_submission.json", first)
    with pytest.raises(ValueError, match="Duplicate staged budget reservation"):
        state.admission.reserve_staged_budget(state.plan, "replay_unit", "rank1/off", 0,
            [state.receipts], state.task)

    for path in state.receipts.glob("*.json"):
        path.unlink()
    malformed = state.receipts / "broken_submission.json"
    malformed.write_text('{"staged_budget_reservation":')
    with pytest.raises(ValueError, match="Unreadable staged budget receipt"):
        state.admission.reserve_staged_budget(state.plan, "replay_unit", "rank1/off", 0,
            [state.receipts], state.task)


def test_staged_config_and_serialized_job_match_every_approved_resource(staged_budget):
    state = staged_budget
    state.document()
    authorization = state.admission.require_staged_budget(
        state.plan, "replay_unit", "rank0/off", 0, state.task)
    config = SimpleNamespace(cpu=8, gpu=1, replica=1, image=state.resources["image"],
                             positive_tags=["H800"], mounts=list(state.resources["mounts"],),
                             mem_gb=128)
    state.admission.verify_staged_config(config, authorization)
    mount_key = "mount.brainpp.cn/juicefs"
    payload = {"replicas": 1, "positiveTags": ["H800"], "template": {
        "metadata": {"annotations": {mount_key: state.resources["mounts"][0].removeprefix("juicefs+")}},
        "spec": {"containers": [{"image": state.resources["image"],
        "resources": {"limits": {"cpu": 8, "nvidia.com/gpu": 1, "memory": "128000Mi"}}}]}}}
    annotations = payload["template"]["metadata"]["annotations"]
    state.admission.verify_staged_serialized_resources(payload, authorization)

    container = payload["template"]["spec"]["containers"][0]
    annotations[mount_key] = "foreign-mount"
    with pytest.raises(ValueError, match="cloud mount"):
        state.admission.verify_staged_serialized_resources(payload, authorization)
    annotations[mount_key] = state.resources["mounts"][0].removeprefix("juicefs+")
    for field, value in (("image", "foreign-image"), ("resources", {"limits": {
            "cpu": 8, "nvidia.com/gpu": 2, "memory": "128000Mi"}})):
        original = container[field]
        container[field] = value
        with pytest.raises(ValueError, match="Serialized job differs"):
            state.admission.verify_staged_serialized_resources(payload, authorization)
        container[field] = original
    container["resources"]["limits"]["memory"] = "127999Mi"
    with pytest.raises(ValueError, match="Serialized memory"):
        state.admission.verify_staged_serialized_resources(payload, authorization)
    container["resources"]["limits"]["memory"] = "128000Mi"
    payload["positiveTags"] = []
    with pytest.raises(ValueError, match="hardware tag"):
        state.admission.verify_staged_serialized_resources(payload, authorization)



@pytest.mark.parametrize("change", [
    "declared_order", "reversed_order", "missing", "extra", "duplicate", "wrong_uri",
    "missing_annotation", "extra_type", "unsupported_type", "non_string", "empty",
    "approved_duplicate", "approved_unsupported", "approved_separator",
])
def test_staged_serialized_mounts_match_exact_declared_list(staged_budget, change):
    state = staged_budget
    tenant = "juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant"
    state.resources["mounts"].append(tenant)
    state.document()
    authorization = state.admission.require_staged_budget(
        state.plan, "replay_unit", "rank0/off", 0, state.task)
    values = [mount.removeprefix("juicefs+") for mount in state.resources["mounts"]]
    key = "mount.brainpp.cn/juicefs"
    annotations = {key: ";".join(values)}
    payload = {"replicas": 1, "positiveTags": ["H800"], "template": {
        "metadata": {"annotations": annotations}, "spec": {"containers": [{
            "image": state.resources["image"], "resources": {"limits": {
                "cpu": 8, "nvidia.com/gpu": 1, "memory": "128000Mi"}}}]}}}
    if change == "reversed_order":
        annotations[key] = ";".join(reversed(values))
    elif change == "missing":
        annotations[key] = values[0]
    elif change == "extra":
        annotations[key] += ";s3://oss.i.shaipower.com/other:/mnt/other"
    elif change == "duplicate":
        annotations[key] += ";" + values[0]
    elif change == "wrong_uri":
        annotations[key] = ";".join([values[0], values[1].replace("tenant:", "foreign:")])
    elif change == "missing_annotation":
        del annotations[key]
    elif change == "extra_type":
        annotations["mount.brainpp.cn/config"] = "/foreign:/foreign"
    elif change == "unsupported_type":
        annotations["mount.brainpp.cn/token"] = annotations.pop(key)
    elif change == "non_string":
        annotations[key] = values
    elif change == "empty":
        annotations[key] = ""
    elif change == "approved_duplicate":
        authorization["resources"]["mounts"].append(tenant)
    elif change == "approved_unsupported":
        authorization["resources"]["mounts"][1] = "token://tenant"
    elif change == "approved_separator":
        authorization["resources"]["mounts"][1] += ";" + values[0]
    if change in ("declared_order", "reversed_order"):
        state.admission.verify_staged_serialized_resources(payload, authorization)
    else:
        with pytest.raises(ValueError, match="cloud mount"):
            state.admission.verify_staged_serialized_resources(payload, authorization)



def test_staged_watchdog_stops_at_elapsed_cap_and_records_observed_cost(staged_budget, monkeypatch):
    state = staged_budget
    workers = SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="watchdog-job")))
    stop_called = threading.Event()
    reads = []

    def reader(client, name, replicas=False):
        reads.append(replicas)
        phase = "Stopped" if replicas else "Running"
        return {"metadata": {"uid": "watchdog-uid"}, "status": {"phase": phase}}, ([{"name": name}] if replicas else [])

    ticks = iter((0.0, 61.0, 61.0))
    monkeypatch.setattr(state.admission.time, "monotonic", lambda: next(ticks))

    def stop(command, **kwargs):
        assert command[:5] == ["bash", str(state.admission.STOP_SCRIPT), "--creator", "i-fengyicheng", "--reason"]
        assert command[-1] == "watchdog-job"
        stop_called.set()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(state.admission.subprocess, "run", stop)
    monkeypatch.setattr(state.timing, "TASK", state.task)
    receipt_path = state.task / "watchdog_submission.json"
    receipt = {"staged_budget_reservation": {}}
    authorization = {"approval_sha256": "d" * 64, "gpu": 1, "max_elapsed_minutes": 1,
                     "resources": {"cpu": 8}}

    def wait(_workers):
        assert stop_called.wait(2)
        return 0

    result = state.admission.wait_with_staged_budget(workers, wait, receipt_path, receipt,
        authorization, object(), reader, poll_seconds=0.001)
    assert result == 0
    assert receipt["terminal"]["phase"] == "Stopped"
    watchdog = receipt["budget_watchdog"]
    assert watchdog["stop_requested"] is True
    assert watchdog["stop_exit_code"] == 0
    assert watchdog["observed_running_seconds_upper_bound"] >= 60
    assert watchdog["gpu_seconds_upper_bound"] >= 60
    assert watchdog["cpu_core_seconds_upper_bound"] >= 480
    assert reads[-1] is True


def test_elapsed_cap_does_not_stop_a_replacement_uid(staged_budget, monkeypatch):
    state = staged_budget
    replacement_read = threading.Event()
    calls, stops = [], []
    def read(client, name, replicas=False):
        calls.append(replicas)
        uid = "original" if len(calls) <= 2 else "replacement"
        if uid == "replacement":
            replacement_read.set()
        return {"metadata": {"uid": uid}, "status": {"phase": "Running"}}, []

    ticks = iter((0, 61, 62))
    monkeypatch.setattr(state.admission.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(state.admission.subprocess, "run", lambda *args, **kwargs: stops.append(args))
    receipt = {"staged_budget_reservation": {}}
    workers = SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="same-name")))
    def wait(_):
        assert replacement_read.wait(2)
        return 0

    state.admission.wait_with_staged_budget(workers, wait, state.task / "submission.json", receipt,
        {"approval_sha256": "d" * 64, "gpu": 1, "max_elapsed_minutes": 1, "resources": {"cpu": 8}},
        object(), read, poll_seconds=0.001)
    assert not stops and receipt["uid"] == "original"
    assert "UID changed" in receipt["budget_watchdog"]["last_inspection_error"]["message"]
    assert "terminal" not in receipt


def test_staged_budget_refusal_precedes_platform_loading(staged_budget, monkeypatch):
    import builtins
    import importlib

    state = staged_budget
    monkeypatch.syspath_prepend(str(INTEGRATION))
    calls = (
        ("submit_cp_p2p_benchmark", ["submit_cp_p2p_benchmark.py", "--execute"], "cp"),
        ("submit_target_native_timing", ["submit_target_native_timing.py", "--case",
            "dense_te_cp1_s4096_pp4_det", "--marker", "admission-test"], "native"),
        ("submit_target_overlap_operands", ["submit_target_overlap_operands.py", "--case",
            "dense_te_cp1_s4096_pp4_det", "--cpu-qualification", str(state.task / "cpu.json")], "operand"),
        ("submit_target_dense_timing_matrix", ["submit_target_dense_timing_matrix.py", "--matrix",
            str(state.task / "case_timing_plan_admission-test.json"), "--matrix-sha256", "a" * 64,
            "--rank", "0", "--unit", "off"], "replay"),
    )
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "brainpp" or name.startswith("brainpp.") or name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"platform package imported before staged authorization: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    for module_name, argv, kind in calls:
        module = importlib.import_module(module_name)
        fake_plan = {"source_sha256": {}, "resource_stage": "native_timing",
                     "resource_allocation_id": "whole"}
        monkeypatch.setattr(sys, "argv", argv)

        def denied(*args, **kwargs):
            raise ValueError("No unique registered staged budget")

        if kind == "cp":
            fake_plan["resource_stage"] = "transport_acquisition"
            monkeypatch.setattr(module, "plan", lambda _marker, fake_plan=fake_plan: fake_plan)
            monkeypatch.setattr(state.admission, "require_staged_budget", denied)
        elif kind == "native":
            monkeypatch.setattr(module, "prepare_plan", lambda *_args, fake_plan=fake_plan, **_kwargs: fake_plan)
            monkeypatch.setattr(module, "require_staged_budget", denied)
        elif kind == "operand":
            fake_plan["resource_stage"] = "formal_operands"
            monkeypatch.setattr(module, "prepare_plan", lambda *_args, fake_plan=fake_plan, **_kwargs: fake_plan)
            monkeypatch.setattr(state.admission, "require_staged_budget", denied)
        else:
            release = SimpleNamespace(plan={"source_sha256": {}, "resource_stage": "replay_unit"},
                path=state.timing.TASK / "case_timing_plan_admission-test.json", case=SimpleNamespace(prefix="case"),
                marker="admission-test")
            monkeypatch.setattr(module, "MatrixRelease", lambda *_args, **_kwargs: release)
            monkeypatch.setattr(module.timing, "verify_hashes", lambda _hashes: {})
            monkeypatch.setattr(module.timing, "verify_readable", lambda _paths: None)
            monkeypatch.setattr(module, "require_staged_budget", denied)

        with pytest.raises(ValueError, match="No unique registered staged budget"):
            module.main()


@pytest.mark.parametrize("case,accepted", [("dense_overlap", True), ("dense_te_cp1", False)])
def test_phase_concurrency_keeps_the_budget_limit(staged_budget, case, accepted):
    state = staged_budget
    state.plan["case"] = case
    state.resources["gpu"] = state.plan["resources"]["gpu"] = 16
    state.document(changed=lambda d: d.update(max_concurrent_gpu=16, max_gpu_minutes=16 * 33))
    def approval():
        return state.admission.require_staged_budget(state.plan, "replay_unit", "rank0/off", 0, state.task)
    if not accepted:
        with pytest.raises(ValueError, match="invalid staged resource"):
            approval()
        return
    assert approval()["gpu"] == 16
    state.document(changed=lambda d: d.update(max_concurrent_gpu=8, max_gpu_minutes=16 * 33))
    with pytest.raises(ValueError, match="exceeds staged concurrency"):
        approval()


def test_phase_m_replay_and_native_admission_keep_excluded_nodes(staged_budget):
    state = staged_budget
    launcher = importlib.import_module("submit_target_dense_timing_matrix")
    cases = state.timing.registry
    expected = {"dense", "expert_replicas", "tensor_parallel", "dense_overlap", "expert_replicas_overlap"}
    assert set(cases.PHASE_M_TIMING_CASES) == expected
    for case in ("dense_overlap", "dense_te_cp1"):
        version = cases.allocation_policy(cases.get_case(case))
        policy, _ = state.timing.registered_policy(version)
        limit = state.admission.task_gpu_limit(case)
        assert policy["aggregate_gpu_limit"] == limit
        name = "exp-1210-000000-000001"
        (state.receipts / "job.json").write_text(json.dumps({"name": name, "uid": "uid", "gpu": 8}))
        def reader(client, name, replicas=False):
            task = {"replicas": 1, "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "8"}}}]}}}
            return {"metadata": {"uid": "uid"}, "status": {"phase": "Running"}, "spec": {"taskSpecs": {"default": task}}}, [{"status": {"nodeName": "busy"}}]
        for result in (launcher.account_gpus(None, state.receipts, 16, reader, limit=limit),
                       state.admission.audit_jobs(None, [state.receipts], limit, reader)):
            assert result["aggregate_task_gpu"] > 8 and result["excluded_nodes"] == ["busy"]
            assert bool(result["blockers"]) == (case not in expected)
    assert state.timing.registered_policy("allocation-v1")[0]["aggregate_gpu_limit"] == 8
