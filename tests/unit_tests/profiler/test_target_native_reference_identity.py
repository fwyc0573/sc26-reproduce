"""Reject stale native capture identities across producing checkouts."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def timing(monkeypatch, tmp_path):
    integration = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(integration))
    module = importlib.import_module("target_dense_timing_matrix")
    monkeypatch.setattr(module, "ROOT", tmp_path / "current")
    return module


@pytest.mark.parametrize("mutation", [None, "core020_capture.py", "cmd.py", "cp_primitives.py", "missing"])
def test_native_identity_matches_current_capture_instead_of_original_checkout(timing, tmp_path, mutation):
    frozen = {}
    for name in ("core020_capture.py", "cmd.py", "cp_primitives.py"):
        current = timing.ROOT / "megatron/profiler" / name
        current.parent.mkdir(parents=True, exist_ok=True)
        current.write_text("original " + name)
        recorded = tmp_path / "producer/megatron/profiler" / name
        frozen[str(recorded)] = timing.sha256(current)
    if mutation == "missing":
        frozen = {path: digest for path, digest in frozen.items() if not path.endswith("/cmd.py")}
    elif mutation:
        (timing.ROOT / "megatron/profiler" / mutation).write_text("new capture")
    if mutation:
        with pytest.raises(ValueError, match="capture source changed|did not pin"):
            timing.require_current_capture_sources(frozen)
    else:
        assert set(timing.require_current_capture_sources(frozen)) == {"core020_capture.py", "cmd.py", "cp_primitives.py"}


def test_fresh_dense_native_producer_keeps_actual_frozen_arguments(timing, monkeypatch, tmp_path):
    import json
    module = importlib.import_module("submit_target_native_timing")
    # Use the actual immutable Dense operand records, without allocating a worker.
    case = module.get_case("dense")
    files = timing.operand_evidence(case)
    business = json.loads(files["native_business"].read_text())
    expected = module.training_arguments(case, business)
    current = Path(module.__file__)
    monkeypatch.setattr(timing, "source_paths", lambda *args: [current])
    monkeypatch.setattr(timing, "prerequisites", lambda *args: {"operands_qualified_and_released": True})
    monkeypatch.setattr(timing, "task_module_sources", lambda *args, **kwargs: {current})
    plan = module.prepare_plan(case, "fresh_dense_native", tmp_path, prerequisite_records=timing.TASK)
    assert plan["gpu"] == 4 and len(plan["commands"]) == 6
    assert {(row["mode"], row["repetition"]) for row in plan["commands"]} == {
        (mode, repetition) for mode in ("off", "nvtx") for repetition in range(3)}
    for row in plan["commands"]:
        command = row["command"]
        assert command[-len(expected):] == expected
        assert "--audit-work" not in command
        assert Path(command[command.index("--target-source") - 1]).name == "capture_target_native_timing.py"
    assert files["native_business"].parent == Path(plan["prerequisite_records"]) == timing.TASK


@pytest.mark.parametrize("name", ["dense_overlap", "expert_replicas_overlap"])
def test_legacy_overlap_native_recapture_accepts_fresh_marker(timing, monkeypatch, tmp_path, name):
    import json
    module = importlib.import_module("submit_target_native_timing")
    case = module.get_case(name)
    business_path = tmp_path / "operands.json"
    business_path.write_text(json.dumps({"commands": [{
        "case": name, "training_arguments": module.training_arguments(case, None)}]}))
    owner_path = tmp_path / "owner.json"
    owner_path.write_text(json.dumps({"command": ["bash", "-c", "export PYTHONPATH=target\nexec python native"]}))
    source = Path(module.__file__)
    monkeypatch.setattr(timing, "source_paths", lambda *args: [source])
    monkeypatch.setattr(timing, "task_module_sources", lambda *args: {source})
    monkeypatch.setattr(timing, "operand_evidence", lambda *args: {
        "native_business": business_path, "native_submission": owner_path})
    monkeypatch.setattr(timing, "prerequisites", lambda *args: {
        "bucket_layouts": {str(rank): [{}] for rank in range(case.world)}})
    plan = module.prepare_plan(case, "fresh_legacy_overlap", tmp_path)
    assert plan["marker"] == "fresh_legacy_overlap"
    assert len(plan["commands"]) == 6
    assert plan["bucket_event_observability"]["timing_domain"] == "actual"
    assert all("--record-overlap-events" in row["command"] for row in plan["commands"])
    assert all("fresh_legacy_overlap" in row["directory"] for row in plan["commands"])


def test_te_native_timing_retains_registered_marker_requirement(timing, tmp_path):
    module = importlib.import_module("submit_target_native_timing")
    with pytest.raises(ValueError, match="requires its registry marker"):
        module.prepare_plan("dense_te_cp1_s4096_pp4_det", "fresh_unregistered", tmp_path)


def test_native_preparation_reads_original_records_and_writes_current_task(timing, monkeypatch, tmp_path):
    import json
    module = importlib.import_module("submit_target_native_timing")
    tmp_path.chmod(0o755)
    tmp_path.parent.chmod(0o755)
    records = tmp_path / "original-records"
    records.mkdir()
    output = tmp_path / "current-task"
    output.mkdir()
    business = records / "native.json"
    owner = records / "owner.json"
    business.write_text(json.dumps({"commands": [{"case": "expert_replicas", "world_size": 8, "steps": 15,
        "command": ["capture_target_qwen_parallel_inputs.py", "--tensor-model-parallel-size", "1",
                    "--pipeline-model-parallel-size", "2", "--expert-model-parallel-size", "2",
                    "--global-batch-size", "32", "--train-iters", "15"]}]}))
    owner.write_text(json.dumps({"command": ["bash", "-c", "export PYTHONPATH=target\nexec python native"]}))
    seen = []
    def source_paths(case, task):
        seen.append(("sources", task))
        return [business, owner]
    def prerequisites(paths, case, task):
        seen.append(("prerequisites", task))
        return {"operands_qualified_and_released": True}
    def operand_evidence(case, task):
        seen.append(("operands", task))
        return {"native_business": business, "native_submission": owner}
    monkeypatch.setattr(timing, "source_paths", source_paths)
    monkeypatch.setattr(timing, "prerequisites", prerequisites)
    monkeypatch.setattr(timing, "operand_evidence", operand_evidence)
    monkeypatch.setattr(timing, "task_module_sources", lambda *args: {Path(module.__file__)})
    plan = module.prepare_plan("expert_replicas", "fresh_original_inputs", output, prerequisite_records=records)
    assert seen == [(name, records) for name in ("sources", "prerequisites", "operands")]
    assert plan["prerequisite_records"] == str(records)
    for key in ("plan_path", "receipt_path", "local_report", "verified_path"):
        assert Path(plan[key]).parent == output
        assert not Path(plan[key]).exists()
    assert plan["source_sha256"][str(business)] == timing.sha256(business)
    business.write_text("changed after preparation")
    assert not all(timing.verify_hashes(plan["source_sha256"]).values())


@pytest.mark.parametrize("mutation", [None, "missing_rank", "event_count"])
def test_native_overlap_release_uses_frozen_layouts(timing, monkeypatch, tmp_path, mutation):
    import json
    module = importlib.import_module("submit_target_native_timing")
    layouts = {str(rank): [{"bucket_id": 0}] for rank in range(4)}
    if mutation == "missing_rank":
        del layouts["3"]
    business = tmp_path / "native.json"
    business.write_text(json.dumps({"execution_completed": True, "source_hashes_unchanged": True,
        "commands": [{"returncode": 0, "results": {"qualified_work": True},
                      "ddp_grad_comm_timing_domain": "actual",
                      "ddp_grad_comm_event_count": 59 if mutation == "event_count" else 60} for _ in range(6)]}))
    receipt = {"name": "native-overlap", "case": "dense_overlap", "gpu": 4, "local_report": str(business),
               "verified_path": str(tmp_path / "verified.json"),
               "configuration_matching": {"bucket_layouts": layouts}}
    monkeypatch.setattr(module, "verify_release", lambda *args: {"terminal": "Succeeded"})
    job = {"spec": {"taskSpecs": {"default": {"replicas": 1, "template": {"spec": {
        "containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}],
        "mounts": ["/mnt/codesign-exp"]}}}}}}
    reader = lambda *args, **kwargs: (job, [])
    if mutation:
        with pytest.raises(ValueError, match="frozen all-rank|actual-domain DDP"):
            module.release_native(None, receipt, 0, reader)
        assert not Path(receipt["verified_path"]).exists()
    else:
        module.release_native(None, receipt, 0, reader)
        assert receipt["freeze_released"]
        assert json.loads(Path(receipt["verified_path"]).read_text())["passed"]
