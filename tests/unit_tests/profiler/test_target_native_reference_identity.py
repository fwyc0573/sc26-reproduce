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
    plan = module.prepare_plan(case, "fresh_dense_native", tmp_path)
    assert plan["gpu"] == 4 and len(plan["commands"]) == 6
    assert {(row["mode"], row["repetition"]) for row in plan["commands"]} == {
        (mode, repetition) for mode in ("off", "nvtx") for repetition in range(3)}
    for row in plan["commands"]:
        command = row["command"]
        assert command[-len(expected):] == expected
        assert "--audit-work" not in command
        assert Path(command[command.index("--target-source") - 1]).name == "capture_target_native_timing.py"
    assert str(files["native_business"]).startswith(str(timing.ORIGINAL))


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
