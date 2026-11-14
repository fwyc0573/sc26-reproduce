"""Qualify native compute for the recorded Dense and Qwen distributed layouts."""

import copy
import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "tests/integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "native_compute_manifest", SCRIPTS / "analyze_old_dense_native_controls.py")
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def analysis(world_size):
    steps = []
    for rank in range(world_size):
        for ordinal in range(3):
            activity = {"kind": "compute", "op": "forward_step", "activity": "kernel",
                        "start_ns": 0, "end_ns": (rank + ordinal + 1) * 1000000}
            steps.append({"label": f"dense_native_sample|rank={rank}|sample={ordinal}",
                          "host_ms": 10.0, "activities": [activity],
                          "compute": analyzer.summarize([activity]),
                          "communication": analyzer.summarize([]),
                          "unknown_activities": [], "unknown_kernels": [],
                          "qualified": True})
    return {"steps": steps, "orphan_correlations": []}


@pytest.mark.parametrize("world_size", [4, 8])
def test_complete_native_layout_preserves_every_rank_and_measured_sample(world_size):
    result = analyzer.summarize_steps(analysis(world_size), 1, 2, world_size)
    assert result["complete_steps"] and result["qualified_compute"]
    assert [row["rank"] for row in result["ranks"]] == list(range(world_size))
    for row in result["ranks"]:
        assert [sample["ordinal"] for sample in row["samples"]] == [1, 2]
        assert row["compute_active_median_ms"] == row["rank"] + 2.5
        assert row["phase_active_medians_ms"] == {
            "forward": row["rank"] + 2.5, "backward": 0.0, "optimizer": 0.0}


@pytest.mark.parametrize("fault", ["missing_rank", "missing_step", "duplicate_step",
                                   "unknown_measured", "unclassified_measured"])
def test_eight_rank_profile_cannot_qualify_incomplete_or_unknown_compute(fault):
    recorded = analysis(8)
    if fault == "missing_rank":
        recorded["steps"] = [row for row in recorded["steps"] if "rank=7|" not in row["label"]]
    elif fault == "missing_step":
        recorded["steps"].pop()
    elif fault == "duplicate_step":
        recorded["steps"].append(copy.deepcopy(recorded["steps"][-1]))
    elif fault == "unknown_measured":
        recorded["steps"][-1]["unknown_activities"].append({"activity": "kernel"})
        recorded["steps"][-1]["qualified"] = False
    else:
        recorded["steps"][-1]["activities"][0]["op"] = "unmapped_operation"
    assert not analyzer.summarize_steps(recorded, 1, 2, 8)["qualified_compute"]


def manifest(qwen):
    cases = ("expert_replicas", "tensor_parallel") if qwen else (None,)
    world_size = 8 if qwen else 4
    commands = []
    for case in cases:
        for repetition in range(3):
            for mode in ("off", "nvtx"):
                tag = (case + "_" if case else "") + f"repetition{repetition}_{mode}"
                item = {"tag": tag, "repetition": repetition, "mode": mode,
                        "command": ["python", "-m", "torch.distributed.run", "--standalone",
                                    "--nproc-per-node", str(world_size), "capture.py"],
                        "returncode": 0, "results": {"qualified_work": True}}
                if qwen:
                    item.update(case=case, world_size=world_size)
                commands.append(item)
    result = {"execution_completed": True, "repetitions": 3, "commands": commands}
    if qwen:
        result["cases"] = {case: {} for case in cases}
    return result


@pytest.mark.parametrize("qwen", [False, True])
def test_exports_use_each_recorded_case_repetition_and_launcher_world_size(qwen):
    recorded = manifest(qwen)
    commands = analyzer.export_commands(recorded, Path("/mnt/codesign-exp/ycfeng/native"))
    selected = [row for row in recorded["commands"] if row["mode"] == "nvtx"]
    assert len(commands) == (6 if qwen else 3)
    assert [row["tag"] for row in commands] == [row["tag"] for row in selected]
    assert all(row["world_size"] == (8 if qwen else 4) for row in commands)
    assert all(row["command"][-1].endswith(row["tag"] + ".nsys-rep") for row in commands)


@pytest.mark.parametrize("fault", ["incomplete_execution", "missing_case", "missing_repetition",
                                   "duplicate_repetition", "failed_capture", "unqualified_work",
                                   "wrong_world_size"])
def test_exports_refuse_incomplete_or_inconsistent_qwen_manifest(fault):
    recorded = manifest(True)
    if fault == "incomplete_execution":
        recorded["execution_completed"] = False
    elif fault == "missing_case":
        recorded["commands"] = [row for row in recorded["commands"] if row["case"] != "tensor_parallel"]
    elif fault == "missing_repetition":
        recorded["commands"].pop()
    elif fault == "duplicate_repetition":
        recorded["commands"].append(copy.deepcopy(recorded["commands"][-1]))
    elif fault == "failed_capture":
        recorded["commands"][-1]["returncode"] = 1
    elif fault == "unqualified_work":
        recorded["commands"][-1]["results"]["qualified_work"] = False
    else:
        recorded["commands"][-1]["world_size"] = 4
    with pytest.raises(ValueError):
        analyzer.export_commands(recorded, Path("/mnt/codesign-exp/ycfeng/native"))


def cmd_nsight_manifest():
    recorded = manifest(False)
    recorded["commands"] = [row for row in recorded["commands"] if row["mode"] == "nvtx"]
    for row in recorded["commands"]:
        row["mode"] = "on_nvtx"
        row["tag"] = f"repetition{row['repetition']}_on_nvtx"
    return recorded


def test_exports_use_complete_dense_cmd_nsight_capture_without_changing_mode():
    recorded = cmd_nsight_manifest()
    original = copy.deepcopy(recorded)
    commands = analyzer.export_commands(recorded, Path("/mnt/codesign-exp/ycfeng/native"))
    assert recorded == original
    assert [row["tag"] for row in commands] == [row["tag"] for row in recorded["commands"]]
    assert len(commands) == 3
    assert all(row["world_size"] == 4 for row in commands)
    assert all(row["command"][-1].endswith(row["tag"] + ".nsys-rep") for row in commands)


@pytest.mark.parametrize("fault", ["missing_repetition", "duplicate_repetition", "failed_capture",
                                   "unqualified_work", "mixed_observation_modes"])
def test_cmd_nsight_exports_refuse_incomplete_or_ambiguous_measurements(fault):
    recorded = cmd_nsight_manifest()
    if fault == "missing_repetition":
        recorded["commands"].pop()
    elif fault == "duplicate_repetition":
        recorded["commands"].append(copy.deepcopy(recorded["commands"][-1]))
    elif fault == "failed_capture":
        recorded["commands"][-1]["returncode"] = 1
    elif fault == "unqualified_work":
        recorded["commands"][-1]["results"]["qualified_work"] = False
    else:
        duplicate = copy.deepcopy(recorded["commands"][-1])
        duplicate.update(mode="nvtx", tag="repetition2_nvtx")
        recorded["commands"].append(duplicate)
    with pytest.raises(ValueError):
        analyzer.export_commands(recorded, Path("/mnt/codesign-exp/ycfeng/native"))
