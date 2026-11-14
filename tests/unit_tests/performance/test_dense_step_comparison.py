"""Prevent incomplete inputs and profiled native wall time from passing step checks."""

import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
import compare_old_dense_simulation as comparison


def controls(tmp_path):
    window = {"warmup_steps": 1, "measured_steps": 1, "repetitions": 1,
              "execution_completed": True}
    inputs = dict(window, samples=[])
    for source_mode, modes in comparison.TRACE_MODES.items():
        for mode in modes:
            directory = tmp_path / mode / "repetition0_sample1"
            directory.mkdir(parents=True)
            for rank in range(4):
                (directory / f"rank{rank}.txt").write_text("fixture\n")
        for rank in range(4):
            row = {"repetition": 0, "ordinal": 1, "rank": rank, "mode": source_mode,
                   "event_directory": str(Path("/original") / modes[0] / "repetition0_sample1")}
            if source_mode == "on_nvtx":
                row["active_directory"] = "/original/active_on_nvtx/repetition0_sample1"
            inputs["samples"].append(row)
    ranks = [{"rank": rank, "execution_completed": True, "samples": [
        {"ordinal": ordinal, "measured": ordinal == 1, "wall_ms": 100.0 + rank,
         "forward_count": 4, "backward_count": 4, "optimizer_count": 1,
         "optimizer": {"update_successful": True, "grad_norm_finite": True}}
        for ordinal in range(2)]} for rank in range(4)]
    native = dict(window, commands=[{"mode": "off", "repetition": 0, "returncode": 0,
                                    "results": {"qualified_work": True, "ranks": ranks}}])
    observed = copy.deepcopy(native["commands"][0])
    observed["mode"] = "nvtx"
    for rank in observed["results"]["ranks"]:
        for sample in rank["samples"]:
            sample["wall_ms"] = 999.0
    native["commands"].append(observed)
    return inputs, native


def test_each_mode_uses_the_maximum_native_rank_without_profiler_wall_time(tmp_path):
    steps = comparison.matched_steps(*controls(tmp_path), tmp_path)
    assert len(steps) == 3
    assert {step["mode"] for step in steps} == {"event_on", "event_on_nvtx", "active_on_nvtx"}
    assert all(step["actual_ms"] == 103.0 for step in steps)


@pytest.mark.parametrize("fault", ["missing_rank", "duplicate_rank", "wrong_ordinal",
                                  "missing_trace", "missing_native", "failed_native", "native_window"])
def test_partial_or_mismatched_evidence_is_rejected_before_simulation(tmp_path, fault):
    inputs, native = controls(tmp_path)
    if fault == "missing_rank":
        inputs["samples"].pop()
    elif fault == "duplicate_rank":
        inputs["samples"][-1] = copy.deepcopy(inputs["samples"][0])
    elif fault == "wrong_ordinal":
        inputs["samples"][0]["ordinal"] = 2
    elif fault == "missing_trace":
        (tmp_path / "event_on/repetition0_sample1/rank0.txt").unlink()
    elif fault == "missing_native":
        native["commands"].pop(0)
    elif fault == "failed_native":
        native["commands"][0]["returncode"] = 1
    elif fault == "native_window":
        native["commands"][0]["results"]["ranks"][0]["samples"][1]["measured"] = False
    with pytest.raises(ValueError):
        comparison.matched_steps(inputs, native, tmp_path)


def test_mode_errors_cannot_cancel_and_zero_reference_remains_undefined():
    samples = [{"mode": mode, "repetition": rep, "predicted_ms": predicted,
                "actual_ms": actual} for rep in range(3)
               for mode, predicted, actual in [("event_on", 120.0, 100.0),
                                               ("active_on_nvtx", 100.0, 100.0),
                                               ("zero", 1.0, 0.0)]]
    results = comparison.summarize_comparisons(samples, 0.10)
    assert not results["event_on"]["within_step_tolerance"]
    assert results["event_on"]["comparison"]["absolute_difference_ms"] == 20.0
    assert results["active_on_nvtx"]["within_step_tolerance"]
    assert not results["zero"]["within_step_tolerance"]
    assert results["zero"]["comparison"]["relative_difference_percent"] is None


def test_requested_cmd_mode_keeps_complete_native_matching(tmp_path):
    inputs, native = controls(tmp_path)
    inputs["samples"] = [row for row in inputs["samples"] if row["mode"] == "on"]
    steps = comparison.matched_steps(inputs, native, tmp_path, ("on",))
    assert len(steps) == 1
    assert steps[0]["mode"] == "event_on" and steps[0]["actual_ms"] == 103.0
    inputs["samples"].pop()
    with pytest.raises(ValueError, match="missing, duplicate or unexpected"):
        comparison.matched_steps(inputs, native, tmp_path, ("on",))


@pytest.mark.parametrize("modes", [(), ("on", "on"), ("off",)])
def test_requested_modes_reject_empty_duplicate_or_untimed_inputs(tmp_path, modes):
    inputs, native = controls(tmp_path)
    with pytest.raises(ValueError, match="unique supported timed"):
        comparison.matched_steps(inputs, native, tmp_path, modes)
