"""Q6 must not cancel errors across Dense ranks, phases or repetitions."""

import copy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def q6(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
    return importlib.import_module("target_dense_q6")


def compute_capture():
    return {"repetitions": [{"repetition": repetition, "complete_steps": True, "orphan_correlation_count": 0,
        "ranks": [{"rank": rank, "samples": [{"ordinal": ordinal, "qualified": True, "compute": {"active_ms": 300.0},
            "phases": {phase: {"active_ms": 100.0} for phase in ("forward", "backward", "optimizer")}}
            for ordinal in range(5, 15)]} for rank in range(4)]} for repetition in range(3)]}


def step_samples():
    return [{"mode": "event_on", "repetition": repetition, "ordinal": ordinal,
             "actual_ms": 100.0, "predicted_ms": 100.0} for repetition in range(3) for ordinal in range(5, 15)]


def test_zero_actual_is_undefined_even_for_zero_prediction(q6):
    for predicted in (0.0, 1.0):
        result = q6.error(0.0, predicted, 0.05)
        assert result["relative_error"] is None and result["relative_error_percent"] is None
        assert result["absolute_error_ms"] == predicted
        assert result["verdict"] == "UNDEFINED" and not result["within_tolerance"]


def test_markdown_zero_reference_is_undefined_not_a_percentage(q6):
    row = {"repetition": 0, "rank": 0, "phase": "forward", **q6.error(0, 1, 0.05)}
    text = q6.render_markdown({"scope": "unit diagnostic", "compute": {"rows": [row]}})
    assert "| undefined | UNDEFINED |" in text and "undefined%" not in text


@pytest.mark.parametrize("actual,predicted,verdict", [(100, 105, "PASS"), (100, 95, "PASS"), (100, 105.001, "FAIL"), (100, 94.999, "FAIL")])
def test_symmetric_absolute_arithmetic_at_boundary(q6, actual, predicted, verdict):
    assert q6.error(actual, predicted, 0.05)["verdict"] == verdict


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_time_is_rejected(q6, value):
    with pytest.raises(ValueError):
        q6.error(value, 1, 0.05)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("phase", ("total", "forward", "backward", "optimizer"))
def test_each_rank_phase_and_repetition_has_its_own_verdict(q6, rank, phase):
    native = compute_capture()
    fake = copy.deepcopy(native)
    for sample in fake["repetitions"][0]["ranks"][rank]["samples"]:
        target = sample["compute"] if phase == "total" else sample["phases"][phase]
        target["active_ms"] *= 1.06
    result = q6.compare_compute(native, fake)
    assert len(result["rows"]) == 48
    assert not result["passed"]
    failures = [row for row in result["rows"] if row["verdict"] == "FAIL"]
    assert [(row["repetition"], row["rank"], row["phase"]) for row in failures] == [(0, rank, phase)]
    summary = next(row for row in result["descriptive"] if (row["rank"], row["phase"]) == (rank, phase))
    assert summary["comparison"]["verdict"] == "PASS" and summary["descriptive_only"]
    assert summary["predicted"]["range_ms"] > 0


def test_opposite_rank_errors_cannot_cancel(q6):
    native, fake = compute_capture(), compute_capture()
    for rank, factor in ((0, 1.1), (1, 0.9)):
        for sample in fake["repetitions"][0]["ranks"][rank]["samples"]:
            sample["compute"]["active_ms"] *= factor
    assert not q6.compare_compute(native, fake)["passed"]


def test_phase_error_cannot_hide_in_independent_total(q6):
    native, fake = compute_capture(), compute_capture()
    for sample in fake["repetitions"][1]["ranks"][3]["samples"]:
        sample["phases"]["forward"]["active_ms"] = 120
        sample["phases"]["backward"]["active_ms"] = 80
    result = q6.compare_compute(native, fake)
    assert not result["passed"]
    assert all(row["verdict"] == "PASS" for row in result["rows"] if row["phase"] == "total")


def test_unqualified_work_is_not_a_numerical_pass(q6):
    native, fake = compute_capture(), compute_capture()
    fake["repetitions"][2]["ranks"][0]["samples"][0]["qualified"] = False
    result = q6.compare_compute(native, fake)
    assert not result["passed"]
    assert sum(row["verdict"] == "UNQUALIFIED" for row in result["rows"]) == 4


def test_step_repetition_failure_is_not_hidden_by_three_run_median(q6):
    samples = step_samples()
    for sample in samples:
        if sample["repetition"] == 0:
            sample["predicted_ms"] = 111
    result = q6.compare_steps(samples)
    assert result["complete"] and not result["passed"]
    assert result["rows"][0]["samples_above_limit"] == 10
    assert result["descriptive"][0]["comparison"]["verdict"] == "PASS"


def test_diagnostic_step_cannot_replace_formal_event_on(q6):
    samples = step_samples()
    for sample in samples:
        sample["mode"] = "event_on_nvtx"
    result = q6.compare_steps(samples)
    assert not result["complete"] and not result["passed"]


def test_partial_or_duplicate_sample_cannot_pass(q6):
    samples = step_samples()
    for changed in (samples[:-1], samples + [samples[0]]):
        with pytest.raises(ValueError):
            q6.compare_steps(changed)


def test_all_sample_errors_retained_no_nsight_stall_trimming(q6):
    samples = step_samples()
    samples[6]["predicted_ms"] = 1400
    result = q6.compare_steps(samples)
    assert len(result["rows"][0]["samples"]) == 10
    assert result["rows"][0]["predicted_spread"]["max_ms"] == 1400
    assert result["rows"][0]["samples_above_limit"] == 1
