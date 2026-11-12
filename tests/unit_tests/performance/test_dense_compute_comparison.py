"""Check complete-step comparison and prevent cross-metric acceptance claims."""

import copy
import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "tests/integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("dense_compute_comparison",
    SCRIPTS / "analyze_old_dense_controls.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_phase_overlap_does_not_inflate_complete_step_and_replay_stays_separate():
    activities = [{"kind": "compute", "op": name, "cmd_uid": name,
        "activity": "kernel", "start_ns": start, "end_ns": end}
        for name, start, end in [("forward_step", 0, 10_000_000),
                                 ("backward_step", 5_000_000, 15_000_000)]]
    step = {"qualified": True, "activities": activities,
        "compute": comparison.summarize(activities), "communication": {"active_ms": 3.0},
        "replay_io": {"active_ms": 8.0}, "unknown_activities": []}
    actual = comparison.summarize_step(step, [])
    assert actual["qualified"]
    assert actual["compute"]["active_ms"] == 15.0
    assert actual["phases"]["forward"]["active_ms"] == 10.0
    assert actual["phases"]["backward"]["active_ms"] == 10.0
    assert actual["replay_io"]["active_ms"] == 8.0
    step["activities"][0]["op"] = "unaccounted_work"
    assert not comparison.summarize_step(step, [])["qualified"]


def test_raw_elapsed_spans_remain_distinct_from_gpu_active_intervals():
    line = "rank:0:forward_step(duration=100.0,cmd_uid=fwd1,sub_operations=[])"
    activities = [{"kind": "compute", "op": "forward_step", "cmd_uid": "fwd1",
        "activity": "kernel", "start_ns": start, "end_ns": end}
        for start, end in [(0, 60_000_000), (80_000_000, 100_000_000)]]
    step = {"qualified": True, "activities": activities,
        "compute": comparison.summarize(activities), "communication": {"active_ms": 0.0},
        "replay_io": {"active_ms": 0.0}, "unknown_activities": []}
    assert comparison.trace_totals([line])["phases_ms"]["forward"] == 100.0
    actual = comparison.summarize_step(step, [line])["same_capture_commands"][0]
    assert actual["event_ms"] == 100.0
    assert actual["compute_active_ms"] == 80.0
    assert actual["compute_execution_span_ms"] == 100.0
    assert actual["event_minus_compute_active_ms"] == 20.0


def test_run_medians_follow_complete_step_totals_without_trimming():
    runs = [{"samples": [{"f": f, "b": b} for f, b in [(1, 100), (2, 1), (100, 2)]]},
            {"samples": [{"f": 10, "b": 10}]}]
    actual = comparison.aggregate_runs(runs, lambda row: row["f"] + row["b"])
    assert actual == {"median_ms": 60.5, "run_medians_ms": [101, 20],
                      "run_ranges_ms": [[3, 102], [20, 20]]}


def test_zero_reference_has_no_relative_difference():
    actual = comparison.difference(2.0, 0.0)
    assert actual["absolute_difference_ms"] == 2.0
    assert actual["relative_difference_percent"] is None


def controls():
    native = {"execution_completed": True, "warmup_steps": 5,
              "measured_steps": 10, "repetitions": 3}
    fake = dict(native, strict_work_qualified=True, commands=[
        {"rank": rank, "repetition": rep, "mode": mode, "returncode": 0,
         "results": {"qualified_work": True}}
        for rep in range(3) for rank in range(4) for mode in comparison.MODES])
    gpu = {"qualified_compute": True,
           "repetitions": [{"ranks": [{"rank": rank} for rank in range(4)]} for _ in range(3)]}
    return fake, native, gpu


def test_complete_controls_keep_all_ranks_modes_and_repetitions():
    captures, ranks = comparison.validate_controls(*controls())
    assert len(captures) == 48
    assert ranks == [0, 1, 2, 3]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "window", "unmatched", "failed",
                                  "unqualified_native", "native_repetition", "native_rank"])
def test_incomplete_controls_cannot_enter_the_comparison(fault):
    fake, native, gpu = controls()
    if fault == "missing":
        fake["commands"].pop()
    elif fault == "duplicate":
        fake["commands"][-1] = copy.deepcopy(fake["commands"][0])
    elif fault == "window":
        fake["measured_steps"] -= 1
    elif fault == "unmatched":
        fake["commands"][0]["results"]["qualified_work"] = False
    elif fault == "failed":
        fake["commands"][0]["returncode"] = 1
    elif fault == "unqualified_native":
        gpu["qualified_compute"] = False
    elif fault == "native_repetition":
        gpu["repetitions"].pop()
    elif fault == "native_rank":
        gpu["repetitions"][1]["ranks"].pop()
    with pytest.raises(ValueError):
        comparison.validate_controls(fake, native, gpu)
