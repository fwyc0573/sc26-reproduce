"""Verify native scalar wait attribution with queued CUDA compute intervals."""

import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
from compare_native_cmd_activity import optimizer_scalar_observations


def scalar_capture(with_resets=False):
    records = ["trace_src_func=_all_reduce_optimizer_scalar,duration=10.0,group=mp,comm_func=allreduce"] * 2
    commands = [{"name": "optimizer_step", "trace":
                 "rank:0:optimizer_step(duration=30.0,cmd_uid=cmd-1,sub_operations=" + repr(records) + ")"}]
    phases = [{"start": start, "end": start + 10, "tid": 1,
               "fields": {"op": "optimizer_step", "phase": "comm", "cmd_uid": "cmd-1"}} for start in (100, 200)]
    phases.insert(0, {"start": 90, "end": 260, "tid": 1,
                      "fields": {"op": "optimizer_step", "phase": "compute", "cmd_uid": "cmd-1"}})
    if with_resets:
        commands[:0] = [{"name": "optimizer_step", "trace":
            f"rank:0:optimizer_step(duration=1.0,cmd_uid=cmd-reset-{index},sub_operations=[])"}
            for index in range(2)]
        phases[:0] = [{"start": index * 20, "end": index * 20 + 10, "tid": 1,
            "fields": {"op": "optimizer_step", "phase": "compute", "cmd_uid": f"cmd-reset-{index}"}}
            for index in range(2)]
    activities = [
        {"kind": "compute", "launch_ns": 90, "start_ns": 95, "end_ns": 140, "activity": "kernel"},
        {"kind": "compute", "launch_ns": 120, "start_ns": 120, "end_ns": 149, "activity": "kernel"},
        {"kind": "comm", "launch_ns": 105, "start_ns": 145, "end_ns": 150, "activity": "kernel"},
        {"kind": "compute", "launch_ns": 190, "start_ns": 195, "end_ns": 240, "activity": "kernel"},
    ]
    return {"phase_ranges": phases, "activities": activities}, commands, [(112, 150, 1), (212, 250, 1)]


@pytest.mark.parametrize("with_resets", [False, True])
def test_scalar_wait_keeps_prequeued_compute_separate_from_later_compute_and_communication(with_resets):
    step, commands, synchronizations = scalar_capture(with_resets)
    original = copy.deepcopy(step)
    result = optimizer_scalar_observations(step, commands, synchronizations)
    assert step == original
    assert [row["prequeued_compute_active_ms"] for row in result] == [40 / 1e6, 40 / 1e6]
    assert [row["communication_active_ms"] for row in result] == [5 / 1e6, 0]
    assert [row["phase_start_to_sync_end_ms"] for row in result] == [50 / 1e6, 50 / 1e6]
    assert all(row["reported_scalar_span_ms"] == 10 for row in result)


@pytest.mark.parametrize("with_resets", [False, True])
@pytest.mark.parametrize("fault", ["missing_phase", "missing_sync", "first_sync_missing", "different_command"])
def test_scalar_wait_refuses_missing_observation_boundaries(fault, with_resets):
    step, commands, synchronizations = scalar_capture(with_resets)
    if fault == "missing_phase":
        step["phase_ranges"].pop()
    elif fault == "missing_sync":
        synchronizations.pop()
    elif fault == "first_sync_missing":
        synchronizations.pop(0)
    else:
        step["phase_ranges"][-1]["fields"]["cmd_uid"] = "cmd-reset-0"
    with pytest.raises(ValueError):
        optimizer_scalar_observations(step, commands, synchronizations)
