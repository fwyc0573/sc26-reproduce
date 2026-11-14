"""Preserve every sampled duration when capture counters exceed one-step schedule IDs."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))

from prepare_old_dense_simulation import rebase_step_trace
from src.core import simu_engine


@pytest.mark.parametrize("offset", [0, 12])
def test_rebased_step_preserves_each_duration_through_profile_and_schedule(tmp_path, offset):
    durations = {"forward_step": [17.61, 15.50, 16.28, 15.72],
                 "backward_step": [23.51, 71.78, 89.55, 19.77],
                 "optimizer_step": [86.78]}
    lines = []
    scheduled = []
    expected = []
    for name, values in durations.items():
        state = "finalize" if name == "optimizer_step" else "steady"
        first = offset // 4 if name == "optimizer_step" else offset
        for local_id, duration in enumerate(values):
            uid = f"cmd-{name}-{local_id}"
            lines.append(f"rank:0:{name}(batch_id={first + local_id},mg_state={state},"
                         f"duration={duration},timestamp=1000.0,group_kind=None,"
                         f"cmd_uid={uid},sub_operations=[])")
            scheduled.append(simu_engine.Operation(name=name, duration=None, batch_id=local_id,
                             mg_state=state, op_kind="comp"))
            expected.append((name, local_id, uid, duration))
    rebased, offsets = rebase_step_trace(lines)
    assert offsets == {"forward_step": offset, "backward_step": offset, "optimizer_step": offset // 4}
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "rank0.txt").write_text("\n".join(rebased) + "\n")
    rank = SimpleNamespace(world_rank=0, _get_pp_local_rank=lambda: 0)
    ranks = {0: rank}
    mpu = SimpleNamespace(world_size=1, pp_size=1, tp_size=1, dp_size=1, exp_size=1, ep_size=1, mp_size=1)
    profiles = simu_engine.process_mg_profile_files(str(profile), mpu, ranks)
    traces = simu_engine.process_mg_files(str(profile), ranks, simu_engine.MODE_PROFILE, profiles, True, mpu, 1)
    schedule = simu_engine.Stage(0, rank, 0, framework="megatron-lm")
    schedule.operations_list = scheduled
    engine = simu_engine.SimulatorEngine.__new__(simu_engine.SimulatorEngine)
    engine.running_mode = simu_engine.MODE_SIMULATE
    engine.optimization_enabled = False
    engine.moe_rank_selection = "all"
    engine.mpu = mpu
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    stages, _ = engine._init_3d_parallel_all_ranks({0: schedule}, ranks, traces, profiles)
    assert [(op.name, op.batch_id, op.cmd_uid, op.duration)
            for op in stages[0].operations_list] == expected


@pytest.mark.parametrize("batch_ids", [[12, 12], [12, 14]])
def test_step_rebasing_rejects_duplicate_or_missing_microbatches(batch_ids):
    lines = [f"rank:0:backward_step(batch_id={batch_id},duration=1.0,sub_operations=[])"
             for batch_id in batch_ids]
    with pytest.raises(ValueError, match="duplicate or missing"):
        rebase_step_trace(lines)
