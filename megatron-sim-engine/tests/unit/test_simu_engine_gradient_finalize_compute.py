"""Preserve measured local gradient finalization before predicted DP communication."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.simu_engine import MODE_SIMULATE, Operation, SimulatorEngine, Stage, SubOperation, TimelinesManager


def stages(world_size, semantics=None):
    ranks = {rank: SimpleNamespace(world_rank=rank, _get_pp_local_rank=lambda: 0,
                                         dp_groups=list(range(world_size)))
             for rank in range(world_size)}
    schedule = Stage(0, ranks[0], 0, framework="megatron-lm")
    schedule.operations_list = [Operation(name="dp_allreduce", duration=None, batch_id=0,
        mg_state="finalize", op_kind="comm", group_kind="dp",
        tensor_shape=[4096], tensor_dtype="torch.float16")]
    traces = {}
    profiles = {}
    for rank in ranks:
        trace = Stage(rank, ranks[rank], 0, framework="megatron-lm")
        trace.operations_list = [Operation(name="dp_allreduce", duration=4.68,
            end_timestamp=100.0, batch_id=0, wrank_id=rank, stage_id=0,
            mg_state="finalize", op_kind="comp" if semantics else "comm", group_kind="dp",
            cmd_uid="finalize-" + str(rank), op_semantics=semantics,
            trace_metadata={"finalize_base_duration_ms": 4.68})]
        traces[rank] = trace
        profiles[rank] = {"dp_allreduce": {"duration": 4.68, "sub_ops_list": None}}
    engine = SimulatorEngine.__new__(SimulatorEngine)
    engine.running_mode = MODE_SIMULATE
    engine.optimization_enabled = False
    engine.moe_rank_selection = "all"
    engine.mpu = SimpleNamespace(world_size=world_size, pp_size=1, tp_size=1,
                                dp_size=world_size, exp_size=1, ep_size=1)
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    complete, _ = engine._init_3d_parallel_all_ranks({0: schedule}, ranks, traces, profiles)
    return complete


@pytest.mark.parametrize("world_size", [1, 2])
def test_local_finalization_compute_precedes_dp_communication(world_size):
    for stage in stages(world_size):
        assert len(stage.operations_list) == 2
        compute, communication = stage.operations_list
        assert isinstance(compute, SubOperation)
        assert compute.op_kind == "comp"
        assert compute.duration == pytest.approx(4.68)
        assert compute.batch_id == communication.batch_id == 0
        assert compute.wrank_id == communication.wrank_id == stage.wrank_id
        assert communication.op_kind == "comm"
        assert communication.name == "dp_allreduce"
        assert communication.duration is None


def test_overlap_wait_keeps_its_existing_compute_base_without_duplication():
    for stage in stages(2, "metadata_placeholder"):
        assert len(stage.operations_list) == 1
        assert stage.operations_list[0].op_kind == "comp"
        assert stage.operations_list[0].duration == pytest.approx(4.68)


@pytest.mark.parametrize("world_size", [1, 2])
def test_actual_timeline_keeps_local_compute_when_dp_communication_is_filtered(world_size):
    class Backend:
        def __init__(self):
            self.requests = []

        def predict(self, request):
            self.requests.append(request)
            return 3.25

    backend = Backend()
    manager = TimelinesManager(
        dependency_relationship={"SingleStage": {}}, comm_matching_relationship={},
        compelete_wranks_list=stages(world_size), running_mode=MODE_SIMULATE,
        mpu_info=SimpleNamespace(world_size=world_size, pp_size=1),
        global_waiting_pool={}, global_finished_operations={}, cc_backend=backend,
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)),
        optimization_enabled=False,
    )
    for index in range(2):
        for timeline in manager.stages_timeline_process_dict.values():
            manager._add_operation_to_timeline(timeline, timeline.waiting_queue.popleft())
    for timeline in manager.stages_timeline_process_dict.values():
        assert len(timeline.comp_timeline) == 1
        assert timeline.comp_timeline[0].join_time == 0
        assert timeline.comp_timeline[0].finish_time == pytest.approx(4.68)
        if world_size == 1:
            assert timeline.comm_timeline == []
        else:
            assert len(timeline.comm_timeline) == 1
            assert timeline.comm_timeline[0].join_time == pytest.approx(4.68)
            assert timeline.comm_timeline[0].duration == pytest.approx(3.25)
            assert timeline.comm_timeline[0].finish_time == pytest.approx(7.93)
    assert len(backend.requests) == (0 if world_size == 1 else 1)


def test_rank_trace_preserves_dp_shape_after_stage_profile_fallback(tmp_path, monkeypatch):
    import src.core.simu_engine as engine_module

    shapes = {0: [3440705536], 1: [3440705536], 2: [3432325120], 3: [3432325120]}
    ranks = {rank: SimpleNamespace(world_rank=rank,
        _get_pp_local_rank=lambda rank=rank: rank // 2,
        dp_groups=[rank // 2 * 2, rank // 2 * 2 + 1]) for rank in shapes}
    mpu = SimpleNamespace(world_size=4, pp_size=2, tp_size=1, dp_size=2,
                          exp_size=1, ep_size=1)
    profile_directory = tmp_path / "profile"
    schedule_directory = tmp_path / "schedule"
    profile_directory.mkdir()
    schedule_directory.mkdir()
    for rank, shape in shapes.items():
        (profile_directory / f"rank{rank}.txt").write_text(
            f"rank:{rank}:dp_allreduce(batch_id=0,mg_state=finalize,duration=4.68,"
            f"timestamp=100.0,group_kind=dp,input__shape={shape},"
            f"input__dtype=torch.float16,cmd_uid=finalize-{rank})\n")
    for stage in (0, 1):
        (schedule_directory / f"stage{stage}.txt").write_text(
            f"stage:{stage}:dp_allreduce(batch_id=0,mg_state=finalize,group_kind=dp)\n")
    monkeypatch.setattr(engine_module, "get_comm_op_exc_time", lambda **kwargs: 3.25)
    profiles = engine_module.process_mg_profile_files(str(profile_directory), mpu, ranks)
    traces = engine_module.process_mg_files(str(profile_directory), ranks,
        MODE_SIMULATE, profiles, True, mpu, 4)
    schedules = engine_module.process_mg_files(str(schedule_directory), ranks,
        MODE_SIMULATE, profiles, False, mpu, 2)
    engine = SimulatorEngine.__new__(SimulatorEngine)
    engine.running_mode = MODE_SIMULATE
    engine.optimization_enabled = False
    engine.moe_rank_selection = "all"
    engine.mpu = mpu
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    complete, _ = engine._init_3d_parallel_all_ranks(schedules, ranks, traces, profiles)
    for stage in complete:
        communication = next(op for op in stage.operations_list if op.op_kind == "comm")
        assert communication.tensor_shape == shapes[stage.wrank_id]
        assert communication.tensor_dtype == "torch.float16"
        assert communication.cmd_uid == f"finalize-{stage.wrank_id}"
