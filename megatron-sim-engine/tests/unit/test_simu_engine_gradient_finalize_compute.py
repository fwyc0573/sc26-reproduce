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


@pytest.mark.parametrize("world_size", [1, 4])
def test_actual_bucket_suboperations_preserve_groups_compute_and_padded_bytes(tmp_path, monkeypatch, world_size):
    from src.core import simu_engine

    ranks = {rank: SimpleNamespace(world_rank=rank, _get_pp_local_rank=lambda: 0,
        dp_groups=list(range(world_size))) for rank in range(world_size)}
    mpu = SimpleNamespace(world_size=world_size, pp_size=1, tp_size=1,
        dp_size=world_size, exp_size=1, ep_size=1, pp_groups=[list(ranks)])
    profiles_path = tmp_path / "profile"
    schedules_path = tmp_path / "schedule"
    profiles_path.mkdir()
    schedules_path.mkdir()
    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time", lambda **kwargs: 0.25)
    for rank in ranks:
        groups = [list(ranks), [rank] if world_size == 1 else [rank // 2 * 2, rank // 2 * 2 + 1]]
        subops = [f"trace_src_func=all_reduce,duration=0.0,timestamp={100 + offset},"
            f"input__shape=[{size}],input__dtype=torch.float32,group=dp,comm_func=allreduce,"
            f"group_ranks={group},bucket_id={offset - 1},bucket_numel_unpadded={size - 1}"
            for offset, size, group in zip((1, 2), (6, 10), groups, strict=True)]
        (profiles_path / f"rank{rank}.txt").write_text(
            f"rank:{rank}:dp_allreduce(duration={3.0 + rank},timestamp={103.0 + rank},"
            f"batch_id=0,mg_state=finalize,cmd_uid=finalize-{rank},"
            f"finalize_base_duration_ms={3.0 + rank},sub_operations={subops!r})\n")
    (schedules_path / "stage0.txt").write_text(
        "stage:0:dp_allreduce(batch_id=0,mg_state=finalize,group_kind=dp)\n")
    profiles = simu_engine.process_mg_profile_files(str(profiles_path), mpu, ranks)
    assert all(profiles[rank]["dp_allreduce"]["sub_ops_list"] for rank in ranks)
    traces = simu_engine.process_mg_files(str(profiles_path), ranks, MODE_SIMULATE, profiles, True, mpu, world_size)
    schedules = simu_engine.process_mg_files(str(schedules_path), ranks, MODE_SIMULATE, profiles, False, mpu, 1)
    engine = SimulatorEngine.__new__(SimulatorEngine)
    engine.running_mode = MODE_SIMULATE
    engine.optimization_enabled = False
    engine.moe_rank_selection = "all"
    engine.mpu = mpu
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    complete, _ = engine._init_3d_parallel_all_ranks(schedules, ranks, traces, profiles)
    for stage in complete:
        communications = [op for op in stage.operations_list if op.op_kind == "comm"]
        assert len(communications) == 2
        assert [simu_engine.get_tensor_data_size(op.tensor_shape, op.tensor_dtype)
                for op in communications] == [24, 40]
        assert all(op.trace_metadata.get("group_ranks") for op in communications)
        assert sum(op.duration for op in stage.operations_list if op.op_kind == "comp") == 3.0 + stage.wrank_id

    class Backend:
        def __init__(self):
            self.requests = []
        def predict(self, request):
            self.requests.append(request)
            return 0.25

    backend = Backend()
    manager = TimelinesManager(dependency_relationship={"SingleStage": {}},
        comm_matching_relationship={}, compelete_wranks_list=complete,
        running_mode=MODE_SIMULATE, mpu_info=mpu,
        global_waiting_pool={}, global_finished_operations={}, cc_backend=backend,
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)),
        optimization_enabled=False)
    manager.start_pop_operators()
    assert len(backend.requests) == (0 if world_size == 1 else 3)
    if world_size == 4:
        assert {(request.comm_group, request.data_size_bytes) for request in backend.requests} == {
            ((0, 1, 2, 3), 24), ((0, 1), 40), ((2, 3), 40)}
    for rank, timeline in manager.stages_timeline_process_dict.items():
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        assert sum(op.duration for op in timeline.comp_timeline) == pytest.approx(3.0 + rank)


def test_mixed_dp_tp_embedding_finalization_keeps_actual_participants_and_compute(tmp_path, monkeypatch):
    from src.core import simu_engine

    pp_groups = [[0, 2], [1, 3], [4, 6], [5, 7]]
    ranks = {rank: SimpleNamespace(world_rank=rank,
        _get_pp_local_rank=lambda rank=rank: rank // 2 % 2,
        dp_groups=[rank % 4, rank % 4 + 4],
        tp_groups=[rank // 2 * 2, rank // 2 * 2 + 1],
        ep_groups=[rank // 4 * 4 + rank % 2, rank // 4 * 4 + rank % 2 + 2])
        for rank in range(8)}
    mpu = SimpleNamespace(world_size=8, pp_size=2, tp_size=2, dp_size=2,
        exp_size=1, ep_size=2, pp_groups=pp_groups)
    profiles_path, schedules_path = tmp_path / 'profile', tmp_path / 'schedule'
    profiles_path.mkdir()
    schedules_path.mkdir()
    monkeypatch.setattr(simu_engine, 'get_comm_op_exc_time', lambda **kwargs: 0.25)
    for rank, groups in ranks.items():
        subops = [f'trace_src_func=all_reduce,duration=0.0,timestamp={101.0 + index},'
            f'input__shape=[{size}],input__dtype=torch.float32,group={kind},comm_func=allreduce,group_ranks={members}'
            for index, (kind, size, members) in enumerate((
                ('dp', 6, groups.dp_groups), ('tp', 3, groups.tp_groups), ('ep', 10, groups.ep_groups)))]
        (profiles_path / f'rank{rank}.txt').write_text(
            f'rank:{rank}:dp_allreduce(duration={4.0 + rank},timestamp={104.0 + rank},'
            f'batch_id=0,mg_state=finalize,cmd_uid=finalize-{rank},'
            f'finalize_base_duration_ms={4.0 + rank},sub_operations={subops!r})\n')
    for stage in range(2):
        (schedules_path / f'stage{stage}.txt').write_text(
            f'stage:{stage}:dp_allreduce(batch_id=0,mg_state=finalize,group_kind=dp)\n')
    profiles = simu_engine.process_mg_profile_files(str(profiles_path), mpu, ranks)
    traces = simu_engine.process_mg_files(str(profiles_path), ranks, MODE_SIMULATE, profiles, True, mpu, 8)
    schedules = simu_engine.process_mg_files(str(schedules_path), ranks, MODE_SIMULATE, profiles, False, mpu, 2)
    engine = SimulatorEngine.__new__(SimulatorEngine)
    engine.running_mode, engine.optimization_enabled, engine.moe_rank_selection = MODE_SIMULATE, False, 'all'
    engine.mpu = mpu
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    complete, _ = engine._init_3d_parallel_all_ranks(schedules, ranks, traces, profiles)

    class Backend:
        def __init__(self):
            self.requests = []
        def predict(self, request):
            self.requests.append(request)
            return 0.25

    backend = Backend()
    manager = TimelinesManager(dependency_relationship={'FirstStage': {}, 'LastStage': {}},
        comm_matching_relationship={}, compelete_wranks_list=complete,
        running_mode=MODE_SIMULATE, mpu_info=mpu,
        global_waiting_pool={}, global_finished_operations={}, cc_backend=backend,
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)),
        optimization_enabled=False)
    manager.start_pop_operators()
    assert len(backend.requests) == 12
    assert {(request.group_kind, request.comm_group, request.data_size_bytes) for request in backend.requests} == {
        (kind, tuple(getattr(rank, kind + '_groups')), size)
        for rank in ranks.values() for kind, size in [('dp', 24), ('tp', 12), ('ep', 40)]}
    for rank, timeline in manager.stages_timeline_process_dict.items():
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        assert sum(op.duration for op in timeline.comp_timeline) == pytest.approx(4.0 + rank)
        assert [op.group_kind for op in timeline.comm_timeline] == ['dp', 'tp', 'ep']
