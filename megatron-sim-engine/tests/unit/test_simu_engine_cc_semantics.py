"""Unit tests for TimelinesManager communication semantic alignment."""

from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.simu_engine import MODE_PROFILE, Operation, TimelinesManager


class _CaptureBackend:
    def __init__(self) -> None:
        self.requests = []

    def predict(self, request):
        self.requests.append(request)
        return 3.25


def _build_manager_for_unit_tests(backend: _CaptureBackend) -> TimelinesManager:
    manager = TimelinesManager.__new__(TimelinesManager)
    manager.cc_backend = backend
    manager.cc_estimator = None
    manager.mpu_info = SimpleNamespace(world_size=2)
    manager.optimization_enabled = False
    manager.is_moe_model = False
    manager.selected_ranks = set()
    manager.comm_matching_relationship = {}
    return manager


def test_get_comm_kind_recognizes_reducescatter() -> None:
    manager = TimelinesManager.__new__(TimelinesManager)
    op = Operation(
        name="tp_reducescatter",
        op_kind="comm",
        group_kind=None,
        mg_state="steady",
    )

    comm_kind, parallel_kind = manager._get_comm_operation_kind_and_parallel_dimension(op)

    assert comm_kind == "reducescatter"
    assert parallel_kind == "tp"


@pytest.mark.parametrize(
    ("name", "expected_kind", "expected_group"),
    [
        ("tp_all_to_all", "all_to_all", "tp"),
        ("tp_allgather", "allgather", "tp"),
        ("tp_reduce_scatter", "reducescatter", "tp"),
        ("tp_broadcast", "broadcast", "tp"),
    ],
)
def test_get_comm_kind_accepts_trace_collective_aliases(name, expected_kind, expected_group) -> None:
    manager = TimelinesManager.__new__(TimelinesManager)
    operation = Operation(name=name, op_kind="comm", group_kind="tp", mg_state="steady")

    comm_kind, parallel_kind = manager._get_comm_operation_kind_and_parallel_dimension(operation)

    assert (comm_kind, parallel_kind) == (expected_kind, expected_group)


def test_calculate_comm_duration_passes_standardized_p2p_metadata() -> None:
    backend = _CaptureBackend()
    manager = _build_manager_for_unit_tests(backend)
    manager._get_comm_group_for_operation = lambda _op: None
    manager._get_comm_data_size = lambda _op, _size: 4096

    send_op = Operation(
        name="send_forward",
        op_kind="comm",
        group_kind="pp",
        wrank_id=4,
        mg_state="warmup",
        tensor_shape=[8, 16],
        tensor_dtype="torch.float16",
    )
    recv_op = Operation(
        name="recv_forward",
        op_kind="comm",
        group_kind="pp",
        wrank_id=12,
        mg_state="warmup",
        tensor_shape=[8, 16],
        tensor_dtype="torch.float16",
    )

    manager._calculate_comm_duration([send_op, recv_op])

    assert backend.requests, "cc backend should receive one request"
    request = backend.requests[-1]
    assert request.comm_group == (4, 12)
    assert request.metadata["p2p_src_index"] == 0
    assert request.metadata["p2p_dst_index"] == 1
    assert request.metadata["p2p_direction"] == "0->1"
    assert request.metadata["mg_state"] == "warmup"
    assert send_op.duration == 3.25
    assert recv_op.duration == 3.25


def test_get_comm_matching_for_tp_reducescatter_without_explicit_mapping() -> None:
    backend = _CaptureBackend()
    manager = _build_manager_for_unit_tests(backend)

    operation = Operation(
        name="tp_reducescatter",
        op_kind="comm",
        group_kind="tp",
        wrank_id=0,
        mg_state="steady",
    )
    timeline = SimpleNamespace(
        wrank_id=0,
        stage_rank=SimpleNamespace(tp_groups=[0, 1, 2, 3]),
    )

    matching_name, matching_ranks, stage_offset = manager._get_comm_matching_operation_name_and_wrank_id(
        operation=operation,
        comm_kind="reducescatter",
        parallel_kind="tp",
        timeline=timeline,
    )

    assert matching_name == "tp_reducescatter"
    assert matching_ranks == [1, 2, 3]
    assert stage_offset is None


def test_get_comm_group_supports_flat_ep_and_exp_groups() -> None:
    manager = TimelinesManager.__new__(TimelinesManager)
    stage_rank = SimpleNamespace(
        dp_groups=[0, 4, 8, 12],
        pp_groups=[0, 8],
        tp_groups=[0, 1, 2, 3],
        ep_groups=[0, 4, 8, 12],
        exp_groups=[0, 4, 8, 12],
        cp_groups=None,
        dp_modulo_exp_groups=[0, 8],
    )
    manager.stages_timeline_process_dict = {0: SimpleNamespace(wrank_id=0, stage_rank=stage_rank)}

    ep_op = Operation(
        name="ep_allreduce",
        op_kind="comm",
        group_kind="ep",
        wrank_id=0,
        mg_state="steady",
    )
    exp_op = Operation(
        name="exp_all_to_all",
        op_kind="comm",
        group_kind="exp",
        wrank_id=0,
        mg_state="steady",
    )
    exp_dp_op = Operation(
        name="exp_dp_allreduce",
        op_kind="comm",
        group_kind="exp_dp",
        wrank_id=0,
        mg_state="steady",
    )
    pp_op = Operation(
        name="send_forward",
        op_kind="comm",
        group_kind="pp",
        wrank_id=0,
        mg_state="warmup",
    )

    assert manager._get_comm_group_for_operation(ep_op) == [0, 4, 8, 12]
    assert manager._get_comm_group_for_operation(exp_op) == [0, 4, 8, 12]
    assert manager._get_comm_group_for_operation(exp_dp_op) == [0, 8]
    assert manager._get_comm_group_for_operation(pp_op) == [0, 8]


def test_ddp_overlap_parser_predicts_padded_bucket_and_dp_peers(tmp_path):
    from src.core import simu_engine

    trace = (
        "rank:0:ddp_grad_comm(comm_uid=ddpcomm-1,iter=0,stage_id=0,mg_state=finalize,"
        "group_kind=dp,comm_func=allreduce,buffer_id=0,bucket_id=0,bucket_offset=0,"
        "bucket_numel=6,bucket_numel_unpadded=5,param_count=1,trigger_cmd_uid=cmd-finalize,"
        "trigger_op=dp_allreduce,trigger_batch_id=0,trigger_timestamp_ms=100.0,"
        "launch_timestamp_ms=100.25,launch_return_timestamp_ms=100.26,launch_source=target_start_grad_sync,"
        "timing_domain=metadata_only,metadata_only=True,status=completed,"
        "completion_observed_timestamp_ms=100.5,completion_source=work_future_callback,"
        "wait_cmd_uid=cmd-finalize,wait_start_timestamp_ms=100.4,wait_end_timestamp_ms=100.55,"
        "logical_stream_role=dp_comm,grad_dtype=torch.float32,data_parallel_world_size=2,"
        "duration=0.0,timestamp=100.5,sub_operations=[])"
    )
    (tmp_path / "rank0.txt").write_text(trace + "\n")
    mpu = SimpleNamespace(world_size=1, dp_size=1, pp_size=1, tp_size=1, ep_size=1)
    rank = SimpleNamespace(_get_pp_local_rank=lambda: 0)
    operation = simu_engine.process_mg_files(
        str(tmp_path), {0: rank}, MODE_PROFILE, {}, True, mpu, 1
    )[0].operations_list[0]

    assert operation.tensor_shape == [6]

    backend = _CaptureBackend()
    manager = _build_manager_for_unit_tests(backend)
    timeline = SimpleNamespace(wrank_id=0, stage_rank=SimpleNamespace(dp_groups=[0, 2]))
    manager.stages_timeline_process_dict = {0: timeline}
    manager._calculate_comm_duration([operation])

    assert backend.requests[-1].comm_group == (0, 2)
    assert backend.requests[-1].data_size_bytes == 24
    assert manager._get_comm_matching_operation_name_and_wrank_id(
        operation, "allreduce", "dp", timeline
    ) == ("dp_allreduce", [2], None)


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("recorded_group", [None, [0, 1, 2, 3, 4, 5, 6, 7]])
def test_optimizer_mp_allreduce_preserves_pipeline_and_tp_peers(optimized, recorded_group):
    backend = _CaptureBackend()
    manager = _build_manager_for_unit_tests(backend)
    manager.optimization_enabled = optimized
    manager.selected_ranks = {0, 1, 4, 5}
    timeline = SimpleNamespace(wrank_id=1,
        stage_rank=SimpleNamespace(mp_groups=[0, 1, 4, 5]))
    manager.stages_timeline_process_dict = {1: timeline}
    operation = Operation(name="mp_allreduce", op_kind="comm", group_kind="mp",
        wrank_id=1, mg_state=None, tensor_shape=[1], tensor_dtype="torch.float32")
    if recorded_group is not None:
        operation.trace_metadata["group_ranks"] = recorded_group
    expected = recorded_group if recorded_group is not None else [0, 1, 4, 5]
    peers = [rank for rank in expected if rank != 1 and (not optimized or rank in manager.selected_ranks)]
    assert manager._get_comm_operation_kind_and_parallel_dimension(operation) == ("allreduce", "mp")
    assert manager._get_comm_group_for_operation(operation) == expected
    assert manager._get_comm_matching_operation_name_and_wrank_id(
        operation, "allreduce", "mp", timeline) == ("mp_allreduce", peers, None)
    manager._calculate_comm_duration([operation])
    assert backend.requests[-1].comm_group == tuple(expected)
    assert backend.requests[-1].data_size_bytes == 4


@pytest.mark.parametrize("recorded_group", [None, [0, 1, 2, 3]])
def test_profile_parser_breaks_optimizer_scalar_comm_with_tp_one(tmp_path, monkeypatch, recorded_group):
    from src.core import simu_engine

    calls = []
    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time",
        lambda **kwargs: calls.append(kwargs) or 0.1)
    mp = SimpleNamespace(tp_size=1, pp_size=2, mp_size=2)
    rank = SimpleNamespace(mp_groups=[0, 2])
    subops = [f"trace_src_func=scalar,duration=0.0,timestamp={timestamp},"
              "input__shape=[1],input__dtype=torch.float32,group=mp,comm_func=allreduce"
              + (f",group_ranks={recorded_group}" if recorded_group is not None else "")
              for timestamp in (101.0, 102.0)]
    line = simu_engine.CMD_SUBOP_PARALLELISM.get("optimizer_step")
    assert line == ("mp",)
    (tmp_path / "rank0.txt").write_text(
        f"rank:0:optimizer_step(duration=3.0,timestamp=103.0,batch_id=0,sub_operations={subops!r})\n")
    parsed = simu_engine.process_mg_profile_files(str(tmp_path), mp, {0: rank})
    subops = parsed[0]["optimizer_step"]["sub_ops_list"]
    assert [op.name for op in subops] == ["sub_comp", "mp_allreduce", "sub_comp", "mp_allreduce", "sub_comp"]
    assert sum(op.duration for op in subops if op.op_kind == "comp") == 3.0
    expected = recorded_group if recorded_group is not None else [0, 2]
    assert len(calls) == 2 and all(call["comm_group"] == expected and call["data_size"] == 4 for call in calls)
    if recorded_group is not None:
        assert all(op.trace_metadata["group_ranks"] == expected for op in subops if op.op_kind == "comm")


@pytest.mark.parametrize("expert_group", [False, True])
def test_optimizer_scalar_timeline_waits_for_mp_arrivals_and_preserves_compute(tmp_path, monkeypatch, expert_group):
    from src.core import simu_engine

    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time", lambda **kwargs: 0.1)
    world = 4 if expert_group else 2
    ranks = {rank: SimpleNamespace(world_rank=rank, _get_pp_local_rank=lambda rank=rank: rank // (world // 2),
        mp_groups=[rank % 2, rank % 2 + 2] if expert_group else [0, 1],
        tp_groups=[rank], dp_groups=[rank]) for rank in range(world)}
    pp_groups = [[0, 2], [1, 3]] if expert_group else [[0, 1]]
    mpu = SimpleNamespace(world_size=world, pp_size=2, tp_size=1, mp_size=2, dp_size=1, exp_size=1, pp_groups=pp_groups)
    for rank in ranks:
        start = 100.0
        subops = [f"trace_src_func=scalar,duration=0.0,timestamp={start + offset},"
                  "input__shape=[1],input__dtype=torch.float32,group=mp,comm_func=allreduce"
                  + (f",group_ranks={group}" if expert_group else "")
                  for offset, group in zip((1.0 + rank, 2.0 + rank),
                      (ranks[rank].mp_groups, list(ranks)), strict=True)]
        (tmp_path / f"rank{rank}.txt").write_text(
            f"rank:{rank}:optimizer_step(duration={3.0 + rank},timestamp={103.0 + rank},"
            f"batch_id=0,mg_state=None,sub_operations={subops!r})\n")
    profiles = simu_engine.process_mg_profile_files(str(tmp_path), mpu, ranks)
    stages = []
    for rank in ranks:
        stage = simu_engine.Stage(rank, ranks[rank], rank, framework="megatron-lm")
        operation = Operation(name="optimizer_step", op_kind="comp", batch_id=0,
                              mg_state=None, wrank_id=rank)
        stage.operations_list, _ = simu_engine.add_sub_ops_according_to_profile_dict(
            profiles, operation, rank, simu_engine.MODE_SIMULATE, None)
        stages.append(stage)
    backend = _CaptureBackend()
    manager = TimelinesManager(dependency_relationship={"FirstStage": {}, "LastStage": {}},
        comm_matching_relationship={}, compelete_wranks_list=stages,
        running_mode=simu_engine.MODE_SIMULATE, mpu_info=mpu,
        global_waiting_pool={}, global_finished_operations={}, cc_backend=backend,
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)),
        optimization_enabled=False)
    manager.start_pop_operators()
    assert len(backend.requests) == (3 if expert_group else 2)
    if expert_group:
        assert {request.comm_group for request in backend.requests} == {(0, 2), (1, 3), (0, 1, 2, 3)}
    for rank, timeline in manager.stages_timeline_process_dict.items():
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        assert sum(op.duration for op in timeline.comp_timeline) == 3.0 + rank
        assert [op.name for op in timeline.comm_timeline] == ["mp_allreduce", "mp_allreduce"]
        if not expert_group:
            assert timeline.comm_timeline[0].finish_time == pytest.approx(5.25)
            assert timeline.comm_timeline[1].finish_time == pytest.approx(9.5)
            assert timeline.comp_timeline[-1].join_time == pytest.approx(9.5)
            assert timeline.comp_timeline[-1].finish_time == pytest.approx(10.5)
