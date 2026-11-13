"""Retain local TP finalization work on both sides of its predicted collective."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src.core.simu_engine as engine_module
from src.core.simu_engine import MODE_PROFILE, MODE_SIMULATE, Operation, SimulatorEngine, Stage, TimelinesManager


def parsed_finalization(tmp_path, monkeypatch):
    directory = tmp_path / "profile"
    directory.mkdir()
    for rank in (0, 1):
        subop = "trace_src_func=reduce_wrapper,duration=0.0,timestamp=97.0,input__shape=[4096],input__dtype=torch.float32,func_name=_allreduce_layernorm_grads,group=tp,comm_func=allreduce"
        line = f"rank:{rank}:tp_allreduce(batch_id=0,mg_state=finalize,duration=5.0,timestamp=100.0,group_kind=None,input__shape=[4096],input__dtype=torch.float32,cmd_uid=tp-finalize-{rank},sub_operations={[subop]!r})"
        (directory / ("rank" + str(rank) + ".txt")).write_text(line + "\n")
    ranks = {rank: SimpleNamespace(world_rank=rank, _get_pp_local_rank=lambda: 0,
        tp_groups=[0, 1], dp_groups=[rank]) for rank in (0, 1)}
    mpu = SimpleNamespace(world_size=2, pp_size=1, tp_size=2, dp_size=1, exp_size=1, ep_size=1)
    monkeypatch.setattr(engine_module, "get_comm_op_exc_time", lambda **kwargs: 3.25)
    profiles = engine_module.process_mg_profile_files(str(directory), mpu, ranks)
    traces = engine_module.process_mg_files(str(directory), ranks, MODE_PROFILE, profiles, True, mpu, 2)
    return profiles, traces, ranks, mpu


def test_tp_finalization_profile_preserves_both_compute_segments(tmp_path, monkeypatch):
    profiles, traces, _, _ = parsed_finalization(tmp_path, monkeypatch)
    for rank in (0, 1):
        children = profiles[rank]["tp_allreduce"]["sub_ops_list"]
        assert [child.op_kind for child in children] == ["comp", "comm", "comp"]
        assert [child.duration for child in children] == pytest.approx([2.0, 3.25, 3.0])
        assert traces[rank].operations_list[0].duration == 0.0
        assert traces[rank].operations_list[0].op_kind == "comp"
        trace_children = traces[rank].operations_list[1:]
        assert [child.op_kind for child in trace_children] == ["comp", "comm", "comp"]
        assert [child.duration for child in trace_children] == pytest.approx([2.0, 0.0, 3.0])


def test_tp_finalization_actual_timeline_places_copy_after_predicted_collective(tmp_path, monkeypatch):
    profiles, traces, ranks, mpu = parsed_finalization(tmp_path, monkeypatch)
    schedule = Stage(0, ranks[0], 0, framework="megatron-lm")
    schedule.operations_list = [Operation(name="tp_allreduce", duration=None, batch_id=0,
        mg_state="finalize", op_kind="comm", group_kind="tp", tensor_shape=[4096], tensor_dtype="torch.float32")]
    engine = SimulatorEngine.__new__(SimulatorEngine)
    engine.running_mode = MODE_SIMULATE
    engine.optimization_enabled = False
    engine.moe_rank_selection = "all"
    engine.mpu = mpu
    engine.simulator_config = SimpleNamespace(slowdown=SimpleNamespace(enabled=False))
    complete, _ = engine._init_3d_parallel_all_ranks({0: schedule}, ranks, traces, profiles)
    for stage in complete:
        assert [operation.op_kind for operation in stage.operations_list] == ["comp", "comm", "comp"]
        assert [operation.duration for operation in stage.operations_list] == pytest.approx([2.0, 3.25, 3.0])

    class Backend:
        def predict(self, request):
            return 3.25

    timelines = TimelinesManager(dependency_relationship={"SingleStage": {}}, comm_matching_relationship={},
        compelete_wranks_list=complete, running_mode=MODE_SIMULATE,
        mpu_info=SimpleNamespace(world_size=2, pp_size=1), global_waiting_pool={},
        global_finished_operations={}, cc_backend=Backend(),
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)), optimization_enabled=False)
    for _ in range(3):
        for timeline in timelines.stages_timeline_process_dict.values():
            timelines._add_operation_to_timeline(timeline, timeline.waiting_queue.popleft())
    for timeline in timelines.stages_timeline_process_dict.values():
        assert [operation.duration for operation in timeline.comp_timeline] == pytest.approx([2., 3.])
        assert timeline.comm_timeline[0].join_time == pytest.approx(2.)
        assert timeline.comm_timeline[0].finish_time == pytest.approx(5.25)
        assert timeline.comp_timeline[-1].join_time == pytest.approx(5.25)
        assert timeline.comp_timeline[-1].finish_time == pytest.approx(8.25)
