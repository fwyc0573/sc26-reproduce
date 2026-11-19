"""Preserve batch preparation around TP broadcast and satisfy forward dependencies."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core import simu_engine as engine_module


def test_batch_broadcast_preserves_compute_and_waits_for_every_participant(tmp_path, monkeypatch):
    predictions = []
    monkeypatch.setattr(engine_module, "get_comm_op_exc_time",
        lambda **kwargs: predictions.append(kwargs) or 2.5)
    ranks = {rank: SimpleNamespace(world_rank=rank, _get_pp_local_rank=lambda: 0,
        tp_groups=[0, 1], dp_groups=[rank]) for rank in (0, 1)}
    mpu = SimpleNamespace(world_size=2, pp_size=1, tp_size=2, dp_size=1, exp_size=1)
    for rank in ranks:
        subop = (f"trace_src_func=broadcast,duration=0.0,timestamp={102.0 + rank},"
                 "input__shape=[2],input__dtype=torch.int64,group=tp,comm_func=broadcast,"
                 "group_ranks=[0, 1],source_rank=0")
        (tmp_path / f"rank{rank}.txt").write_text(
            f"rank:{rank}:get_batch(duration={5.0 + rank},timestamp={105.0 + rank},"
            f"batch_id=0,mg_state=steady,sub_operations={[subop]!r})\n")
    profiles = engine_module.process_mg_profile_files(str(tmp_path), mpu, ranks)
    assert len(predictions) == 2
    assert all(row == {"comm_group": [0, 1], "data_size": 16, "comm_func": "broadcast"}
               for row in predictions)
    stages = []
    for rank in ranks:
        operation = engine_module.Operation(name="get_batch", op_kind="comp", batch_id=0,
            mg_state="steady", wrank_id=rank)
        stage = engine_module.Stage(rank, ranks[rank], rank, framework="megatron-lm")
        stage.operations_list, _ = engine_module.add_sub_ops_according_to_profile_dict(
            profiles, operation, rank, engine_module.MODE_SIMULATE, None)
        stage.operations_list.append(engine_module.Operation(name="forward_step", duration=1.0,
            op_kind="comp", batch_id=0, mg_state="steady", wrank_id=rank))
        stages.append(stage)
    requests = []
    manager = engine_module.TimelinesManager(
        dependency_relationship={"SingleStage": {"forward_step": ["get_batch", 0]}},
        comm_matching_relationship={}, compelete_wranks_list=stages,
        running_mode=engine_module.MODE_SIMULATE, mpu_info=mpu,
        global_waiting_pool={}, global_finished_operations={},
        cc_backend=SimpleNamespace(predict=lambda request: requests.append(request) or 2.5),
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)),
        optimization_enabled=False)
    manager.start_pop_operators()
    assert len(requests) == 1
    assert requests[0].comm_group == (0, 1) and requests[0].data_size_bytes == 16
    assert requests[0].metadata["source_rank"] == 0
    for rank, timeline in manager.stages_timeline_process_dict.items():
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        assert sum(op.duration for op in timeline.comp_timeline) == pytest.approx(6.0 + rank)
        assert len(timeline.comm_timeline) == 1
        broadcast = timeline.comm_timeline[0]
        assert broadcast.name == "tp_broadcast"
        assert broadcast.join_time == pytest.approx(2.0 + rank)
        assert broadcast.waiting_time == pytest.approx(1.0 - rank)
        assert broadcast.finish_time == pytest.approx(5.5)
        assert timeline.comp_timeline[-1].name == "forward_step"
        assert timeline.comp_timeline[-1].join_time == pytest.approx(8.5)
        assert timeline.comp_timeline[-1].finish_time == pytest.approx(9.5)
