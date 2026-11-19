"""Replay native 1F1B batch preparation without consuming it as fused P2P."""

from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core import simu_engine as engine_module


def native_pipeline_operations(rank, pipeline_stages, microbatches):
    operations = []
    durations = {"get_batch": 2.0, "forward_step": 3.0, "loss_func": 1.0,
                 "backward_step": 4.0, "optimizer_step": 5.0}

    def append(name, batch, state):
        if (name in ("recv_forward", "send_backward") and rank == 0
                or name in ("send_forward", "recv_backward") and rank == pipeline_stages - 1):
            return
        communication = name not in durations
        operations.append(engine_module.Operation(name=name, batch_id=batch,
            mg_state=state, wrank_id=rank, op_kind="comm" if communication else "comp",
            duration=0.0 if communication else durations[name],
            group_kind="pp" if communication else None,
            tensor_shape=[2, 1, 4] if communication else None,
            tensor_dtype="torch.float32" if communication else None))

    def forward(batch, state):
        append("get_batch", batch, state)
        append("forward_step", batch, state)
        if rank == pipeline_stages - 1:
            append("loss_func", batch, state)

    warmup = min(pipeline_stages - rank - 1, microbatches)
    remaining = microbatches - warmup
    for batch in range(warmup):
        append("recv_forward", batch, "warmup")
        forward(batch, "warmup")
        append("send_forward", batch, "warmup")
    if remaining:
        append("recv_forward", warmup, "steady")
    for batch in range(remaining):
        forward(warmup + batch, "steady")
        append("send_forward", warmup + batch, "steady")
        append("recv_backward", batch, "steady")
        append("backward_step", batch, "steady")
        append("send_backward", batch, "steady")
        if batch < remaining - 1:
            append("recv_forward", warmup + batch + 1, "steady")
    for batch in range(remaining, microbatches):
        append("recv_backward", batch, "cooldown")
        append("backward_step", batch, "cooldown")
        append("send_backward", batch, "cooldown")
    append("optimizer_step", 0, "finalize")
    return operations


@pytest.mark.parametrize("pipeline_stages", [2, 3], ids=["last-stage", "middle-stage"])
def test_native_pipeline_get_batch_preserves_order_and_p2p_partners(pipeline_stages):
    microbatches = 4
    stages = []
    for rank in range(pipeline_stages):
        rank_info = SimpleNamespace(world_rank=rank, pp_groups=list(range(pipeline_stages)),
            tp_groups=[rank], dp_groups=[rank], _get_pp_local_rank=lambda rank=rank: rank,
            _get_pp_next_world_rank=lambda rank=rank: rank + 1,
            _get_pp_previous_world_rank=lambda rank=rank: rank - 1)
        stage = engine_module.Stage(rank, rank_info, rank, framework="megatron-lm")
        stage.operations_list = native_pipeline_operations(rank, pipeline_stages, microbatches)
        stages.append(stage)
    mpu = SimpleNamespace(world_size=pipeline_stages, pp_size=pipeline_stages, tp_size=1,
        dp_size=1, ep_size=1, exp_size=1, pep_size=1, pp_groups=[list(range(pipeline_stages))])
    engine = engine_module.SimulatorEngine.__new__(engine_module.SimulatorEngine)
    engine.mpu = mpu
    requests = []
    manager = engine_module.TimelinesManager(
        dependency_relationship=engine._get_dependency_relationship("megatron-lm", "1F1B-none_interleaved"),
        comm_matching_relationship=engine._get_comm_matching_relationship("megatron-lm", "1F1B-none_interleaved"),
        compelete_wranks_list=stages, running_mode=engine_module.MODE_SIMULATE, mpu_info=mpu,
        global_waiting_pool={}, global_finished_operations={}, optimization_enabled=False,
        cc_backend=SimpleNamespace(predict=lambda request: requests.append(request) or 0.5),
        simulator_config=SimpleNamespace(slowdown=SimpleNamespace(enabled=False)))
    matches = []
    predict = manager._calculate_comm_duration

    def record_matches(operations):
        matches.append(list(operations))
        predict(operations)

    manager._calculate_comm_duration = record_matches
    manager.start_pop_operators()
    assert not manager.global_waiting_pool
    for stage in stages:
        timeline = manager.stages_timeline_process_dict[stage.wrank_id]
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        identity = lambda operation: (operation.name, operation.batch_id, operation.mg_state)
        assert list(map(identity, timeline.final_merge_timeline)) == list(map(identity, stage.operations_list))
        counts = Counter(operation.name for operation in timeline.comp_timeline)
        assert counts["get_batch"] == counts["forward_step"] == counts["backward_step"] == microbatches
        assert counts["optimizer_step"] == 1
        assert counts["loss_func"] == (microbatches if stage.wrank_id == pipeline_stages - 1 else 0)
        assert sum(operation.duration for operation in timeline.comp_timeline
                   if operation.name == "get_batch") == 2.0 * microbatches
        for batch in range(microbatches):
            batch_operation = next(operation for operation in timeline.comp_timeline
                                   if operation.name == "get_batch" and operation.batch_id == batch)
            forward = next(operation for operation in timeline.comp_timeline
                           if operation.name == "forward_step" and operation.batch_id == batch)
            assert forward.join_time >= batch_operation.finish_time
            if stage.wrank_id:
                receive = next(operation for operation in timeline.comm_timeline
                               if operation.name == "recv_forward" and operation.batch_id == batch)
                assert batch_operation.join_time >= receive.finish_time
    for operations, request in zip(matches, requests, strict=True):
        assert len(operations) in (2, 4)
        assert request.metadata["p2p_direction"] == ("bidir" if len(operations) == 4
                                                    else "0->1" if operations[0].name.startswith("send") else "1->0")
        for operation in operations:
            partner_name, offset = manager.comm_matching_relationship[operation.name]
            partners = [partner for partner in operations if partner.name == partner_name
                        and partner.wrank_id == operation.wrank_id + offset
                        and partner.batch_id == operation.batch_id]
            assert len(partners) == 1
            assert partners[0].finish_time == pytest.approx(operation.finish_time)
