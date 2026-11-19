"""Price broadcasts only from the exact measured analytical configuration."""

import json
import math
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))

from src.core.comm_sim import nccl_comm


@pytest.fixture(autouse=True)
def isolated_communication_state(monkeypatch):
    monkeypatch.setattr(nccl_comm, "GPUS_PER_MACHINE", 8)
    monkeypatch.setattr(nccl_comm, "_comm_time_cache", {})


@pytest.fixture
def measured_broadcasts():
    evidence_path = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tp_broadcast_business_20261119ds.json"
    evidence = json.loads(evidence_path.read_text())
    return {int(key.rsplit("|", 1)[1]): duration_ms
            for key, duration_ms in evidence["profile_table"].items()}


@pytest.mark.parametrize("data_size", [1024, 2048, 65536])
def test_tp2_broadcast_uses_exact_measured_value(data_size, measured_broadcasts):
    measured_ms = measured_broadcasts[data_size]
    assert nccl_comm.NCCL_COMM_DB[nccl_comm.INTRA_COMM]["broadcast"][2][data_size] == measured_ms * 1000
    assert nccl_comm.get_across_comm_type_and_comm_func([0, 1], "broadcast") == (nccl_comm.INTRA_COMM, "broadcast")
    assert nccl_comm.get_comm_op_exc_time([0, 1], data_size, "broadcast") == round(measured_ms, 2)
    assert nccl_comm.get_comm_op_exc_time([1, 0], data_size, "broadcast") == round(measured_ms, 2)


def test_broadcast_interpolates_measured_sizes(measured_broadcasts):
    data_size = 8192
    fraction = math.log(data_size / 2048) / math.log(65536 / 2048)
    expected_ms = math.exp(math.log(measured_broadcasts[2048]) + fraction *
                           math.log(measured_broadcasts[65536] / measured_broadcasts[2048]))
    timings = nccl_comm.NCCL_COMM_DB[nccl_comm.INTRA_COMM]["broadcast"][2]
    assert nccl_comm._enhanced_interpolation(data_size, timings) == pytest.approx(expected_ms * 1000)
    assert nccl_comm.get_comm_op_exc_time([0, 1], data_size, "broadcast") == round(expected_ms, 2)


def test_singleton_broadcast_follows_singleton_collective_rule():
    # TP1 get_batch records singleton-group broadcasts (Dense, Qwen expert replicas).
    assert nccl_comm.get_comm_op_exc_time([3], 65536, "broadcast") == \
        nccl_comm.get_comm_op_exc_time([3], 65536, "allreduce")


@pytest.mark.parametrize("members", [[], [0, 1, 2], [0, 1, 2, 3], list(range(8))])
def test_unmeasured_broadcast_group_size_fails(members):
    with pytest.raises(ValueError, match=f"No measured broadcast profile for {nccl_comm.INTRA_COMM}, group size {len(members)}"):
        nccl_comm.get_comm_op_exc_time(members, 2048, "broadcast")
    assert not nccl_comm._comm_time_cache


@pytest.mark.parametrize("members", [[0, 8], [7, 8], list(range(16))])
def test_cross_node_broadcast_without_measurement_fails(members):
    with pytest.raises(ValueError, match=f"No measured broadcast profile for {nccl_comm.MIXED_COMM}, group size {len(members)}"):
        nccl_comm.get_comm_op_exc_time(members, 2048, "broadcast")
    assert not nccl_comm._comm_time_cache


@pytest.mark.parametrize("communication_type,group_size", [
    (nccl_comm.INTRA_COMM, 4), (nccl_comm.INTER_COMM, 2), (nccl_comm.MIXED_COMM, 2),
])
def test_broadcast_configuration_never_adapts(communication_type, group_size):
    with pytest.raises(ValueError, match="broadcast requires an exact measured configuration"):
        nccl_comm._find_best_matching_config(group_size, communication_type, "broadcast")


@pytest.mark.parametrize("members,data_size,operation,expected_ms", [
    ([0, 1], 1024, "allreduce", 0.01),
    ([0, 1, 2, 3], 1048576, "allreduce", 0.08),
    ([0, 1], 2048, "send_recv", 0.10),
    ([0, 1, 2, 3], 1048576, "reduce_scatter", 0.04),
    ([0, 8], 1048576, "allreduce", 0.06),
    ([0, 8], 2048, "send_recv", 0.10),
    ([0, 8], 1048576, "reduce_scatter", 0.03),
])
def test_existing_collective_predictions_are_unchanged(members, data_size, operation, expected_ms):
    assert nccl_comm.get_comm_op_exc_time(members, data_size, operation) == expected_ms
