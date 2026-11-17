"""Verify TP2/EP2 operand capture and input-only assembly at native call boundaries."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from parallel_collective_replay import (
    ParallelCollectiveCapture, capture_parallel_collectives, qualify_parallel_collectives,
)


def capture_pair(directory, kind, inputs, outputs, input_splits=None, output_splits=None, op="SUM"):
    for rank in range(2):
        capture = ParallelCollectiveCapture(directory, rank, 0)
        tensor = inputs[rank].clone()
        output = tensor if kind == "all_reduce" else torch.empty_like(outputs[rank])
        capture.collective(kind, tensor, output, [0, 1], lambda: output.copy_(outputs[rank]),
            op=op, input_splits=None if input_splits is None else input_splits[rank],
            output_splits=None if output_splits is None else output_splits[rank])
        capture.finish()


@pytest.mark.parametrize("kind", ["all_reduce", "all_gather", "reduce_scatter", "all_to_all"])
def test_input_only_assembly_matches_each_native_primitive(tmp_path, kind):
    inputs = [torch.arange(12, dtype=torch.float32).reshape(4, 3),
              torch.arange(12, 24, dtype=torch.float32).reshape(4, 3)]
    splits = None
    if kind == "all_reduce":
        outputs = [inputs[0] + inputs[1]] * 2
    elif kind == "all_gather":
        outputs = [torch.cat(inputs, dim=0)] * 2
    elif kind == "reduce_scatter":
        outputs = (inputs[0] + inputs[1]).chunk(2, dim=0)
    else:
        splits = [[1, 3], [2, 2]]
        outputs = [torch.cat([inputs[0][:1], inputs[1][:2]]),
                   torch.cat([inputs[0][1:], inputs[1][2:]])]
    capture_pair(tmp_path, kind, inputs, outputs, input_splits=splits, output_splits=[[1, 2], [3, 2]] if splits else None)
    report = qualify_parallel_collectives(tmp_path, range(2), 1)
    assert report["passed"] and report["collective_count"] == 2
    assert report["operation_counts"] == {kind: 2}


def test_bf16_max_and_sum_keep_original_input_before_in_place_native_mutation(tmp_path):
    inputs = [torch.tensor([[2.0, -1.0]], dtype=torch.bfloat16),
              torch.tensor([[7.0, 4.0]], dtype=torch.bfloat16)]
    for op, output in [("SUM", inputs[0] + inputs[1]), ("MAX", torch.maximum(*inputs))]:
        directory = tmp_path / op
        capture_pair(directory, "all_reduce", inputs, [output] * 2, op=op)
        assert qualify_parallel_collectives(directory, range(2), 1)["passed"]
        assert torch.equal(torch.load(directory / "rank0/step0/collective0.pt", weights_only=True)["input"], inputs[0])


def test_corrupted_native_output_cannot_make_assembly_pass(tmp_path):
    inputs = [torch.ones(4, 3), torch.full((4, 3), 2.0)]
    capture_pair(tmp_path, "reduce_scatter", inputs, [torch.zeros(2, 3)] * 2)
    report = qualify_parallel_collectives(tmp_path, range(2), 1)
    assert not report["passed"]
    assert all(not row["input_only_output_exact"] for row in report["checks"])


def test_public_hook_waits_for_async_result_and_restores_original_calls(tmp_path):
    group = object()
    other = object()
    capture = ParallelCollectiveCapture(tmp_path, 0, 0)
    tensor = torch.ones(2, 3)
    handle = SimpleNamespace(wait=Mock(side_effect=lambda: tensor.add_(2)))
    native = SimpleNamespace(ReduceOp=SimpleNamespace(SUM="SUM"),
        get_process_group_ranks=lambda value: [0, 1], **{name: Mock(return_value=handle) for name in (
            "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "reduce_scatter", "all_to_all_single")})
    original = native.all_reduce
    with capture_parallel_collectives(native, lambda: capture, lambda: (group,)):
        assert native.all_reduce(tensor, group=group, async_op=True) is handle
        assert len(capture.records) == 1 and handle.wait.call_count == 1
        native.all_reduce(tensor, group=other)
        assert len(capture.records) == 1
    assert native.all_reduce is original
    payload = torch.load(tmp_path / "rank0/step0/collective0.pt", weights_only=True)
    assert torch.equal(payload["input"], torch.ones(2, 3))
    assert torch.equal(payload["output"], torch.full((2, 3), 3.0))
    assert original.call_count == 2


def test_group_boundary_order_is_independent_of_other_group_calls(tmp_path):
    captures = {rank: ParallelCollectiveCapture(tmp_path, rank, 0) for rank in range(4)}
    groups = [[0, 1], [0, 2], [2, 3], [1, 3]]
    for members in groups:
        for rank in members:
            tensor = torch.full((2, 3), float(rank))
            expected = torch.full((2, 3), float(sum(members)))
            captures[rank].collective("all_reduce", tensor, tensor, members, lambda: tensor.copy_(expected))
    for capture in captures.values():
        capture.finish()
    result = qualify_parallel_collectives(tmp_path, range(4), 1)
    assert result["passed"] and result["collective_count"] == 8


def test_capture_refuses_to_overwrite_existing_native_evidence(tmp_path):
    value = torch.ones(2)
    capture = ParallelCollectiveCapture(tmp_path, 0, 0)
    capture.collective("all_reduce", value, value, [0, 1], lambda: None)
    with pytest.raises(FileExistsError):
        ParallelCollectiveCapture(tmp_path, 0, 0).collective("all_reduce", value, value, [0, 1], lambda: None)


def test_private_gather_and_scatter_aliases_reach_the_public_hook(monkeypatch, tmp_path):
    group = object()
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda candidate: [0, 1])
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", lambda output, input, group, async_op:
        output.copy_(torch.cat([input, input + 10])))
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", lambda output, input, op, group, async_op:
        output.copy_(input.chunk(2)[0] * 2))
    capture = ParallelCollectiveCapture(tmp_path, 0, 0)
    with capture_parallel_collectives(torch.distributed, lambda: capture, lambda: (group,)):
        torch.distributed._all_gather_base(torch.empty(4, 3), torch.ones(2, 3), group=group)
        torch.distributed._reduce_scatter_base(torch.empty(2, 3), torch.ones(4, 3), group=group)
    assert [row["kind"] for row in capture.records] == ["all_gather", "reduce_scatter"]


def test_variable_list_reduce_scatter_records_original_split_sizes(monkeypatch, tmp_path):
    group = object()
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda candidate: [0, 1])
    monkeypatch.setattr(torch.distributed, "reduce_scatter", lambda output, inputs, op, group, async_op:
                        output.copy_(inputs[0] * 2))
    capture = ParallelCollectiveCapture(tmp_path, 0, 0)
    inputs = [torch.ones(2, 3), torch.full((3, 3), 2.0)]
    output = torch.empty_like(inputs[0])
    with capture_parallel_collectives(torch.distributed, lambda: capture, lambda: (group,)):
        torch.distributed.reduce_scatter(output, inputs, group=group)
    record = capture.records[0]
    assert record["input_splits"] == [2, 3]
    payload = torch.load(record["path"], weights_only=True)
    assert torch.equal(payload["input"], torch.cat(inputs))
    assert torch.equal(payload["output"], inputs[0] * 2)


def gloo_capture_rank(rank, rendezvous, directory):
    distributed = torch.distributed
    distributed.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    group = distributed.group.WORLD
    capture = ParallelCollectiveCapture(directory, rank, 0)
    try:
        with capture_parallel_collectives(distributed, lambda: capture, lambda: (group,)):
            value = torch.full((4, 3), float(rank + 1))
            distributed.all_reduce(value, group=group, async_op=True).wait()
            assert torch.equal(value, torch.full((4, 3), 3.0))
            source = torch.full((2, 3), float(rank + 1))
            gathered = [torch.empty_like(source) for _ in range(2)]
            distributed.all_gather(gathered, source, group=group)
            inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3) + rank * 12
            output = torch.empty_like(inputs)
            distributed.all_to_all_single(output, inputs, group=group)
        capture.finish()
    finally:
        distributed.destroy_process_group()


def test_actual_gloo_collectives_preserve_results_and_qualify_all_sends(tmp_path):
    torch.multiprocessing.spawn(gloo_capture_rank,
        args=(str(tmp_path / "rendezvous"), str(tmp_path / "operands")), nprocs=2, join=True)
    result = qualify_parallel_collectives(tmp_path / "operands", range(2), 1)
    assert result["passed"] and result["collective_count"] == 6
    assert result["operation_counts"] == {"all_reduce": 2, "all_gather": 2, "all_to_all": 2}
