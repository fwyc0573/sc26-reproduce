"""Verify strict local sends, independent peer assembly and complete consumption."""

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
from parallel_collective_replay import ParallelCollectiveCapture, qualify_parallel_collectives
from qwen_parallel_replay import ParallelCollectiveReplay
from tests.unit_tests.profiler.test_parallel_collective_capture import gloo_capture_rank


def qualified_inputs(directory):
    sends = {
        "all_reduce": [torch.tensor([1.0, 3.0]), torch.tensor([2.0, 4.0])],
        "all_gather": [torch.tensor([[1.0, 3.0]]), torch.tensor([[2.0, 4.0]])],
        "reduce_scatter": [torch.tensor([[1.0], [3.0]]), torch.tensor([[2.0], [4.0]])],
        "all_to_all": [torch.tensor([[1.0], [2.0], [3.0]]), torch.tensor([[4.0], [5.0], [6.0]])],
    }
    outputs = {
        "all_reduce": [torch.tensor([3.0, 7.0]), torch.tensor([3.0, 7.0])],
        "all_gather": [torch.tensor([[1.0, 3.0], [2.0, 4.0]])] * 2,
        "reduce_scatter": [torch.tensor([[3.0]]), torch.tensor([[7.0]])],
        "all_to_all": [torch.tensor([[1.0], [4.0], [5.0]]), torch.tensor([[2.0], [3.0], [6.0]])],
    }
    splits = [[1, 2], [2, 1]]
    for rank in (0, 1):
        capture = ParallelCollectiveCapture(directory, rank, 0)
        for kind in sends:
            output = outputs[kind][rank].clone()
            capture.collective(kind, sends[kind][rank], output, [0, 1], lambda: None,
                **({"input_splits": splits[rank], "output_splits": splits[rank]} if kind == "all_to_all" else {}))
        capture.finish()
    return write_readiness(directory, [0, 1]), sends, outputs, splits


def write_readiness(directory, ranks):
    ready = qualify_parallel_collectives(directory, ranks, 1)
    work = directory / "native_work.json"
    work.write_text('{"execution_completed": true}\n')
    ready.update(execution_completed=True, native_directory=str(directory), native_work_report=str(work),
        native_work_sha256=hashlib.sha256(work.read_bytes()).hexdigest(), source_sha256={name:
        hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest()
        for name in ("qualify_qwen_parallel_inputs.py", "parallel_collective_replay.py")})
    path = directory / "READY.json"
    path.write_text(json.dumps(ready))
    return path


@pytest.mark.parametrize("rank", [0, 1])
def test_reconstructs_all_primitives_without_using_saved_results(tmp_path, rank):
    readiness, sends, outputs, splits = qualified_inputs(tmp_path)
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, readiness)
    original_load = torch.load
    def load_sends_only(*args, **kwargs):
        value = original_load(*args, **kwargs)
        value.pop("output")
        return value
    with patch.object(torch, "load", side_effect=load_sends_only):
        for kind in sends:
            details = {"input_splits": splits[rank], "output_splits": splits[rank]} if kind == "all_to_all" else {}
            output = replay.reconstruct(kind, sends[kind][rank], [0, 1], **details)
            assert torch.equal(output, outputs[kind][rank])
    assert len(replay.finish()) == 4
    with pytest.raises(ValueError, match="unqualified or repeated"):
        replay.reconstruct("all_reduce", sends["all_reduce"][rank], [0, 1])


@pytest.mark.parametrize("change", ["value", "dtype", "shape", "kind", "op", "group"])
def test_rejects_a_changed_local_send_or_boundary(tmp_path, change):
    readiness, sends, _, _ = qualified_inputs(tmp_path)
    replay = ParallelCollectiveReplay(tmp_path, 0, 0, readiness)
    input_ = sends["all_reduce"][0]
    if change == "value":
        input_ = input_ + 1
    elif change == "dtype":
        input_ = input_.double()
    elif change == "shape":
        input_ = input_.unsqueeze(0)
    with pytest.raises(ValueError):
        replay.reconstruct("all_gather" if change == "kind" else "all_reduce", input_,
            [1, 0] if change == "group" else [0, 1], op="MAX" if change == "op" else "SUM")
    assert not replay.results
    with pytest.raises(ValueError, match="did not consume every"):
        replay.finish()


def test_refuses_unqualified_or_changed_native_inputs(tmp_path):
    readiness, sends, _, _ = qualified_inputs(tmp_path)
    ready = json.loads(readiness.read_text())
    ready["checks"].pop()
    readiness.write_text(json.dumps(ready))
    with pytest.raises(ValueError, match="does not cover every"):
        ParallelCollectiveReplay(tmp_path, 0, 0, readiness)
    readiness, sends, _, _ = qualified_inputs(tmp_path / "fresh")
    replay = ParallelCollectiveReplay(tmp_path / "fresh", 0, 0, readiness)
    path = tmp_path / "fresh/rank1/step0/collective0.pt"
    path.touch()
    with pytest.raises(ValueError, match="file changed"):
        replay.reconstruct("all_reduce", sends["all_reduce"][0], [0, 1])


def test_rejects_all_to_all_split_changes(tmp_path):
    readiness, sends, _, splits = qualified_inputs(tmp_path)
    replay = ParallelCollectiveReplay(tmp_path, 0, 0, readiness)
    for kind in list(sends)[:3]:
        replay.reconstruct(kind, sends[kind][0], [0, 1])
    with pytest.raises(ValueError, match="splits differ"):
        replay.reconstruct("all_to_all", sends["all_to_all"][0], [0, 1],
            input_splits=[2, 1], output_splits=splits[0])


@pytest.mark.parametrize("kind", ["all_gather", "reduce_scatter"])
def test_unequal_expert_tensor_parallel_splits(tmp_path, kind):
    splits = [1, 3]
    if kind == "all_gather":
        sends = [torch.tensor([[2.0, 3.0]]), torch.arange(6, dtype=torch.float32).reshape(3, 2)]
        outputs = [torch.cat(sends)] * 2
    else:
        sends = [torch.arange(8, dtype=torch.float32).reshape(4, 2),
            torch.arange(8, 16, dtype=torch.float32).reshape(4, 2)]
        outputs = (sends[0] + sends[1]).split(splits)
    for rank in range(2):
        capture = ParallelCollectiveCapture(tmp_path, rank, 0)
        capture.collective(kind, sends[rank], outputs[rank], [0, 1], lambda: None,
            input_splits=splits if kind == "reduce_scatter" else None)
        capture.finish()
    readiness = write_readiness(tmp_path, [0, 1])
    for rank in range(2):
        replay = ParallelCollectiveReplay(tmp_path, rank, 0, readiness)
        details = {"input_splits" if kind == "reduce_scatter" else "output_splits": splits}
        actual = replay.reconstruct(kind, sends[rank], [0, 1], **details)
        assert torch.equal(actual, outputs[rank])
        assert len(replay.finish()) == 1
        replay = ParallelCollectiveReplay(tmp_path, rank, 0, readiness)
        with pytest.raises(ValueError, match="splits differ"):
            replay.reconstruct(kind, sends[rank], [0, 1], **{next(iter(details)): [2, 2]})


def test_joint_four_member_routing_count_gather(tmp_path):
    sends = [torch.arange(32, dtype=torch.int64) + rank for rank in range(4)]
    expected = torch.cat(sends)
    for rank in range(4):
        capture = ParallelCollectiveCapture(tmp_path, rank, 0)
        capture.collective("all_gather", sends[rank], expected, list(range(4)), lambda: None)
        capture.finish()
    readiness = write_readiness(tmp_path, list(range(4)))
    for rank in range(4):
        replay = ParallelCollectiveReplay(tmp_path, rank, 0, readiness)
        actual = replay.reconstruct("all_gather", sends[rank], list(range(4)), output_splits=[32] * 4)
        assert torch.equal(actual, expected)
        assert len(replay.finish()) == 1



def test_group_order_allows_independent_groups_to_run_in_a_different_order(tmp_path):
    captures = {rank: ParallelCollectiveCapture(tmp_path, rank, 0) for rank in range(4)}
    groups = [[0, 1], [0, 2], [2, 3], [1, 3]]
    for members in groups:
        for rank in members:
            capture = captures[rank]
            local = torch.full((2,), float(rank))
            result = torch.full((2,), float(sum(members)))
            capture.collective("all_reduce", local, result, members, lambda: None)
    for capture in captures.values():
        capture.finish()
    readiness = write_readiness(tmp_path, list(range(4)))
    replay = ParallelCollectiveReplay(tmp_path, 0, 0, readiness)
    for members in ([0, 2], [0, 1]):
        result = replay.reconstruct("all_reduce", torch.zeros(2), members)
        assert torch.equal(result, torch.full((2,), float(sum(members))))
    assert len(replay.finish()) == 2


def test_actual_gloo_sends_reconstruct_with_current_local_inputs(tmp_path):
    directory = tmp_path / "operands"
    torch.multiprocessing.spawn(gloo_capture_rank,
        args=(str(tmp_path / "rendezvous"), str(directory)), nprocs=2, join=True)
    readiness = write_readiness(directory, [0, 1])
    for rank in (0, 1):
        replay = ParallelCollectiveReplay(directory, rank, 0, readiness)
        reduced = replay.reconstruct("all_reduce", torch.full((4, 3), float(rank + 1)), [0, 1])
        assert torch.equal(reduced, torch.full((4, 3), 3.0))
        gathered = replay.reconstruct("all_gather", torch.full((2, 3), float(rank + 1)), [0, 1])
        assert torch.equal(gathered, torch.cat([torch.ones(2, 3), torch.full((2, 3), 2.0)]))
        inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3) + rank * 12
        received = replay.reconstruct("all_to_all", inputs, [0, 1])
        expected = torch.cat([torch.arange(rank * 6, rank * 6 + 6).reshape(2, 3),
            torch.arange(12 + rank * 6, 18 + rank * 6).reshape(2, 3)]).float()
        assert torch.equal(received, expected)
        assert len(replay.finish()) == 3
