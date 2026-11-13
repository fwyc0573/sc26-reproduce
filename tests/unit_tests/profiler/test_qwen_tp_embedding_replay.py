"""Exercise the actual embedding mask and strict TP peer replay on CPU tensors."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay


def embedding_forward(reduce):
    path = ROOT / "megatron/core/tensor_parallel/layers.py"
    tree = ast.parse(path.read_text())
    embedding = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                     and node.name == "VocabParallelEmbedding")
    forward = next(node for node in embedding.body if isinstance(node, ast.FunctionDef)
                   and node.name == "forward")
    namespace = {"torch": torch, "reduce_from_tensor_model_parallel_region": reduce}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["forward"]


def shard(weight, rank):
    count = weight.size(0) // 2
    return SimpleNamespace(tensor_model_parallel_size=2, vocab_start_index=rank * count,
                           vocab_end_index=(rank + 1) * count, weight=weight[rank * count:(rank + 1) * count])


@pytest.mark.parametrize("token_ids", [[0, 1, 2], [3, 4, 5], [5, 6, 7]])
def test_actual_embedding_forward_preserves_local_work_and_adds_only_the_peer(tmp_path, token_ids):
    weight = torch.arange(1, 33, dtype=torch.bfloat16).reshape(8, 4)
    tokens = torch.tensor([token_ids])
    expected = weight[tokens]
    local = [embedding_forward(lambda value: value)(shard(weight, rank), tokens) for rank in range(2)]
    assert torch.equal(local[0] + local[1], expected)
    for rank in range(2):
        capture = DenseReductionCapture(tmp_path, rank, 0)
        value = local[rank].clone()
        capture.all_reduce(value, "SUM", [0, 1], lambda: value.copy_(expected))
        capture.finish()
    for rank in range(2):
        replay = DenseReductionReplay(tmp_path, rank, 0)

        def reduce(value):
            replay.all_reduce(value, "SUM", [0, 1])
            return value

        actual = embedding_forward(reduce)(shard(weight, rank), tokens)
        assert torch.equal(actual, expected)
        assert replay.finish() == [{"ordinal": 0, "op": "SUM", "members": [0, 1],
                                   "local_input_exact": True, "output_exact": True}]
    if max(token_ids) < 4:
        assert torch.equal(local[1], torch.zeros_like(expected))
        assert not torch.equal(local[1], expected)
    if min(token_ids) < 4 <= max(token_ids):
        assert all(not torch.equal(value, expected) for value in local)


def test_changed_local_embedding_weights_are_refused_by_the_existing_replay(tmp_path):
    weight = torch.arange(1, 33, dtype=torch.bfloat16).reshape(8, 4)
    tokens = torch.tensor([[1, 4]])
    expected = weight[tokens]
    for rank in range(2):
        local = embedding_forward(lambda value: value)(shard(weight, rank), tokens)
        capture = DenseReductionCapture(tmp_path, rank, 0)
        capture.all_reduce(local, "SUM", [0, 1], lambda: local.copy_(expected))
        capture.finish()
    replay = DenseReductionReplay(tmp_path, 0, 0)

    def reduce(value):
        replay.all_reduce(value, "SUM", [0, 1])
        return value

    altered = weight.clone()
    altered[1].add_(1)
    with pytest.raises(ValueError, match="local collective input differs"):
        embedding_forward(reduce)(shard(altered, 0), tokens)
    assert replay.ordinal == 0


def model_parallel_reduce(monkeypatch, args, physical_tp, wrapper):
    """Execute the actual autograd entry and logical reduction dispatcher."""
    from types import ModuleType

    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    profiler = ModuleType("megatron.profiler")
    profiler.reduce_wrapper = wrapper
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setitem(sys.modules, "megatron.profiler", profiler)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda label: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    path = ROOT / "megatron/core/tensor_parallel/mappings.py"
    names = {"_get_tensor_parallel_world_size_and_rank", "_reduce",
             "_ReduceFromModelParallelRegion", "reduce_from_tensor_model_parallel_region"}
    nodes = [node for node in ast.parse(path.read_text()).body
             if getattr(node, "name", None) in names]
    scope = {"torch": torch, "nvtx": torch.cuda.nvtx,
             "get_tensor_model_parallel_world_size": lambda: physical_tp,
             "get_tensor_model_parallel_rank": lambda: args.tp_rank,
             "get_tensor_model_parallel_group": lambda: None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope["reduce_from_tensor_model_parallel_region"]


@pytest.mark.parametrize("rank", [0, 1])
def test_actual_embedding_autograd_consumes_every_logical_tp_sum(tmp_path, monkeypatch, rank):
    weight = torch.arange(1, 33, dtype=torch.bfloat16).reshape(8, 4)
    profiles = [torch.tensor([[0, 1, 2]]), torch.tensor([[3, 4, 5]])]
    for member in range(2):
        capture = DenseReductionCapture(tmp_path, member, 0)
        for tokens in profiles:
            expected = weight[tokens]
            local = embedding_forward(lambda value: value)(shard(weight, member), tokens)
            capture.all_reduce(local, "SUM", [0, 1], lambda: local.copy_(expected))
        capture.finish()
    replay = DenseReductionReplay(tmp_path, rank, 0)

    def wrapper(value, **kwargs):
        replay.all_reduce(value, "SUM", [0, 1])
        return value

    args = SimpleNamespace(is_scaling_mode=True, fake_tp=2, tp_rank=rank)
    reduce = model_parallel_reduce(monkeypatch, args, physical_tp=1, wrapper=wrapper)
    forward = embedding_forward(reduce)
    for tokens in profiles:
        assert torch.equal(forward(shard(weight, rank), tokens), weight[tokens])
    assert len(replay.finish()) == len(profiles)


@pytest.mark.parametrize("scaling,physical_tp,logical_tp,expected_calls", [
    (False, 1, 1, 0), (False, 2, 2, 1), (True, 1, 1, 0), (True, 1, 2, 1)])
def test_actual_autograd_reduce_preserves_tp1_and_native_delegation(
        monkeypatch, scaling, physical_tp, logical_tp, expected_calls):
    calls = []

    def wrapper(value, **kwargs):
        calls.append(kwargs)
        return value

    args = SimpleNamespace(is_scaling_mode=scaling, fake_tp=logical_tp, tp_rank=0)
    reduce = model_parallel_reduce(monkeypatch, args, physical_tp, wrapper)
    value = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    output = reduce(value)
    assert torch.equal(output, value)
    assert len(calls) == expected_calls
    gradient = torch.ones_like(value)
    actual, = torch.autograd.grad(output, value, gradient)
    assert torch.equal(actual, gradient)
    assert len(calls) == expected_calls
