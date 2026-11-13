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
