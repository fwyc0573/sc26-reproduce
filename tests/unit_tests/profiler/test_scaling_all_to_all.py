"""Check local all-to-all contributions through the production autograd path."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


PATH = Path(__file__).resolve().parents[3] / "megatron/core/tensor_parallel/mappings.py"


def mappings(monkeypatch, group_type, rank, world_size, scaling=True):
    args = SimpleNamespace(is_scaling_mode=scaling, fake_tp=world_size,
                           fake_exp=world_size, tp_rank=rank, exp_rank=rank,
                           scaling_comm_adjacent_copy_iters=0)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1 if scaling else world_size)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    scope = {"torch": torch,
             "get_tensor_model_parallel_world_size": lambda: 1 if scaling else world_size,
             "get_tensor_model_parallel_rank": lambda: 0 if scaling else rank,
             "get_tensor_model_parallel_group": lambda: None}
    names = {"_profiled_all_to_all_single", "_AllToAll", "all_to_all",
             "_get_tensor_parallel_world_size_and_rank", "all_to_all_sp2hp", "all_to_all_hp2sp"}
    nodes = [node for node in ast.parse(PATH.read_text()).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PATH), "exec"), scope)
    return scope


def exchange(inputs, splits, destination):
    """Assemble one receiver from all senders using the native split matrix."""
    pieces = [torch.split(payload, counts)[destination]
              for payload, counts in zip(inputs, splits)]
    return torch.cat(pieces)


@pytest.mark.parametrize("group_type", ["tp", "exp"])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_equal_split_preserves_only_the_available_sender(monkeypatch, group_type, rank):
    scope = mappings(monkeypatch, group_type, rank, 3)
    payload = torch.arange(1, 25, dtype=torch.float32).reshape(6, 4).requires_grad_()
    peers = [torch.zeros_like(payload) for _ in range(3)]
    peers[rank] = payload.detach()
    expected = exchange(peers, [[2, 2, 2]] * 3, rank)
    output = scope["all_to_all"](None, payload, group_type=group_type)
    torch.testing.assert_close(output, expected)
    assert output.data_ptr() != payload.data_ptr()
    gradient = torch.arange(1, 25, dtype=torch.float32).reshape_as(output)
    output.backward(gradient)
    return_peers = [torch.zeros_like(gradient) for _ in range(3)]
    return_peers[rank] = gradient
    torch.testing.assert_close(payload.grad, exchange(return_peers, [[2, 2, 2]] * 3, rank))


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_unequal_split_forward_and_backward_keep_the_self_exchange(monkeypatch, rank):
    scope = mappings(monkeypatch, "exp", rank, 3)
    splits = [[2, 1, 0], [3, 0, 1], [1, 4, 2]]
    input_splits = splits[rank]
    output_splits = [counts[rank] for counts in splits]
    payload = torch.arange(1, sum(input_splits) * 4 + 1, dtype=torch.float32).reshape(-1, 4)
    payload.requires_grad_()
    peers = [torch.zeros((sum(counts), 4)) for counts in splits]
    peers[rank] = payload.detach()
    expected = exchange(peers, splits, rank)
    output = scope["all_to_all"](None, payload, output_splits, input_splits, group_type="exp")
    torch.testing.assert_close(output, expected)
    gradient = torch.arange(1, output.numel() + 1, dtype=torch.float32).reshape_as(output)
    output.backward(gradient)
    backward_splits = [list(counts) for counts in zip(*splits)]
    return_peers = [torch.zeros((sum(counts), 4)) for counts in backward_splits]
    return_peers[rank] = gradient
    torch.testing.assert_close(payload.grad, exchange(return_peers, backward_splits, rank))


@pytest.mark.parametrize("explicit_splits", [False, True])
def test_singleton_exchange_is_identity_in_both_directions(monkeypatch, explicit_splits):
    scope = mappings(monkeypatch, "exp", 0, 1)
    payload = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    splits = [3] if explicit_splits else None
    output = scope["all_to_all"](None, payload, splits, splits, group_type="exp")
    assert output.data_ptr() == payload.data_ptr()
    torch.testing.assert_close(output, payload)
    output.sum().backward()
    torch.testing.assert_close(payload.grad, torch.ones_like(payload))


@pytest.mark.parametrize("rank", [0, 1])
def test_sequence_hidden_round_trip_keeps_the_local_feature_partition(monkeypatch, rank):
    scope = mappings(monkeypatch, "tp", rank, 2)
    payload = torch.arange(1, 25, dtype=torch.float32).reshape(3, 8).requires_grad_()
    output = scope["all_to_all_hp2sp"](scope["all_to_all_sp2hp"](payload))
    expected = torch.zeros_like(payload)
    expected[:, rank * 4:(rank + 1) * 4] = payload.detach()[:, rank * 4:(rank + 1) * 4]
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    torch.testing.assert_close(payload.grad, (expected != 0).to(payload.dtype))


def test_native_exchange_still_calls_the_collective_with_contiguous_input(monkeypatch):
    scope = mappings(monkeypatch, "exp", 1, 2, scaling=False)
    payload = torch.arange(12, dtype=torch.float32).reshape(3, 4).transpose(0, 1)
    calls = []

    def collective(output, input_, output_split_sizes, input_split_sizes, group):
        calls.append((input_.is_contiguous(), output_split_sizes, input_split_sizes, group))
        output.copy_(input_.flip(0))

    monkeypatch.setattr(torch.distributed, "all_to_all_single", collective)
    group = object()
    output = scope["all_to_all"](group, payload, group_type="exp")
    torch.testing.assert_close(output, payload.flip(0))
    assert calls == [(True, None, None, group)]
