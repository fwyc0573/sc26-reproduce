"""Exercise native optimizer gradient selection for physical and fake TP ranks."""

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import List

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def functions(path, names, scope):
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def optimizer_selection(monkeypatch, args, physical_rank):
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(__import__("sys").modules, "megatron.training", training)
    scope = functions(ROOT / "megatron/core/tensor_parallel/mappings.py",
        {"_get_tensor_parallel_world_size_and_rank"}, {
            "get_tensor_model_parallel_world_size": lambda: 1 if args.is_scaling_mode else 2,
            "get_tensor_model_parallel_rank": lambda: physical_rank})
    functions(ROOT / "megatron/core/tensor_parallel/layers.py",
              {"param_is_not_tensor_parallel_duplicate"}, scope)
    functions(ROOT / "megatron/core/transformer/module.py", {"param_is_not_shared"}, scope)
    scope.update(torch=torch, List=List, tensor_parallel=SimpleNamespace(
        param_is_not_tensor_parallel_duplicate=scope["param_is_not_tensor_parallel_duplicate"]))
    return functions(ROOT / "megatron/core/optimizer/optimizer.py",
                     {"get_parameters", "get_main_grads_for_grad_norm"}, scope)


def parameter(values, *, sharded=None, shared=False, has_grad=True):
    value = torch.nn.Parameter(torch.zeros(len(values)))
    if has_grad:
        value.grad = torch.tensor(values, dtype=torch.float32)
    if sharded is not None:
        value.tensor_model_parallel = sharded
    value.shared = shared
    return value


@pytest.mark.parametrize("scaling,logical_rank,physical_rank", [
    (False, 0, 0), (False, 1, 1), (True, 0, 0), (True, 1, 0)])
def test_actual_optimizer_uses_each_logical_tp_replica_once(monkeypatch, scaling, logical_rank, physical_rank):
    args = SimpleNamespace(is_scaling_mode=scaling, fake_tp=2, tp_rank=logical_rank)
    scope = optimizer_selection(monkeypatch, args, physical_rank)
    sharded = parameter([3.0, 4.0], sharded=True)
    replicated = parameter([12.0], sharded=False)
    default_replicated = parameter([5.0])
    shared = parameter([100.0], sharded=True, shared=True)
    unused = parameter([100.0], sharded=True, has_grad=False)
    optimizer = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{
        "params": [sharded, replicated, default_replicated, shared, unused]}]))
    optimizer.get_parameters = lambda: scope["get_parameters"](optimizer)
    actual = scope["get_main_grads_for_grad_norm"](optimizer)
    expected = [sharded.grad] + ([replicated.grad, default_replicated.grad] if logical_rank == 0 else [])
    assert [id(value) for value in actual] == [id(value) for value in expected]
    assert sum(float(value.square().sum()) for value in actual) == (194.0 if logical_rank == 0 else 25.0)


@pytest.mark.parametrize("logical_rank", [0, 1])
def test_actual_fake_and_native_optimizer_select_identical_gradients(monkeypatch, logical_rank):
    params = [parameter([3.0, 4.0], sharded=True), parameter([12.0], sharded=False)]
    optimizer = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"params": params}]))
    selected = []
    for scaling, physical_rank in [(False, logical_rank), (True, 0)]:
        scope = optimizer_selection(monkeypatch,
            SimpleNamespace(is_scaling_mode=scaling, fake_tp=2, tp_rank=logical_rank), physical_rank)
        optimizer.get_parameters = lambda: scope["get_parameters"](optimizer)
        selected.append(scope["get_main_grads_for_grad_norm"](optimizer))
    assert [id(value) for value in selected[0]] == [id(value) for value in selected[1]]
