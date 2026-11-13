"""Exercise logical TP gradient synchronization through the production function."""

import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

ROOT = Path(__file__).resolve().parents[2]


def finalizer():
    node = next(node for node in ast.parse((ROOT / "megatron/core/distributed/finalize_model_grads.py").read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "_allreduce_layernorm_grads")
    namespace = {"List": list, "torch": torch, "TransformerConfig": object, "nullcontext": nullcontext,
        "_flatten_dense_tensors": _flatten_dense_tensors, "_unflatten_dense_tensors": _unflatten_dense_tensors,
        "get_attr_wrapped_model": lambda chunk, name: getattr(chunk, name),
        "_get_tensor_parallel_world_size_and_rank": mock.Mock(return_value=(2, 0)),
        "CMD": mock.MagicMock()}
    def reduce(value, **kwargs):
        value.mul_(2)
        return value
    namespace["_reduce"] = mock.Mock(side_effect=reduce)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("sequence_parallel,qk_layernorm", [(True, False), (False, True)])
@pytest.mark.parametrize("scaling", [False, True])
def test_layernorm_finalization_uses_logical_rank_and_preserves_local_copy(sequence_parallel, qk_layernorm, scaling):
    namespace = finalizer()
    norm = SimpleNamespace(sequence_parallel=sequence_parallel, main_grad=torch.tensor([1., 2.]))
    qk = SimpleNamespace(main_grad=torch.tensor([3., 4.]))
    unrelated = SimpleNamespace(main_grad=torch.tensor([5., 6.]))
    chunk = SimpleNamespace(named_parameters=lambda: [("norm.weight", norm),
        ("q_layernorm.weight", qk), ("linear.weight", unrelated)])
    args = SimpleNamespace(simu_rank=0, fake_current_rank_id=7, pp_rank=1, simu_stage_id=0,
        is_scaling_mode=scaling, stage_operations_trace={}, simu_micro_batch_ids={"tp_allreduce": -1},
        simu_start=True, trace_start=0, current_iter=0)
    namespace["_allreduce_layernorm_grads"]([chunk],
        SimpleNamespace(sequence_parallel=sequence_parallel, qk_layernorm=qk_layernorm), args)
    namespace["_reduce"].assert_called_once()
    assert namespace["_reduce"].call_args.kwargs == {"func": "_allreduce_layernorm_grads"}
    assert torch.equal(qk.main_grad, torch.tensor([6., 8.]))
    assert torch.equal(norm.main_grad, torch.tensor([2., 4.]) if sequence_parallel else torch.tensor([1., 2.]))
    assert torch.equal(unrelated.main_grad, torch.tensor([5., 6.]))
    kwargs = namespace["CMD"].call_args.kwargs
    assert kwargs["name_cmd"] == "tp_allreduce"
    assert kwargs["rank_id"] == (7 if scaling else 0)
    assert kwargs["stage_id"] == (1 if scaling else 0)
    assert "group_kind" not in kwargs
    namespace["CMD"].return_value.phase_range.assert_called_once_with("compute")


def test_tp_singleton_does_not_emit_or_launch_a_collective():
    namespace = finalizer()
    namespace["_get_tensor_parallel_world_size_and_rank"].return_value = (1, 0)
    chunk = SimpleNamespace(named_parameters=lambda: [("q_layernorm.weight",
        SimpleNamespace(main_grad=torch.ones(2)))])
    namespace["_allreduce_layernorm_grads"]([chunk], SimpleNamespace(sequence_parallel=True, qk_layernorm=True))
    namespace["CMD"].assert_not_called()
    namespace["_reduce"].assert_not_called()


def test_fake_training_calls_layernorm_finalization_between_dp_and_optimizer():
    tree = ast.parse((ROOT / "megatron/training/training.py").read_text())
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_allreduce_layernorm_grads")
    namespace = {"model": object(), "config": object(), "args": object(),
                 "_allreduce_layernorm_grads": mock.Mock()}
    exec(compile(ast.Module(body=[call], type_ignores=[]), str(ROOT), "exec"), namespace)
    namespace["_allreduce_layernorm_grads"].assert_called_once_with(
        namespace["model"], namespace["config"], namespace["args"])
    enclosing = next(node for node in ast.walk(tree) if isinstance(node, ast.For) and call in node.body)
    before = ast.get_source_segment((ROOT / "megatron/training/training.py").read_text(), enclosing)
    assert before.index("with dp_allreduce_cmd:") < before.index("_allreduce_layernorm_grads(model, config, args)") < before.index('name_cmd="optimizer_step"')
