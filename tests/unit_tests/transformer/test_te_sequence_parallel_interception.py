"""Exercise TE interception with the actual logical TP mapping method bodies."""

import ast
from functools import wraps
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def load_functions(path, names, scope):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize("scaling", [False, True])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("async_op", [False, True])
def test_te_collectives_preserve_logical_rows_and_native_calls(monkeypatch, scaling, tp_size, tp_rank, async_op):
    args = SimpleNamespace(is_scaling_mode=scaling, fake_tp=tp_size, tp_rank=tp_rank)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    scope = {"torch": torch, "_get_sequence_parallel_world_size_and_rank": lambda: (tp_size, tp_rank)}
    mappings = ModuleType("megatron.core.tensor_parallel.mappings")
    scope = load_functions(ROOT / "megatron/core/tensor_parallel/mappings.py",
                           {"_gather_along_first_dim", "_reduce_scatter_along_first_dim"}, scope)
    mappings._gather_along_first_dim = scope["_gather_along_first_dim"]
    mappings._reduce_scatter_along_first_dim = scope["_reduce_scatter_along_first_dim"]
    package = ModuleType("megatron.core.tensor_parallel")
    package.mappings = mappings
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", package)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.mappings", mappings)
    calls = []
    handle = object()

    def native(input_, group, async_op=False):
        calls.append((input_, group, async_op))
        return input_, handle

    modules = []
    for name in ("base", "linear", "layernorm_linear"):
        module = ModuleType("transformer_engine.pytorch.module." + name)
        module.gather_along_first_dim = native
        if name != "base":
            module.reduce_scatter_along_first_dim = native
        monkeypatch.setitem(sys.modules, module.__name__, module)
        modules.append(module)
    scope = load_functions(ROOT / "megatron/core/transformer/custom_layers/transformer_engine.py",
                           {"_install_scaling_te_sequence_parallel"}, {"wraps": wraps, "importlib": importlib})
    install = scope["_install_scaling_te_sequence_parallel"]
    install()
    installed = [module.gather_along_first_dim for module in modules]
    install()
    assert [module.gather_along_first_dim for module in modules] == installed
    local = torch.arange(12).reshape(4, 3)
    group = object()
    for module in modules:
        gathered, work = module.gather_along_first_dim(local, group, async_op=async_op)
        if scaling and tp_size > 1:
            expected = torch.zeros(8, 3, dtype=local.dtype)
            expected[tp_rank * 4:(tp_rank + 1) * 4] = local
            torch.testing.assert_close(gathered, expected)
            assert work is None
        else:
            assert gathered is local and work is handle
        if hasattr(module, "reduce_scatter_along_first_dim"):
            scattered, work = module.reduce_scatter_along_first_dim(gathered, group, async_op=async_op)
            torch.testing.assert_close(scattered, local)
            assert work is (None if scaling and tp_size > 1 else handle)
    assert len(calls) == (0 if scaling and tp_size > 1 else 5)
    assert all(call[1] is group and call[2] == async_op for call in calls)


@pytest.mark.parametrize("scaling,tp_size", [(False, 2), (True, 1), (True, 2), (True, 8)])
@pytest.mark.parametrize("pipeline_input", [False, True])
def test_rotary_positions_cover_gathered_qkv_rows(scaling, tp_size, pipeline_input):
    path = ROOT / "megatron/core/models/common/embeddings/rotary_pos_embedding.py"
    tree = ast.parse(path.read_text())
    rotary = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RotaryEmbedding")
    method = next(node for node in rotary.body if isinstance(node, ast.FunctionDef) and node.name == "get_rotary_seq_len")
    scope = {"TransformerBlock": SimpleNamespace, "Tensor": torch.Tensor,
             "TransformerConfig": SimpleNamespace,
             "parallel_state": SimpleNamespace(get_tensor_model_parallel_world_size=lambda: 1 if scaling else tp_size)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    local = torch.zeros(128, 1, 1024)
    transformer = SimpleNamespace(input_tensor=local if pipeline_input else None)
    config = SimpleNamespace(sequence_parallel=True, tensor_model_parallel_size=tp_size,
                             context_parallel_size=1, is_scaling_mode=scaling)
    sequence = scope["get_rotary_seq_len"](None, None, transformer,
                                         None if pipeline_input else local, config)
    assert sequence == local.size(0) * tp_size
