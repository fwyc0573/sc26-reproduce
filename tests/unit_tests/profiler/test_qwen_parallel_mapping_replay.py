"""Exercise strict replay through the production mapping and autograd method bodies."""

import ast
from contextlib import contextmanager
from functools import wraps
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "tests/integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
from parallel_collective_replay import ParallelCollectiveCapture
from qwen_parallel_replay import ParallelCollectiveReplay, replay_parallel_mappings
from tests.unit_tests.profiler.test_qwen_parallel_replay import write_readiness


def production_mappings(monkeypatch, rank):
    args = SimpleNamespace(is_scaling_mode=True, fake_tp=2, fake_exp=2,
                           tp_rank=rank, exp_rank=rank, scaling_comm_adjacent_copy_iters=0)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, training.__name__, training)
    profiler = ModuleType("megatron.profiler")
    calls = []

    def reduce(input_, **kwargs):
        calls.append("reduce")
        return input_

    def allreduce(input_, **kwargs):
        calls.append("allreduce")
        return input_, None

    profiler.reduce_wrapper = reduce
    profiler.allreduce_wrapper = allreduce
    monkeypatch.setitem(sys.modules, profiler.__name__, profiler)
    # The integration entry imports this package after Megatron has loaded it.
    megatron = ModuleType("megatron")
    megatron.profiler = profiler
    monkeypatch.setitem(sys.modules, megatron.__name__, megatron)
    mappings = ModuleType("megatron.core.tensor_parallel.mappings")
    mappings.__dict__.update(torch=torch,
        nvtx=SimpleNamespace(range_push=lambda label: None, range_pop=lambda: None),
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        get_expert_model_parallel_group=lambda: None)
    path = ROOT / "megatron/core/tensor_parallel/mappings.py"
    utils = ROOT / "megatron/core/tensor_parallel/utils.py"
    split = next(node for node in ast.parse(utils.read_text()).body
                 if getattr(node, "name", None) == "split_tensor_along_last_dim")
    mappings.__dict__.update(List=list, divide=lambda numerator, denominator: numerator // denominator)
    exec(compile(ast.Module(body=[split], type_ignores=[]), str(utils), "exec"), mappings.__dict__)
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), mappings.__dict__)
    layers = ModuleType("megatron.core.tensor_parallel.layers")
    layers.allreduce_wrapper = allreduce
    for name in ("_gather_along_first_dim", "_reduce_scatter_along_first_dim"):
        setattr(layers, name, getattr(mappings, name))
    package = ModuleType("megatron.core.tensor_parallel")
    package.mappings, package.layers = mappings, layers
    for module in (package, mappings, layers):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    dispatcher = ModuleType("megatron.core.transformer.moe.token_dispatcher")
    dispatcher.torch = torch
    dispatcher._gather_along_first_dim_expert_parallel = mappings._gather_along_first_dim_expert_parallel
    dispatcher_path = ROOT / "megatron/core/transformer/moe/token_dispatcher.py"
    dispatcher_class = next(node for node in ast.parse(dispatcher_path.read_text()).body
                            if getattr(node, "name", None) == "MoEAlltoAllTokenDispatcher")
    preprocess = next(node for node in dispatcher_class.body if getattr(node, "name", None) == "preprocess")
    exec(compile(ast.Module(body=[preprocess], type_ignores=[]), str(dispatcher_path), "exec"),
         dispatcher.__dict__)
    dispatcher.MoEAlltoAllTokenDispatcher = type("MoEAlltoAllTokenDispatcher", (), {"preprocess": dispatcher.preprocess})
    moe = ModuleType("megatron.core.transformer.moe")
    moe.token_dispatcher = dispatcher
    monkeypatch.setitem(sys.modules, moe.__name__, moe)
    monkeypatch.setitem(sys.modules, dispatcher.__name__, dispatcher)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    return mappings, layers, profiler, calls


def captures(directory, operations):
    for rank in range(2):
        capture = ParallelCollectiveCapture(directory, rank, 0)
        for kind, sends, outputs, details in operations:
            capture.collective(kind, sends[rank], outputs[rank], [0, 1], lambda: None,
                               **({key: value[rank] for key, value in details.items()}))
        capture.finish()
    return write_readiness(directory, [0, 1])


@contextmanager
def io_range():
    yield


@pytest.mark.parametrize("rank", [0, 1])
def test_sequence_gather_and_scatter_replay_actual_backward(tmp_path, monkeypatch, rank):
    mappings, layers, _, _ = production_mappings(monkeypatch, rank)
    sends = [torch.arange(6.0).reshape(2, 3), torch.arange(6.0, 12.0).reshape(2, 3)]
    total = torch.cat(sends)
    gradients = [total + 1, total + 3]
    reduced = list((gradients[0] + gradients[1]).chunk(2))
    ready = captures(tmp_path, [
        ("all_gather", sends, [total, total], {}),
        ("reduce_scatter", gradients, reduced, {}),
        ("reduce_scatter", gradients, reduced, {}),
        ("all_gather", sends, [total, total], {}),
    ])
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, ready)
    original = layers._gather_along_first_dim
    with replay_parallel_mappings(lambda: replay, lambda: {"tp": [0, 1]}, io_range):
        local = sends[rank].clone().requires_grad_()
        output = mappings.gather_from_sequence_parallel_region(local)
        assert torch.equal(output, total)
        output.backward(gradients[rank])
        assert torch.equal(local.grad, reduced[rank])
        assert torch.equal(gradients[rank], total + (1 if rank == 0 else 3))
        full = gradients[rank].clone().requires_grad_()
        output = mappings.reduce_scatter_to_sequence_parallel_region(full)
        assert torch.equal(output, reduced[rank])
        output.backward(sends[rank])
        assert torch.equal(full.grad, total)
        assert layers._gather_along_first_dim is mappings._gather_along_first_dim
        assert layers._reduce_scatter_along_first_dim is mappings._reduce_scatter_along_first_dim
    assert layers._gather_along_first_dim is original
    assert len(replay.finish()) == 4


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("group_type", ["tp", "exp"])
def test_all_to_all_actual_backward_swaps_unequal_splits(tmp_path, monkeypatch, rank, group_type):
    mappings, _, _, _ = production_mappings(monkeypatch, rank)
    splits = [[1, 2], [2, 2]]
    receives = [list(row) for row in zip(*splits)]
    sends = [torch.arange(6.0).reshape(3, 2), torch.arange(10.0, 18.0).reshape(4, 2)]

    def exchange(values, counts, destination):
        return torch.cat([torch.split(value, sizes)[destination] for value, sizes in zip(values, counts)])

    outputs = [exchange(sends, splits, peer) for peer in range(2)]
    gradients = [value + 20 for value in outputs]
    backward = [exchange(gradients, receives, peer) for peer in range(2)]
    ready = captures(tmp_path, [
        ("all_to_all", sends, outputs, {"input_splits": splits, "output_splits": receives}),
        ("all_to_all", gradients, backward, {"input_splits": receives, "output_splits": splits}),
    ])
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, ready)
    with replay_parallel_mappings(lambda: replay, lambda: {group_type: [0, 1]}, io_range):
        local = sends[rank].clone().requires_grad_()
        output = mappings.all_to_all(None, local, receives[rank], splits[rank], group_type=group_type)
        assert torch.equal(output, outputs[rank])
        output.backward(gradients[rank])
        assert torch.equal(local.grad, backward[rank])
    assert len(replay.finish()) == 2


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_reduce_and_last_dimension_gather_preserve_autograd_and_aliases(tmp_path, monkeypatch, rank):
    mappings, layers, profiler, calls = production_mappings(monkeypatch, rank)
    sends = [torch.arange(6.0).reshape(2, 3), torch.arange(10.0, 16.0).reshape(2, 3)]
    summed = sends[0] + sends[1]
    maximum = torch.maximum(*sends)
    gathered = torch.cat(sends)
    ready = captures(tmp_path, [
        ("all_reduce", sends, [summed, summed], {}),
        ("all_reduce", sends, [maximum, maximum], {"op": ["MAX", "MAX"]}),
        ("all_reduce", sends, [summed, summed], {}),
        ("all_gather", sends, [gathered, gathered], {}),
    ])
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, ready)
    with replay_parallel_mappings(lambda: replay, lambda: {"tp": [0, 1]}, io_range):
        local = sends[rank].clone().requires_grad_()
        output = mappings.reduce_from_tensor_model_parallel_region(local)
        assert torch.equal(output, summed)
        output.sum().backward()
        assert torch.equal(local.grad, torch.ones_like(local))
        value = sends[rank].clone()
        mappings._reduce(value, op=torch.distributed.ReduceOp.MAX)
        assert torch.equal(value, maximum)
        value = sends[rank].clone()
        result, handle = layers.allreduce_wrapper(value)
        assert result is value and handle is None and torch.equal(value, summed)
        assert layers.allreduce_wrapper is profiler.allreduce_wrapper
        local = sends[rank].clone().requires_grad_()
        output = mappings.gather_from_tensor_model_parallel_region(local)
        assert torch.equal(output, torch.cat(sends, dim=-1))
        gradient = torch.arange(12.0).reshape(2, 6)
        output.backward(gradient)
        assert torch.equal(local.grad, gradient.chunk(2, dim=-1)[rank])
    assert calls == ["reduce", "reduce", "allreduce"]
    assert len(replay.finish()) == 4


@pytest.mark.parametrize("rank", [0, 1])
def test_te_bridge_and_output_projection_alias_use_the_installed_replay(tmp_path, monkeypatch, rank):
    mappings, layers, _, _ = production_mappings(monkeypatch, rank)
    modules = []
    for name in ("base", "linear", "layernorm_linear"):
        module = ModuleType("transformer_engine.pytorch.module." + name)
        module.gather_along_first_dim = lambda *args, **kwargs: pytest.fail("Physical gather reached")
        if name != "base":
            module.reduce_scatter_along_first_dim = lambda *args, **kwargs: pytest.fail("Physical scatter reached")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        modules.append(module)
    path = ROOT / "megatron/core/transformer/custom_layers/transformer_engine.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if getattr(node, "name", None) == "_install_scaling_te_sequence_parallel")
    scope = {"wraps": wraps, "importlib": importlib}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    sends = [torch.ones(2, 3), torch.full((2, 3), 2.0)]
    total = torch.cat(sends)
    full = [torch.ones(4, 3), torch.full((4, 3), 2.0)]
    reduced = [torch.full((2, 3), 3.0)] * 2
    operations = [("all_gather", sends, [total, total], {})]
    for module in modules:
        operations.append(("all_gather", sends, [total, total], {}))
        if hasattr(module, "reduce_scatter_along_first_dim"):
            operations.append(("reduce_scatter", full, reduced, {}))
    ready = captures(tmp_path, operations)
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, ready)
    with replay_parallel_mappings(lambda: replay, lambda: {"tp": [0, 1]}, io_range):
        scope["_install_scaling_te_sequence_parallel"]()
        assert torch.equal(layers._gather_along_first_dim(sends[rank]), total)
        for module in modules:
            output, handle = module.gather_along_first_dim(sends[rank], None, async_op=True)
            assert torch.equal(output, total) and handle is None
            if hasattr(module, "reduce_scatter_along_first_dim"):
                output, handle = module.reduce_scatter_along_first_dim(full[rank], None, async_op=True)
                assert torch.equal(output, reduced[rank]) and handle is None
    assert len(replay.finish()) == 6


def test_changed_local_send_is_refused_and_patches_restore_after_failure(tmp_path, monkeypatch):
    mappings, layers, profiler, _ = production_mappings(monkeypatch, 0)
    sends = [torch.ones(2, 3), torch.full((2, 3), 2.0)]
    ready = captures(tmp_path, [("all_gather", sends, [torch.cat(sends)] * 2, {})])
    replay = ParallelCollectiveReplay(tmp_path, 0, 0, ready)
    originals = (mappings._gather_along_first_dim, layers._gather_along_first_dim, profiler.reduce_wrapper)
    with pytest.raises(ValueError, match="local parallel send differs"):
        with replay_parallel_mappings(lambda: replay, lambda: {"tp": [0, 1]}, io_range):
            mappings.gather_from_sequence_parallel_region(sends[0] + 1)
    assert (mappings._gather_along_first_dim, layers._gather_along_first_dim, profiler.reduce_wrapper) == originals
    assert not replay.results


@pytest.mark.parametrize("rank", [0, 2])
def test_dispatcher_ep_counts_gather_precedes_token_exchange(tmp_path, monkeypatch, rank):
    mappings, _, _, _ = production_mappings(monkeypatch, rank // 2)
    dispatcher_module = sys.modules["megatron.core.transformer.moe.token_dispatcher"]
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    members = [0, 2]
    counts = [torch.tensor([1, 2, 3, 4]), torch.tensor([4, 3, 2, 1])]
    global_counts = torch.cat(counts)
    splits = [[3, 7], [7, 3]]
    sends = [torch.arange(20.0).reshape(10, 2), torch.arange(20.0, 40.0).reshape(10, 2)]
    outputs = [torch.cat([value.split(sizes)[position] for value, sizes in zip(sends, splits)])
               for position in range(2)]
    for position, peer in enumerate(members):
        capture = ParallelCollectiveCapture(tmp_path, peer, 0)
        capture.collective("all_gather", counts[position], global_counts, members, lambda: None)
        capture.collective("all_to_all", sends[position], outputs[position], members, lambda: None,
                           input_splits=splits[position], output_splits=splits[position])
        capture.finish()
    ready = write_readiness(tmp_path, members)
    replay = ParallelCollectiveReplay(tmp_path, rank, 0, ready)
    position = members.index(rank)
    config = SimpleNamespace(is_scaling_mode=True, expert_model_parallel_size=2, exp_rank=position,
        num_moe_experts=4, num_global_tokens_per_expert=torch.zeros_like(global_counts),
        per_rank_dispatching_results={position: {"num_local_tokens_per_expert": counts[position]}})
    dispatcher = SimpleNamespace(config=config, num_experts=4, num_local_experts=2,
                                 local_expert_indices=list(range(position * 2, position * 2 + 2)))
    original = dispatcher_module._gather_along_first_dim_expert_parallel
    with replay_parallel_mappings(lambda: replay, lambda: {"exp": members}, io_range):
        config.per_rank_dispatching_results[position]["num_local_tokens_per_expert"] = counts[position] + 1
        with pytest.raises(ValueError, match="local parallel send differs"):
            dispatcher_module.MoEAlltoAllTokenDispatcher.preprocess(dispatcher, torch.empty(0))
        assert not replay.results
        assert torch.equal(config.num_global_tokens_per_expert, torch.zeros_like(global_counts))
        config.per_rank_dispatching_results[position]["num_local_tokens_per_expert"] = counts[position]
        tokens = dispatcher_module.MoEAlltoAllTokenDispatcher.preprocess(dispatcher, torch.empty(0))
        assert tokens.tolist() == [5, 5]
        assert dispatcher.input_splits.tolist() == splits[position]
        assert dispatcher.output_splits.tolist() == splits[position]
        output = mappings.all_to_all(None, sends[position], dispatcher.output_splits,
                                     dispatcher.input_splits, group_type="exp")
        assert torch.equal(output, outputs[position])
        assert [row["kind"] for row in replay.finish()] == ["all_gather", "all_to_all"]
        # The alias must also check the live local counts before any token exchange.
        with pytest.raises(ValueError, match="unqualified or repeated"):
            dispatcher_module._gather_along_first_dim_expert_parallel(counts[position])
    assert dispatcher_module._gather_along_first_dim_expert_parallel is original
    assert torch.equal(config.num_global_tokens_per_expert, torch.zeros_like(global_counts))
