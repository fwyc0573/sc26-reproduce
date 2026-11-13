"""Exercise fused column-linear sequence shapes through actual autograd methods."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def load_nodes(path, names, scope):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in names]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def linear_function(monkeypatch, scaling, tp_rank):
    args = SimpleNamespace(is_scaling_mode=scaling, fake_tp=2, tp_rank=tp_rank)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    physical_tp = 1 if scaling else 2
    calls = []
    group = object()

    class Work:
        def wait(self):
            calls.append("wait")

    def allgather(output, input_, group, async_op=False):
        calls.append(("gather", async_op, tuple(input_.shape), tuple(output.shape)))
        if physical_tp == 1:
            output.copy_(input_)
        else:
            output.zero_()
            output.chunk(physical_tp)[tp_rank].copy_(input_)
        return Work() if async_op else None

    def reduce_scatter(output, input_, group, async_op=False):
        calls.append(("scatter", async_op, tuple(input_.shape), tuple(output.shape)))
        output.copy_(input_.chunk(physical_tp)[tp_rank])
        return Work() if async_op else None

    monkeypatch.setattr(torch.distributed, "_all_gather_base", allgather)
    monkeypatch.setattr(torch.distributed, "_reduce_scatter_base", reduce_scatter)
    scope = dict(torch=torch, get_tensor_model_parallel_world_size=lambda: physical_tp,
                 get_tensor_model_parallel_rank=lambda: 0 if scaling else tp_rank,
                 get_tensor_model_parallel_group=lambda: group)
    load_nodes(ROOT / "megatron/core/tensor_parallel/mappings.py",
               {"_get_sequence_parallel_world_size_and_rank", "_gather_along_first_dim",
                "_reduce_scatter_along_first_dim"}, scope)

    def prepare(grad_output, total_input):
        return grad_output.reshape(-1, grad_output.size(-1)), total_input.reshape(-1, total_input.size(-1))

    def fused_wgrad(total_input, grad_output, main_grad):
        main_grad.add_(grad_output.t().matmul(total_input))

    scope.update(
        custom_fwd=lambda function: function, custom_bwd=lambda function: function,
        nvtx=SimpleNamespace(range_push=lambda name: None, range_pop=lambda: None),
        get_global_memory_buffer=lambda: SimpleNamespace(
            get_tensor=lambda shape, dtype, name: torch.empty(shape, dtype=dtype)),
        prepare_input_tensors_for_wgrad_compute=prepare,
        allreduce_wrapper=lambda tensor, group, async_op, func: (tensor, None),
        fused_weight_gradient_mlp_cuda=SimpleNamespace(wgrad_gemm_accum_fp32=fused_wgrad,
                                                     wgrad_gemm_accum_fp16=fused_wgrad),
    )
    load_nodes(ROOT / "megatron/core/tensor_parallel/layers.py",
               {"LinearWithGradAccumulationAndAsyncCommunication"}, scope)
    return scope["LinearWithGradAccumulationAndAsyncCommunication"], calls


@pytest.mark.parametrize("scaling", [True, False])
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("fusion,defer_wgrad", [(False, False), (True, False), (True, True)])
def test_output_projection_and_gradients_cover_native_sequence(monkeypatch, scaling, tp_rank, fusion, defer_wgrad):
    linear, calls = linear_function(monkeypatch, scaling, tp_rank)
    local = torch.linspace(-1, 1, 128 * 3).reshape(128, 1, 3).requires_grad_()
    weight = torch.arange(21, dtype=torch.float32).reshape(7, 3).requires_grad_()
    if fusion:
        weight.main_grad = torch.zeros_like(weight)
    bias = torch.arange(7, dtype=torch.float32).requires_grad_()
    deferred = [] if defer_wgrad else None
    output = linear.apply(local, weight, bias, fusion, False, True, deferred)
    parts = [torch.zeros_like(local), torch.zeros_like(local)]
    parts[tp_rank] = local
    total_input = torch.cat(parts)
    expected = total_input @ weight.t() + bias
    assert output.shape == (256, 1, 7), "Output projection must cover all native sequence rows"
    torch.testing.assert_close(output, expected)
    gradient = torch.linspace(0, 1, output.numel()).reshape_as(output)
    output.backward(gradient)
    torch.testing.assert_close(local.grad, (gradient @ weight).chunk(2)[tp_rank])
    torch.testing.assert_close(bias.grad, gradient.reshape(-1, 7).sum(0))
    if defer_wgrad:
        assert len(deferred) == 1
        torch.testing.assert_close(deferred[0], gradient)
        assert weight.grad is None
    else:
        expected_wgrad = gradient.reshape(-1, 7).t() @ total_input.reshape(-1, 3)
        torch.testing.assert_close(weight.main_grad if fusion else weight.grad, expected_wgrad)
    if scaling:
        assert calls == [], "Fake sequence communication must use the existing logical mappings"
    else:
        assert [entry[0] for entry in calls if isinstance(entry, tuple)] == (
            ["gather", "scatter"] if defer_wgrad else ["gather", "gather", "scatter"])
        assert calls.count("wait") == (1 if defer_wgrad else 2)


@pytest.mark.parametrize("scaling", [False, True])
def test_non_sequence_linear_keeps_local_shape(monkeypatch, scaling):
    linear, calls = linear_function(monkeypatch, scaling, 0)
    local = torch.arange(12, dtype=torch.float32).reshape(4, 1, 3).requires_grad_()
    weight = torch.ones(2, 3, requires_grad=True)
    output = linear.apply(local, weight, None, False, False, False, None)
    torch.testing.assert_close(output, local @ weight.t())
    output.sum().backward()
    torch.testing.assert_close(local.grad, torch.ones_like(output) @ weight)
    torch.testing.assert_close(weight.grad, torch.ones(4, 2).t() @ local.reshape(4, 3))
    assert calls == []
