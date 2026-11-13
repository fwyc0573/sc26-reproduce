"""Exercise fixed routing through the actual MoELayer and router method bodies."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[4]


def load_method(path, class_name, method_name, namespace):
    """Load a real method without importing optional GPU runtime dependencies."""
    tree = ast.parse((ROOT / path).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == method_name)
    scope = dict(namespace, torch=torch)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(ROOT / path), "exec"), scope)
    return scope[method_name]


@pytest.mark.parametrize("scaling,tp_size,tp_rank,dispatcher", [
    (True, 2, 0, "alltoall"), (True, 2, 1, "alltoall"),
    (False, 2, 0, "alltoall"), (False, 2, 1, "alltoall"),
    (True, 1, 0, "alltoall"), (False, 1, 0, "alltoall"),
    (True, 2, 0, "allgather"), (False, 2, 1, "allgather"),
])
def test_fixed_routing_preserves_token_layout_and_local_gradients(scaling, tp_size, tp_rank, dispatcher):
    config = SimpleNamespace(
        is_scaling_mode=scaling, exp_rank=0, fake_tp=tp_size, tensor_model_parallel_size=tp_size,
        moe_token_dispatcher_type=dispatcher, num_moe_experts=32,
        moe_router_topk_scaling_factor=None, moe_aux_loss_coeff=0,
    )
    local_rows = 256 // tp_size
    needs_gather = tp_size > 1 and dispatcher == "alltoall"
    routing_rows = 256 if needs_gather else local_rows
    indices = (torch.arange(routing_rows).unsqueeze(1) + torch.arange(4)) % 32
    config.pre_fixed_routing_results = {0: {"indices": indices}}
    local_logits = torch.linspace(-1, 1, local_rows * 32).reshape(local_rows, 1, 32).requires_grad_()
    gather_calls = []

    def gather(logits):
        gather_calls.append(logits)
        parts = [torch.zeros_like(logits), torch.zeros_like(logits)]
        parts[tp_rank] = logits
        return torch.cat(parts)

    namespace = {
        "parallel_state": SimpleNamespace(get_expert_model_parallel_rank=lambda: 0),
        "gather_from_sequence_parallel_region": gather,
    }
    forward = load_method("megatron/core/transformer/moe/moe_layer.py", "MoELayer", "forward", namespace)
    compute_scores = load_method("megatron/core/transformer/moe/router.py", "TopKRouter",
                                 "compute_scores_from_logits_and_indices", {})
    router = SimpleNamespace(
        config=config, score_function="softmax", topk=4, num_experts=32,
        training=False, gating=lambda hidden: hidden, apply_z_loss=lambda logits: logits,
        _apply_expert_bias=lambda routing_map: None,
    )
    router.compute_scores_from_logits_and_indices = lambda **kwargs: compute_scores(router, **kwargs)
    dispatched = {}

    def permutation(hidden, scores, routed_indices):
        assert routed_indices.shape == scores.shape == (routing_rows, 4)
        assert torch.equal(routed_indices, indices)
        assert hidden.shape == (local_rows, 1, 32)
        dispatched["scores"] = scores
        dispatched["tokens_per_expert"] = torch.bincount(routed_indices.flatten(), minlength=32)
        return hidden, dispatched["tokens_per_expert"]

    layer = SimpleNamespace(
        config=config, router=router, shared_experts=None,
        token_dispatcher=SimpleNamespace(token_permutation=permutation,
                                        token_unpermutation=lambda output, bias: (output, bias)),
        experts=lambda hidden, counts: (hidden, None),
    )
    forward(layer, local_logits)
    assert len(gather_calls) == int(needs_gather)
    assert dispatched["tokens_per_expert"].sum().item() == routing_rows * 4
    expected_logits = local_logits.view(local_rows, 32)
    if needs_gather:
        expected_logits = gather(expected_logits)
    selected = torch.gather(expected_logits, 1, indices)
    expected_scores = torch.softmax(selected, dim=-1)
    torch.testing.assert_close(dispatched["scores"], expected_scores)
    weights = torch.arange(4, dtype=torch.float32)
    expected_gradient = torch.autograd.grad((expected_scores * weights).sum(), local_logits)[0]
    (dispatched["scores"] * weights).sum().backward()
    torch.testing.assert_close(local_logits.grad, expected_gradient)
    assert local_logits.grad.shape == local_logits.shape
    assert torch.isfinite(local_logits.grad).all()
    assert local_logits.grad.abs().sum().item() > 0
