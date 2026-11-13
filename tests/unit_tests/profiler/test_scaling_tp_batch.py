"""Exercise fake TP batch construction and the actual loss normalization seam."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def load_functions():
    path = ROOT / "megatron/profiler/utils.py"
    names = {"get_batch_on_this_tp_rank", "sim_get_batch", "sim_loss_func"}
    tree = ast.parse(path.read_text())
    methods = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"torch": torch, "average_losses_across_data_parallel_group": lambda losses, args: losses}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("stage", ["first", "last", "single"])
@pytest.mark.parametrize("allocator_value", [0.0, float("nan")])
def test_fake_tp_batch_uses_dataset_and_finite_loss(monkeypatch, tp_rank, stage, allocator_value):
    """Allocator contents must not replace a dataset mask on a nonzero TP rank."""
    broadcasts = []
    profiler = ModuleType("megatron.profiler")
    profiler.broadcast_wrapper = lambda tensor, **kwargs: broadcasts.append(kwargs["func"])
    monkeypatch.setitem(sys.modules, "megatron.profiler", profiler)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    original_empty = torch.empty

    def empty(*args, **kwargs):
        return original_empty(*args, **kwargs).fill_(allocator_value)

    monkeypatch.setattr(torch, "empty", empty)
    fields = {
        "tokens": torch.arange(256).reshape(1, 256) + 2001,
        "labels": torch.arange(256).reshape(1, 256) + 3001,
        "loss_mask": torch.ones(1, 256),
        "attention_mask": torch.triu(torch.ones(1, 1, 256, 256, dtype=torch.bool), diagonal=1),
        "position_ids": torch.arange(256).reshape(1, 256),
    }
    fields["loss_mask"][:, ::7] = 0
    consumed = []

    def dataset():
        consumed.append(True)
        yield fields

    args = SimpleNamespace(tp_rank=tp_rank, fake_tp=2, fake_pp=1 if stage == "single" else 2,
        is_pre_process=stage != "last", is_post_process=stage != "first", micro_batch_size=1,
        seq_length=256, create_attention_mask_in_dataloader=True, is_scaling_mode=True,
        sequence_parallel=True, context_parallel_size=1)
    functions = load_functions()
    tokens, labels, mask, attention, positions = functions["sim_get_batch"](args, dataset())
    if args.is_post_process:
        weight = torch.nn.Parameter(torch.tensor(2.0))
        losses = weight * torch.ones(1, 128)
        loss, _ = functions["sim_loss_func"](mask, losses, args)
        loss.backward()
        assert torch.isfinite(loss), "Uninitialized fake TP mask produces a nonfinite loss"
        assert torch.isfinite(weight.grad), "Uninitialized fake TP mask produces a nonfinite gradient"
        torch.testing.assert_close(loss, torch.tensor(2.0))
        torch.testing.assert_close(weight.grad, torch.tensor(1.0))
    assert consumed == [True]
    start = tp_rank * 128
    end = start + 128
    torch.testing.assert_close(tokens, fields["tokens"])
    torch.testing.assert_close(labels, fields["labels"][:, start:end])
    torch.testing.assert_close(mask, fields["loss_mask"][:, start:end])
    torch.testing.assert_close(attention, fields["attention_mask"][:, :, start:end, start:end])
    torch.testing.assert_close(positions, fields["position_ids"])
    expected = {
        "single": ["tokens", "labels", "loss_mask", "attention_mask", "position_ids"],
        "first": ["tokens", "attention_mask", "position_ids"],
        "last": ["labels", "loss_mask", "attention_mask"],
    }
    assert broadcasts == expected[stage]
