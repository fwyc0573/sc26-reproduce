"""Compare actual bootstrap and rank-selected model RNG initialization."""

import ast
from contextlib import contextmanager
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def seed_function(monkeypatch, args, tp_rank, ep_rank):
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    seeds = {}
    default = torch.Generator()
    monkeypatch.setattr(torch.cuda, "manual_seed", default.manual_seed)
    tracker = SimpleNamespace(reset=seeds.clear, add=lambda name, seed: seeds.update({name: seed}))
    path = ROOT / "megatron/core/tensor_parallel/random.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "model_parallel_cuda_manual_seed")
    scope = dict(torch=torch, get_tensor_model_parallel_rank=lambda: tp_rank,
                 get_expert_model_parallel_rank=lambda: ep_rank,
                 initialize_rng_tracker=lambda: None, _CUDA_RNG_STATE_TRACKER=tracker,
                 _MODEL_PARALLEL_RNG_TRACKER_NAME="model", _EXPERT_PARALLEL_RNG_TRACKER_NAME="expert",
                 _DATA_PARALLEL_RNG_TRACKER_NAME="data")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["model_parallel_cuda_manual_seed"], seeds, default


def rank_selected_rng_statements():
    """Read the real rank-transition statements between args assignment and cache setup."""
    path = ROOT / "megatron/training/training.py"
    tree = ast.parse(path.read_text())
    pretrain = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "pretrain")
    for branch in ast.walk(pretrain):
        if not isinstance(branch, ast.If):
            continue
        for index, statement in enumerate(branch.body):
            if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Name)
                    and statement.value.func.id == "add_extra_args_kwargs"
                    and statement.value.keywords):
                statements = []
                for next_statement in branch.body[index + 1:]:
                    if isinstance(next_statement, ast.Assign):
                        break
                    statements.append(next_statement)
                return compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")
    raise AssertionError("The actual fake rank transition was not found")


@pytest.mark.parametrize("tp_rank,ep_rank", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_rank_selection_restores_native_model_and_expert_rng(monkeypatch, tp_rank, ep_rank):
    native, native_seeds, _ = seed_function(monkeypatch, SimpleNamespace(is_scaling_mode=False),
                                          tp_rank, ep_rank)
    native(42)
    expected = dict(native_seeds)
    args = SimpleNamespace(is_scaling_mode=True, seed=42)
    fake, fake_seeds, default = seed_function(monkeypatch, args, 0, 0)
    fake(42)
    assert fake_seeds == {"data": 42, "model": 2760, "expert": 1066}
    torch.rand(10, generator=default)
    before_selection = default.get_state().clone()
    args.tp_rank, args.exp_rank = tp_rank, ep_rank

    @contextmanager
    def preserve_default_rng(devices):
        assert devices == ["cpu"]
        saved = default.get_state()
        yield
        default.set_state(saved)

    monkeypatch.setattr(torch.random, "fork_rng", preserve_default_rng)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    exec(rank_selected_rng_statements(), {"args": args, "torch": torch,
         "tensor_parallel": SimpleNamespace(model_parallel_cuda_manual_seed=fake)})
    assert fake_seeds == expected, "Fake weights must use native TP and EP initialization seeds"
    assert torch.equal(default.get_state(), before_selection), "Preserve default RNG consumed by warmup"


def test_native_core_rng_does_not_require_training_args(monkeypatch):
    seed, seeds, _ = seed_function(monkeypatch, None, 1, 1)
    module = sys.modules["megatron.training"]

    def unavailable():
        raise AssertionError("Training arguments have not been initialized")

    module.get_args = unavailable
    seed(42)
    assert seeds == {"data": 42, "model": 2761, "expert": 1167}
