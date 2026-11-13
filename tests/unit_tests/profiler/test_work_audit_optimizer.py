"""Keep optimizer identities complete for actual single and chained optimizers."""

import ast
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("optimizer_work_audit",
    ROOT / "tests/integration/megatron_fidelity/audit_old_dense_work.py")
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def chained_optimizer(children):
    path = ROOT / "megatron/core/optimizer/optimizer.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ChainedOptimizer")
    scope = {"MegatronOptimizer": object, "List": List, "ShardedStateDict": dict, "math": math,
             "torch": torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    return scope["ChainedOptimizer"](children)


def adam(value):
    parameter = torch.nn.Parameter(torch.tensor([value], dtype=torch.float32))
    optimizer = torch.optim.Adam([parameter], lr=0.01)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    return SimpleNamespace(param_groups=optimizer.param_groups, state=optimizer.state)


@pytest.mark.parametrize("child_count", [1, 2])
def test_optimizer_state_contains_each_actual_child(child_count):
    children = [adam(float(index + 1)) for index in range(child_count)]
    optimizer = children[0] if child_count == 1 else chained_optimizer(children)
    expected = [group for child in children for group in AUDIT.optimizer_state_identities(child)]
    actual = AUDIT.optimizer_state_identities(optimizer)
    assert actual == expected
    assert len(actual) == child_count
    assert all(set(group["parameters"][0]["state"]) == {"step", "exp_avg", "exp_avg_sq"}
               for group in actual)
    if child_count == 2:
        assert actual[0]["parameters"][0]["main_parameter"] != actual[1]["parameters"][0]["main_parameter"]
