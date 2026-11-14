"""Exercise singleton gradients and fixed, non-associative four-rank scalar sums."""

import copy
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay
from qualify_qwen_optimizer_inputs import scalar_schedule


def scalar_inputs(directory, step=0):
    members = [0, 1, 4, 5]
    inputs = [torch.tensor([value]) for value in (1e20, -1e20, 3.0, 4.0)]
    for rank, value in zip(members, inputs):
        capture = DenseReductionCapture(directory, rank, step)
        tensor = value.clone()
        capture.all_reduce(tensor, "SUM", members, lambda: tensor.fill_(7.0))
        capture.finish()
    schedule = {"native_input_directory": str(directory), "passed": True, "execution_completed": True,
                "groups": [{"members": members, "steps": [step], "tree": "(((0+1)+2)+3)"}]}
    return members, inputs, schedule


def test_singleton_gradient_preserves_local_values_and_consumes_the_native_boundary(tmp_path):
    value = torch.tensor([2.0, -3.0])
    capture = DenseReductionCapture(tmp_path, 3, 0)
    capture.all_reduce(value, "SUM", [3], lambda: None)
    capture.finish()
    replay = DenseReductionReplay(tmp_path, 3, 0)
    replay.all_reduce(value, "SUM", [3])
    assert torch.equal(value, torch.tensor([2.0, -3.0]))
    assert replay.finish()[0]["output_exact"]
    with pytest.raises(ValueError, match="more collectives"):
        replay.all_reduce(value, "SUM", [3])


@pytest.mark.parametrize("position", range(4))
def test_scalar_sum_uses_one_qualified_tree_for_each_rank(tmp_path, position):
    members, inputs, schedule = scalar_inputs(tmp_path)
    replay = DenseReductionReplay(tmp_path, members[position], 0, scalar_schedule=schedule)
    replay.all_reduce(inputs[position], "SUM", members)
    assert inputs[position].item() == 7.0
    assert replay.finish()[0]["output_exact"]


@pytest.mark.parametrize("change", ["unqualified", "directory", "step", "local", "tree", "missing"])
def test_scalar_replay_refuses_invalid_inputs_or_qualification(tmp_path, change):
    members, inputs, schedule = scalar_inputs(tmp_path)
    message = ""
    if change == "unqualified":
        schedule["passed"] = False
        message = "unqualified"
    elif change == "directory":
        schedule["native_input_directory"] = str(tmp_path / "other")
        message = "different native operands"
    elif change == "step":
        schedule["groups"][0]["steps"] = [1]
        message = "absent"
    elif change == "local":
        inputs[0].mul_(2)
        message = "input differs"
    elif change == "tree":
        schedule["groups"][0]["tree"] = "(((0+2)+1)+3)"
        message = "differs from native"
    elif change == "missing":
        schedule = None
        message = "qualified scalar schedule"
    replay = DenseReductionReplay(tmp_path, members[0], 0, scalar_schedule=schedule)
    with pytest.raises(ValueError, match=message):
        replay.all_reduce(inputs[0], "SUM", members)
    with pytest.raises(ValueError, match="every native collective"):
        replay.finish()


def inspection():
    scalar = {"members": [0, 1, 4, 5], "op": "SUM", "dtype": "torch.float32", "shape": [1],
              "step": 0, "ordinal": 2, "candidates": [
                  {"tree": "(((0+1)+2)+3)", "output_exact": True},
                  {"tree": "((0+1)+(2+3))", "output_exact": True}]}
    later = copy.deepcopy(scalar)
    later["step"] = 1
    return {"execution_completed": True, "groups": [
        {"members": [0], "exact_reconstruction": True},
        {"members": [0, 2], "exact_reconstruction": True}, scalar, later]}


def test_qualification_selects_one_tree_matching_all_captured_scalars(tmp_path):
    observed = inspection()
    observed["groups"][-1]["candidates"][0]["output_exact"] = False
    report = scalar_schedule(observed, tmp_path, 2)
    assert report["passed"]
    assert report["groups"][0]["tree"] == "((0+1)+(2+3))"
    assert all(check["fixed_tree_exact"] for check in report["groups"][0]["checks"])


def test_qualification_refuses_scalars_with_no_common_tree(tmp_path):
    observed = inspection()
    observed["groups"][2]["candidates"][1]["output_exact"] = False
    observed["groups"][-1]["candidates"][0]["output_exact"] = False
    report = scalar_schedule(observed, tmp_path, 2)
    assert not report["passed"]
    assert report["groups"][0]["tree"] is None


def test_qualification_rejects_missing_steps_or_failed_dp_reductions(tmp_path):
    observed = inspection()
    observed["groups"].pop()
    assert not scalar_schedule(observed, tmp_path, 2)["passed"]
    observed = inspection()
    observed["groups"][1]["exact_reconstruction"] = False
    assert not scalar_schedule(observed, tmp_path, 2)["passed"]
    observed = inspection()
    observed["groups"][2]["shape"] = [2]
    with pytest.raises(ValueError, match="FP32 scalar SUM"):
        scalar_schedule(observed, tmp_path, 2)
