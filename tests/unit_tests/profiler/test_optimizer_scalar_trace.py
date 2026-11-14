"""Exercise actual optimizer scalar callers with the production CMD decorator."""

import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Union

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("optimizer_scalar_cmd", ROOT / "megatron/profiler/cmd.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
CMD = module.CMD


class Event:
    def __init__(self, **kwargs):
        pass

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 0.12


def actual_optimizer_callers(monkeypatch):
    scope = {"CMD": CMD, "torch": torch, "nullcontext": nullcontext,
             "List": List, "Optional": Optional, "Union": Union, "inf": torch.inf}
    names = {"_all_reduce_optimizer_scalar", "clip_grad_norm_fp32", "count_zeros_fp32"}
    tree = ast.parse((ROOT / "megatron/core/optimizer/clip_grads.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "megatron/core/optimizer/clip_grads.py"), "exec"), scope)
    tree = ast.parse((ROOT / "megatron/core/optimizer/optimizer.py").read_text())
    unscale = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                   and node.name == "_unscale_main_grads_and_check_for_nan")
    exec(compile(ast.Module(body=[unscale], type_ignores=[]), "optimizer_unscale", "exec"), scope)
    real_tensor = torch.tensor

    def tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    scope["amp_C"] = SimpleNamespace(multi_tensor_l2norm="l2norm")
    scope["multi_tensor_applier"] = lambda *args: (torch.tensor([5.0]), None)
    return scope


@pytest.mark.parametrize("scaling,timing", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("caller,expected_op", [
    ("norm_l2", torch.distributed.ReduceOp.SUM),
    ("norm_inf", torch.distributed.ReduceOp.MAX),
    ("zeros", torch.distributed.ReduceOp.SUM),
    ("found_inf", torch.distributed.ReduceOp.MAX),
])
def test_scalar_callers_record_mp_and_still_invoke_strict_replay(monkeypatch, scaling, timing, caller, expected_op):
    scope = actual_optimizer_callers(monkeypatch)
    command = CMD(rank_id=1, mg_state=None, name_cmd="optimizer_step", simu_start=True,
        trace_start=0, current_iter=0, args=SimpleNamespace(do_trace=timing,
        trace_subop_sync_mode="event", is_scaling_mode=scaling, kernel_ground_truth=False))
    calls = []
    group = object()

    def replay(input_, op, group):
        calls.append((input_, op, group))
        input_.fill_(25.0 if caller == "norm_l2" else 0.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", replay)
    CMD.set_current_cmd(command)
    try:
        if caller == "norm_l2":
            result = scope["clip_grad_norm_fp32"]([], [torch.tensor([3., 4.])], 100.,
                model_parallel_group=group)
            assert result == 5.0
        elif caller == "norm_inf":
            scope["clip_grad_norm_fp32"]([], [torch.tensor([3., 4.])], 100.,
                norm_type=torch.inf, model_parallel_group=group)
        elif caller == "zeros":
            assert scope["count_zeros_fp32"]([], group) == 0.0
        else:
            monkeypatch.setattr(torch, "_amp_foreach_non_finite_check_and_unscale_", lambda *args: None)
            optimizer = SimpleNamespace(found_inf=torch.zeros(1),
                _collect_main_grad_data_for_unscaling=lambda: [],
                grad_scaler=SimpleNamespace(inv_scale=torch.ones(1)),
                get_model_parallel_group=lambda: group)
            assert scope["_unscale_main_grads_and_check_for_nan"](optimizer) is False
    finally:
        CMD.reset_current_cmd()
    assert len(calls) == 1 and calls[0][1] == expected_op and calls[0][2] is group
    assert len(command.sub_operations) == (1 if timing else 0)
    if timing:
        line = command.sub_operations[0]
        assert "group=mp" in line and "comm_func=allreduce" in line
        assert "input__shape=[1]" in line and "input__dtype=torch.float32" in line
        assert f"duration={0.0 if scaling else 0.12}" in line


def test_scalar_trace_propagates_first_strict_refusal(monkeypatch):
    scope = actual_optimizer_callers(monkeypatch)
    calls = []

    def refusal(*args, **kwargs):
        calls.append(1)
        raise ValueError("Fake local collective input differs from native; replay refused")

    monkeypatch.setattr(torch.distributed, "all_reduce", refusal)
    command = CMD(rank_id=1, mg_state=None, name_cmd="optimizer_step", simu_start=True,
        trace_start=0, current_iter=0, args=SimpleNamespace(do_trace=True,
        trace_subop_sync_mode="event", is_scaling_mode=True))
    CMD.set_current_cmd(command)
    try:
        with pytest.raises(ValueError, match="replay refused"):
            scope["count_zeros_fp32"]([], object())
    finally:
        CMD.reset_current_cmd()
    assert calls == [1] and command.sub_operations == []
