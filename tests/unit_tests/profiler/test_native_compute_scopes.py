"""Execute native operation bodies to verify their compute and communication scopes."""

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]


def function_body(path, name):
    tree = ast.parse((ROOT / path).read_text())
    return next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == name).body


def command_scopes(enabled):
    active = [None]

    class Command:
        def __init__(self, **kwargs):
            self.fields = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        @staticmethod
        def get_current_cmd():
            return Command() if enabled else None

        @contextmanager
        def phase_range(self, phase, extra_tags=None):
            previous = active[0]
            if enabled:
                active[0] = phase
            try:
                yield
            finally:
                active[0] = previous

    return Command, active


@pytest.mark.parametrize("observed", [False, True])
def test_native_zero_grad_is_optimizer_compute(observed):
    body = function_body("megatron/training/training.py", "train_step")
    boundary = next(index for index, node in enumerate(body)
                    if isinstance(node, ast.If) and isinstance(node.test, ast.Compare))
    command, active = command_scopes(observed)
    calls = []
    chunk = SimpleNamespace(zero_grad_buffer=lambda: calls.append(("buffer", active[0])))
    optimizer = SimpleNamespace(zero_grad=lambda: calls.append(("optimizer", active[0])))
    resolved = SimpleNamespace(simu_rank=0, stage_operations_trace={},
        simu_micro_batch_ids={}, simu_stage_id=0, simu_start=True, trace_start=6, current_iter=5)
    namespace = {"get_args": lambda: resolved, "get_timers": lambda: None,
        "model": [chunk], "optimizer": optimizer, "CMD": command}
    exec(compile(ast.Module(body=body[:boundary], type_ignores=[]), "native_zero_grad", "exec"), namespace)
    phase = "compute" if observed else None
    assert calls == [("buffer", phase), ("optimizer", phase)]
    assert active[0] is None
    assert namespace["zero_grad_cmd"].fields["mg_state"] is None


@pytest.mark.parametrize("observed", [False, True])
def test_native_model_forward_is_compute(observed):
    body = function_body("pretrain_llama.py", "forward_step")
    block = next(node for node in body if isinstance(node, ast.With))
    command, active = command_scopes(observed)
    phases = []
    model = Mock(side_effect=lambda *args, **kwargs: phases.append(active[0]) or "output")
    namespace = {"cmd": command(), "nvtx": SimpleNamespace(range_push=Mock(), range_pop=Mock()),
        "model": model, "tokens": "tokens", "position_ids": "positions",
        "attention_mask": "attention", "labels": "labels"}
    exec(compile(ast.Module(body=[block], type_ignores=[]), "native_forward", "exec"), namespace)
    assert phases == ["compute" if observed else None]
    assert namespace["output_tensor"] == "output"
    model.assert_called_once_with("tokens", "positions", "attention", labels="labels")
    assert active[0] is None


@pytest.mark.parametrize("observed", [False, True])
def test_native_nonfinite_reduce_is_communication(observed):
    body = function_body("megatron/core/optimizer/optimizer.py", "_unscale_main_grads_and_check_for_nan")
    command, active = command_scopes(observed)
    phases = []
    found_inf = SimpleNamespace(fill_=Mock(), item=lambda: 0.0)
    group = object()
    optimizer = SimpleNamespace(_collect_main_grad_data_for_unscaling=lambda: ["grad"],
        found_inf=found_inf, grad_scaler=SimpleNamespace(inv_scale="scale"),
        get_model_parallel_group=lambda: group)
    all_reduce = Mock(side_effect=lambda *args, **kwargs: phases.append(active[0]))
    torch = SimpleNamespace(_amp_foreach_non_finite_check_and_unscale_=Mock(),
        distributed=SimpleNamespace(all_reduce=all_reduce, ReduceOp=SimpleNamespace(MAX="MAX")))
    function = ast.FunctionDef(name="unscale", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body, decorator_list=[])
    def scalar(input_, op, group):
        with command().phase_range("comm"):
            return torch.distributed.all_reduce(input_, op=op, group=group)

    namespace = {"CMD": command, "torch": torch, "nullcontext": nullcontext,
                 "_all_reduce_optimizer_scalar": scalar}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 "native_nonfinite", "exec"), namespace)
    assert namespace["unscale"](optimizer) is False
    assert phases == ["comm" if observed else None]
    all_reduce.assert_called_once_with(found_inf, op="MAX", group=group)
    torch._amp_foreach_non_finite_check_and_unscale_.assert_called_once_with(["grad"], found_inf, "scale")
    assert active[0] is None
