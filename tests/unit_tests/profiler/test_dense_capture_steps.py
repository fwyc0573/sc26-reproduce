"""Verify complete-step trace slices at the capture wrapper's actual call sites."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/integration/megatron_fidelity/capture_old_dense_controls.py"


def capture_hooks(resolved):
    tree = ast.parse(SCRIPT.read_text())
    functions = {node.name: node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name in ("forward", "zero")}
    for function in functions.values():
        function.decorator_list = []
    scope = ast.parse("""
def hooks():
    current = None
    started = None
    sample_range = None
    def read():
        return current
    return forward, zero, read
""").body[0]
    scope.body[-1:-1] = [functions["forward"], functions["zero"]]
    namespace = {
        "get_args": lambda: resolved,
        "torch": SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock(),
            nvtx=SimpleNamespace(range_start=Mock(return_value=1), range_end=Mock()))),
        "report": {"samples": []},
        "time": SimpleNamespace(perf_counter=Mock(side_effect=[1.0, 1.01, 2.0, 2.02])),
        "original_forward": Mock(), "original_zero": Mock(),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[scope], type_ignores=[])),
                 str(SCRIPT), "exec"), namespace)
    return namespace["hooks"](), namespace


@pytest.mark.parametrize("trace", [False, True])
def test_trace_slice_keeps_metadata_and_does_not_mix_steps(trace):
    resolved = SimpleNamespace(fake_current_rank_id=0, simu_start=True,
        iteration=0, current_iter=0, stage_operations_trace={0: ["previous-step"]})
    (forward, zero, read), namespace = capture_hooks(resolved)
    forward()
    forward()
    if trace:
        resolved.stage_operations_trace[0].extend(["first-forward", "first-backward",
                                                  "ep_allreduce-without-cmd-exit"])
    zero()
    first = namespace["report"]["samples"][0]
    assert first["forward_count"] == 2
    assert first["trace_records"] == (["first-forward", "first-backward",
        "ep_allreduce-without-cmd-exit"] if trace else [])
    assert read() is None
    resolved.iteration = 1
    forward()
    if trace:
        resolved.stage_operations_trace[0].extend(["second-forward", "second-optimizer"])
    zero()
    second = namespace["report"]["samples"][1]
    assert second["trace_records"] == (["second-forward", "second-optimizer"] if trace else [])
    assert first["trace_records"] == (["first-forward", "first-backward",
        "ep_allreduce-without-cmd-exit"] if trace else [])
    assert namespace["torch"].cuda.synchronize.call_count == 4
