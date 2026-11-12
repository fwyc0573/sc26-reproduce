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
@pytest.mark.parametrize("nvtx", [False, True])
def test_trace_slice_keeps_metadata_and_does_not_mix_steps(trace, nvtx):
    resolved = SimpleNamespace(fake_current_rank_id=0, simu_start=True,
        iteration=0, current_iter=0, trace_kernel_ground_truth=nvtx,
        stage_operations_trace={0: ["previous-step"]})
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
    assert namespace["torch"].cuda.nvtx.range_start.call_count == (2 if nvtx else 0)
    assert namespace["torch"].cuda.nvtx.range_end.call_count == (2 if nvtx else 0)


def strict_timing_inputs():
    samples = [{"ordinal": ordinal, "measured": ordinal >= 1,
        "forward_count": 4, "backward_count": 4, "finalization_count": 1,
        "optimizer_count": 1, "optimizer": {"update_successful": True,
            "grad_norm_finite": True, "grad_norm": 100.0 + ordinal},
        "wall_ms": 200.0 + ordinal} for ordinal in range(3)]
    replay = {"completed": True, "steps": [{"step": ordinal, "collectives": [
        {"local_input_exact": True, "output_exact": True} for _ in range(4)]}
        for ordinal in range(3)]}
    native = [{"optimizer_norm": 100.0 + ordinal} for ordinal in range(3)]
    return samples, replay, native


def strict_timing_summary():
    script = ROOT / "tests/integration/megatron_fidelity/run_old_dense_controls.py"
    tree = ast.parse(script.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "summarize_strict_samples")
    from statistics import median
    namespace = {"median": median}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
    return namespace[function.name]


def test_strict_timing_summary_keeps_measured_window():
    samples, replay, native = strict_timing_inputs()
    actual = strict_timing_summary()(samples, replay, native, 1, 2)
    assert actual["qualified_work"] is True
    assert actual["wall_samples_ms"] == [201.0, 202.0]
    assert actual["wall_median_ms"] == 201.5


@pytest.mark.parametrize("fault", ["sample_missing", "replay_missing", "native_missing",
    "collective_missing", "local_mismatch", "output_mismatch", "norm_mismatch",
    "skipped_optimizer", "nonfinite", "incomplete_forward", "incomplete_finalization",
    "replay_incomplete", "wrong_ordinal", "wrong_window"])
def test_strict_timing_summary_rejects_incomplete_native_work(fault):
    samples, replay, native = strict_timing_inputs()
    if fault == "sample_missing":
        samples.pop()
    elif fault == "replay_missing":
        replay["steps"].pop()
    elif fault == "native_missing":
        native.pop()
    elif fault == "collective_missing":
        replay["steps"][1]["collectives"].pop()
    elif fault == "local_mismatch":
        replay["steps"][1]["collectives"][0]["local_input_exact"] = False
    elif fault == "output_mismatch":
        replay["steps"][1]["collectives"][0]["output_exact"] = False
    elif fault == "norm_mismatch":
        samples[1]["optimizer"]["grad_norm"] += 1
    elif fault == "skipped_optimizer":
        samples[1]["optimizer"]["update_successful"] = False
    elif fault == "nonfinite":
        samples[1]["optimizer"]["grad_norm_finite"] = False
    elif fault == "incomplete_forward":
        samples[1]["forward_count"] = 3
    elif fault == "incomplete_finalization":
        samples[1]["finalization_count"] = 0
    elif fault == "replay_incomplete":
        replay["completed"] = False
    elif fault == "wrong_ordinal":
        samples[1]["ordinal"] = 2
    elif fault == "wrong_window":
        samples[1]["measured"] = False
    with pytest.raises(ValueError, match="incomplete or mismatched native work"):
        strict_timing_summary()(samples, replay, native, 1, 2)
