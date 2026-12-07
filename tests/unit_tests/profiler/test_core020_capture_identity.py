"""Exercise optimizer reset identities through installed capture and trace conversion."""

import ast
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import importlib.util
import inspect
import math
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
CAPTURE = ROOT / "megatron/profiler/core020_capture.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def capture_runtime(monkeypatch):
    cmd = load_module("identity_cmd", ROOT / "megatron/profiler/cmd.py")
    converter = load_module("identity_converter", ROOT / "tests/integration/megatron_fidelity/build_active_compute_trace.py")
    schedules = SimpleNamespace(forward_step=lambda: None, backward_step=lambda: None,
        forward_step_calc_loss=lambda: None)
    training = SimpleNamespace(train_step=lambda: None)
    groups = SimpleNamespace(get_pipeline_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_context_parallel_group=lambda check_initialized=False: None)
    bucket = SimpleNamespace(start_grad_sync=lambda: None, finish_grad_sync=lambda: None)
    finalization = SimpleNamespace(_allreduce_non_tensor_model_parallel_grads=lambda: None,
        _allreduce_embedding_grad=lambda: None)
    namespace = dict(ExitStack=ExitStack, contextmanager=contextmanager, nullcontext=nullcontext,
        wraps=wraps, inspect=inspect, math=math, time=time, SimpleNamespace=SimpleNamespace,
        patch=patch, torch=torch, schedules=schedules, training=training, parallel_state=groups,
        get_args=lambda: SimpleNamespace(rank=0, context_parallel_size=1),
        get_num_microbatches=lambda: 1, _ParamAndGradBucketGroup=bucket,
        gradient_finalization=finalization, P2PCommunicator=SimpleNamespace(_communicate=lambda: None),
        PARALLEL_COLLECTIVES={},
        layers=SimpleNamespace(dist_all_gather_func=None, dist_reduce_scatter_func=None),
        mappings=SimpleNamespace(dist_all_gather_func=None, dist_reduce_scatter_func=None))
    tree = ast.parse(CAPTURE.read_text())
    capture_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                         and node.name == "CoarseCapture")
    exec(compile(ast.Module(body=[capture_class], type_ignores=[]), str(CAPTURE), "exec"), namespace)
    # Import only the production class: native Megatron imports require the GPU runtime.
    # CMD, operation, installed, observed and trace conversion remain production code.
    active = []
    phases = []
    activities = []
    clock = [0]

    class Event:
        def __init__(self, enable_timing):
            self.tick = None

        def record(self):
            clock[0] += 1
            self.tick = clock[0]

        def synchronize(self):
            pass

        def elapsed_time(self, stop):
            return float(stop.tick - self.tick)

    def push(label):
        active.append(label)
        if "|phase=" in label:
            phases.append({"start": len(phases) * 1000, "end": len(phases) * 1000 + 100,
                "fields": dict(part.split("=", 1) for part in label.split("|")[1:])})

    def activity():
        label = next(label for label in reversed(active) if "|phase=compute" in label)
        fields = dict(part.split("=", 1) for part in label.split("|")[1:])
        start = len(activities) * 1_000_000
        activities.append(dict(kind="compute", activity="kernel", cmd_uid=fields["cmd_uid"],
            launch_ns=start, start_ns=start, end_ns=start + 250_000))

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cmd.nvtx, "range_push", push)
    monkeypatch.setattr(cmd.nvtx, "range_pop", active.pop)
    monkeypatch.setattr(torch.autograd.profiler, "emit_nvtx", nullcontext)
    cmd.CMD.reset_current_cmd()
    yield SimpleNamespace(capture_type=namespace["CoarseCapture"], cmd=cmd.CMD, training=training,
        converter=converter, activity=activity, active=active, phases=phases, activities=activities)
    cmd.CMD.reset_current_cmd()


def run_step(runtime, mode, chunks=1, warmups=0, steps=1, failure=None):
    capture = runtime.capture_type(runtime.cmd, warmups, mode)
    calls = []
    values = [torch.ones(2) for _ in range(chunks + 1)]
    weights = torch.tensor([1.0])

    def reset(index):
        calls.append(index)
        values[index].zero_()
        if runtime.active and any("|phase=compute" in label for label in runtime.active):
            runtime.activity()
        if failure == index:
            raise RuntimeError("reset failed")
        return values[index]

    models = [SimpleNamespace(zero_grad_buffer=lambda index=index: reset(index),
        forward=lambda: None) for index in range(chunks)]

    def update():
        calls.append("step")
        weights.add_(1)
        if any("|phase=compute" in label for label in runtime.active):
            runtime.activity()
        return True, 1.0, None

    optimizer = SimpleNamespace(zero_grad=lambda: reset(chunks), step=update)
    originals = [model.zero_grad_buffer for model in models] + [optimizer.zero_grad, optimizer.step]

    def train_step(model, optimizer, config, iteration):
        for chunk in model:
            assert chunk.zero_grad_buffer() is values[model.index(chunk)]
        assert optimizer.zero_grad() is values[-1]
        return optimizer.step()

    runtime.training.train_step = train_step
    entry = SimpleNamespace(get_batch=lambda: None)
    try:
        with capture.installed(entry):
            for ordinal in range(steps):
                runtime.training.train_step(models, optimizer,
                    SimpleNamespace(grad_sync_func=None, finalize_model_grads_func=None), iteration=ordinal)
    finally:
        assert runtime.training.train_step is train_step
        assert originals == [model.zero_grad_buffer for model in models] + [optimizer.zero_grad, optimizer.step]
        assert not runtime.active and capture.active_command is None and runtime.cmd.get_current_cmd() is None
        assert capture.current is None
    return capture, calls, values, weights


def test_installed_resets_retain_compute_identity_in_complete_trace(capture_runtime):
    runtime = capture_runtime
    capture, calls, values, weights = run_step(runtime, "on_nvtx")
    step = dict(qualified=True, label="dense_native_sample|rank=0|sample=0",
        activities=runtime.activities, phase_ranges=runtime.phases, replay_io={})
    # This is the real converter's historical failure boundary, using identities
    # emitted by the real installed wrappers rather than hand-written trace rows.
    lines = capture.traces[0]
    corrected, converted = runtime.converter.convert_trace(lines, step)
    assert calls == [0, 1, "step"]
    assert all(torch.equal(value, torch.zeros_like(value)) for value in values)
    assert weights.item() == 2
    assert capture.samples[0]["optimizer_count"] == 1
    assert len(lines) == len(corrected) == len(converted["commands"]) == 3
    assert [row["trace"] for row in capture.samples[0]["commands"]] == lines
    assert {row["cmd_uid"] for row in converted["commands"]} == {
        row["cmd_uid"] for row in runtime.activities}
    parsed = [runtime.converter.trace_utils.parse_trace_line(line)[2] for line in lines]
    assert [row["batch_id"] for row in parsed] == [0, 1, 2]
    assert [row["mg_state"] for row in parsed] == [None, None, "finalize"]
    assert converted["compute_active_ms"] == 0.75
    assert all(row["active_ms"] == 0.25 for row in converted["commands"])
    # A genuinely missing compute identity must still be refused.
    with pytest.raises(ValueError, match="Compute commands are absent from the complete profiler trace"):
        runtime.converter.convert_trace(lines[1:], step)


@pytest.mark.parametrize("mode", ["off", "on", "nvtx", "on_nvtx"])
def test_resets_keep_work_and_mode_specific_measurement_identity(capture_runtime, mode):
    runtime = capture_runtime
    capture, calls, values, weights = run_step(runtime, mode, warmups=1, steps=2)
    assert calls == [0, 1, "step"] * 2
    assert weights.item() == 3
    assert all(torch.equal(value, torch.zeros_like(value)) for value in values)
    assert [sample["optimizer_count"] for sample in capture.samples] == [1, 1]
    assert [sample["measured"] for sample in capture.samples] == [False, True]
    assert capture.samples[0]["commands"] == []
    expected = 3 if mode in ("on", "on_nvtx") else 0
    commands = capture.samples[1]["commands"]
    assert len(commands) == len(capture.traces.get(0, [])) == expected
    assert all(row["name"] == "optimizer_step" for row in commands)
    assert len(runtime.activities) == (3 if mode in ("nvtx", "on_nvtx") else 0)


@pytest.mark.parametrize("failure", [0, 1])
def test_reset_failure_propagates_and_restores_capture(capture_runtime, failure):
    runtime = capture_runtime
    with pytest.raises(RuntimeError, match="reset failed"):
        run_step(runtime, "on_nvtx", failure=failure)
    assert runtime.cmd.get_current_cmd() is None and runtime.active == []
