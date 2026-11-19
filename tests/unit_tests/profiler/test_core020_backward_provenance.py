"""Exercise native-style late loss scaling through the capture's installed seam."""

import ast
import importlib.util
import inspect
import math
import time
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("core020_provenance_cmd", ROOT / "megatron/profiler/cmd.py")
cmd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmd_module)
CMD = cmd_module.CMD


@pytest.fixture
def native_capture():
    autograd_backward = torch.autograd.backward

    @wraps(autograd_backward)
    def retained_backward(*args, **kwargs):
        return autograd_backward(*args, **kwargs, retain_graph=True)

    def custom_backward(output, grad_output):
        torch.autograd.Variable._execution_engine.run_backward(
            (output,), (torch.ones_like(output) if grad_output is None else grad_output,),
            True, False, (), allow_unreachable=True, accumulate_grad=True)

    def backward_step(input_tensor, output_tensor, output_tensor_grad, config):
        input_tensor.retain_grad()
        outputs = output_tensor if isinstance(output_tensor, list) else [output_tensor]
        gradients = output_tensor_grad if isinstance(output_tensor_grad, list) else [output_tensor_grad]
        if gradients[0] is None and config.grad_scale_func is not None:
            outputs[0] = config.grad_scale_func(outputs[0])
        if outputs[0].requires_grad:
            if config.deallocate_pipeline_outputs:
                schedules.custom_backward(outputs[0], gradients[0])
            else:
                torch.autograd.backward(outputs[0], grad_tensors=gradients[0])
        return input_tensor.grad

    schedules = SimpleNamespace(backward_step=backward_step, custom_backward=custom_backward,
        forward_step=lambda: None, forward_step_calc_loss=lambda is_last_stage: None)
    training = SimpleNamespace(train_step=lambda: None)
    tree = ast.parse((ROOT / "megatron/profiler/core020_capture.py").read_text())
    capture_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                         and node.name == "CoarseCapture")
    namespace = dict(ExitStack=ExitStack, contextmanager=contextmanager, nullcontext=nullcontext,
        wraps=wraps, inspect=inspect, math=math, time=time, SimpleNamespace=SimpleNamespace,
        patch=patch, torch=torch, schedules=schedules, training=training)
    exec(compile(ast.Module(body=[capture_class], type_ignores=[]),
                 str(ROOT / "megatron/profiler/core020_capture.py"), "exec"), namespace)
    CMD.reset_current_cmd()
    with patch.object(torch.autograd, "backward", retained_backward):
        yield SimpleNamespace(capture_type=namespace["CoarseCapture"], schedules=schedules,
            backward_step=backward_step, custom_backward=custom_backward,
            autograd_backward=autograd_backward, retained_backward=retained_backward)
    CMD.reset_current_cmd()


def capture_for(native_capture, phase_enabled):
    capture = native_capture.capture_type(CMD, 0, "nvtx" if phase_enabled else "off")
    capture.rank = 2
    capture.stage = 1
    capture.state = "steady"
    capture.microbatches = 1
    capture.warmup_microbatches = 0
    capture.current = dict(ordinal=0, backward_count=0, commands=[])
    return capture


@pytest.mark.parametrize("deallocate", [False, True])
@pytest.mark.parametrize("phase_enabled", [False, True])
def test_late_native_loss_scale_root_is_labeled_and_hooks_are_removed(
    native_capture, deallocate, phase_enabled
):
    capture = capture_for(native_capture, phase_enabled)
    value = torch.tensor([2.0, 3.0], requires_grad=True)
    output = value.square().sum()
    scaled_outputs = []

    def scale_loss(loss):
        scaled = torch.tensor([8.0]) * loss
        scaled_outputs.append(scaled)
        return scaled

    config = SimpleNamespace(grad_scale_func=scale_loss, deallocate_pipeline_outputs=deallocate)
    active = []
    pushes = []
    pops = []

    def push(label):
        active.append(label)
        pushes.append(label)

    def pop():
        pops.append(active.pop())

    with patch.object(cmd_module.nvtx, "range_push", push), \
            patch.object(cmd_module.nvtx, "range_pop", pop), \
            patch.object(torch.cuda, "Event") as event, \
            patch.object(torch.cuda, "synchronize") as sync:
        with capture.installed(SimpleNamespace()):
            result = native_capture.schedules.backward_step(value, output, None, config)
        assert result is value.grad
        assert torch.equal(result, torch.tensor([32.0, 48.0]))
        assert config.grad_scale_func is scale_loss
        assert len(scaled_outputs) == 1
        node_labels = [label for label in pushes if "autograd_node=" in label]
        if phase_enabled:
            assert len(node_labels) == 8
            for name in ("MulBackward0", "SumBackward0", "PowBackward0", "torch::autograd::AccumulateGrad"):
                labels = [label for label in node_labels if "autograd_node=" + name in label]
                assert len(labels) == 2
                assert all("op=backward_step" in label for label in labels)
                assert sum("|phase=compute" in label for label in labels) == 1
                command_uid = pushes[0].split("|cmd_uid=", 1)[1].split("|", 1)[0]
                assert all("|cmd_uid=" + command_uid in label for label in labels)
        else:
            assert pushes == []
        assert active == []
        assert len(pushes) == len(pops)
        pushes.clear()
        native_capture.autograd_backward(scaled_outputs[0])
        assert pushes == []
        assert torch.equal(value.grad, torch.tensor([64.0, 96.0]))
        event.assert_not_called()
        sync.assert_not_called()
    assert native_capture.schedules.backward_step is native_capture.backward_step
    assert native_capture.schedules.custom_backward is native_capture.custom_backward
    assert torch.autograd.backward is native_capture.retained_backward
    assert CMD.get_current_cmd() is None


def test_phase_disabled_does_not_patch_engine_entries_or_register_hooks(native_capture):
    capture = capture_for(native_capture, False)
    capture.cmd_args.trace_kernel_ground_truth = True
    value = torch.tensor([2.0, 3.0], requires_grad=True)

    def scale_loss(output):
        assert torch.autograd.backward is native_capture.retained_backward
        assert native_capture.schedules.custom_backward is native_capture.custom_backward
        return torch.tensor([8.0]) * output

    config = SimpleNamespace(grad_scale_func=scale_loss, deallocate_pipeline_outputs=False)
    with patch.object(CMD, "autograd_provenance") as provenance, \
            patch.object(cmd_module.nvtx, "range_push") as push, \
            patch.object(cmd_module.nvtx, "range_pop") as pop:
        with capture.installed(SimpleNamespace()):
            native_capture.schedules.backward_step(value, value.square().sum(), None, config)
    provenance.assert_not_called()
    assert push.call_count == pop.call_count == 1
    assert "autograd_node=" not in push.call_args.args[0]
    assert torch.equal(value.grad, torch.tensor([32.0, 48.0]))


def test_backward_failure_restores_hooks_and_engine_entry(native_capture):
    capture = capture_for(native_capture, True)
    value = torch.tensor([2.0, 3.0], requires_grad=True)
    output = value.square().sum()
    config = SimpleNamespace(grad_scale_func=None, deallocate_pipeline_outputs=False)
    engine = Mock(side_effect=RuntimeError("backward failed"))
    labels = []
    with patch.object(torch.autograd, "backward", engine), \
            patch.object(cmd_module.nvtx, "range_push", labels.append), \
            patch.object(cmd_module.nvtx, "range_pop", labels.pop):
        with capture.installed(SimpleNamespace()):
            with pytest.raises(RuntimeError, match="backward failed"):
                native_capture.schedules.backward_step(value, output, None, config)
        assert torch.autograd.backward is engine
        assert labels == []
        with patch.object(cmd_module.nvtx, "range_push") as push:
            native_capture.autograd_backward(output)
        push.assert_not_called()
    assert torch.equal(value.grad, torch.tensor([4.0, 6.0]))
    assert native_capture.schedules.backward_step is native_capture.backward_step
    assert CMD.get_current_cmd() is None
