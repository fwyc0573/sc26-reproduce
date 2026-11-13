"""Verify trace controls at the CMD, decorator, and asynchronous call sites."""

import importlib.util
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


cmd_path = Path(__file__).resolve().parents[3] / "megatron/profiler/cmd.py"
spec = importlib.util.spec_from_file_location("test_cmd_trace_controls", cmd_path)
cmd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmd_module)
CMD = cmd_module.CMD


@CMD.get_trace_decorator()
def compute(value):
    return value + 1


@CMD.get_trace_decorator(comm_func="allreduce")
def collective(value):
    return value + 1


def build_cmd(do_trace=True, simu_start=True, current_iter=1, nvtx=False):
    return CMD(
        rank_id=0,
        mg_state="steady",
        name_cmd="forward_step",
        use_cuda=True,
        stage_operations_trace_dict={},
        micro_batch_ids_dict={"forward_step": -1},
        stage_id=0,
        simu_start=simu_start,
        trace_start=2,
        current_iter=current_iter,
        args=SimpleNamespace(
            do_trace=do_trace,
            trace_subop_sync_mode="global",
            trace_cmd_sync_mode="global",
            trace_kernel_ground_truth=nvtx,
            trace_kernel_ground_truth_phase=nvtx,
            trace_kernel_boundary_sync_mode="global",
            is_scaling_mode=False,
        ),
    )


@pytest.fixture(autouse=True)
def reset_trace_state():
    CMD.reset_current_cmd()
    CMD.set_current_profile_sign(False)
    CMD.temp_async_records.clear()
    yield
    CMD.reset_current_cmd()
    CMD.temp_async_records.clear()


@pytest.fixture
def cuda_calls():
    with ExitStack() as stack:
        calls = SimpleNamespace()
        calls.event = stack.enter_context(mock.patch.object(cmd_module.torch.cuda, "Event"))
        calls.event.return_value.elapsed_time.return_value = 0.25
        calls.sync = stack.enter_context(mock.patch.object(cmd_module.torch.cuda, "synchronize"))
        calls.push = stack.enter_context(mock.patch.object(cmd_module.nvtx, "range_push"))
        calls.pop = stack.enter_context(mock.patch.object(cmd_module.nvtx, "range_pop"))
        yield calls


def assert_no_timing(cmd, calls):
    calls.event.assert_not_called()
    calls.sync.assert_not_called()
    assert cmd.stage_operations_trace_dict == {}
    assert cmd.sub_operations == []
    assert CMD.get_current_cmd() is None
    assert CMD.temp_async_records == {}


@pytest.mark.parametrize("do_trace,simu_start,current_iter", [
    (False, True, 1),
    (False, False, 1),
    (True, False, 1),
    (True, True, 0),
])
def test_off_and_inactive_window_skip_parent_and_subop_timing(
    do_trace, simu_start, current_iter, cuda_calls
):
    cmd = build_cmd(do_trace, simu_start, current_iter)
    CMD.set_current_cmd(cmd)
    with cmd:
        assert compute(3) == 4
        assert collective(3) == 4
        key = CMD.async_start_trace("collective", {}, {}, comm_func="allreduce")
        CMD.async_end_trace(key)
    assert_no_timing(cmd, cuda_calls)
    cuda_calls.push.assert_not_called()
    cuda_calls.pop.assert_not_called()
    assert cmd.micro_batch_ids_dict == {"forward_step": -1}


@pytest.mark.parametrize("simu_start,current_iter", [(True, 1), (False, 1), (True, 0)])
def test_explicit_duration_update_obeys_trace_control(simu_start, current_iter, cuda_calls):
    cmd = build_cmd(False, simu_start, current_iter)
    cmd.no_trace_update(5.0, 10.0)
    assert_no_timing(cmd, cuda_calls)
    assert cmd.micro_batch_ids_dict == {"forward_step": -1}


def test_nvtx_only_has_ranges_without_events_sync_or_records(cuda_calls):
    cmd = build_cmd(do_trace=False, nvtx=True)
    CMD.set_current_cmd(cmd)
    with cmd:
        assert compute(3) == 4
        with cmd.phase_range("compute"):
            assert collective(3) == 4
        key = CMD.async_start_trace("collective", {}, {}, comm_func="allreduce")
        assert key is None
        CMD.async_end_trace(key)
    assert_no_timing(cmd, cuda_calls)
    labels = [call.args[0] for call in cuda_calls.push.call_args_list]
    assert len(labels) == 3
    assert "|batch=0|" in labels[0]
    assert "|phase=compute" in labels[1]
    assert "|phase=comm" in labels[2]
    assert cuda_calls.pop.call_count == len(labels)


@pytest.mark.parametrize("simu_start,current_iter", [(False, 1), (True, 0)])
def test_nvtx_only_obeys_capture_window(simu_start, current_iter, cuda_calls):
    cmd = build_cmd(False, simu_start, current_iter, nvtx=True)
    CMD.set_current_cmd(cmd)
    with cmd:
        with cmd.phase_range("compute"):
            assert collective(3) == 4
    assert_no_timing(cmd, cuda_calls)
    cuda_calls.push.assert_not_called()
    cuda_calls.pop.assert_not_called()


def test_trace_on_preserves_parent_and_subop_timing(cuda_calls):
    cmd = build_cmd()
    CMD.set_current_cmd(cmd)
    with cmd:
        assert compute(3) == 4
    assert cuda_calls.event.call_count == 2
    assert cuda_calls.event.return_value.record.call_count == 2
    assert cuda_calls.sync.call_count == 2
    assert len(cmd.stage_operations_trace_dict[0]) == 1
    assert len(cmd.sub_operations) == 1
    assert cmd.duration == 0.25
    assert CMD.get_current_cmd() is None


def test_nvtx_only_balances_ranges_on_workload_exception(cuda_calls):
    cmd = build_cmd(do_trace=False, nvtx=True)
    CMD.set_current_cmd(cmd)
    with pytest.raises(RuntimeError, match="workload error"):
        with cmd:
            with cmd.phase_range("compute"):
                raise RuntimeError("workload error")
    assert_no_timing(cmd, cuda_calls)
    assert cuda_calls.push.call_count == cuda_calls.pop.call_count == 2


def test_async_trace_on_still_records_subop(cuda_calls):
    cmd = build_cmd()
    CMD.set_current_cmd(cmd)
    with cmd:
        key = CMD.async_start_trace("collective", {}, {}, comm_func="allreduce")
        assert key is not None
        CMD.async_end_trace(key)
    assert len(cmd.sub_operations) == 1
    assert CMD.temp_async_records == {}
    assert cuda_calls.sync.call_count == 2


def test_autograd_nodes_emit_cmd_identity_without_modifying_gradients(cuda_calls):
    cmd = build_cmd(do_trace=False, nvtx=True)
    weight = cmd_module.torch.tensor(2.0, requires_grad=True)
    output = weight.square()
    with cmd.autograd_provenance(output):
        output.backward(retain_graph=True)
    assert weight.grad.item() == 4.0
    labels = [call.args[0] for call in cuda_calls.push.call_args_list]
    assert any("autograd_node=PowBackward0" in label for label in labels)
    assert any("autograd_node=torch::autograd::AccumulateGrad" in label for label in labels)
    assert all("cmd_uid=" + cmd.cmd_uid in label for label in labels)
    assert cuda_calls.pop.call_count == len(labels)
    cuda_calls.push.reset_mock()
    output.backward()
    cuda_calls.push.assert_not_called()
    cuda_calls.event.assert_not_called()
    cuda_calls.sync.assert_not_called()


def test_autograd_provenance_off_skips_hook_registration(cuda_calls):
    cmd = build_cmd(do_trace=False, nvtx=False)
    weight = cmd_module.torch.tensor(2.0, requires_grad=True)
    output = weight.square()
    with mock.patch.object(cmd_module.torch.autograd.graph.Node, "register_prehook") as register:
        with cmd.autograd_provenance(output):
            output.backward()
    register.assert_not_called()
    cuda_calls.push.assert_not_called()
    assert weight.grad.item() == 4.0


@pytest.mark.parametrize("relative_path,function_name", [
    ("megatron/core/pipeline_parallel/schedules.py", "backward_step"),
    ("megatron/profiler/utils.py", "sim_backward_step"),
])
@pytest.mark.parametrize("deallocate", [False, True])
@pytest.mark.parametrize("nvtx_enabled", [False, True])
def test_production_backward_attaches_node_provenance(relative_path, function_name,
                                                     deallocate, nvtx_enabled, cuda_calls):
    import ast
    import contextlib

    path = cmd_path.parents[2] / relative_path
    definitions = [node for node in ast.parse(path.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name in
                   ("custom_backward", function_name)]
    namespace = {"torch": cmd_module.torch, "Variable": cmd_module.torch.autograd.Variable,
                 "CMD": CMD, "contextlib": contextlib, "nullcontext": contextlib.nullcontext,
                 "parallel_state": SimpleNamespace(get_pipeline_model_parallel_world_size=lambda: 1)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    cmd = build_cmd(do_trace=False, nvtx=nvtx_enabled)
    cmd.name_cmd = "backward_step"
    CMD.set_current_cmd(cmd)
    weight = cmd_module.torch.tensor(2.0, requires_grad=True)
    input_tensor = weight * 1
    output = input_tensor.square()
    config = SimpleNamespace(timers=None, grad_scale_func=lambda loss: loss * 3,
                             deallocate_pipeline_outputs=deallocate)
    arguments = ([input_tensor], [output], [None], None, config)
    if function_name == "sim_backward_step":
        arguments = (0, *arguments)
    result = namespace[function_name](*arguments)
    assert weight.grad.item() == 12
    assert result[0].item() == 12
    labels = [call.args[0] for call in cuda_calls.push.call_args_list]
    assert bool(labels) == nvtx_enabled
    assert all("op=backward_step" in label for label in labels)
    assert cuda_calls.pop.call_count == len(labels)
    cuda_calls.event.assert_not_called()
    cuda_calls.sync.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_replay_io_scope_is_observation_only_without_cuda_synchronization(enabled, cuda_calls):
    args = SimpleNamespace(trace_kernel_ground_truth=enabled,
                           trace_kernel_ground_truth_phase=enabled, fake_current_rank_id=3)
    with CMD.replay_io_range(args):
        pass
    assert cuda_calls.push.call_count == int(enabled)
    assert cuda_calls.pop.call_count == int(enabled)
    cuda_calls.sync.assert_not_called()
    cuda_calls.event.assert_not_called()
    if enabled:
        cuda_calls.push.assert_called_once_with("scaling_replay_io|rank=3")


@pytest.mark.parametrize("use_cuda", [True, False])
def test_command_duration_excludes_replay_but_preserves_compute_intervals(use_cuda, cuda_calls):
    clock_ms = [0.0]

    class Event:
        def record(self):
            self.timestamp = clock_ms[0]

        def elapsed_time(self, other):
            return other.timestamp - self.timestamp

    cuda_calls.event.side_effect = lambda **kwargs: Event()
    cmd = build_cmd()
    cmd.use_cuda = use_cuda
    CMD.set_current_cmd(cmd)
    with mock.patch.object(cmd_module.time, "perf_counter", lambda: clock_ms[0] / 1000):
        with cmd:
            clock_ms[0] += 2.125
            with CMD.replay_io_range(cmd.args):
                clock_ms[0] += 1000
            clock_ms[0] += 3.375
            with CMD.replay_io_range(cmd.args):
                clock_ms[0] += 500
            clock_ms[0] += 1.25
    assert cmd.duration == 6.75
    assert len(cmd.stage_operations_trace_dict[0]) == 1
    assert "duration=6.75," in cmd.stage_operations_trace_dict[0][0]
    cuda_calls.sync.assert_called_once()
    assert CMD.get_current_cmd() is None


@pytest.mark.parametrize("nvtx", [False, True])
def test_replay_inside_trace_off_command_keeps_timing_disabled(nvtx, cuda_calls):
    cmd = build_cmd(do_trace=False, nvtx=nvtx)
    cmd.args.fake_current_rank_id = 0
    CMD.set_current_cmd(cmd)
    with cmd:
        with CMD.replay_io_range(cmd.args):
            pass
    assert_no_timing(cmd, cuda_calls)
    assert cuda_calls.push.call_count == cuda_calls.pop.call_count
