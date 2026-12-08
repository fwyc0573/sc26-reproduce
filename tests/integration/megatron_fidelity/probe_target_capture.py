"""Qualify target coarse seams with native CPU forward/loss/backward execution."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_reduction_callers(capture, cmd, torch):
    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    meter = capture.CoarseCapture(Command, 0, "on")
    meter.rank, meter.stage = 2, 1
    meter.current = {"ordinal": 0, "commands": [], "gradient_bucket_events": []}
    model = SimpleNamespace(ddp_config=SimpleNamespace(overlap_grad_reduce=True))
    calls = []

    def observe(fail=False):
        calls.append(meter.active_command)
        if fail:
            raise LookupError("failed reduction")

    config = SimpleNamespace(grad_sync_func=[observe, observe], finalize_model_grads_func=observe)
    try:
        with meter.reduction_phase(config, [model, model]):
            raise AssertionError("Virtual pipeline capture must refuse before the schedule runs")
    except ValueError as error:
        assert "virtual pipeline" in str(error) and "2 model chunks" in str(error)
    assert config.grad_sync_func == [observe, observe] and not calls

    config.grad_sync_func = observe
    with patch.object(torch.cuda, "synchronize", lambda: None), meter.reduction_phase(config, [model]):
        for failed_call in ("launch", "finalize"):
            try:
                config.grad_sync_func(fail=failed_call == "launch")
                config.finalize_model_grads_func(fail=True)
            except LookupError as error:
                assert str(error) == "failed reduction"
            else:
                raise AssertionError("Lost reduction failure")
            assert not meter.current["commands"] and not meter.traces.get(2)
            assert meter.active_command is None and Command.get_current_cmd() is None
        calls.clear()
        for _ in range(2):
            config.grad_sync_func()
            config.finalize_model_grads_func()
        first, first_wait, second, second_wait = calls
        assert first is first_wait and second is second_wait and first.cmd_uid != second.cmd_uid
        assert [row["trace"] for row in meter.current["commands"]] == [str(first), str(second)]
        assert meter.traces[2] == [str(first), str(second)]
    assert config.grad_sync_func is observe and config.finalize_model_grads_func is observe
    config.finalize_model_grads_func = None
    with meter.reduction_phase(config, [model]):
        assert config.finalize_model_grads_func is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source.resolve()))
    import torch
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.training.training as training
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.transformer.transformer_config import TransformerConfig
    root = Path(__file__).resolve().parents[3]
    capture = load("target_capture_probe", root / "megatron/profiler/core020_capture.py")
    cmd = load("target_capture_cmd_probe", root / "megatron/profiler/cmd.py")

    check_reduction_callers(capture, cmd, torch)

    def require_phase(operation, phase):
        if mode in ("nvtx", "on_nvtx"):
            assert any(f"|op={operation}|" in label and f"|phase={phase}" in label
                       for label in active_labels), f"Missing native {operation} {phase} scope"

    def native_all_reduce(tensor, **kwargs):
        require_phase("all_reduce", "comm")
        return tensor

    def native_broadcast(tensor, **kwargs):
        require_phase("broadcast", "comm")
        return tensor

    def native_p2p(communicator, **kwargs):
        require_phase("_communicate", "comm")
        transport_calls.append(dict(kwargs))
        receive_prev = torch.full(kwargs["tensor_shape"], 3.0) if kwargs["recv_prev"] else None
        receive_next = torch.full(kwargs["tensor_shape"], 5.0) if kwargs["recv_next"] else None
        transport_results.append((receive_prev, receive_next, work_handle))
        return transport_results[-1]

    class Clock:
        tick = 0
        def __init__(self, enable_timing):
            self.value = None
        def record(self, stream=None):
            Clock.tick += 1
            self.value = Clock.tick
        def synchronize(self):
            pass
        def elapsed_time(self, stop):
            return float(stop.value - self.value)

    class Model(torch.nn.Module):
        def __init__(self, overlap_grad_reduce):
            super().__init__()
            # train_step receives the DistributedDataParallel chunks, so the reduction command reads
            # the real reduction configuration from here.
            self.ddp_config = SimpleNamespace(overlap_grad_reduce=overlap_grad_reduce)
            self.linear = torch.nn.Linear(4, 1, bias=False)
        def set_input_tensor(self, tensors):
            pass
        def forward(self, inputs):
            return self.linear(inputs)
        def zero_grad_buffer(self):
            require_phase("optimizer_step", "compute")

    class Optimizer:
        def __init__(self, model):
            self.child = torch.optim.SGD(model.parameters(), lr=0.1)
            self.root_calls = 0
        def step(self):
            self.root_calls += 1
            torch.distributed.all_reduce(torch.tensor(1), group=None)
            self.child.step()
            return True, 1.0, None
        def zero_grad(self):
            require_phase("optimizer_step", "compute")
            self.child.zero_grad()

    original = {"step": training.train_step, "forward": schedules.forward_step,
                "backward": schedules.backward_step, "loss": schedules.forward_step_calc_loss}
    cases = []
    # Native overlap windows pass --record-overlap-events; every other window leaves it off, so both
    # settings of the bucket observation have to be covered against the same installation.
    for mode, overlap_events in product(("off", "on", "nvtx", "on_nvtx"), (False, True)):
        for rank, stage in ((0, 0), (2, 1)):
            model = Model(overlap_events)
            optimizer = Optimizer(model)
            config = TransformerConfig(num_layers=2, hidden_size=4, num_attention_heads=1,
                gradient_accumulation_fusion=False, deallocate_pipeline_outputs=False)
            finalized = []
            def finalize(models, *args, **kwargs):
                finalized.append(1)
            config.finalize_model_grads_func = finalize
            grad_sync_commands = []

            def grad_sync(parameters):
                # Pipeline stages after the first launch every bucket here, in the schedule's
                # bubble. reduction_phase must already have entered the step's one dp_allreduce
                # command, so the launch is attributable and its kernels carry a range.
                grad_sync_commands.append(getattr(meter.active_command, "name_cmd", None))
            config.grad_sync_func = grad_sync
            args = SimpleNamespace(rank=rank)
            batch = torch.ones(1, 4)
            entry = SimpleNamespace(get_batch=lambda iterator: batch)
            original_batch = entry.get_batch
            def forward_func(iterator, model):
                inputs = entry.get_batch(iterator)
                assert inputs is batch
                output = model(inputs)
                return output, lambda tensor: (tensor.sum(), {"lm loss": tensor.sum().detach()})

            def native_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                    config, forward_backward_func, iteration=None, pg_collection=None, p2p_communicator=None):
                assert bool(engine_context) == (mode in ("nvtx", "on_nvtx")), "Missing native autograd engine NVTX context"
                model[0].zero_grad_buffer()
                optimizer.zero_grad()
                tensor = torch.tensor(1)
                assert torch.distributed.all_reduce(tensor, group=None) is tensor
                assert torch.distributed.broadcast(tensor, src=0, group=None) is tensor
                communicator = object.__new__(P2PCommunicator)
                communicator.config = config
                config.pipeline_dtype = torch.float32
                shape = (1, 4)
                sent = torch.ones(shape)
                calls_before = len(transport_calls)
                assert communicator.recv_forward(shape, is_first_stage=True) is None
                assert communicator.recv_backward(shape, is_last_stage=True) is None
                communicator.send_forward(sent, is_last_stage=True)
                communicator.send_backward(sent, is_first_stage=True)
                assert len(transport_calls) == calls_before
                received = communicator.recv_forward(shape, is_first_stage=False)
                assert received is transport_results[-1][0] and torch.equal(received, torch.full(shape, 3.0))
                gradient = communicator.recv_backward(shape, is_last_stage=False)
                assert gradient is transport_results[-1][1] and torch.equal(gradient, torch.full(shape, 5.0))
                communicator.send_forward(sent, is_last_stage=False)
                communicator.send_backward(sent, is_first_stage=False)
                gradient = communicator.send_forward_recv_backward(sent, shape, is_last_stage=False)
                assert gradient is transport_results[-1][1]
                received = communicator.send_backward_recv_forward(sent, shape, is_first_stage=False)
                assert received is transport_results[-1][0]
                assert len(transport_calls) - calls_before == 6
                assert all(row['tensor_send_next'] is sent or row['tensor_send_prev'] is sent
                           for row in transport_calls[2:])
                for microbatch in range(4):
                    store = []
                    output, tokens = schedules.forward_step(forward_step_func, None, model[0], 4,
                        None, store, config, 1, current_microbatch=microbatch, is_last_stage=stage == 1)
                    schedules.backward_step(None, output, None, config)
                # The bucket observation is installed for the trace windows and for any window that
                # was asked to record overlap events, and only for those.
                expected_buckets = mode != "off" or overlap_events
                patched = capture._ParamAndGradBucketGroup.start_grad_sync is not bucket_start
                assert patched == expected_buckets, (mode, overlap_events, patched)
                config.grad_sync_func(model[0].parameters())
                config.finalize_model_grads_func(model)
                optimizer.step()
                return "native_step_result"

            meter = capture.CoarseCapture(cmd.CMD, 0, mode)
            meter.record_overlap_events = overlap_events
            bucket_start = capture._ParamAndGradBucketGroup.start_grad_sync
            labels = []
            active_labels = []
            engine_context = []
            transport_calls = []
            transport_results = []
            work_handle = object()

            @contextmanager
            def engine_nvtx():
                engine_context.append("enter")
                try:
                    yield
                finally:
                    engine_context.append("exit")

            def push(label):
                active_labels.append(label)
                labels.append(label)

            with ExitStack() as stack:
                stack.enter_context(patch.object(training, "train_step", native_step))
                stack.enter_context(patch.object(capture, "get_args", lambda: args))
                stack.enter_context(patch.object(capture, "get_num_microbatches", lambda: 4))
                stack.enter_context(patch.object(parallel_state, "get_pipeline_model_parallel_rank", lambda: stage))
                stack.enter_context(patch.object(parallel_state, "get_pipeline_model_parallel_world_size", lambda: 2))
                stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=object()))
                stack.enter_context(patch.object(torch.cuda, "Event", Clock))
                stack.enter_context(patch.object(torch.cuda, "synchronize", lambda: None))
                stack.enter_context(patch.object(torch.cuda.nvtx, "range_push", push))
                stack.enter_context(patch.object(torch.cuda.nvtx, "range_pop", active_labels.pop))
                stack.enter_context(patch.object(torch.autograd.profiler, "emit_nvtx", engine_nvtx))
                stack.enter_context(patch.object(torch.distributed, "all_reduce", native_all_reduce))
                stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda group: [rank, rank ^ 2]))
                stack.enter_context(patch.object(torch.distributed, "broadcast", native_broadcast))
                stack.enter_context(patch.object(P2PCommunicator, "_communicate", native_p2p))
                with meter.installed(entry):
                    result = training.train_step(forward_func, None, [model], optimizer, None, config, None, iteration=7)
                    assert result == "native_step_result"
                assert training.train_step is native_step and config.finalize_model_grads_func is finalize
                assert config.grad_sync_func is grad_sync
                assert grad_sync_commands == ["dp_allreduce"]
                assert torch.distributed.all_reduce is native_all_reduce
                assert torch.distributed.broadcast is native_broadcast
                assert P2PCommunicator._communicate is native_p2p
                assert entry.get_batch is original_batch
            assert optimizer.root_calls == 1 and finalized == [1]
            assert not active_labels
            assert engine_context == (["enter", "exit"] if mode in ("nvtx", "on_nvtx") else [])
            if mode in ("nvtx", "on_nvtx"):
                step_label = f"dense_native_sample|rank={rank}|sample=0"
                assert labels and labels[0] == step_label, (mode, rank, labels[:2])
                assert sum(label.startswith("dense_native_sample|") for label in labels) == 1
                assert any(label.startswith("cmd_trace|") for label in labels)
            else:
                assert not labels
            sample = meter.samples[0]
            assert (sample["forward_count"], sample["backward_count"], sample["optimizer_count"]) == (4, 4, 1)
            names = [row["name"] for row in sample["commands"]]
            if mode in ("on", "on_nvtx"):
                assert names.count("get_batch") == 4
                assert names.count("forward_step") == names.count("backward_step") == 4
                assert names.count("loss_func") == (4 if stage == 1 else 0)
                assert names.count("dp_allreduce") == 1
                assert names.count("optimizer_step") == 3
                # The label follows the reduction configuration, because an overlapped reduction only
                # launches and waits inside this command instead of reducing within it.
                reduction = next(row["trace"] for row in sample["commands"] if row["name"] == "dp_allreduce")
                expected_semantics = "wait_flush_only" if overlap_events else "None"
                assert f"op_semantics={expected_semantics}" in reduction, (overlap_events, reduction)
                scalar = [command for command in sample["commands"] if command["name"] == "optimizer_step"][-1]
                assert len(scalar["sub_operations"]) == 1
                assert 'input__shape=[]' in scalar["sub_operations"][0]
                assert f'group_ranks=[{rank}, {rank ^ 2}]' in scalar["sub_operations"][0]
                assert len(meter.traces[rank]) == len(names) + 8
                pipeline_lines = [line for line in meter.traces[rank] if 'group_kind=pp' in line]
                expected = ['recv_forward', 'recv_backward', 'send_forward', 'send_backward',
                            'send_forward', 'recv_backward', 'send_backward', 'recv_forward']
                assert [line.split(':', 2)[2].split('(', 1)[0] for line in pipeline_lines] == expected
                assert all('input__shape=[1, 4]' in line and 'input__dtype=torch.float32' in line
                           and 'duration=0.0' in line for line in pipeline_lines)
                assert cmd.CMD.get_current_cmd() is None
                with patch.object(torch.cuda, "Event", Clock), \
                        patch.object(torch.cuda, "synchronize", lambda: None), \
                        patch.object(torch.cuda.nvtx, "range_push", push), \
                        patch.object(torch.cuda.nvtx, "range_pop", active_labels.pop):
                    meter.current = sample
                    outer = meter.command('forward_step')
                    cmd.CMD.set_current_cmd(outer)
                    with meter.operation('loss_func'):
                        pass
                    assert cmd.CMD.get_current_cmd() is outer
                    cmd.CMD.set_current_cmd(None)
                    meter.current = None
            else:
                assert not names and not meter.traces
            assert capture._ParamAndGradBucketGroup.start_grad_sync is bucket_start
            cases.append({"timing_mode": mode, "record_overlap_events": overlap_events,
                "rank": rank, "stage": stage,
                "forward": sample["forward_count"], "backward": sample["backward_count"],
                "optimizer": sample["optimizer_count"], "trace_operations": len(names),
                "nvtx_ranges": len(labels), "native_p2p_calls": len(transport_calls),
                "pipeline_records": 8 if mode in ('on', 'on_nvtx') else 0})
    assert training.train_step is original["step"] and schedules.forward_step is original["forward"]
    assert schedules.backward_step is original["backward"] and schedules.forward_step_calc_loss is original["loss"]
    report = {"execution_completed": True, "passed": True, "cases": cases,
        "scope": "Native CPU forward/loss/backward seam execution, root optimizer count and hook restoration. "
                 "Actual target P2P public methods preserve no-op behavior, tensor identity and combined send/receive order over a CPU transport fixture. CUDA events/NVTX are mocked; GPU timing, real transport and complete distributed schedules remain unqualified."}
    with options.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_CAPTURE_CPU_PASS", len(cases), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
