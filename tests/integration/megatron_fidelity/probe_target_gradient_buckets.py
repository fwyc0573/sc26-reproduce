"""Verify pinned native gradient bucket capture with CPU transport fixtures."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from probe_target_capture import load


def bucket_transport(torch, process_group):
    """Build the CPU stand-ins for the native bucket transport the capture must preserve."""
    calls, waits = [], []
    clock = {"seconds": 2000.0}

    class Future:
        def then(self, callback):
            self.callback = callback
            return self

        def wait(self):
            clock["seconds"] += 0.001
            self.callback(self)

    @contextmanager
    def coalescing(candidate, async_ops):
        assert candidate is process_group and async_ops
        yield SimpleNamespace(wait=lambda: waits.append("wait"))

    # Keep the real all_reduce argument names/signature; inspect.signature must
    # bind tensor whether the target passes it positionally or by keyword.
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        assert group is process_group and async_op
        clock["seconds"] += 0.001
        calls.append(tensor)
        return SimpleNamespace(get_future=Future)

    return SimpleNamespace(all_reduce=all_reduce, coalescing=coalescing, calls=calls,
                           waits=waits, clock=clock)


@contextmanager
def bucket_cuda_clock(torch, clock, ready_waits):
    """Model one compute stream; elapsed_time is readable only after CMD synchronization."""
    compute = SimpleNamespace(wait_event=lambda event: ready_waits.append(event))
    state = SimpleNamespace(recorded=0, completed=0, syncs=0)

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, stream=None):
            assert stream is compute
            state.recorded += 1
            self.ordinal = state.recorded
            # Deliberately different from the host clock used by the transport.
            self.ms = clock["seconds"] * 500

        def elapsed_time(self, stop):
            assert max(self.ordinal, stop.ordinal) <= state.completed
            return stop.ms - self.ms

    def synchronize():
        state.completed = state.recorded
        state.syncs += 1

    with patch.object(torch.cuda, "Event", Event), patch.object(torch.cuda, "synchronize", synchronize), \
            patch.object(torch.cuda, "current_stream", lambda: compute):
        yield state


def check_first_and_later_batches(torch, buffers, config_type, capture, cmd, timing_mode="on"):
    """Run pinned readiness/start/finish/reset methods across the first-batch seam.

    ``timing_mode="off"`` is the native operand window: CMD keeps no global current command, so
    the same records must come from the command the capture itself entered.
    """
    group = object()
    transport = bucket_transport(torch, group)
    calls, waits, clock = transport.calls, transport.waits, transport.clock
    parameters = [torch.nn.Parameter(torch.ones(4)) for _ in range(2)]
    buckets = [buffers._ParamAndGradBucket([parameter], None, torch.ones(4), index * 4,
        4, 1.0, index, {parameter: (index * 4, index * 4 + 4, index)}, [])
        for index, parameter in enumerate(parameters)]
    config = config_type(overlap_grad_reduce=True, use_distributed_optimizer=False)
    bucket_group = buffers._ParamAndGradBucketGroup(buckets, config, group, 2)

    meter = capture.CoarseCapture(cmd.CMD, 0, timing_mode)
    meter.record_overlap_events = timing_mode == "off"
    meter.rank, meter.stage = 0, 0
    meter.cmd_args.trace_ddp_grad_overlap = True
    rows = []
    with ExitStack() as stack:
        device = stack.enter_context(bucket_cuda_clock(torch, transport.clock, []))
        stack.enter_context(patch.object(torch.distributed, "get_rank", lambda: 0))
        stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda candidate: [0, 1]))
        stack.enter_context(patch.object(torch.distributed, "all_reduce", transport.all_reduce))
        stack.enter_context(patch.object(buffers, "_coalescing_manager", transport.coalescing))
        stack.enter_context(patch.object(cmd.time, "perf_counter", lambda: clock["seconds"]))
        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, "start_grad_sync",
            meter.gradient_buckets(buffers._ParamAndGradBucketGroup.start_grad_sync)))
        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, "finish_grad_sync",
            meter.finish_gradient_buckets(buffers._ParamAndGradBucketGroup.finish_grad_sync)))
        for ordinal in range(2):
            meter.current = {"ordinal": ordinal, "commands": []}
            assert bucket_group.is_first_batch == (ordinal == 0)
            with meter.operation("backward_step", "backward"):
                if ordinal:
                    with cmd.CMD.replay_io_range(meter.cmd_args):
                        clock["seconds"] += 1.
                for parameter in parameters:
                    bucket_group.register_grad_ready(parameter)
                if ordinal:
                    with cmd.CMD.replay_io_range(meter.cmd_args):
                        clock["seconds"] += 2.
            assert len(calls) == ordinal * 2 + (0 if ordinal == 0 else 2)
            with meter.operation("dp_allreduce", "finalize"):
                clock["seconds"] += 0.001
                bucket_group.finish_grad_sync()
                assert not meter._overlap_bucket_pending
                bucket_group.finish_grad_sync()  # Idempotent: no duplicate events.
            events = meter.current["gradient_bucket_events"]
            assert len(events) == 2
            assert device.syncs == (2 * (ordinal + 1) if timing_mode == "on" else 0)
            raw = [line for line in meter.traces[0] if ":ddp_grad_comm(" in line][-len(events):]
            if timing_mode == "on":
                expected_offsets = [.5, 1.] if ordinal == 0 else [0., .5]
                assert [event["compute_launch_offset_ms"] for event in events] == expected_offsets
            for event, line in zip(events, raw, strict=True):
                assert f"comm_uid={event['comm_uid']}," in line
                if timing_mode == "on":
                    offset = event['compute_launch_offset_ms']
                    assert f"compute_launch_offset_ms={offset}," in line
                    assert meter.traces[0][-1] == meter.current["commands"][-1]["trace"]
                else:
                    assert "compute_launch_offset_ms" not in event and "compute_launch_offset_ms" not in line
                assert event["status"] == "completed"
                assert event["timing_domain"] == "actual" and event["metadata_only"] is False
                assert event["completion_source"] == "work_future_callback"
                assert event["launch_timestamp_ms"] <= event["completion_observed_timestamp_ms"] <= event["wait_end_timestamp_ms"]
                if ordinal == 0:
                    assert event["wait_start_timestamp_ms"] <= event["launch_timestamp_ms"] <= event["launch_return_timestamp_ms"] <= event["wait_end_timestamp_ms"]
                    assert event["trigger_op"] == "dp_allreduce"
                else:
                    assert event["launch_return_timestamp_ms"] <= event["wait_start_timestamp_ms"]
                    assert event["trigger_op"] == "backward_step"
            # The worker admits a window by these keys in collective order; see
            # run_target_native_timing.py validate_native_overlap_rank.
            keys = [[event["bucket_id"], event["bucket_offset"], event["bucket_numel"],
                     event["bucket_numel_unpadded"], event["param_count"], event["grad_dtype"],
                     event["group_ranks"]] for event in events]
            assert keys == sorted(keys, key=lambda key: key[0])
            assert len({json.dumps(key) for key in keys}) == len(keys)
            rows.append({"first_batch": ordinal == 0, "events": events, "pending_after_finish": 0,
                         "collective_keys": keys})
            bucket_group.reset()
    assert len(calls) == 4 and len(waits) == 2
    assert len([line for line in meter.traces[0] if ":ddp_grad_comm(" in line]) == 4
    assert cmd.CMD.get_current_cmd() is None
    return rows


def check_pipeline_bubble_launch(torch, buffers, config_type, capture, cmd, timing_mode="on"):
    """Run the launch position that pipeline stages after the first actually use.

    Those stages keep grad sync disabled for the whole backward, so no parameter hook dispatches,
    and the schedule launches every bucket together in the pipeline bubble through
    ``config.grad_sync_func`` before it calls ``finalize_model_grads_func``
    (schedules.py:2473-2474, 2503-2504 and 2520-2523). One bucket group holds the whole parameter
    set, which is the layout the target builds once it turns bucketing off past the first stage.
    ``is_first_batch`` never clears on such a stage because no per-parameter ready count is ever
    recorded, so every step launches from the bubble.
    """
    group = object()
    transport = bucket_transport(torch, group)
    parameters = [torch.nn.Parameter(torch.ones(4)) for _ in range(3)]
    index_map = {parameter: (index * 4, index * 4 + 4, index)
                 for index, parameter in enumerate(parameters)}
    # A data-parallel size of 2 scales gradients in place before the collective, as dense_overlap
    # does, so the kernel that needs the command's range actually runs here.
    bucket = buffers._ParamAndGradBucket(parameters, None, torch.ones(12), 0, 12, 0.5, 0,
                                         index_map, [])
    config = config_type(overlap_grad_reduce=True, use_distributed_optimizer=False)
    bucket_group = buffers._ParamAndGradBucketGroup([bucket], config, group, 2)

    meter = capture.CoarseCapture(cmd.CMD, 0, timing_mode)
    meter.record_overlap_events = timing_mode == "off"
    meter.rank, meter.stage = 2, 1

    def grad_sync_func(*unused):
        # DistributedDataParallel.start_grad_sync dispatches every bucket group.
        bucket_group.start_grad_sync()

    def finalize_model_grads_func(*unused):
        transport.clock["seconds"] += 0.001
        bucket_group.finish_grad_sync()
        assert not meter._overlap_bucket_pending
        bucket_group.finish_grad_sync()  # Idempotent: no duplicate events.

    # The schedule's own two call sites, which reduction_phase joins into one command.
    schedule = SimpleNamespace(grad_sync_func=grad_sync_func,
                               finalize_model_grads_func=finalize_model_grads_func)
    model = [SimpleNamespace(ddp_config=config)]
    rows = []
    with ExitStack() as stack:
        device = stack.enter_context(bucket_cuda_clock(torch, transport.clock, []))
        stack.enter_context(patch.object(torch.distributed, "get_rank", lambda: 2))
        stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda candidate: [2, 3]))
        stack.enter_context(patch.object(torch.distributed, "all_reduce", transport.all_reduce))
        stack.enter_context(patch.object(buffers, "_coalescing_manager", transport.coalescing))
        stack.enter_context(patch.object(cmd.time, "perf_counter", lambda: transport.clock["seconds"]))
        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, "start_grad_sync",
            meter.gradient_buckets(buffers._ParamAndGradBucketGroup.start_grad_sync)))
        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, "finish_grad_sync",
            meter.finish_gradient_buckets(buffers._ParamAndGradBucketGroup.finish_grad_sync)))
        for ordinal in range(2):
            # train_step seeds the event list, so an unobserved launch reads as an empty window
            # rather than a missing key.
            meter.current = {"ordinal": ordinal, "commands": [], "gradient_bucket_events": []}
            assert bucket_group.is_first_batch
            bucket_group.is_last_microbatch = False  # disable_grad_sync() holds the whole backward
            with meter.reduction_phase(schedule, model):
                with meter.operation("backward_step", "backward"):
                    for parameter in parameters:
                        bucket_group.register_grad_ready(parameter)
                assert len(transport.calls) == ordinal  # the backward dispatched nothing
                bucket_group.is_last_microbatch = True  # enable_grad_sync() in the bubble
                assert cmd.CMD.get_current_cmd() is None and meter.active_command is None
                schedule.grad_sync_func(parameters)
                assert len(transport.calls) == ordinal + 1
                schedule.finalize_model_grads_func([object()])
            events = meter.current["gradient_bucket_events"]
            assert len(events) == 1
            event = events[0]
            assert event["trigger_op"] == "dp_allreduce" and event["stage_id"] == 1
            assert event["status"] == "completed" and event["completion_source"] == "work_future_callback"
            assert event["timing_domain"] == "actual" and event["metadata_only"] is False
            assert event["param_count"] == 3 and event["bucket_numel"] == 12
            assert event["group_ranks"] == [2, 3] and event["launch_source"] == "target_start_grad_sync"
            assert device.syncs == (2 * (ordinal + 1) if timing_mode == "on" else 0)
            assert ("compute_launch_offset_ms" in event) == (timing_mode == "on")
            # One command covers the bubble launch and the finalize wait, so the launch references a
            # command the released stream really contains. Q6 and the simulator both resolve the
            # bucket's trigger against emitted commands and refuse a dangling or duplicated one.
            assert event["trigger_cmd_uid"] and event["trigger_cmd_uid"] == event["wait_cmd_uid"]
            assert event["launch_timestamp_ms"] <= event["wait_start_timestamp_ms"]
            assert event["launch_timestamp_ms"] <= event["completion_observed_timestamp_ms"] <= event["wait_end_timestamp_ms"]
            commands = meter.current["commands"]
            if timing_mode == "off":
                # The operand window measures nothing, so it emits no command of its own.
                assert not commands and event["trigger_batch_id"] is None
            else:
                assert [row["name"] for row in commands] == ["backward_step", "dp_allreduce"]
                assert event["trigger_batch_id"] is not None
                emitted = [row["trace"] for row in commands if f"cmd_uid={event['trigger_cmd_uid']}" in row["trace"]]
                assert len(emitted) == 1 and ":dp_allreduce(" in emitted[0]
                # The command launches and waits for the buckets instead of reducing them itself.
                assert "op_semantics=wait_flush_only" in emitted[0]
            rows.append({"ordinal": ordinal, "launched_in_backward": False,
                         "events": events, "pending_after_finish": 0})
            bucket_group.reset()
    assert len(transport.calls) == 2 and len(transport.waits) == 2
    assert len([line for line in meter.traces[2] if ":ddp_grad_comm(" in line]) == 2
    assert cmd.CMD.get_current_cmd() is None and meter.active_command is None
    # The scaled gradients prove the in-place scaling ran inside the command rather than outside it.
    assert torch.equal(bucket.grad_data, torch.full((12,), 0.5 ** 2))
    return rows


def check_bucket_replay_handles(torch, buffers, config_type):
    """Run production overlap replay through the target's real DDP wait path."""
    import importlib
    from contextlib import nullcontext
    from dense_reduction_replay import DenseReductionCapture
    from target_timing_cases import get_case

    group = object()
    parameter = torch.nn.Parameter(torch.zeros(4))
    layout = [{"buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
        "param_dtype": "torch.float32", "grad_dtype": "torch.float32", "bucket_id": 0,
        "bucket_offset": 0, "bucket_numel": 4, "bucket_numel_unpadded": 4,
        "param_count": 1, "parameters": ["weight"], "group_ranks": [0, 1]}]
    config = config_type(overlap_grad_reduce=True, use_distributed_optimizer=False)
    bucket = buffers._ParamAndGradBucket([parameter], None, torch.zeros(4), 0, 4, 1.0, 0,
        {parameter: (0, 4, 0)}, [])
    bucket_group = buffers._ParamAndGradBucketGroup([bucket], config, group, 2)
    calls, works, waits = [], [], []

    class Work:
        def __init__(self, ordinal):
            self.ordinal = ordinal
            self.wait_count = 0

        def wait(self):
            self.wait_count += 1

    @contextmanager
    def coalescing(candidate, async_ops):
        assert candidate is group and async_ops is True
        handle = SimpleNamespace(wait=lambda: (waits.append("wait"), [work.wait() for work in works]))
        yield handle

    def transport(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        assert group is group_object and async_op is True
        work = Work(len(calls))
        calls.append({"tensor": tensor, "async_op": async_op, "work": work})
        works.append(work)
        return work

    group_object = group
    case = get_case("dense_overlap")
    fixture_temporary = tempfile.TemporaryDirectory()
    native_directory = Path(fixture_temporary.name) / "native"
    reduction_directory = native_directory / "samples/audit/reductions"
    report_path = native_directory / "rank0.json"
    report = {"logical_rank": 0, "case": case.name, "execution_completed": True,
        "overlap_grad_reduce": True, "ddp_bucket_size": case.bucket_size,
        "bucket_layout_source": "native_grad_data_tensor_identity", "bucket_layout": layout}
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps(report))
    business = {"execution_completed": True, "qualified_native_operands": True,
        "case": case.name, "ranks": [{"rank": 0, "report": str(report_path),
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "bucket_layout": layout}]}
    for step in range(2):
        local = torch.arange(1, 5, dtype=torch.float32) + step
        peer = local + 10
        for rank, value in ((0, local), (1, peer)):
            capture = DenseReductionCapture(reduction_directory, rank, step)
            capture.ddp_bucket_by_tensor = {id(value): layout[0]}
            reduced = local + peer
            capture.all_reduce(value, "SUM", [0, 1], lambda value=value, reduced=reduced:
                value.copy_(reduced))
            capture.finish()

    audit = {"logical_rank": 0, "initial_state": {"path": "fixture-initial-state.pt"},
        "steps": [{}, {}]}
    replay_module = importlib.import_module("target_dense_replay")
    audit_module = importlib.import_module("target_work_audit")
    training = importlib.import_module("megatron.training.training")

    def train_step(model, optimizer, opt_param_scheduler):
        del model, optimizer, opt_param_scheduler
        works.clear()
        bucket_group.register_grad_ready(parameter)
        bucket_group.finish_grad_sync()
        bucket_group.reset()

    def runtime_layout(model, distributed):
        del model, distributed
        return layout, {id(bucket.grad_data): layout[0]}

    with tempfile.TemporaryDirectory() as temporary:
        model = [torch.nn.Linear(4, 1, bias=False)]
        with ExitStack() as stack:
            stack.enter_context(patch.object(replay_module, "restore_initial_state", lambda *args: []))
            stack.enter_context(patch.object(replay_module, "restore_rng_state", lambda state: None))
            stack.enter_context(patch.object(audit_module, "gradient_bucket_layout", runtime_layout))
            stack.enter_context(patch.object(training, "train_step", train_step))
            stack.enter_context(patch.object(torch.cuda, "current_stream",
                lambda: SimpleNamespace(wait_event=lambda event: None)))
            stack.enter_context(patch.object(torch.distributed, "get_backend", lambda: "fake"))
            stack.enter_context(patch.object(torch.distributed, "get_rank", lambda: 0))
            stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda value: [0, 1]))
            stack.enter_context(patch.object(torch.distributed, "all_reduce", transport))
            stack.enter_context(patch.object(buffers, "_coalescing_manager", coalescing))
            with replay_module.replay_dense_steps(native_directory, audit, nullcontext,
                    qualification={"scalar_schedule": None}, case=case, native_business=business) as reductions:
                for step in range(2):
                    local = torch.arange(1, 5, dtype=torch.float32) + step
                    bucket.grad_data.copy_(local)
                    training.train_step(model, None, None)
                    assert len(calls) == step + 1
                    assert calls[-1]["async_op"] is True and calls[-1]["work"].wait_count == 1
                    assert waits == ["wait"] * (step + 1)
                    assert torch.equal(bucket.grad_data, local + local + 10)
            assert len(reductions) == 2
            assert all(row["collectives"][0]["local_input_exact"]
                       and row["collectives"][0]["output_exact"]
                       and row["collectives"][0]["ddp_bucket_metadata"] == layout[0]
                       for row in reductions)
    fixture_temporary.cleanup()
    return {"passed": True, "steps": 2, "production_replay_patch_installed": True,
        "first_batch_finish_launched": True,
        "later_backward_hook_launched": True, "async_work_handle_preserved": True,
        "ddp_wait_completed_each_reduction": True,
        "bucket_identity_from_native_layout": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source))
    import torch
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / 'megatron-sim-engine'))
    from src.core import simu_engine
    capture = load('gradient_bucket_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('gradient_bucket_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    cases = []
    for metadata_only in (False, True):
        for overlap in (False, True):
            for average in (False, True):
                for members in ([0], [0, 2]):
                    group = object()
                    calls, waits, contexts, ready_waits = [], [], [], []
                    clock = {'seconds': 1000.0}
                    class Future:
                        def __init__(self):
                            self.callback = None

                        def then(self, callback):
                            self.callback = callback
                            return self

                        def complete(self):
                            assert self.callback is not None
                            self.callback(self)

                        def wait(self):
                            return None

                    works = []
                    handle = SimpleNamespace(works=works, wait=lambda: waits.append('wait'))
                    @contextmanager
                    def coalescing(candidate, async_ops):
                        assert candidate is group and async_ops == overlap
                        contexts.append('enter')
                        yield handle
                        if not async_ops:
                            handle.wait()
                        contexts.append('exit')

                    def transport(tensor, op, group, async_op):
                        if metadata_only:
                            with cmd.CMD.replay_io_range(meter.cmd_args):
                                clock['seconds'] += 1.0
                            clock['seconds'] += 0.001
                        future = Future()
                        work = SimpleNamespace(get_future=lambda: future, wait=future.wait)
                        works.append(work)
                        calls.append({'tensor': tensor, 'op': op, 'group': group,
                                      'async_op': async_op, 'values': tensor.clone(),
                                      'future': future})
                        return work if async_op else None

                    event = object()
                    buckets = []
                    for index, (padded, unpadded) in enumerate(((6, 5), (10, 9))):
                        parameter = torch.nn.Parameter(torch.ones(unpadded))
                        parameter._cudagraph_wgrad_ready_event = event
                        gradients = torch.arange(1, padded + 1, dtype=torch.float32) * 2
                        buckets.append(buffers._ParamAndGradBucket([parameter], None, gradients,
                            index * 6, unpadded, 0.5, index,
                            {parameter: (index * 6, index * 6 + unpadded, index)}, []))
                    config = DistributedDataParallelConfig(overlap_grad_reduce=overlap,
                        use_distributed_optimizer=False, average_in_collective=average)
                    bucket_group = buffers._ParamAndGradBucketGroup(buckets, config, group, len(members))
                    meter = capture.CoarseCapture(cmd.CMD if overlap else Command, 0, 'on')
                    meter.rank, meter.stage = 0, 0
                    meter.current = {'ordinal': 0, 'commands': []}
                    meter.cmd_args.trace_ddp_grad_overlap = overlap
                    meter.cmd_args.is_scaling_mode = metadata_only
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
                        stack.enter_context(patch.object(torch.cuda, 'current_stream',
                            lambda: SimpleNamespace(wait_event=lambda candidate: ready_waits.append(candidate))))
                        if overlap:
                            device = stack.enter_context(bucket_cuda_clock(torch, clock, ready_waits))
                        stack.enter_context(patch.object(torch.distributed, 'get_process_group_ranks',
                            lambda candidate: members if candidate is group else []))
                        stack.enter_context(patch.object(torch.distributed, 'get_rank', lambda: 0))
                        stack.enter_context(patch.object(cmd.time, 'perf_counter', lambda: clock['seconds']))
                        stack.enter_context(patch.object(torch.distributed, 'all_reduce', transport))
                        stack.enter_context(patch.object(buffers, '_coalescing_manager', coalescing))
                        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, 'start_grad_sync',
                            meter.gradient_buckets(buffers._ParamAndGradBucketGroup.start_grad_sync)))
                        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, 'finish_grad_sync',
                            meter.finish_gradient_buckets(buffers._ParamAndGradBucketGroup.finish_grad_sync)))
                        with meter.operation('dp_allreduce', 'finalize'):
                            clock['seconds'] += 0.001
                            if overlap:
                                bucket_group.start_grad_sync()
                                assert bucket_group.grad_reduce_handle is handle
                                bucket_group.start_grad_sync()
                                calls[1]['future'].complete()
                                clock['seconds'] += 0.01
                                calls[0]['future'].complete()
                            bucket_group.finish_grad_sync()
                            if overlap:
                                bucket_group.finish_grad_sync()
                            clock['seconds'] += 0.001
                    assert len(calls) == 2 and len(waits) == 1
                    assert contexts == ['enter', 'exit'] and ready_waits == [event]
                    assert bucket_group.grad_reduce_handle is None
                    expected_op = torch.distributed.ReduceOp.AVG if average else torch.distributed.ReduceOp.SUM
                    for call, bucket in zip(calls, buckets, strict=True):
                        expected = torch.arange(1, bucket.grad_data.numel() + 1, dtype=torch.float32)
                        assert call['tensor'] is bucket.grad_data and call['group'] is group
                        assert call['async_op'] == overlap and call['op'] == expected_op
                        assert torch.equal(call['values'], expected) and torch.equal(bucket.grad_data, expected)
                    command = meter.current['commands'][0]
                    subops = command['sub_operations']
                    assert len(subops) == (0 if overlap else 2)
                    overlap_events = meter.current.get('gradient_bucket_events', [])
                    event_lines = []
                    assert len(overlap_events) == (2 if overlap else 0)
                    if overlap:
                        event_lines = [line for lines in meter.traces.values() for line in lines
                                       if ':ddp_grad_comm(' in line]
                        assert len(event_lines) == 2
                        for record, line in zip(overlap_events, event_lines, strict=True):
                            assert record['status'] == 'completed'
                            assert record['completion_source'] == 'work_future_callback'
                            assert record['launch_timestamp_ms'] <= record['launch_return_timestamp_ms']
                            assert record['launch_timestamp_ms'] <= record['completion_observed_timestamp_ms']
                            assert record['completion_observed_timestamp_ms'] <= record['wait_end_timestamp_ms']
                            assert record['wait_start_timestamp_ms'] <= record['wait_end_timestamp_ms']
                            assert record['trigger_cmd_uid'] and record['wait_cmd_uid']
                            assert f"bucket_id={record['bucket_id']}" in line
                            assert f"bucket_numel={record['bucket_numel']}" in line
                            assert 'group_kind=dp' in line and 'comm_func=allreduce' in line
                        offsets = [row['compute_launch_offset_ms'] for row in overlap_events]
                        assert offsets == ([.5, 1.] if metadata_only else [.5, .5])
                        assert device.syncs == 1
                        assert meter.traces[0] == [*event_lines, command['trace']]
                        for line, row in zip(event_lines, overlap_events, strict=True):
                            _, parsed = simu_engine.parse_megatron_cmd(line.split(':', 2)[2])
                            assert {k: parsed[k] for k in row} == row
                        completion_by_bucket = {record['bucket_id']: record['completion_observed_timestamp_ms']
                                                for record in overlap_events}
                        assert completion_by_bucket[1] < completion_by_bucket[0]
                    predicted_bytes = []
                    if not overlap:
                        for row, bucket in zip(subops, buckets, strict=True):
                            assert f'input__shape=[{bucket.grad_data.numel()}]' in row
                            assert f'bucket_numel_unpadded={bucket.numel_unpadded}' in row
                            assert f'bucket_id={bucket.bucket_id}' in row
                            assert f'group_ranks={members}' in row and 'group=dp' in row
                            assert 'input__dtype=torch.float32' in row and 'async_op=False' in row
                            assert f'reduce_op={expected_op}' in row
                            if metadata_only:
                                assert 'duration=0.0,' in row
                        name, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
                        assert name == 'dp_allreduce'
                        predicted = []
                        with patch.object(simu_engine, 'get_comm_op_exc_time',
                                lambda **kwargs: predicted.append(kwargs) or 0.1):
                            operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                                float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                                float(fields['duration']), 0, False, SimpleNamespace(dp_groups=[0, 1, 2, 3]))
                        comms = [operation for operation in operations if operation.op_kind == 'comm']
                        if metadata_only:
                            assert command['duration_ms'] == 4.0
                            assert abs(sum(op.duration for op in operations if op.op_kind == 'comp') - 4.0) < 0.01
                        assert len(comms) == len(predicted) == 2
                        assert all(row['comm_group'] == members for row in predicted)
                        manager = simu_engine.TimelinesManager.__new__(simu_engine.TimelinesManager)
                        manager.optimization_enabled = False
                        manager.comm_matching_relationship = {}
                        for operation in comms:
                            assert manager._get_comm_matching_operation_name_and_wrank_id(
                                operation, 'allreduce', 'dp', SimpleNamespace(wrank_id=0))[1] == members[1:]
                        predicted_bytes = [simu_engine.get_tensor_data_size(op.tensor_shape, op.tensor_dtype) for op in comms]
                        assert predicted_bytes == [24, 40]
                    assert cmd.CMD.get_current_cmd() is None
                    cases.append({'metadata_only': metadata_only, 'overlap_grad_reduce': overlap,
                        'average_in_collective': average, 'group_ranks': members,
                        'native_calls': 2, 'coalescing_waits': 1,
                        'native_scaling_and_ready_wait_preserved': True,
                        'captured_bucket_records': len(subops),
                        'captured_overlap_events': len(overlap_events), 'prediction_bytes': predicted_bytes,
                        'overlap_events': overlap_events, 'overlap_trace_lines': event_lines,
                        'trace': command['trace']})
    first_and_later = check_first_and_later_batches(
        torch, buffers, DistributedDataParallelConfig, capture, cmd)
    # The native operand window runs --timing-mode off with --record-overlap-events, where CMD
    # publishes no global current command. It must still observe the same buckets in the same order.
    untimed = check_first_and_later_batches(
        torch, buffers, DistributedDataParallelConfig, capture, cmd, timing_mode='off')
    assert [row['collective_keys'] for row in untimed] == [row['collective_keys'] for row in first_and_later]
    assert [row['events'][0]['trigger_op'] for row in untimed] == ['dp_allreduce', 'backward_step']
    # Pipeline stages after the first never dispatch from the backward; both windows must still
    # observe the bubble launch the schedule uses there.
    bubble = check_pipeline_bubble_launch(
        torch, buffers, DistributedDataParallelConfig, capture, cmd)
    untimed_bubble = check_pipeline_bubble_launch(
        torch, buffers, DistributedDataParallelConfig, capture, cmd, timing_mode='off')
    assert [row['events'][0]['trigger_op'] for row in untimed_bubble] == ['dp_allreduce'] * 2
    assert [row['events'][0]['bucket_numel'] for row in bubble] == [12, 12]
    replay_fixture = check_bucket_replay_handles(torch, buffers, DistributedDataParallelConfig)
    result = {'first_and_later_batches': first_and_later, 'untimed_first_and_later_batches': untimed,
        'pipeline_bubble_launch': bubble, 'untimed_pipeline_bubble_launch': untimed_bubble,
        'execution_completed': True, 'passed': True, 'python': sys.version,
        'torch': torch.__version__, 'cases': cases, 'bucket_replay_fixture': replay_fixture,
        'scope': 'Pinned native CPU gradient bucket methods with transport, coalescing and CUDA-stream fixtures. Synchronous bucket metadata reaches parser and participant matching with padded bytes. Overlap bucket launch, completion-bound, wait-envelope and bucket-layout records are emitted while native transport is preserved, both when the backward hooks dispatch on the first pipeline stage and when the schedule launches from the pipeline bubble on later stages. This fixture does not qualify physical GPU completion timing, NCCL overlap or simulator accuracy.'}
    # The parser and its local imports live outside the integration scripts' import scan.
    # Include dynamic replay imports too; the native preparation reports the target separately.
    imported = {Path(filename).resolve() for module in tuple(sys.modules.values())
                if module is not None and isinstance(filename := vars(module).get('__file__'), str)
                and Path(filename).is_relative_to(root)}
    result['source_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(imported)}
    with options.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_GRADIENT_BUCKETS_PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
