"""Attach existing coarse CMD operations to the pinned native training seams."""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
import inspect
import math
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid
from weakref import WeakKeyDictionary

import torch
from megatron.core import parallel_state
import megatron.core.pipeline_parallel.schedules as schedules
from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.tensor_parallel import layers, mappings
import megatron.training.training as training
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training import get_args

gradient_finalization = import_module("megatron.core.distributed.finalize_model_grads")


PARALLEL_COLLECTIVES = {
    "broadcast": ("broadcast", "tensor"),
    "all_reduce": ("allreduce", "tensor"),
    "all_gather": ("allgather", "tensor"),
    "all_gather_into_tensor": ("allgather", "input_tensor"),
    "reduce_scatter_tensor": ("reducescatter", "input"),
    "all_to_all_single": ("all_to_all", "input"),
}


# Resolve lazily: groups belong to the current model-parallel initialization.
PARALLEL_GROUPS = (
    ("tp", lambda: parallel_state.get_tensor_model_parallel_group()),
    ("exp", lambda: parallel_state.get_expert_model_parallel_group()),
    ("tp", lambda: parallel_state.get_expert_tensor_parallel_group()),
    ("exp", lambda: parallel_state.get_expert_tensor_and_model_parallel_group()),
    ("cp", lambda: parallel_state.get_context_parallel_group(check_initialized=False)),
)


class ExchangeParent:
    """One schedule parent. Identify invocations by autograd context, never by call count."""

    def __init__(self, phase, rank, members):
        self.phase, self.rank, self.members = phase, rank, members
        self.invocations = WeakKeyDictionary()
        self.next_index = 0

    def records(self, endpoints, primitive, observe_layout=None):
        phase, rank, members = self.phase, self.rank, self.members
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == phase:
                ctx = frame.f_locals.get("ctx")
                if isinstance(ctx, torch.autograd.function.FunctionCtx):
                    break
            frame = frame.f_back
        else:
            raise ValueError(f"Cannot identify CP {phase} invocation on rank {rank}")
        if ctx not in self.invocations:
            self.invocations[ctx] = (self.next_index, {"isend": 0, "irecv": 0})
            self.next_index += 1
        invocation, rounds = self.invocations[ctx]
        if observe_layout is not None:
            observe_layout(phase, frame.f_locals)
        del frame
        rows = []
        turns = rounds.copy()
        for direction, tensor, peer in endpoints:
            if direction not in rounds:
                raise ValueError(f"CP rank {rank} {phase} invocation {invocation}: unknown endpoint {direction}")
            if type(peer) is not int or peer not in members or peer == rank:
                raise ValueError(f"CP rank {rank} {phase} invocation {invocation} round {turns[direction]}: unknown {direction} peer {peer}")
            src, dst = (rank, peer) if direction == "isend" else (peer, rank)
            rows.append((direction, {"group": "cp", "comm_func": direction, "primitive": primitive,
                "pass": phase, "invocation": invocation, "round": turns[direction],
                "group_ranks": members, "source_rank": src, "destination_rank": dst,
                "input__shape": list(tensor.shape), "input__dtype": str(tensor.dtype),
                "payload_bytes": tensor.numel() * tensor.element_size()}))
            turns[direction] += 1
        rounds.update(turns)
        return rows


@contextmanager
def intercept_cp(group, active, launch):
    """Intercept a whole batch once; preserve c10d's identity-based internal dispatch."""
    dist = torch.distributed
    rank, members = dist.get_rank(), dist.get_process_group_ranks(group)
    def direct(function, bind_peer):
        @wraps(function)
        def communicate(*args, **kwargs):
            # The batch primitive dispatches its own component operations. Its
            # outer call owns their interval, including the native coalescing exit.
            if in_batch.get() or not active(kwargs.get("group", args[2] if len(args) > 2 else None)):
                return function(*args, **kwargs)
            tensor, peer, group_peer = bind_peer(*args, **kwargs)
            if group_peer is not None:
                if peer is not None or type(group_peer) is not int or group_peer not in range(len(members)):
                    raise ValueError(f"CP rank {rank} {function.__name__}: invalid peers {peer=}, {group_peer=}")
                peer = members[group_peer]
            return launch(lambda: function(*args, **kwargs),
                          [(function.__name__, tensor, peer)], function.__name__)
        return communicate

    batch = dist.batch_isend_irecv
    in_batch = ContextVar("cp_batch", default=False)

    @wraps(batch)
    def batched(p2p_op_list):
        if not p2p_op_list or not any(active(op.group) for op in p2p_op_list):
            return batch(p2p_op_list)
        endpoints = []
        for op in p2p_op_list:
            if op.group is not group:
                raise ValueError(f"CP rank {rank} batch has conflicting groups for {op.op.__name__} peer {op.peer}")
            endpoints.append((op.op.__name__, op.tensor, op.peer))
        token = in_batch.set(True)
        try:
            return launch(lambda: batch(p2p_op_list), endpoints, batch.__name__)
        finally:
            in_batch.reset(token)

    def send_peer(tensor, dst=None, group=None, tag=0, group_dst=None):
        return tensor, dst, group_dst

    def recv_peer(tensor, src=None, group=None, tag=0, group_src=None):
        return tensor, src, group_src

    with ExitStack() as stack:
        for name, wrapper in (("isend", direct(dist.isend, send_peer)),
                              ("irecv", direct(dist.irecv, recv_peer)), ("batch_isend_irecv", batched)):
            # P2POp validates function identity against the c10d aliases.
            for module in (dist, dist.distributed_c10d):
                stack.enter_context(patch.object(module, name, wrapper))
        yield



class CoarseCapture:
    """Record native model, loss, backward, finalization and root optimizer work.

    The supplied CMD implementation owns timing and its existing trace format.
    Native training owns tensor values, schedules, groups and communication.
    Communication attribution must be completed before compute acceptance.
    """

    def __init__(self, cmd_type, warmup_steps, timing_mode):
        if timing_mode not in ("off", "on", "nvtx", "on_nvtx"):
            raise ValueError(f"Unsupported timing mode: {timing_mode}")
        self.cmd_type = cmd_type
        self.warmup_steps = warmup_steps
        self.timing_mode = timing_mode
        self.samples = []
        self.traces = {}
        self.batch_ids = dict.fromkeys(
            ("get_batch", "forward_step", "backward_step", "loss_func", "dp_allreduce", "optimizer_step",
             "send_forward", "recv_forward", "send_backward", "recv_backward"), -1)
        self.current = None
        self.state = None
        # CMD.set_current_cmd keeps no global CMD while timing is off, so the
        # overlap bucket observation reads the entered CMD from here instead.
        self.active_command = None
        self.parent_timing_basis = None
        self._overlap_bucket_buffer_ids = {}
        self._overlap_bucket_pending = {}
        self.cp_operands = None
        self.record_overlap_events = False
        self.cmd_args = SimpleNamespace(
            do_trace=timing_mode in ("on", "on_nvtx"), is_scaling_mode=False,
            trace_kernel_ground_truth=timing_mode in ("nvtx", "on_nvtx"),
            trace_kernel_ground_truth_phase=timing_mode in ("nvtx", "on_nvtx"),
            trace_kernel_boundary_sync_mode="none", trace_subop_sync_mode="event",
            trace_cmd_sync_mode="global")

    def command(self, name, state=None, **metadata):
        return self.cmd_type(
            rank_id=self.rank, mg_state=self.state if state is None else state,
            name_cmd=name, stage_operations_trace_dict=self.traces,
            micro_batch_ids_dict=self.batch_ids, stage_id=self.stage,
            simu_start=True, trace_start=self.warmup_steps + 1,
            current_iter=self.current["ordinal"], args=self.cmd_args, **metadata)

    @contextmanager
    def operation(self, name, state=None, **metadata):
        if self.current is None:
            yield
            return
        cmd = self.command(name, state, **metadata)
        if self.parent_timing_basis and name in ("forward_step", "backward_step"):
            cmd.timing_basis = self.parent_timing_basis
        previous = self.cmd_type.get_current_cmd()
        previous_active = self.active_command
        self.cmd_type.set_current_cmd(cmd)
        self.active_command = cmd
        try:
            with cmd, cmd.phase_range("compute"):
                yield cmd
        finally:
            self.cmd_type.set_current_cmd(previous)
            self.active_command = previous_active
            if getattr(cmd, "launch_error", None) is not None:
                self.current["capture_error"] = f"Rank {self.rank} {name}: {cmd.launch_error}"
        if cmd._is_timing_enabled():
            if cmd.duration is None or not math.isfinite(cmd.duration) or cmd.duration < 0:
                raise ValueError(f"Missing or invalid native CMD duration for {name}")
            self.current["commands"].append({
                "name": name, "duration_ms": cmd.duration,
                **({"timing_basis": cmd.timing_basis} if getattr(cmd, "timing_basis", None) else {}),
                "sub_operations": list(cmd.sub_operations), "trace": str(cmd)})

    def timed(self, function, name, state=None):
        @wraps(function)
        def measured(*args, **kwargs):
            with self.operation(name, state):
                return function(*args, **kwargs)
        return measured

    @contextmanager
    def _backward_provenance(self, command):
        if not command._is_kernel_ground_truth_phase_enabled():
            yield
            return

        def observed_backward(function):
            signature = inspect.signature(function)
            output_name = next(iter(signature.parameters))

            @wraps(function)
            def observed(*args, **kwargs):
                output = signature.bind(*args, **kwargs).arguments[output_name]
                with command.autograd_provenance(output):
                    return function(*args, **kwargs)
            return observed

        with patch.object(torch.autograd, "backward", observed_backward(torch.autograd.backward)), \
                patch.object(schedules, "custom_backward", observed_backward(schedules.custom_backward)):
            yield

    def observed(self, function, name, phase):
        @wraps(function)
        def observe(*args, **kwargs):
            with self.command(name).phase_range(phase):
                return function(*args, **kwargs)
        return observe

    def optimizer_collective(self, function):
        """Record scalar reductions without replacing native optimizer transport."""
        @self.cmd_type.get_trace_decorator(
            attrs={"input_": ["shape", "dtype"]}, group_type="mp", comm_func="allreduce",
            dynamic_attrs={"group_ranks": "group_ranks", "reduce_op": "op"})
        def all_reduce(input_, op, group, async_op, group_ranks):
            return function(input_, op=op, group=group, async_op=async_op)

        @wraps(function)
        def communicate(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
            current = self.cmd_type.get_current_cmd()
            if current is None or current.name_cmd != "optimizer_step":
                return function(tensor, op=op, group=group, async_op=async_op)
            members = torch.distributed.get_process_group_ranks(group)
            return all_reduce(tensor, op, group, async_op, members)
        return communicate

    def pipeline(self, function):
        """Retain actual native PP messages in the existing zero-cost fake schedule.

        One native call can send and receive together. Record both messages in
        their native schedule order without calling transport a second time or
        changing its tensors, work handles, or synchronization.
        """
        @wraps(function)
        def communicate(communicator, **kwargs):
            if self.current is None:
                return function(communicator, **kwargs)
            state = self.state
            if state is None:
                state = "warmup" if self.warmup_microbatches else "steady"
            if kwargs["recv_prev"]:
                state = ("warmup" if self.current["forward_count"] < self.warmup_microbatches
                         else "steady")
            if (kwargs["recv_next"] and self.warmup_microbatches
                    and self.current["forward_count"] == self.microbatches
                    and self.current["backward_count"] >= self.microbatches - self.warmup_microbatches):
                state = "cooldown"
            messages = []
            for name, tensor_key, receive_key in (
                    ("send_forward", "tensor_send_next", None),
                    ("recv_backward", None, "recv_next"),
                    ("send_backward", "tensor_send_prev", None),
                    ("recv_forward", None, "recv_prev")):
                tensor = kwargs[tensor_key] if tensor_key else None
                if tensor is None and not (receive_key and kwargs[receive_key]):
                    continue
                shape = tensor.shape if tensor is not None else kwargs["tensor_shape"]
                dtype = tensor.dtype if tensor is not None else communicator.config.pipeline_dtype
                messages.append(self.command(name, state, group_kind="pp",
                    input__shape=shape, input__dtype=dtype))
            timestamp = time.perf_counter() * 1000
            with self.command("_communicate", state).phase_range("comm"):
                result = function(communicator, **kwargs)
            for message in messages:
                message.no_trace_update(0.0, timestamp)
            return result
        return communicate

    def gradient_buckets(self, function):
        """Observe synchronous native DP buckets without replacing their transport."""
        @wraps(function)
        def synchronize(bucket_group, *args, **kwargs):
            current = self.cmd_type.get_current_cmd()
            config = bucket_group.ddp_config
            if config.overlap_grad_reduce:
                return self._overlap_gradient_buckets(
                    bucket_group, function, args, kwargs, current or self.active_command)
            if (current is None or current.name_cmd != "dp_allreduce"
                    or config.use_distributed_optimizer):
                return function(bucket_group, *args, **kwargs)
            transport = torch.distributed.all_reduce

            @self.cmd_type.get_trace_decorator(
                attrs={"input_": ["shape", "dtype"]}, group_type="dp", comm_func="allreduce",
                dynamic_attrs={"group_ranks": "group_ranks", "reduce_op": "op",
                    "bucket_id": "bucket_id", "bucket_offset": "offset",
                    "bucket_numel_unpadded": "numel_unpadded", "async_op": "async_op"})
            def all_reduce(input_, op, group, async_op, group_ranks, bucket_id, offset, numel_unpadded):
                return transport(input_, op=op, group=group, async_op=async_op)

            def communicate(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
                bucket = next(bucket for bucket in bucket_group.buckets if tensor is bucket.grad_data)
                return all_reduce(tensor, op, group, async_op,
                    torch.distributed.get_process_group_ranks(group),
                    bucket.bucket_id, bucket.offset, bucket.numel_unpadded)

            with patch.object(torch.distributed, "all_reduce", communicate):
                return function(bucket_group, *args, **kwargs)
        return synchronize

    @staticmethod
    def overlaps_grad_reduce(model_chunk):
        """Plain schedule callers have no DDP buckets to overlap."""
        ddp_config = getattr(model_chunk, "ddp_config", None)
        return ddp_config is not None and ddp_config.overlap_grad_reduce

    @contextmanager
    def reduction_phase(self, config, model):
        """Share one data-parallel reduction command between launch and finalize on each attempt.

        On pipeline stages after the first the schedule withholds ``enable_grad_sync()`` through the
        whole backward (schedules.py:2473-2474 and 2503-2504 guard it with ``grad_sync_first_stage``),
        so no backward hook dispatches and the schedule launches every bucket together in the pipeline
        bubble through ``config.grad_sync_func`` at schedules.py:2520-2523, immediately before
        ``config.finalize_model_grads_func`` at schedules.py:2536. The first stage never reaches the
        bubble call at all, because ``enable_grad_sync()`` clears the ``no_sync_context`` that guards
        it. Both calls are the same data-parallel reduction, so they share one command: the bubble
        launch then carries a trigger the released stream actually contains, and its gradient scaling
        and coalesced collective run inside that command's range instead of outside every range.

        With overlapped reductions the command no longer performs the collective itself: it launches
        the buckets and waits for them. ``wait_flush_only`` is the existing label for that, and the
        simulator needs it to pair the command with the bucket records; without it the command reads
        as a shape-less synchronous reduction, which drops both the wait and the command's own work.
        """
        if len(model) > 1:
            raise ValueError("Reduction capture does not support virtual pipeline parallelism "
                             f"({len(model)} model chunks)")
        launch_grads, finalize_grads = config.grad_sync_func, config.finalize_model_grads_func
        semantics = "wait_flush_only" if self.overlaps_grad_reduce(model[0]) else None
        active = False
        span = ExitStack()

        @contextmanager
        def attempt():
            nonlocal active
            # A finish can emit buckets before a later finish or the finalizer raises.
            # CMD also writes its raw line on exceptional exit. Discard both representations.
            trace_start = len(self.traces.get(self.rank, ()))
            command_start = len(self.current["commands"])
            event_start = len(self.current["gradient_bucket_events"])
            active = True
            try:
                with self.operation("dp_allreduce", "finalize", op_semantics=semantics):
                    yield
            except BaseException:
                if self.rank in self.traces:
                    del self.traces[self.rank][trace_start:]
                del self.current["commands"][command_start:]
                del self.current["gradient_bucket_events"][event_start:]
                self._overlap_bucket_pending.clear()
                raise
            finally:
                active = False

        def enter():
            if not active:
                span.enter_context(attempt())

        @wraps(finalize_grads)
        def finalize(*args, **kwargs):
            enter()
            with span:
                return finalize_grads(*args, **kwargs)

        @wraps(launch_grads)
        def launch(*args, **kwargs):
            enter()
            try:
                return launch_grads(*args, **kwargs)
            except BaseException:
                # The caller can catch this and retry without leaving the step.
                span.__exit__(*sys.exc_info())
                raise

        with ExitStack() as patches, span:
            # A backward hook can leave a pending bucket even before the schedule calls launch.
            patches.callback(self._overlap_bucket_pending.clear)
            # One command spans launch and finalize, so a caller without a finalizer gets neither.
            if finalize_grads is not None:
                patches.enter_context(patch.object(config, "finalize_model_grads_func", finalize))
                if launch_grads is not None:
                    patches.enter_context(patch.object(config, "grad_sync_func", launch))
            yield

    def _overlap_gradient_buckets(self, bucket_group, function, args, kwargs, current):
        if (current is None or self.current is None
                or not (current._is_timing_enabled() or self.record_overlap_events)
                or bucket_group.ddp_config.use_distributed_optimizer):
            return function(bucket_group, *args, **kwargs)

        group = bucket_group.data_parallel_group
        group_ranks = list(torch.distributed.get_process_group_ranks(group))
        buffer_id = self._overlap_bucket_buffer_ids.setdefault(
            id(bucket_group), len(self._overlap_bucket_buffer_ids))
        trigger_timestamp = round(time.perf_counter() * 1000, 2)
        records = []
        by_tensor = {}
        for bucket in bucket_group.buckets:
            record = {
                "comm_uid": f"ddpcomm-{uuid.uuid4().hex[:12]}",
                "iter": getattr(current, "current_iter", None),
                "stage_id": getattr(current, "stage_id", None),
                "mg_state": getattr(current, "mg_state", None),
                "group_kind": "dp",
                "comm_func": "allreduce",
                "buffer_id": buffer_id,
                "bucket_id": bucket.bucket_id,
                "bucket_offset": bucket.offset,
                "bucket_numel": int(bucket.grad_data.numel()),
                "bucket_numel_unpadded": bucket.numel_unpadded,
                "param_count": len(bucket.params_list),
                "group_ranks": group_ranks,
                "trigger_cmd_uid": getattr(current, "cmd_uid", None),
                "trigger_op": getattr(current, "name_cmd", None),
                "trigger_batch_id": getattr(current, "batch_id", None),
                "trigger_timestamp_ms": trigger_timestamp,
                "launch_timestamp_ms": None,
                "launch_return_timestamp_ms": None,
                "launch_source": "target_start_grad_sync",
                "timing_domain": "metadata_only" if self.cmd_args.is_scaling_mode else "actual",
                "metadata_only": bool(self.cmd_args.is_scaling_mode),
                "status": "pending",
                "completion_observed_timestamp_ms": None,
                "completion_source": None,
                "wait_cmd_uid": None,
                "wait_start_timestamp_ms": None,
                "wait_end_timestamp_ms": None,
                "logical_stream_role": "dp_comm",
                "grad_dtype": str(bucket.grad_data.dtype),
                "data_parallel_world_size": len(group_ranks),
                "_trace_dict": current.stage_operations_trace_dict,
                "_rank_id": current.rank_id,
                "_event_emitted": False,
            }
            records.append(record)
            by_tensor[id(bucket.grad_data)] = record

        transport = torch.distributed.all_reduce
        signature = inspect.signature(transport)
        nvtx_enabled = self.cmd_args.trace_kernel_ground_truth and torch.cuda.is_available()

        def mark_complete(future, record):
            record["completion_observed_timestamp_ms"] = round(time.perf_counter() * 1000, 2)
            record["completion_source"] = "work_future_callback"
            record["status"] = "completed"
            return future

        @wraps(transport)
        def observe_all_reduce(*collective_args, **collective_kwargs):
            bound = signature.bind(*collective_args, **collective_kwargs)
            record = by_tensor.get(id(bound.arguments["tensor"]))
            if record is None:
                return transport(*collective_args, **collective_kwargs)
            record["launch_timestamp_ms"] = round(time.perf_counter() * 1000, 2)
            if nvtx_enabled:
                torch.cuda.nvtx.range_push(
                    f"ddp_grad_bucket|rank={self.rank}|buffer={buffer_id}|bucket={record['bucket_id']}"
                )
            try:
                work = transport(*collective_args, **collective_kwargs)
                get_future = getattr(work, "get_future", None)
                future = get_future() if callable(get_future) else None
                if future is not None and callable(getattr(future, "then", None)):
                    record["_callback_future"] = future.then(
                        lambda completed, bucket_record=record: mark_complete(completed, bucket_record)
                    )
                return work
            finally:
                if nvtx_enabled:
                    torch.cuda.nvtx.range_pop()
                record["launch_return_timestamp_ms"] = round(time.perf_counter() * 1000, 2)

        with patch.object(torch.distributed, "all_reduce", observe_all_reduce):
            result = function(bucket_group, *args, **kwargs)

        records = [record for record in records if record["launch_timestamp_ms"] is not None]
        if not records:
            return result

        pending = {"records": records,
                   "callback_futures": [record.pop("_callback_future") for record in records
                                        if "_callback_future" in record]}
        self._overlap_bucket_pending[id(bucket_group)] = pending
        return result

    def finish_gradient_buckets(self, function):
        """Record the host observation and wait envelope for asynchronous DP buckets."""
        @wraps(function)
        def finish(bucket_group, *args, **kwargs):
            current = self.cmd_type.get_current_cmd() or self.active_command
            wait_start = round(time.perf_counter() * 1000, 2)
            failure = None
            try:
                return function(bucket_group, *args, **kwargs)
            except BaseException as error:
                failure = error
                raise
            finally:
                # First-batch launches happen inside finish_grad_sync; later
                # batches already have pending launches from backward hooks.
                pending = self._overlap_bucket_pending.pop(id(bucket_group), None)
                records = [] if pending is None else pending["records"]
                try:
                    if pending is not None and failure is None:
                        for future in pending["callback_futures"]:
                            future.wait()
                except BaseException as error:
                    failure = error
                    raise
                finally:
                    self._emit_finished_gradient_buckets(records, current, wait_start, failure)
        return finish

    def _emit_finished_gradient_buckets(self, records, current, wait_start, failure):
        wait_end = round(time.perf_counter() * 1000, 2)
        for record in records:
            record["wait_cmd_uid"] = getattr(current, "cmd_uid", None)
            record["wait_start_timestamp_ms"] = wait_start
            record["wait_end_timestamp_ms"] = wait_end
            if record["completion_observed_timestamp_ms"] is None:
                # Coalesced collectives have no per-bucket future. This is the host
                # return from finish_grad_sync, not a device completion timestamp.
                record["completion_observed_timestamp_ms"] = wait_end
                record["completion_source"] = "finish_grad_sync_return"
            record["status"] = "failed" if failure else "completed"
            observed_end = record["completion_observed_timestamp_ms"]
            record["duration"] = round(max(0.0, observed_end - record["launch_timestamp_ms"]), 2)
            record["timestamp"] = observed_end
            fields = {key: value for key, value in record.items() if not key.startswith("_")}
            self.cmd_type.emit_trace_event(
                rank_id=record["_rank_id"],
                stage_operations_trace_dict=record["_trace_dict"],
                event_name="ddp_grad_comm",
                fields=fields,
            )
            record["_event_emitted"] = True
            if self.current is not None:
                self.current.setdefault("gradient_bucket_events", []).append(fields)

    def finalization_allreduce(self, function, group_type):
        """Retain native TP or embedding reductions within their own call scope."""
        @wraps(function)
        def synchronize(*args, **kwargs):
            current = self.cmd_type.get_current_cmd()
            if current is None or current.name_cmd != "dp_allreduce":
                return function(*args, **kwargs)
            transport = torch.distributed.all_reduce

            @self.cmd_type.get_trace_decorator(
                attrs={"input_": ["shape", "dtype"]}, group_type=group_type, comm_func="allreduce",
                dynamic_attrs={"group_ranks": "group_ranks", "reduce_op": "op"})
            def all_reduce(input_, op, group, async_op, group_ranks):
                return transport(input_, op=op, group=group, async_op=async_op)

            def communicate(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
                return all_reduce(tensor, op, group, async_op,
                    torch.distributed.get_process_group_ranks(group))

            with patch.object(torch.distributed, "all_reduce", communicate):
                return function(*args, **kwargs)
        return synchronize

    def parallel_collective(self, function, comm_func, input_name):
        """Record native TP/EP calls without changing arguments or work objects."""
        signature = inspect.signature(function)

        def transport(input_, group_kind, group_ranks, async_op, reduce_op, source_rank,
                      input_split_sizes, output_split_sizes, execute):
            return execute()

        transport.__name__ = function.__name__
        recorded = self.cmd_type.get_trace_decorator(
            attrs={"input_": ["shape", "dtype"]}, comm_func=comm_func,
            dynamic_attrs={"group": "group_kind", "group_ranks": "group_ranks",
                "async_op": "async_op", "reduce_op": "reduce_op", "source_rank": "source_rank",
                "input_split_sizes": "input_split_sizes", "output_split_sizes": "output_split_sizes"})(transport)

        @wraps(function)
        def communicate(*args, **kwargs):
            current = self.cmd_type.get_current_cmd()
            if current is None or current.name_cmd not in ("get_batch", "forward_step", "backward_step", "loss_func"):
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            group = bound.arguments["group"]
            group_kind = next((kind for kind, resolve in PARALLEL_GROUPS
                               if group is not None and group is resolve()), None)
            if group_kind is None:
                return function(*args, **kwargs)
            return recorded(bound.arguments[input_name], group_kind,
                torch.distributed.get_process_group_ranks(group), bound.arguments.get("async_op", False),
                bound.arguments.get("op"), bound.arguments.get("src"), bound.arguments.get("input_split_sizes"),
                bound.arguments.get("output_split_sizes"), lambda: function(*args, **kwargs))
        return communicate

    @contextmanager
    def cp_primitives(self, group):
        dist = torch.distributed
        members = dist.get_process_group_ranks(group)
        rank = dist.get_rank()
        if rank not in members or len(members) != group.size():
            raise ValueError(f"Cannot determine CP group membership for rank {rank}: {members}")

        def records(command, execute, endpoints, primitive):
            parent = getattr(command, "_exchange_parent", None)
            if parent is None:
                phase = {"forward_step": "forward", "backward_step": "backward"}[command.name_cmd]
                parent = command._exchange_parent = ExchangeParent(phase, rank, members)
            return parent.records(endpoints, primitive)

        @self.cmd_type.get_trace_decorator(comm_func="p2p", launch_records=records)
        def launch(execute, endpoints, primitive):
            return execute()

        def active(candidate):
            if (dist.group.WORLD if candidate is None else candidate) is not group:
                return False
            cmd = self.cmd_type.get_current_cmd()
            if cmd is None:
                return False
            if cmd.name_cmd not in ("forward_step", "backward_step"):
                if cmd._is_timing_enabled():
                    raise ValueError(f"CP rank {rank}: unsupported parent {cmd.name_cmd}")
                return False
            return True

        with patch.object(self, "parent_timing_basis", "inclusive_of_exchanges_and_waits"), intercept_cp(group, active, launch):
            yield

    @contextmanager
    def parallel_collectives(self, cp_size=None):
        """Install the actual Torch boundaries and the pinned mappings aliases."""
        from torch.distributed import distributed_c10d

        with ExitStack() as stack:
            cp = parallel_state.get_context_parallel_group(check_initialized=False)
            if cp_size is not None and cp_size > 1 and (cp is None or cp.size() != cp_size):
                raise ValueError(f"Cannot identify the configured {cp_size}-rank context-parallel group")
            if cp is not None and cp.size() > 1:
                stack.enter_context(self.cp_primitives(cp))
            for name, (comm_func, input_name) in PARALLEL_COLLECTIVES.items():
                function = self.parallel_collective(getattr(torch.distributed, name), comm_func, input_name)
                stack.enter_context(patch.object(torch.distributed, name, function))
                stack.enter_context(patch.object(distributed_c10d, name, function))
            for module in (layers, mappings):
                stack.enter_context(patch.object(module, "dist_all_gather_func", torch.distributed.all_gather_into_tensor))
                stack.enter_context(patch.object(module, "dist_reduce_scatter_func", torch.distributed.reduce_scatter_tensor))
            yield

    @contextmanager
    def installed(self, entry):
        original_step = training.train_step
        signature = inspect.signature(original_step)
        original_forward = schedules.forward_step
        original_backward = schedules.backward_step
        original_loss = schedules.forward_step_calc_loss
        loss_signature = inspect.signature(original_loss)

        @wraps(original_forward)
        def forward(*args, **kwargs):
            if self.current is not None:
                self.state = "warmup" if self.current["forward_count"] < self.warmup_microbatches else "steady"
                self.current["forward_count"] += 1
            return original_forward(*args, **kwargs)

        @wraps(original_backward)
        def backward(*args, **kwargs):
            if self.current is None:
                return original_backward(*args, **kwargs)
            self.state = "cooldown" if self.current["backward_count"] >= self.microbatches - self.warmup_microbatches else "steady"
            self.current["backward_count"] += 1
            with self.operation("backward_step") as command:
                with self._backward_provenance(command):
                    return original_backward(*args, **kwargs)

        @wraps(original_loss)
        def loss(*args, **kwargs):
            bound = loss_signature.bind(*args, **kwargs)
            if not bound.arguments.get("is_last_stage"):
                return original_loss(*args, **kwargs)
            with self.operation("loss_func"):
                return original_loss(*args, **kwargs)

        @wraps(original_step)
        def step(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            resolved = get_args()
            self.rank = resolved.rank
            self.stage = parallel_state.get_pipeline_model_parallel_rank()
            self.microbatches = get_num_microbatches()
            self.warmup_microbatches = min(
                parallel_state.get_pipeline_model_parallel_world_size() - self.stage - 1,
                self.microbatches)
            ordinal = len(self.samples)
            self.current = {"ordinal": ordinal, "iteration": bound.arguments["iteration"],
                "measured": ordinal >= self.warmup_steps, "forward_count": 0,
                "backward_count": 0, "optimizer_count": 0, "commands": [],
                "gradient_bucket_events": []}
            self.samples.append(self.current)
            config = bound.arguments["config"]
            optimizer = bound.arguments["optimizer"]
            original_optimizer = optimizer.step

            @wraps(original_optimizer)
            def optimizer_step(*opt_args, **opt_kwargs):
                with self.operation("optimizer_step", "finalize"):
                    result = original_optimizer(*opt_args, **opt_kwargs)
                success, norm, zeros = result
                grad_norm = None if norm is None else float(norm)
                self.current["optimizer_count"] += 1
                self.current["optimizer"] = {
                    "update_successful": bool(success),
                    "grad_norm": grad_norm,
                    "grad_norm_finite": grad_norm is not None and math.isfinite(grad_norm),
                    "num_zeros": zeros}
                return result

            try:
                with ExitStack() as stack:
                    stack.enter_context(patch.object(entry, "get_batch", self.timed(entry.get_batch, "get_batch")))
                    if self.cmd_args.trace_kernel_ground_truth_phase:
                        stack.enter_context(torch.autograd.profiler.emit_nvtx())
                        for model in bound.arguments["model"]:
                            stack.enter_context(patch.object(model, "zero_grad_buffer",
                                self.observed(model.zero_grad_buffer, "optimizer_step", "compute")))
                        stack.enter_context(patch.object(optimizer, "zero_grad",
                            self.observed(optimizer.zero_grad, "optimizer_step", "compute")))
                        for name in ("all_reduce", "broadcast"):
                            stack.enter_context(patch.object(torch.distributed, name,
                                self.observed(getattr(torch.distributed, name), name, "comm")))
                    if self.cmd_args.do_trace or self.cmd_args.trace_kernel_ground_truth_phase:
                        stack.enter_context(self.parallel_collectives(getattr(resolved, "context_parallel_size", None)))
                        stack.enter_context(patch.object(torch.distributed, "all_reduce",
                            self.optimizer_collective(torch.distributed.all_reduce)))
                        stack.enter_context(patch.object(P2PCommunicator, "_communicate",
                            self.pipeline(P2PCommunicator._communicate)))
                        for name, group in (("_allreduce_non_tensor_model_parallel_grads", "tp"),
                                            ("_allreduce_embedding_grad", "ep")):
                            stack.enter_context(patch.object(gradient_finalization, name,
                                self.finalization_allreduce(getattr(gradient_finalization, name), group)))
                    if (self.cmd_args.do_trace or self.cmd_args.trace_kernel_ground_truth_phase
                            or self.record_overlap_events):
                        stack.enter_context(patch.object(_ParamAndGradBucketGroup, "start_grad_sync",
                            self.gradient_buckets(_ParamAndGradBucketGroup.start_grad_sync)))
                        stack.enter_context(patch.object(_ParamAndGradBucketGroup, "finish_grad_sync",
                            self.finish_gradient_buckets(_ParamAndGradBucketGroup.finish_grad_sync)))
                    if self.cp_operands is not None:
                        # Outermost primitive wrapper: exclude replay from the native host-call clock.
                        stack.enter_context(self.cp_operands.primitives())
                    for model in bound.arguments["model"]:
                        stack.enter_context(patch.object(model, "forward", self.timed(model.forward, "forward_step")))
                    stack.enter_context(patch.object(optimizer, "step", optimizer_step))
                    stack.enter_context(self.reduction_phase(config, bound.arguments["model"]))
                    torch.cuda.synchronize()
                    observation = nullcontext()
                    if self.cmd_args.trace_kernel_ground_truth:
                        observation = torch.cuda.nvtx.range(f"dense_native_sample|rank={self.rank}|sample={ordinal}")
                    with observation:
                        started = time.perf_counter()
                        result = original_step(*bound.args, **bound.kwargs)
                        torch.cuda.synchronize()
                        self.current["wall_ms"] = (time.perf_counter() - started) * 1000
                    return result
            finally:
                self.current = None
                self.state = None

        with patch.object(training, "train_step", step), patch.object(schedules, "forward_step", forward), \
                patch.object(schedules, "backward_step", backward), patch.object(schedules, "forward_step_calc_loss", loss):
            yield self
