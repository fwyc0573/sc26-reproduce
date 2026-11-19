"""Attach existing coarse CMD operations to the pinned native training seams."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from importlib import import_module
import inspect
import math
import time
from types import SimpleNamespace
from unittest.mock import patch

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
    def operation(self, name, state=None):
        if self.current is None:
            yield
            return
        cmd = self.command(name, state)
        previous = self.cmd_type.get_current_cmd()
        self.cmd_type.set_current_cmd(cmd)
        try:
            with cmd, cmd.phase_range("compute"):
                yield cmd
        finally:
            self.cmd_type.set_current_cmd(previous)
        if cmd._is_timing_enabled():
            if cmd.duration is None or not math.isfinite(cmd.duration) or cmd.duration < 0:
                raise ValueError(f"Missing or invalid native CMD duration for {name}")
            self.current["commands"].append({
                "name": name, "duration_ms": cmd.duration,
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
            if (current is None or current.name_cmd != "dp_allreduce"
                    or config.overlap_grad_reduce or config.use_distributed_optimizer):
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
            groups = ((parallel_state.get_tensor_model_parallel_group(), "tp"),
                      (parallel_state.get_expert_model_parallel_group(), "exp"),
                      (parallel_state.get_expert_tensor_parallel_group(), "tp"),
                      (parallel_state.get_expert_tensor_and_model_parallel_group(), "exp"))
            group_kind = next((kind for native, kind in groups if group is native), None)
            if group_kind is None:
                return function(*args, **kwargs)
            return recorded(bound.arguments[input_name], group_kind,
                torch.distributed.get_process_group_ranks(group), bound.arguments.get("async_op", False),
                bound.arguments.get("op"), bound.arguments.get("src"), bound.arguments.get("input_split_sizes"),
                bound.arguments.get("output_split_sizes"), lambda: function(*args, **kwargs))
        return communicate

    @contextmanager
    def parallel_collectives(self):
        """Install the actual Torch boundaries and the pinned mappings aliases."""
        from torch.distributed import distributed_c10d

        with ExitStack() as stack:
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
                "backward_count": 0, "optimizer_count": 0, "commands": []}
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
                        stack.enter_context(self.parallel_collectives())
                        stack.enter_context(patch.object(torch.distributed, "all_reduce",
                            self.optimizer_collective(torch.distributed.all_reduce)))
                        stack.enter_context(patch.object(P2PCommunicator, "_communicate",
                            self.pipeline(P2PCommunicator._communicate)))
                        stack.enter_context(patch.object(_ParamAndGradBucketGroup, "start_grad_sync",
                            self.gradient_buckets(_ParamAndGradBucketGroup.start_grad_sync)))
                        for name, group in (("_allreduce_non_tensor_model_parallel_grads", "tp"),
                                            ("_allreduce_embedding_grad", "ep")):
                            stack.enter_context(patch.object(gradient_finalization, name,
                                self.finalization_allreduce(getattr(gradient_finalization, name), group)))
                    for model in bound.arguments["model"]:
                        stack.enter_context(patch.object(model, "forward", self.timed(model.forward, "forward_step")))
                    stack.enter_context(patch.object(optimizer, "step", optimizer_step))
                    stack.enter_context(patch.object(config, "finalize_model_grads_func",
                        self.timed(config.finalize_model_grads_func, "dp_allreduce", "finalize")))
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
