""" 
一般用法：
        # trace send_backward的duration和一系列属性, 并记录到stage_operations_trace
        cmd = CMD(
            rank_id=args.simu_rank,
            mg_state=args.simu_state,
            name_cmd="send_backward",
            use_cuda=True,
            stage_operations_trace_dict=args.stage_operations_trace,
            micro_batch_ids_dict=args.simu_micro_batch_ids,
            stage_id=args.simu_stage_id,
            simu_start=args.simu_start,
            trace_start=args.trace_start,
            group_kind="pp",
            current_iter=args.current_iter,
            args=args
        )
        with cmd: 
            send_backward(input_tensor_grad, recv_tensor_shapes, config)
        
            
        # 当添加CMD.set_current_cmd(cmd)时, 设定了全局cmd, 用于记录当前cmd调用的子cmd(不过嵌套追踪的条件是func有装饰器修饰,如果是额外些的func,则不会记录,参考dp_allreduce和ep...)
        cmd = CMD(
            rank_id=args.simu_rank,
            mg_state=args.simu_state,
            name_cmd="backward_step",
            use_cuda=True,
            stage_operations_trace_dict=args.stage_operations_trace,
            micro_batch_ids_dict=args.simu_micro_batch_ids,
            stage_id=args.simu_stage_id,
            simu_start=args.simu_start,
            trace_start=args.trace_start,
            current_iter=args.current_iter,
            args=args
        )
        CMD.set_current_cmd(cmd)
        with cmd: 
            input_tensor_grad = backward_step(
                input_tensor, output_tensor, output_tensor_grad, model_type, config
            )
        print(f"rank:{args.simu_rank}, bwd_subop num: {len(cmd.sub_operations)}, bwd_subop: {cmd.sub_operations}")

"""
import math
import time
import torch
import torch.cuda.nvtx as nvtx
import os
import uuid
import threading
from contextlib import contextmanager, nullcontext
from typing import Optional, Dict, List
from threading import Lock
import inspect
import os
import time

# Global variables with thread safety
cmd_var_lock = Lock()
async_records_lock = Lock()
current_cmd_var = None
single_gpu_profile = False

class CMD:
    # Thread-safe async records with proper cleanup
    temp_async_records = {}
    _async_record_timeout = 300  # 5 minutes timeout for async operations

    def __init__(self, rank_id, mg_state, name_cmd, use_cuda=True, stage_operations_trace_dict=None, 
                 micro_batch_ids_dict=None, stage_id=None, duration=None, time_stamp=None, description=None, \
                    group_kind=None, input__shape=None, input__dtype=None, simu_start=None, trace_start=None, current_iter=None, \
                        args=None, cmd_uid=None, op_semantics=None, finalize_base_duration_ms=None):
        self.rank_id = rank_id
        self.stage_id = stage_id
        self.mg_state = mg_state
        self.name_cmd = name_cmd
        self.duration = duration
        self.time_stamp = time_stamp
        self.description = description
        self.group_kind = group_kind
        self.cmd_uid = cmd_uid or f"cmd-{uuid.uuid4().hex[:12]}"
        self.op_semantics = op_semantics
        self.finalize_base_duration_ms = finalize_base_duration_ms
        
        # Normalize input shape to list format
        if isinstance(input__shape, torch.Size):
            self.input__shape = list(input__shape)
        elif isinstance(input__shape, tuple):
            self.input__shape = list(input__shape)
        elif isinstance(input__shape, list) or input__shape == None:
            self.input__shape = input__shape
        else:
            raise ValueError(f"input__shape type error: {input__shape}")

        self.input__dtype = input__dtype

        self.use_cuda = use_cuda  # Fixed: use the parameter instead of hardcoded True

        self.start_event = None
        self.stop_event = None
        self.start_time = None
        self.stop_time = None
        self.compute_stream = None
        self._bucket_launches = []
        self.finished_bucket_events = []
        self._replay_intervals = []
        self._replay_wall_ms = 0.0
        self._subop_timestamps = []
        self.simu_start = simu_start
        self.trace_start = trace_start
        self.current_iter = current_iter
        self.stage_operations_trace_dict = stage_operations_trace_dict
        self.micro_batch_ids_dict = micro_batch_ids_dict
        self.args = args
        self.sub_operations = []
        self.launch_error = None
        self.timing_basis = None
        self._nvtx_range_pushed = False
        self._nvtx_label = None
        self._phase_nvtx_stack = []
        
        # Track if this CMD is the current global command
        self._is_current_cmd = False

    @staticmethod
    def _format_trace_line(rank_id, event_name, fields, sub_operations=None):
        """Format a trace line while keeping sub_operations as the trailing field."""
        field_parts = []
        for key, value in fields.items():
            field_parts.append(f"{key}={value}")
        if sub_operations is None:
            sub_operations = []
        field_parts.append(f"sub_operations={sub_operations}")
        return f"rank:{rank_id}:{event_name}(" + ",".join(field_parts) + ")"

    @staticmethod
    def emit_trace_event(rank_id, stage_operations_trace_dict, event_name, fields, sub_operations=None):
        """Append a non-CMD trace event to the current trace file payload."""
        if stage_operations_trace_dict is None:
            raise RuntimeError(
                f"Trace event {event_name} cannot be emitted without stage_operations_trace_dict"
            )
        line = CMD._format_trace_line(
            rank_id=rank_id,
            event_name=event_name,
            fields=fields,
            sub_operations=sub_operations,
        )
        if rank_id not in stage_operations_trace_dict:
            stage_operations_trace_dict[rank_id] = []
        stage_operations_trace_dict[rank_id].append(line)

    def set_tensor_shape_and_dtype(self, input__shape, input__dtype):
        """Set tensor shape and dtype with proper type validation"""
        if isinstance(input__shape, torch.Size):
            self.input__shape = list(input__shape)
        elif isinstance(input__shape, tuple):
            self.input__shape = list(input__shape)
        elif isinstance(input__shape, list) or input__shape == None:
            self.input__shape = input__shape
        else:
            raise ValueError(f"input__shape type error: {input__shape}")

        self.input__dtype = input__dtype

    def _is_trace_window_active(self):
        """Whether this command belongs to the configured capture window."""
        return bool(self.simu_start and self.current_iter >= self.trace_start - 1)

    def _is_timing_enabled(self):
        """Whether CMD and sub-operation durations should be recorded."""
        return bool(
            self._is_trace_window_active()
            and self.args is not None
            and self.args.do_trace
        )

    def _is_kernel_ground_truth_enabled(self):
        """Whether CMD-level NVTX ranges should be emitted."""
        return bool(
            self.use_cuda
            and self._is_trace_window_active()
            and self.args is not None
            and getattr(self.args, "trace_kernel_ground_truth", False)
        )

    def _is_kernel_ground_truth_phase_enabled(self):
        """Whether nested phase-level NVTX ranges should be emitted."""
        return bool(
            self._is_kernel_ground_truth_enabled()
            and self.args is not None
            and getattr(self.args, "trace_kernel_ground_truth_phase", False)
        )

    def _get_kernel_boundary_sync_mode(self):
        """Return synchronization mode used at phase boundaries."""
        mode = "none"
        if self.args is not None:
            mode = getattr(self.args, "trace_kernel_boundary_sync_mode", "none")
        if mode not in ("none", "event", "global"):
            raise ValueError(f"Unsupported trace_kernel_boundary_sync_mode: {mode}")
        return mode

    def _sync_for_kernel_boundary(self):
        """Synchronize around phase boundaries to reduce cross-phase carry-in/out."""
        if not self.use_cuda or not self._is_timing_enabled():
            return
        mode = self._get_kernel_boundary_sync_mode()
        if mode == "none":
            return
        if mode == "event":
            boundary_event = torch.cuda.Event(enable_timing=False)
            boundary_event.record()
            boundary_event.synchronize()
            return
        torch.cuda.synchronize()

    def _get_cmd_sync_mode(self):
        """Return synchronization mode for top-level CMD timing."""
        mode = "global"
        if self.args is not None:
            mode = getattr(
                self.args,
                "trace_cmd_sync_mode",
                getattr(self.args, "trace_subop_sync_mode", "global"),
            )
        if mode not in ("global", "event"):
            raise ValueError(f"Unsupported trace_cmd_sync_mode: {mode}")
        return mode

    def _sync_for_cmd_timing(self):
        """Synchronize according to the configured top-level CMD sync mode."""
        mode = self._get_cmd_sync_mode()
        if mode == "event":
            if self.stop_event is None:
                raise ValueError("event sync mode requires a stop_event")
            self.stop_event.synchronize()
            return
        torch.cuda.synchronize()

    def _build_kernel_ground_truth_nvtx_label(
        self, phase: Optional[str] = None, extra_tags: Optional[Dict[str, object]] = None
    ):
        """Build stable NVTX label for kernel-level ground-truth analysis."""
        if self.args is None:
            return None
        label_prefix = getattr(self.args, "trace_kernel_ground_truth_prefix", "cmd_trace")
        if label_prefix is None:
            label_prefix = "cmd_trace"
        rank = getattr(self, "rank_id", "None")
        stage_id = getattr(self, "stage_id", "None")
        batch_id = getattr(self, "batch_id", "None")
        current_iter = getattr(self, "current_iter", "None")
        mg_state = getattr(self, "mg_state", "None")
        cmd_uid = getattr(self, "cmd_uid", "None")
        label = (
            f"{label_prefix}|rank={rank}|op={self.name_cmd}|state={mg_state}|"
            f"stage={stage_id}|batch={batch_id}|iter={current_iter}|cmd_uid={cmd_uid}"
        )
        if phase is not None:
            label += f"|phase={phase}"
        if extra_tags:
            for key in sorted(extra_tags):
                value = extra_tags[key]
                if value is None:
                    continue
                label += f"|{key}={value}"
        return label

    def _push_kernel_ground_truth_nvtx(self):
        """Push CMD-level NVTX range when kernel ground-truth mode is enabled."""
        if not self._is_kernel_ground_truth_enabled():
            return
        self._nvtx_label = self._build_kernel_ground_truth_nvtx_label()
        nvtx.range_push(self._nvtx_label)
        self._nvtx_range_pushed = True

    def _push_kernel_phase_nvtx(
        self, phase: str, extra_tags: Optional[Dict[str, object]] = None
    ):
        """Push nested phase NVTX range (phase=compute|comm) under current CMD."""
        if not self._is_kernel_ground_truth_phase_enabled():
            return False
        if phase not in ("compute", "comm"):
            raise ValueError(f"Unsupported kernel ground-truth phase: {phase}")
        self._sync_for_kernel_boundary()
        phase_label = self._build_kernel_ground_truth_nvtx_label(
            phase=phase, extra_tags=extra_tags
        )
        nvtx.range_push(phase_label)
        self._phase_nvtx_stack.append(phase_label)
        return True

    def _pop_kernel_phase_nvtx(self):
        """Pop latest nested phase NVTX range."""
        if not self._phase_nvtx_stack:
            return
        self._sync_for_kernel_boundary()
        nvtx.range_pop()
        self._phase_nvtx_stack.pop()

    def _pop_all_kernel_phase_nvtx(self):
        """Pop all remaining nested phase NVTX ranges."""
        while self._phase_nvtx_stack:
            self._pop_kernel_phase_nvtx()

    @contextmanager
    def phase_range(self, phase: str, extra_tags: Optional[Dict[str, object]] = None):
        """Context manager for phase-level NVTX ranges inside a CMD window."""
        pushed = self._push_kernel_phase_nvtx(phase, extra_tags=extra_tags)
        try:
            yield
        finally:
            if pushed:
                self._pop_kernel_phase_nvtx()

    def _record_compute_event(self, event):
        if self.compute_stream is None:
            event.record()
        else:
            event.record(self.compute_stream)

    def record_bucket_launch(self, fields):
        if self.compute_stream is None or self.start_event is None:
            raise ValueError(f"Timed DDP bucket {fields['comm_uid']} requires the parent CUDA clock")
        marker = torch.cuda.Event(enable_timing=True)
        marker.record(self.compute_stream)
        self._bucket_launches.append((fields, marker, len(self._replay_intervals)))

    @staticmethod
    @contextmanager
    def replay_io_range(args):
        """Exclude experiment replay from the enclosing command's elapsed time."""
        cmd = CMD.get_current_cmd()
        timed = cmd is not None and cmd._is_timing_enabled()
        if timed:
            if cmd.use_cuda:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                cmd._record_compute_event(start)
            else:
                started = time.perf_counter()
        enabled = bool(getattr(args, "trace_kernel_ground_truth", False)
                       and getattr(args, "trace_kernel_ground_truth_phase", False))
        if enabled:
            nvtx.range_push(f"scaling_replay_io|rank={args.fake_current_rank_id}")
        try:
            yield
        finally:
            if enabled:
                nvtx.range_pop()
            if timed:
                if cmd.use_cuda:
                    cmd._record_compute_event(stop)
                    cmd._replay_intervals.append((start, stop))
                else:
                    cmd._replay_wall_ms += (time.perf_counter() - started) * 1000

    @contextmanager
    def autograd_provenance(self, output_tensors):
        """Emit this CMD's identity on the CPU thread executing each autograd node."""
        if not self._is_kernel_ground_truth_phase_enabled():
            yield
            return
        roots = output_tensors if isinstance(output_tensors, (list, tuple)) else [output_tensors]
        nodes = [tensor.grad_fn for tensor in roots if tensor is not None and tensor.grad_fn is not None]
        visited = set()
        handles = []
        try:
            while nodes:
                node = nodes.pop()
                if node in visited:
                    continue
                visited.add(node)
                node_name = node.name()

                def enter_node(grad_outputs, name=node_name):
                    nvtx.range_push(self._build_kernel_ground_truth_nvtx_label(
                        extra_tags={"autograd_node": name}))
                    nvtx.range_push(self._build_kernel_ground_truth_nvtx_label(
                        phase="compute", extra_tags={"autograd_node": name}))

                def leave_node(grad_inputs, grad_outputs):
                    nvtx.range_pop()
                    nvtx.range_pop()

                handles.append(node.register_prehook(enter_node))
                handles.append(node.register_hook(leave_node))
                nodes.extend(parent for parent, _ in node.next_functions if parent is not None)
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _pop_kernel_ground_truth_nvtx(self):
        """Pop CMD-level NVTX range if pushed."""
        if not self._nvtx_range_pushed:
            return
        nvtx.range_pop()
        self._nvtx_range_pushed = False

    def no_trace_update(self, duration, timestamp):
        """Update CMD with duration and timestamp without tracing"""
        if not self._is_timing_enabled():
            return

        if self.micro_batch_ids_dict is not None:
            self.micro_batch_ids_dict[self.name_cmd] += 1
            self.batch_id = self.micro_batch_ids_dict[self.name_cmd]

        self.duration = duration
        self.time_stamp = timestamp
        if self.rank_id not in self.stage_operations_trace_dict:
            self.stage_operations_trace_dict[self.rank_id] = []
        self.stage_operations_trace_dict[self.rank_id].append(str(self))

    def __enter__(self):
        """Context manager entry with proper error handling"""
        if not self._is_timing_enabled() and not self._is_kernel_ground_truth_enabled():
            return self

        if self.micro_batch_ids_dict is not None:
            self.micro_batch_ids_dict[self.name_cmd] += 1
            self.batch_id = self.micro_batch_ids_dict[self.name_cmd]

        try:
            if not self._is_timing_enabled():
                self._push_kernel_ground_truth_nvtx()
                if self.group_kind is not None:
                    self._push_kernel_phase_nvtx("comm")
                return self
            if self.use_cuda:
                self.start_event = torch.cuda.Event(enable_timing=True)
                self.stop_event = torch.cuda.Event(enable_timing=True)
                self._record_compute_event(self.start_event)
                self._push_kernel_ground_truth_nvtx()
                if self.group_kind is not None:
                    self._push_kernel_phase_nvtx("comm")
            else:
                self.start_time = time.perf_counter()
        except Exception as e:
            print(f"Warning: Failed to start timing for {self.name_cmd}: {e}")
            
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with guaranteed cleanup"""
        try:
            self._pop_all_kernel_phase_nvtx()
            self._pop_kernel_ground_truth_nvtx()
            if not self._is_timing_enabled():
                return
            if self.use_cuda:
                compute_prefixes = [(0.0, self.start_event)]
                if self.stop_event is not None:
                    self._record_compute_event(self.stop_event)
                    self._sync_for_cmd_timing()
                    self.stop_time = time.perf_counter()
                    if self.start_event is not None:
                        self.duration = self._compute_elapsed_to(
                            self.stop_event, len(self._replay_intervals), compute_prefixes
                        )
                    else:
                        self.duration = 0.0
                else:
                    self.duration = 0.0
            else:
                torch.cuda.synchronize()
                self.stop_time = time.perf_counter()
                if self.start_time is not None:
                    self.duration = (self.stop_time - self.start_time) * 1000 - self._replay_wall_ms
                else:
                    self.duration = 0.0
            
            for fields, marker, replay_before in self._bucket_launches:
                offset = self._compute_elapsed_to(marker, replay_before, compute_prefixes)
                if not math.isfinite(self.duration) or not 0 <= offset <= self.duration:
                    raise ValueError(f"Invalid DDP compute prefix {offset} for {fields['comm_uid']} "
                                     f"in {self.cmd_uid} ({self.duration} ms)")
                fields["compute_launch_offset_ms"] = round(offset, 2)
            self.duration = round(self.duration, 2)
            if (self.op_semantics == "metadata_placeholder"
                    or self.name_cmd == "dp_allreduce" and self.mg_state == "finalize"
                    and getattr(self.args, "is_scaling_mode", False)):
                self.finalize_base_duration_ms = self.duration
            self.time_stamp = round(self.stop_time * 1000, 2)
            for index, marker, replay_before in self._subop_timestamps:
                if self.use_cuda:
                    offset = self._compute_elapsed_to(marker, replay_before, compute_prefixes)
                else:
                    offset = (marker - self.start_time) * 1000 - replay_before
                timestamp = round(self.time_stamp - self.duration + offset, 2)
                prefix, suffix = self.sub_operations[index].split(",timestamp=", 1)
                _, separator, attributes = suffix.partition(",")
                self.sub_operations[index] = prefix + f",timestamp={timestamp}" + separator + attributes

            if self.launch_error is None:
                # A finalize CMD can launch and finish its own buckets. Their CUDA
                # prefixes are ready now, and their trace rows must precede the wait.
                for fields in self.finished_bucket_events:
                    self.emit_trace_event(self.rank_id, self.stage_operations_trace_dict, "ddp_grad_comm", fields)
                self.stage_operations_trace_dict.setdefault(self.rank_id, []).append(str(self))
            
        except Exception as e:
            if self._bucket_launches or self.finished_bucket_events:
                raise
            print(f"Warning: Failed to stop timing for {self.name_cmd}: {e}")
        finally:
            self._pop_all_kernel_phase_nvtx()
            # Exception path may skip normal pop flow.
            self._pop_kernel_ground_truth_nvtx()
            # Ensure cleanup always happens
            if self._is_current_cmd:
                self.reset_current_cmd()
        if self.launch_error is not None:
            raise ValueError(f"Rank {self.rank_id} {self.name_cmd}: invalid launch capture: {self.launch_error}") from self.launch_error

    def _compute_elapsed_to(self, stop_event, replay_count, prefixes):
        """Reuse completed compute segments for all markers resolved at CMD exit."""
        for i in range(len(prefixes) - 1, replay_count):
            elapsed, start = prefixes[-1]
            replay_start, replay_stop = self._replay_intervals[i]
            prefixes.append((elapsed + start.elapsed_time(replay_start), replay_stop))
        elapsed, start = prefixes[replay_count]
        return elapsed + start.elapsed_time(stop_event)

    def __str__(self):
        """String representation of the CMD object"""
        if not self._is_timing_enabled():
            return CMD._format_trace_line(
                rank_id=self.rank_id,
                event_name=self.name_cmd,
                fields={
                    "stage_id": self.stage_id,
                    "batch_id": None,
                    "mg_state": self.mg_state,
                    "duration": None,
                    "description": self.description,
                    "group_kind": self.group_kind,
                    "cmd_uid": self.cmd_uid,
                    "op_semantics": self.op_semantics,
                    "finalize_base_duration_ms": self.finalize_base_duration_ms,
                },
                sub_operations=self.sub_operations,
            )
        return CMD._format_trace_line(
            rank_id=self.rank_id,
            event_name=self.name_cmd,
            fields={
                "stage_id": self.stage_id,
                "batch_id": self.batch_id,
                "mg_state": self.mg_state,
                "duration": self.duration,
                "description": self.description,
                "group_kind": self.group_kind,
                "cmd_uid": self.cmd_uid,
                "op_semantics": self.op_semantics,
                "finalize_base_duration_ms": self.finalize_base_duration_ms,
                "input__shape": self.input__shape,
                "input__dtype": self.input__dtype,
                "timestamp": self.time_stamp,
                **({"timing_basis": self.timing_basis} if self.timing_basis else {}),
            },
            sub_operations=self.sub_operations,
        )

    @staticmethod
    def _format_sub_operation(operation_name, duration, attr_info, timestamp_ms=None):
        timestamp = (
            round(time.perf_counter() * 1000, 2)
            if timestamp_ms is None
            else round(float(timestamp_ms), 2)
        )
        sub_operation = f"trace_src_func={operation_name},duration={duration},timestamp={timestamp}"
        if attr_info:
            sub_operation += "," + ",".join(f"{key}={value}" for key, value in attr_info.items())
        return sub_operation

    def add_sub_operation(self, operation_name, duration, attr_info, timestamp_ms=None):
        self.sub_operations.append(self._format_sub_operation(operation_name, duration, attr_info, timestamp_ms))

    @staticmethod
    def set_current_cmd(cmd):
        """Set the global current CMD instance with thread safety"""
        global current_cmd_var
        with cmd_var_lock:
            if current_cmd_var is not None:
                current_cmd_var._is_current_cmd = False
            if cmd is not None and (
                cmd._is_timing_enabled() or cmd._is_kernel_ground_truth_enabled()
            ):
                current_cmd_var = cmd
                cmd._is_current_cmd = True
            else:
                current_cmd_var = None

    @staticmethod
    def reset_current_cmd():
        """Reset the global current CMD instance with thread safety"""
        global current_cmd_var
        with cmd_var_lock:
            if current_cmd_var is not None:
                current_cmd_var._is_current_cmd = False
            current_cmd_var = None

    @staticmethod
    def get_current_cmd():
        """Get the global current CMD instance with thread safety"""
        global current_cmd_var
        with cmd_var_lock:
            return current_cmd_var
        
    @staticmethod
    def set_current_profile_sign(setting_sign):
        """Set the single GPU profile mode flag"""
        global single_gpu_profile
        with cmd_var_lock:
            single_gpu_profile = setting_sign

    @staticmethod
    def get_current_profile_sign():
        """Get the single GPU profile mode flag"""
        global single_gpu_profile
        with cmd_var_lock:
            return single_gpu_profile

    @staticmethod
    def _get_subop_sync_mode(current_cmd=None):
        """Return sub-operation sync mode with safe default."""
        mode = "global"
        cmd = current_cmd if current_cmd is not None else CMD.get_current_cmd()
        if cmd is not None and getattr(cmd, "args", None) is not None:
            mode = getattr(cmd.args, "trace_subop_sync_mode", "global")
        if mode not in ("global", "event"):
            raise ValueError(f"Unsupported trace_subop_sync_mode: {mode}")
        return mode

    @staticmethod
    def _sync_for_subop_timing(stop_event=None, current_cmd=None):
        """Synchronize for sub-op timing according to trace_subop_sync_mode."""
        mode = CMD._get_subop_sync_mode(current_cmd=current_cmd)
        if mode == "event":
            if stop_event is None:
                raise ValueError("event sync mode requires a stop_event")
            stop_event.synchronize()
            return
        torch.cuda.synchronize()

    @staticmethod
    def _is_scaling_metadata_only_comm(current_cmd, comm_func):
        """Whether this sub-op should only record trigger metadata in scaling mode."""
        if comm_func is None or current_cmd is None:
            return False
        args = getattr(current_cmd, "args", None)
        return bool(args is not None and getattr(args, "is_scaling_mode", False))

    @staticmethod
    def _should_time_scaling_metadata_comm(current_cmd):
        """Whether scaling metadata-only comm should carry measured sub-op duration."""
        if current_cmd is None:
            return False
        args = getattr(current_cmd, "args", None)
        return bool(
            args is not None and getattr(args, "scaling_trace_metadata_comm_duration", False)
        )

    @staticmethod
    def _cleanup_expired_async_records():
        """Clean up expired async records to prevent memory leaks"""
        current_time = time.time()
        with async_records_lock:
            expired_keys = []
            for key, record in CMD.temp_async_records.items():
                if current_time - record.get('created_time', 0) > CMD._async_record_timeout:
                    expired_keys.append(key)
            
            for key in expired_keys:
                print(f"Warning: Async operation {key} expired and was cleaned up")
                CMD.temp_async_records.pop(key, None)

    @staticmethod
    def get_trace_decorator(
        attrs: Optional[Dict[str, List[str]]] = None,
        group_type: Optional[str] = None,
        comm_func: Optional[str] = None,
        overlap_op: Optional[str] = None,
        dynamic_attrs: Optional[Dict[str, str]] = None,
        launch_records=None,
    ):
        """Get a decorator for tracing function calls"""

        def decorator(func):
            def wrapper(*args, **kwargs):
                # Fix: Correct condition check for async operations
                # TODO: I think in async comm. op, we should not use sync() which break the oringinal running mode (async and paralell)
                # 这2类async comm在real running mode的下，直接返回：因为无法记录comm（还会导致并行并发被sync破坏
                # scaling mode模式下，还是会测量耗时（单纯用于模拟cpu侧？）
                if (
                    func.__name__ in ["allreduce", "_reduce"]
                    and kwargs.get('async_op', False)
                    and CMD.get_current_profile_sign() is False
                ):
                    return func(*args, **kwargs)

                current_cmd = CMD.get_current_cmd()
                if current_cmd is not None and not current_cmd._is_timing_enabled():
                    with current_cmd.phase_range("comm") if comm_func is not None else nullcontext():
                        return func(*args, **kwargs)
                if current_cmd is not None and launch_records is not None:
                    # One async primitive may launch several endpoints. Time only the native
                    # host call. Never synchronize, wait, or retry it on a recording error.
                    rows = tuple(launch_records(current_cmd, *args, **kwargs))
                    phase = (current_cmd.phase_range("comm") if current_cmd._is_kernel_ground_truth_phase_enabled()
                             else nullcontext())
                    issued = False
                    try:
                        with phase:
                            start = time.perf_counter() * 1000
                            result = func(*args, **kwargs)
                            issued = True
                            returned = time.perf_counter() * 1000
                        encoded = []
                        for endpoint, fields in rows:
                            fields.update(op_semantics="async_launch", launch_start_ms=start,
                                          launch_return_ms=returned)
                            encoded.append(current_cmd._format_sub_operation(endpoint, 0.0, fields, start))
                        current_cmd.sub_operations.extend(encoded)
                    except Exception as error:
                        if not issued:
                            raise
                        # The caller owns live Work. Report the first error when it leaves the CMD.
                        if current_cmd.launch_error is None:
                            current_cmd.launch_error = error
                    return result
                if current_cmd is not None:
                    try:
                        def _run_func():
                            phase_range = getattr(current_cmd, "phase_range", None)
                            phase_ctx = (
                                phase_range("comm")
                                if comm_func is not None and callable(phase_range)
                                else nullcontext()
                            )
                            with phase_ctx:
                                return func(*args, **kwargs)

                        metadata_only_comm = CMD._is_scaling_metadata_only_comm(
                            current_cmd=current_cmd, comm_func=comm_func
                        )
                        time_metadata_only_comm = metadata_only_comm and CMD._should_time_scaling_metadata_comm(
                            current_cmd=current_cmd
                        )
                        sync_mode = CMD._get_subop_sync_mode(current_cmd=current_cmd)
                        subop_timestamp_ms = round(time.perf_counter() * 1000, 2)
                        compute_marker = None
                        if (metadata_only_comm and not time_metadata_only_comm
                                and (current_cmd.start_event is not None or current_cmd.start_time is not None)):
                            if current_cmd.use_cuda:
                                compute_marker = torch.cuda.Event(enable_timing=True)
                                current_cmd._record_compute_event(compute_marker)
                                replay_before = len(current_cmd._replay_intervals)
                            else:
                                compute_marker = time.perf_counter()
                                replay_before = current_cmd._replay_wall_ms
                        if current_cmd.use_cuda:
                            if metadata_only_comm and not time_metadata_only_comm:
                                # Scaling mode comm sub-op: keep trigger + metadata only.
                                result = _run_func()
                                duration = 0.0
                            else:
                                if sync_mode == "global":
                                    # In global sync mode, include synchronization wait in
                                    # sub-op duration. Otherwise, hidden wait time leaks into
                                    # enclosing CMD (e.g., forward_step) and inflates comp.
                                    start_time = time.perf_counter()
                                    result = _run_func()
                                    torch.cuda.synchronize()
                                    end_time = time.perf_counter()
                                    duration = (end_time - start_time) * 1000
                                else:
                                    start_event = torch.cuda.Event(enable_timing=True)
                                    stop_event = torch.cuda.Event(enable_timing=True)
                                    start_event.record()
                                    result = _run_func()
                                    stop_event.record()
                                    CMD._sync_for_subop_timing(
                                        stop_event=stop_event, current_cmd=current_cmd
                                    )
                                    duration = start_event.elapsed_time(stop_event)
                        else:
                            if metadata_only_comm and not time_metadata_only_comm:
                                result = _run_func()
                                duration = 0.0
                            else:
                                start_time = time.perf_counter()
                                result = _run_func()
                                torch.cuda.synchronize()
                                end_time = time.perf_counter()
                                duration = (end_time - start_time) * 1000  # convert to ms

                        attr_info = {}
                        bound_args = None
                        if attrs or dynamic_attrs:
                            try:
                                bound_args = inspect.signature(func).bind(*args, **kwargs)
                                bound_args.apply_defaults()

                                if attrs:
                                    for var_name, attributes in attrs.items():
                                        variable = bound_args.arguments.get(var_name)
                                        if variable is not None:
                                            for attr in attributes:
                                                if hasattr(variable, attr):
                                                    value = getattr(variable, attr)
                                                    if attr == 'shape':
                                                        attr_info[f"{var_name}_{attr}"] = list(value)
                                                    else:
                                                        attr_info[f"{var_name}_{attr}"] = value
                                                else:
                                                    attr_info[f"{var_name}_{attr}"] = variable

                                if dynamic_attrs:
                                    for attr_key, arg_name in dynamic_attrs.items():
                                        if arg_name in bound_args.arguments:
                                            attr_info[attr_key] = bound_args.arguments[arg_name]

                            except Exception as e:
                                print(f"Warning: Failed to extract attributes for {func.__name__}: {e}")

                        if group_type and 'group' not in attr_info:
                            attr_info['group'] = group_type
                        if comm_func:
                            attr_info['comm_func'] = comm_func
                        # if overlap_op:
                        #     attr_info['overlap_op'] = overlap_op

                        current_cmd.add_sub_operation(
                            func.__name__,
                            round(duration, 2),
                            attr_info,
                            timestamp_ms=subop_timestamp_ms,
                        )
                        if compute_marker is not None:
                            current_cmd._subop_timestamps.append(
                                (len(current_cmd.sub_operations) - 1, compute_marker, replay_before)
                            )
                    except ValueError:
                        raise
                    except Exception as e:
                        print(f"Warning: Failed to trace {func.__name__}: {e}")
                        result = func(*args, **kwargs)
                else:
                    # Handle the case when current_cmd is None - just execute without tracing
                    result = func(*args, **kwargs)
                return result

            return wrapper

        return decorator

    @staticmethod
    def async_start_trace(operation_name: str, var_dict: Dict[str, any], attrs: Dict[str, List[str]], group_type: Optional[str] = None, comm_func: Optional[str] = None):
        """Start tracing an async operation with thread safety and unique keys"""
        
        # Only scaling mode will invoke CMD.get_current_profile_sign()=true, i.e, the big async op will not be traced (only real running mode will trace the big async op)
        if CMD.get_current_profile_sign() is True:
            return None

        current_cmd = CMD.get_current_cmd()
        if current_cmd is None or not current_cmd._is_timing_enabled():
            return None

        # Clean up expired records periodically
        CMD._cleanup_expired_async_records()

        # raise 0

        # Generate unique key to avoid conflicts
        unique_key = f"{operation_name}_{uuid.uuid4().hex[:8]}_{time.time()}"
        
        attr_info = {}
        
        # Extract attributes first
        try:
            for var_name, variables in var_dict.items():
                if var_name in attrs:
                    for attr in attrs[var_name]:
                        if hasattr(variables, attr):
                            value = getattr(variables, attr)
                            attr_info[f"{var_name}_{attr}"] = list(value) if attr == 'shape' else value
                        else:
                            attr_info[f"{var_name}_{attr}"] = variables

            if group_type:
                attr_info['group'] = group_type
            if comm_func:
                attr_info['comm_func'] = comm_func
        except Exception as e:
            raise 0
            print(f"Warning: Failed to extract attributes for async {operation_name}: {e}")

        # Create timing record
        try:
            with async_records_lock:
                sync_mode = CMD._get_subop_sync_mode(current_cmd=current_cmd)
                if current_cmd.use_cuda:
                    record = {
                        'attr_info': attr_info,
                        'created_time': time.time(),
                        'operation_name': operation_name,
                        'sync_mode': sync_mode,
                        'start_time': time.perf_counter(),
                    }
                    if sync_mode == "event":
                        start_event = torch.cuda.Event(enable_timing=True)
                        start_event.record()
                        record['start_event'] = start_event
                    CMD.temp_async_records[unique_key] = record
                else:
                    start_time = time.perf_counter()
                    CMD.temp_async_records[unique_key] = {
                        'attr_info': attr_info, 
                        'start_time': start_time,
                        'created_time': time.time(),
                        'operation_name': operation_name
                    }
        except Exception as e:
            print(f"Warning: Failed to start async trace for {operation_name}: {e}")
            return None

        return unique_key

    @staticmethod
    def async_end_trace(unique_key: str):
        """End tracing an async operation using the unique key"""
        # single gpu profile模式下让装饰器控制即可
        if CMD.get_current_profile_sign() is True:
            return

        if unique_key is None:
            return

        current_cmd = CMD.get_current_cmd()
        if current_cmd is None or not current_cmd._is_timing_enabled():
            with async_records_lock:
                CMD.temp_async_records.pop(unique_key, None)
            return
        try:
            with async_records_lock:
                if unique_key in CMD.temp_async_records:
                    record = CMD.temp_async_records.pop(unique_key)
                    operation_name = record.get('operation_name', 'unknown')
                    duration = "Async operation, duration not measured"
                    attr_info = record.get('attr_info', {})
                    metadata_only_comm = CMD._is_scaling_metadata_only_comm(
                        current_cmd=current_cmd,
                        comm_func=attr_info.get('comm_func', None),
                    )
                    time_metadata_only_comm = metadata_only_comm and CMD._should_time_scaling_metadata_comm(
                        current_cmd=current_cmd
                    )
                    
                    if metadata_only_comm and not time_metadata_only_comm:
                        duration = 0.0
                    elif current_cmd.use_cuda:
                        sync_mode = record.get('sync_mode', CMD._get_subop_sync_mode(current_cmd=current_cmd))
                        if sync_mode == "global":
                            torch.cuda.synchronize()
                            start_time = record.get('start_time', None)
                            if start_time is not None:
                                duration = (time.perf_counter() - start_time) * 1000
                        else:
                            start_event = record.get('start_event', None)
                            if start_event is not None:
                                stop_event = torch.cuda.Event(enable_timing=True)
                                stop_event.record()
                                CMD._sync_for_subop_timing(
                                    stop_event=stop_event, current_cmd=current_cmd
                                )
                                duration = start_event.elapsed_time(stop_event)
                    else:
                        start_time = record.get('start_time', None)
                        if start_time is not None:
                            torch.cuda.synchronize()
                            end_time = time.perf_counter()
                            duration = (end_time - start_time) * 1000  # convert to ms
                    
                    current_cmd.add_sub_operation(operation_name, round(duration, 2), attr_info)
                else:
                    print(f"Warning: Async operation {unique_key} not found in records")
        except ValueError:
            raise
        except Exception as e:
            print(f"Warning: Failed to end async trace for {unique_key}: {e}")

    @staticmethod
    def _write_to_file(content):
        """Write content to log file"""
        filename = "./cmd_operations_log.txt"
        with open(filename, 'a') as f:
            f.write(f"{content}\n")

def write_list_to_file(stage_or_rank_id, list_to_write, file_path=None, name_args=None):
    """Write a list to file with proper naming and directory creation"""
    from megatron.training import get_args
    from megatron.core import parallel_state as mpu
    args = get_args()

    # Build a dynamic sub-directory name based on key parameters
    if args.is_scaling_mode:
        # For scaling mode, use fake args
        if (args.fake_pp * args.fake_tp * args.fake_exp) > 0:
            dp_size = args.fake_world_size // (args.fake_pp * args.fake_tp)
        else:
            dp_size = args.fake_world_size
        run_config = (
            f"pp{args.fake_pp}_"
            f"tp{args.fake_tp}_"
            f"ep{args.fake_exp}_"
            f"expn{args.fake_num_experts}_"
            f"dp{dp_size}_"
            f"nl{args.num_layers}_"
            f"hs{args.hidden_size}_"
            f"sl{args.seq_length}"
        )
    else:
        # For realistic mode, use actual mpu sizes
        run_config = (
            f"pp{mpu.get_pipeline_model_parallel_world_size()}_"
            f"tp{mpu.get_tensor_model_parallel_world_size()}_"
            f"exp{mpu.get_expert_model_parallel_world_size()}_"
            f"expn{args.num_experts}_"
            f"dp{mpu.get_data_parallel_world_size()}_"
            f"nl{args.num_layers}_"
            f"hs{args.hidden_size}_"
            f"sl{args.seq_length}"
        )

    log_file_name = f"{name_args}_rank{stage_or_rank_id}_{time.strftime('%Y%m%d%H%M%S')}.txt"

    if file_path is None:
        # This corresponds to 'realistic_trace' which is the default
        base_dir = "./realistic_trace"
        full_path = os.path.join(base_dir, run_config)
    else:
        # This corresponds to 'profiler_log' or other user-specified path
        full_path = os.path.join(file_path, run_config)
    
    os.makedirs(full_path, exist_ok=True)
    filename = os.path.join(full_path, log_file_name)

    with open(filename, 'w') as f:
        for item in list_to_write:
            f.write(f"{item}\n")
