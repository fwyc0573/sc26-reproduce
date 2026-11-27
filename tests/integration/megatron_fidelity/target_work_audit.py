"""Observe actual native Dense work using the existing strict audit representation."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import inspect
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from megatron.core import parallel_state
import megatron.core.pipeline_parallel.schedules as schedules
import megatron.training.training as training
from megatron.training import get_args
from megatron.training.checkpointing import get_rng_state
from megatron.core.utils import unwrap_model

from audit_old_dense_work import tensor_identities, tensor_identity
from dense_reduction_replay import DenseReductionCapture
from target_reduction_capture import capture_native_reductions


def state_identities(value, inspect_cpu=None):
    """Fingerprint checkpoint tensors while preserving native state structure."""
    leaves = []

    def structure(item):
        if torch.is_tensor(item) or isinstance(item, np.ndarray):
            fields = {}
            leaves.append((item, fields))
            return fields
        if isinstance(item, dict):
            return {key: structure(child) for key, child in item.items()}
        if isinstance(item, (tuple, list)):
            return [structure(child) for child in item]
        return item.item() if isinstance(item, np.generic) else item

    checkpoint = structure(value)
    tensors = (torch.from_numpy(item.copy()) if isinstance(item, np.ndarray) else item for item, _ in leaves)
    identities = tensor_identities(tensors, inspect_cpu=inspect_cpu)
    for (_, fields), identity in zip(leaves, identities, strict=True):
        fields.update(identity)
    return checkpoint


def _named_identities(parameters, inspect_cpu=None):
    parameters = list(parameters)
    identities = tensor_identities((tensor for _, tensor in parameters), inspect_cpu=inspect_cpu)
    return [{"name": name, **fields} for (name, _), fields in zip(parameters, identities, strict=True)]


def returned_loss(loss, last_stage):
    if not isinstance(loss, dict) or bool(loss) != last_stage or any(
            not isinstance(key, str) or not torch.is_tensor(value) or value.ndim != 0 for key, value in loss.items()):
        raise ValueError(f"Invalid returned loss dictionary for last_stage={last_stage}")
    return {key: tensor_identity(value) for key, value in loss.items()}


def shared_weight_identities(model):
    result = []
    for chunk in unwrap_model(model):
        if not chunk.share_embeddings_and_output_weights:
            continue
        weight = chunk.shared_embedding_or_output_weight()
        # The pinned GPT model returns None when this stage owns neither tied copy.
        if (weight is not None) != (chunk.pre_process or chunk.post_process):
            raise ValueError("Tied embedding weight differs from pipeline stage ownership")
        if weight is not None:
            result.append({"pre_process": chunk.pre_process, "post_process": chunk.post_process,
                           **tensor_identity(weight)})
    return result


def _bucket_sort_key(row):
    return (row["buffer_kind"], row["param_dtype"], row["bucket_id"],
            row["bucket_offset"], tuple(row["parameters"]))


def gradient_bucket_layout(model, distributed):
    """Describe native DDP buffers and bind each exact grad-data tensor to its bucket."""
    chunks = unwrap_model(model)
    names_by_parameter = {}
    for chunk in chunks:
        for name, parameter in chunk.named_parameters():
            names_by_parameter.setdefault(id(parameter), name)

    layout, by_tensor = [], {}
    for chunk_index, chunk in enumerate(model):
        for buffer_kind, buffers in (("dense", chunk.buffers), ("expert", chunk.expert_parallel_buffers)):
            for buffer_index, buffer in enumerate(buffers):
                group = buffer.data_parallel_group
                group_ranks = list(distributed.get_process_group_ranks(group))
                for bucket in buffer.buckets:
                    parameters = [names_by_parameter[id(parameter)] for parameter in bucket.params_list]
                    row = {
                        "buffer_kind": buffer_kind,
                        "buffer_index": buffer_index,
                        "chunk_index": chunk_index,
                        "param_dtype": str(buffer.param_dtype),
                        "grad_dtype": str(bucket.grad_data.dtype),
                        "bucket_id": int(bucket.bucket_id),
                        "bucket_offset": int(bucket.offset),
                        "bucket_numel": int(bucket.grad_data.numel()),
                        "bucket_numel_unpadded": int(bucket.numel_unpadded),
                        "param_count": len(bucket.params_list),
                        "parameters": parameters,
                        "group_ranks": group_ranks,
                    }
                    layout.append(row)
                    by_tensor[id(bucket.grad_data)] = row
    return sorted(layout, key=_bucket_sort_key), by_tensor


class NativeWorkAudit:
    """Retain initialization, pipeline operands, reductions and optimizer identities.

    Tensor transfers, hashes and completion waits are diagnostic work. This audit
    must run separately from the coarse timing controls.
    """

    cp_mode = "native"
    inspect_parameter_cpu = None

    def __init__(self, entry, directory, case=None):
        self.entry = entry
        self.directory = Path(directory)
        self.report = {"scope": "Native Dense work/state and original operands; not timing acceptance.",
                       "steps": [], "execution_completed": False}
        self.current = None
        self.reductions = None
        self.unscale_calls = 0
        self.scaler_updates = []
        self.cp_operands = None
        self.case = case
        self.allow_overlap = bool(case and case.overlap_grad_reduce)

    def parameters(self):
        return [(f"{index}.{name}", param) for index, chunk in enumerate(unwrap_model(self.model))
                for name, param in chunk.named_parameters()]

    def gradients(self):
        return _named_identities(((name, param.main_grad) for name, param in self.parameters() if hasattr(param, "main_grad")),
                                 self.inspect_parameter_cpu)

    def weights(self):
        return _named_identities(self.parameters(), self.inspect_parameter_cpu)

    def rng_state(self):
        return get_rng_state("torch", parallel_state.get_tensor_model_parallel_group(),
            parallel_state.get_pipeline_model_parallel_group(),
            dp_cp_group=parallel_state.get_data_parallel_group(with_context_parallel=True),
            dp_group=parallel_state.get_data_parallel_group())

    def read_evidence(self, read):
        return read()

    def send_identity(self, field, mb, tensor):
        return tensor_identity(tensor)

    def observe_optimizer(self, optimizer):
        return nullcontext()

    def save_tensor(self, name, tensor):
        if tensor is None:
            return
        destination = self.directory / "pipeline" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            torch.save(tensor.detach().cpu(), output)

    def initialize(self, optimizer, scheduler):
        self.report.update(logical_rank=self.rank, physical_rank=torch.distributed.get_rank(),
            parameter_shapes=self.weights(), optimizer_initial_state=state_identities(optimizer.state_dict(), self.inspect_parameter_cpu),
            scheduler_initial_state=scheduler.state_dict(),
            gradient_scaling_factors=[bucket.gradient_scaling_factor for chunk in self.model
                for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets])
        self.report["shared_weights"] = shared_weight_identities(self.model)
        rng = self.rng_state()
        self.report["initial_rng_state"] = state_identities(rng)
        destination = self.directory / "initial" / f"rank{self.rank}.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Torch serializes native CUDA tensors to storage without allocating a
        # second full model copy. Restore through map_location in fake replay.
        with destination.open("xb") as output:
            torch.save({"rank": self.rank, "model": [chunk.state_dict() for chunk in unwrap_model(self.model)],
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng_state": rng}, output)
        self.report["initial_state"] = {"path": str(destination), "bytes": destination.stat().st_size}

    def validate_configuration(self, resolved):
        cp_ok = resolved.context_parallel_size == 1 or (self.cp_operands is not None
            and self.cp_operands.admits(self.case, resolved.rank, self.cp_mode))
        if not cp_ok:
            raise ValueError("CP capture requires active registered CP operands for this rank and mode")
        if (resolved.tensor_model_parallel_size != 1 or resolved.pipeline_model_parallel_size != (self.case.pp if self.case else 2)
                or resolved.expert_model_parallel_size != 1
                or resolved.use_distributed_optimizer
                or (resolved.overlap_grad_reduce and not self.allow_overlap)):
            raise ValueError("This native operand audit requires Dense TP1/EP1, the registered pipeline and optimizer configuration")
        if resolved.overlap_grad_reduce and (resolved.ddp_bucket_size is None or resolved.ddp_bucket_size <= 0):
            raise ValueError("Overlap operand capture requires an explicit positive DDP bucket size")
        if self.case is not None:
            case = self.case
            actual = (resolved.world_size, resolved.tensor_model_parallel_size,
                resolved.pipeline_model_parallel_size, resolved.expert_model_parallel_size,
                resolved.context_parallel_size, resolved.global_batch_size,
                resolved.overlap_grad_reduce, resolved.ddp_bucket_size)
            expected = (case.world, case.tp, case.pp, case.ep, case.cp, case.global_batch,
                case.overlap_grad_reduce, case.bucket_size)
            if actual != expected:
                raise ValueError("Native operand audit arguments differ from the registered case")
            self.report.update(case=case.name, overlap_grad_reduce=self.allow_overlap,
                ddp_bucket_size=resolved.ddp_bucket_size)

    def observe_work(self):
        return nullcontext()

    @contextmanager
    def installed(self):
        original_step = training.train_step
        step_signature = inspect.signature(original_step)
        original_forward = schedules.forward_step
        forward_signature = inspect.signature(original_forward)
        original_backward = schedules.backward_step
        backward_signature = inspect.signature(original_backward)
        original_batch = self.entry.get_batch

        @wraps(original_batch)
        def batch(*args, **kwargs):
            result = original_batch(*args, **kwargs)
            if self.current is not None:
                if len(result) != len(self.entry.BATCH_KEYS):
                    raise ValueError("Native batch does not match the target BATCH_KEYS schema")
                self.current["batches"].append({name: state_identities(value)
                    for name, value in zip(self.entry.BATCH_KEYS, result, strict=True)})
            return result

        @wraps(original_forward)
        def forward(*args, **kwargs):
            if self.current is None:
                return original_forward(*args, **kwargs)
            bound = forward_signature.bind(*args, **kwargs)
            microbatch = self.current["forward_count"]
            self.current["forward_count"] += 1
            input_tensor = bound.arguments["input_tensor"]
            input_tensor = input_tensor[0] if isinstance(input_tensor, list) else input_tensor
            # The marked receive witness belongs to the schedule entry, before the model can use the buffer.
            marked = self.case is not None and self.case.is_memory_pilot
            if marked:
                received = self.read_evidence(lambda: tensor_identity(input_tensor))
            result = original_forward(*args, **kwargs)
            output_tensor, num_tokens = result
            output_tensor = output_tensor[0] if isinstance(output_tensor, list) else output_tensor
            self.current["pipeline"].append({"microbatch": microbatch,
                "input": received if marked else tensor_identity(input_tensor),
                "output": self.send_identity("output", microbatch, output_tensor),
                "num_tokens": state_identities(num_tokens)})
            self.save_tensor(f"activation_to_rank{self.rank}_iter{self.ordinal}_mb{microbatch}.pt", input_tensor)
            return result

        @wraps(original_backward)
        def backward(*args, **kwargs):
            if self.current is None:
                return original_backward(*args, **kwargs)
            bound = backward_signature.bind(*args, **kwargs)
            microbatch = self.current["backward_count"]
            self.current["backward_count"] += 1
            gradient = bound.arguments["output_tensor_grad"]
            gradient = gradient[0] if isinstance(gradient, list) else gradient
            self.current["pipeline"][microbatch]["output_gradient"] = self.read_evidence(lambda: tensor_identity(gradient))
            self.save_tensor(f"grad_to_rank{self.rank}_iter{self.ordinal}_mb{microbatch}.pt", gradient)
            result = original_backward(*args, **kwargs)
            input_gradient = result[0] if isinstance(result, list) else result
            self.current["pipeline"][microbatch]["input_gradient"] = self.send_identity("input_gradient", microbatch, input_gradient)
            return result

        @wraps(original_step)
        def step(*args, **kwargs):
            bound = step_signature.bind(*args, **kwargs)
            resolved = get_args()
            self.validate_configuration(resolved)
            self.rank = resolved.rank
            self.model = bound.arguments["model"]
            if resolved.overlap_grad_reduce:
                self.bucket_layout, bucket_by_tensor = gradient_bucket_layout(self.model, torch.distributed)
                if "bucket_layout" in self.report and self.report["bucket_layout"] != self.bucket_layout:
                    raise ValueError("Native DDP bucket layout changed between training steps")
                self.report.update(bucket_layout=self.bucket_layout,
                    bucket_layout_source="native_grad_data_tensor_identity")
            else:
                bucket_by_tensor = None
            optimizer = bound.arguments["optimizer"]
            scheduler = bound.arguments["opt_param_scheduler"]
            config = bound.arguments["config"]
            if not self.report["steps"]:
                if self.case is not None and self.case.dense_te:
                    from probe_target_model_constructors import expected_control, inspect_te_stage, resolved_control
                    chunk, = unwrap_model(self.model)
                    observed = resolved_control(resolved, chunk.config)
                    if observed != expected_control(self.case):
                        raise ValueError(f"Native Dense TE configuration differs from the control: {observed}")
                    if self.case.context_operands:
                        from context_operands import inspect_te_stage as inspect_context_stage
                        stage = inspect_context_stage(chunk, parallel_state.get_pipeline_model_parallel_rank(), chunk.config, self.case)
                    else:
                        stage = inspect_te_stage(chunk, parallel_state.get_pipeline_model_parallel_rank(), chunk.config)
                    if self.case.requires_attention_readback:
                        from probe_target_model_constructors import attention_setting
                        self.report["attention_setting"] = self.read_evidence(lambda: attention_setting(chunk))
                    self.report.update(resolved_configuration=observed,
                        model_stage=stage)
                self.initialize(optimizer, scheduler)
            self.ordinal = len(self.report["steps"])
            self.current = {"iteration": bound.arguments["iteration"], "forward_count": 0,
                "backward_count": 0, "finalization_count": 0, "optimizer_count": 0,
                "batches": [], "pipeline": [], "rng_before_step": state_identities(self.rng_state())}
            self.report["steps"].append(self.current)
            self.reductions = DenseReductionCapture(self.directory / "reductions", self.rank, self.ordinal)
            if self.case and self.case.is_memory_pilot and self.cp_mode == 'native':
                from memory_pilot import reduction_role
                self.reductions.role = lambda tensor, op, members: reduction_role(
                    self.current, tensor, op, members, self.case, self.rank, self.report['resolved_configuration'])
            if bucket_by_tensor is not None:
                self.reductions.ddp_bucket_by_tensor = bucket_by_tensor
            original_finalize = config.finalize_model_grads_func
            original_optimizer = optimizer.step

            @wraps(original_finalize)
            def finalize(*final_args, **final_kwargs):
                self.current["finalization_count"] += 1
                self.current["pre_dp_grads"] = self.gradients()
                result = original_finalize(*final_args, **final_kwargs)
                self.current["post_dp_grads"] = self.gradients()
                return result

            @wraps(original_optimizer)
            def optimizer_step(*opt_args, **opt_kwargs):
                self.current["optimizer_count"] += 1
                self.current["grads_before_optimizer"] = self.gradients()
                with self.observe_optimizer(optimizer):
                    result = original_optimizer(*opt_args, **opt_kwargs)
                successful, norm, zeros = result
                value = None if norm is None else float(norm)
                self.current["optimizer"] = {"update_successful": bool(successful),
                    "grad_norm": value if value is None or math.isfinite(value) else str(value),
                    "grad_norm_finite": value is not None and math.isfinite(value),
                    "num_zeros": None if zeros is None else float(zeros),
                    "grad_scale_func_set": config.grad_scale_func is not None,
                    "loss_scale": float(optimizer.get_loss_scale()),
                    "unscale_calls_total": self.unscale_calls, "scaler_updates": list(self.scaler_updates)}
                self.current["optimizer_state"] = state_identities(optimizer.state_dict(), self.inspect_parameter_cpu)
                self.current["model_weights_after_optimizer"] = self.weights()
                self.current["scheduler_before_step"] = scheduler.state_dict()
                return result

            try:
                with ExitStack() as stack:
                    stack.enter_context(patch.object(config, "finalize_model_grads_func", finalize))
                    stack.enter_context(patch.object(optimizer, "step", optimizer_step))
                    if resolved.fp16:
                        def count_unscale(function):
                            @wraps(function)
                            def unscale():
                                self.unscale_calls += 1
                                return function()
                            return unscale

                        def record_scaler_update(function):
                            @wraps(function)
                            def scaler_update(found_inf):
                                self.scaler_updates.append(bool(found_inf))
                                return function(found_inf)
                            return scaler_update

                        for child in optimizer.chained_optimizers:
                            stack.enter_context(patch.object(child, "_unscale_main_grads_and_check_for_nan",
                                count_unscale(child._unscale_main_grads_and_check_for_nan)))
                            stack.enter_context(patch.object(child.grad_scaler, "update",
                                record_scaler_update(child.grad_scaler.update)))
                    stack.enter_context(self.observe_work())
                    result = original_step(*args, **kwargs)
                    if self.cp_operands is not None or (self.case and self.case.is_memory_pilot):
                        self.current["returned_loss"] = self.read_evidence(lambda: returned_loss(
                            result[0], self.rank in self.case.stage_ranks(self.case.pp - 1)))
                    manifest = self.reductions.finish()
                    self.current["native_reduction_inputs"] = str(manifest)
                    self.current["collective_count"] = len(self.reductions.records)
                    if resolved.overlap_grad_reduce:
                        bucket_records = [row for row in self.reductions.records if row.get("ddp_bucket")]
                        if sorted((row["ddp_bucket_metadata"] for row in bucket_records), key=_bucket_sort_key) != self.bucket_layout:
                            raise ValueError("Native step did not capture every registered DDP bucket reduction")
                        self.current["ddp_bucket_collectives"] = len(bucket_records)
                    self.current["rng_after_step"] = state_identities(self.rng_state())
                    return result
            finally:
                self.current = None
                self.reductions = None

        try:
            with patch.object(training, "train_step", step), patch.object(schedules, "forward_step", forward), \
                    patch.object(schedules, "backward_step", backward), patch.object(self.entry, "get_batch", batch), \
                    capture_native_reductions(torch.distributed, lambda: self.reductions):
                yield self
            self.report["execution_completed"] = True
        finally:
            self.report["optimizer_norms_finite"] = bool(self.report["steps"]) and all(
                row.get("optimizer", {}).get("grad_norm_finite") is True for row in self.report["steps"])
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / f"rank{get_args().rank}.json").open("x") as output:
                json.dump(self.report, output, indent=2)
