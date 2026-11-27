"""Observe dense native/fake work identity before accepting timing comparisons."""

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import sys



@contextmanager
def deterministic_backward(enabled):
    """Control Torch gradient algorithms without changing the forward path."""
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    if enabled:
        torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        if enabled:
            torch.use_deterministic_algorithms(previous)


def tensor_identity(tensor, scale=None, *, inspect_cpu=None):
    """Compare finite values while preserving the original storage fingerprint."""
    if tensor is None:
        return None
    import torch

    cpu = tensor.detach().contiguous().cpu()
    if scale is not None:
        cpu = cpu * scale
    result = _cpu_identity(cpu)
    if inspect_cpu is not None:
        inspect_cpu(cpu, result)
    return result


def _cpu_identity(cpu):
    import numpy as np
    import torch

    flat = cpu.reshape(-1)
    raw = np.ascontiguousarray(flat.view(torch.uint8).numpy())
    shape, dtype = list(cpu.shape), str(cpu.dtype)
    exponents = {torch.bfloat16: 0x7f80, torch.float16: 0x7c00,
                 torch.float32: 0x7f800000, torch.float64: 0x7ff0000000000000}
    if cpu.dtype in exponents:
        words = raw.view(f"u{cpu.element_size()}")
        # Fork the running SHA only at the first block whose bytes actually change.
        original, normalized = hashlib.sha256(), None
        block_elements = (4 << 20) // cpu.element_size()
        for offset in range(0, words.size, block_elements):
            block = words[offset:offset + block_elements]
            canonical = block
            # Include subnormals: Torch's comparison can flush them to zero.
            if np.any(((block & exponents[cpu.dtype]) == 0) & (block != 0)):
                zeros = (flat[offset:offset + block.size] == 0).numpy() & (block != 0)
                if zeros.any():
                    canonical = block.copy()
                    canonical[zeros] = 0
                    if normalized is None:
                        normalized = original.copy()
            original.update(block)
            if normalized is not None:
                normalized.update(canonical)
        raw_sha256 = original.hexdigest()
        sha256 = normalized.hexdigest() if normalized is not None else raw_sha256
    else:
        sha256 = raw_sha256 = hashlib.sha256(raw).hexdigest()
        if cpu.is_floating_point():
            canonical = cpu.clone()
            canonical[canonical == 0] = 0
            sha256 = hashlib.sha256(canonical.reshape(-1).view(torch.uint8).numpy()).hexdigest()
    return {"shape": shape, "dtype": dtype, "sha256": sha256, "raw_sha256": raw_sha256}


def _identity_workers():
    """Share the affinity and ancestor CFS quotas among torchrun's local ranks."""
    cpus = len(os.sched_getaffinity(0))
    groups = {}
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, group = line.split(':', 2)
        if not controllers or 'cpu' in controllers.split(','):
            groups['cgroup' if controllers else 'cgroup2'] = Path(group)
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        mount, fs = line.split(' - ')
        kind, _, options = fs.split()[:3]
        if kind not in groups or (kind == 'cgroup' and 'cpu' not in options.split(',')):
            continue
        root, location = map(Path, mount.split()[3:5])
        group = groups[kind]
        relative = group.relative_to(root if group.is_relative_to(root) else '/')
        directory = location / relative
        while directory.is_relative_to(location):
            if kind == 'cgroup2' and (directory / 'cpu.max').is_file():
                quota, period = (directory / 'cpu.max').read_text().split()
                if quota != 'max':
                    cpus = min(cpus, int(quota) // int(period))
            elif kind == 'cgroup' and (directory / 'cpu.cfs_quota_us').is_file():
                quota = int((directory / 'cpu.cfs_quota_us').read_text())
                if quota > 0:
                    cpus = min(cpus, quota // int((directory / 'cpu.cfs_period_us').read_text()))
            directory = directory.parent
    return max(1, cpus // int(os.environ.get('LOCAL_WORLD_SIZE', 1)))


def tensor_identities(tensors, *, inspect_cpu=None):
    """Hash a snapshot in order, staging device reads on the calling thread."""
    def hash_snapshot(cpu):
        result = _cpu_identity(cpu)
        if inspect_cpu is not None:
            inspect_cpu(cpu, result)
        return result

    identities, pending = [], deque()
    outstanding = largest = 0
    pool = None
    with ExitStack() as join:
        for tensor in tensors:
            size = tensor.numel() * tensor.element_size()
            if size < 1 << 20:
                identities.append(tensor_identity(tensor) if inspect_cpu is None else tensor_identity(tensor, inspect_cpu=inspect_cpu))
                continue
            if pool is None:
                workers = _identity_workers()
                pool = join.enter_context(ThreadPoolExecutor(workers))
            largest = max(largest, size)
            # The serial audit held a CPU tensor and both full byte strings.
            while pending and (len(pending) >= workers or outstanding + size > 3 * largest):
                future, extent = pending.popleft()
                future.result()
                outstanding -= extent
            cpu = tensor.detach().contiguous().cpu()
            future = pool.submit(hash_snapshot, cpu)
            del cpu
            identities.append(future)
            pending.append((future, size))
            outstanding += size
    return [item.result() if isinstance(item, Future) else item for item in identities]


def save_gradient_snapshot(parameters, destination, rank, iteration):
    """Save actual post-reduction tensors for later strict boundary replay."""
    import torch

    gradients = [{"name": name, "gradient": param.main_grad.detach().cpu()}
                 for name, param in parameters if hasattr(param, "main_grad")]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        torch.save({"rank": rank, "iteration": iteration, "gradients": gradients}, output)
    return {"path": str(destination), "parameter_count": len(gradients),
            "bytes": destination.stat().st_size}


def optimizer_state_identities(optimizer):
    """Record main weights, moments and group settings without retaining weight copies."""
    import torch

    groups = []
    for child in getattr(optimizer, "chained_optimizers", [optimizer]):
        for group in child.param_groups:
            states = []
            for param in group["params"]:
                state = {key: tensor_identity(value) if torch.is_tensor(value) else value
                         for key, value in child.state[param].items()}
                states.append({"main_parameter": tensor_identity(param), "state": state})
            groups.append({"settings": {key: value for key, value in group.items() if key != "params"},
                           "parameters": states})
    return groups



def tensor_layout(value):
    """Record module tensor layouts without adding tensor transfers."""
    import torch

    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [tensor_layout(item) for item in value]
    if isinstance(value, dict):
        return {key: tensor_layout(item) for key, item in value.items()}
    return None


def save_moe_snapshot(records, destination, rank, step):
    """Retain actual MoE values for diagnosis without changing model execution."""
    import torch

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        torch.save({"rank": rank, "step": step, "records": records}, output)
    return {"path": str(destination), "bytes": destination.stat().st_size,
            "rank": rank, "step": step, "record_count": len(records),
            "backward_record_count": sum(all(name + "_gradient" in record for name in
                ("input", "dispatched_input", "expert_output", "output")) for record in records)}


def observe_module_work(model, current_step, moe_layer_type, moe_tensors=None):
    """Observe leaf layouts and optionally retain actual native MoE values."""
    def install_moe(layer, name):
        active = None
        tensors = None

        def retain(value):
            return value.detach().cpu().clone()

        def retain_boundary(record, name, value):
            record[name] = retain(value)
            if value.requires_grad:
                def gradient(grad):
                    record[name + "_gradient"] = retain(grad)
                value.register_hook(gradient)

        def begin(module, inputs):
            nonlocal active, tensors
            step = current_step()
            if step is None:
                return
            active = {"layer": name, "microbatch": step["forward_count"] - 1,
                      "input": tensor_identity(inputs[0]),
                      "local_expert_indices": list(module.local_expert_indices),
                      "fixed_routing": bool(getattr(module.config, "pre_fixed_routing_results", None))}
            step.setdefault("moe", []).append(active)
            if moe_tensors is not None:
                tensors = {"layer": name, "microbatch": active["microbatch"]}
                retain_boundary(tensors, "input", inputs[0])
                moe_tensors.append(tensors)

        def end(module, inputs, output):
            if active is not None:
                active["output"] = tensor_identity(output[0])
                if tensors is not None:
                    retain_boundary(tensors, "output", output[0])

        original_permutation = layer.token_dispatcher.token_permutation
        original_unpermutation = layer.token_dispatcher.token_unpermutation

        @wraps(original_permutation)
        def permutation(hidden_states, scores, indices):
            result = original_permutation(hidden_states, scores, indices)
            if active is not None:
                dispatched, counts = result
                active.update(routing_indices=tensor_identity(indices), routing_scores=tensor_identity(scores),
                              dispatched_input=tensor_identity(dispatched), tokens_per_expert=counts.tolist())
                if tensors is not None:
                    tensors.update(routing_indices=retain(indices), tokens_per_expert=retain(counts))
                    retain_boundary(tensors, "routing_scores", scores)
                    retain_boundary(tensors, "dispatched_input", dispatched)
            return result

        @wraps(original_unpermutation)
        def unpermutation(hidden_states, bias=None):
            if active is not None:
                active["expert_output"] = tensor_identity(hidden_states)
                if tensors is not None:
                    retain_boundary(tensors, "expert_output", hidden_states)
            return original_unpermutation(hidden_states, bias)

        layer.register_forward_pre_hook(begin)
        layer.register_forward_hook(end)
        layer.token_dispatcher.token_permutation = permutation
        layer.token_dispatcher.token_unpermutation = unpermutation

    for chunk_index, chunk in enumerate(model):
        for name, module in chunk.named_modules():
            label = str(chunk_index) + "." + name
            if isinstance(module, moe_layer_type):
                install_moe(module, label)
            if list(module.children()):
                continue

            def leaf(module, inputs, output, label=label):
                step = current_step()
                if step is not None:
                    step.setdefault("module_calls", []).append({
                        "module": label, "type": type(module).__name__,
                        "microbatch": step["forward_count"] - 1,
                        "inputs": tensor_layout(inputs), "output": tensor_layout(output)})

            module.register_forward_hook(leaf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--native-replay-directory", type=Path)
    parser.add_argument("--native-reduction-directory", type=Path)
    parser.add_argument("--optimizer-state-fingerprints", action="store_true")
    parser.add_argument("--deterministic-backward", action="store_true")
    options, training_args = parser.parse_known_args()
    if options.native_replay_directory is not None:
        options.native_replay_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.native_reduction_directory is not None:
        options.native_reduction_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    sys.argv = ["pretrain_llama.py", *training_args]
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))

    import torch
    import pretrain_llama as entry
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.profiler.utils as fake_work
    from megatron.training.utils import unwrap_model
    from megatron.core.enums import ModelType
    from megatron.core.utils import get_model_config
    from megatron.core.transformer.moe.moe_layer import MoELayer

    report = {"scope": "Work identity audit with tensor copies; not timing acceptance.",
              "source": str(root), "python": sys.version, "torch": torch.__version__,
              "deterministic_algorithms_at_start": torch.are_deterministic_algorithms_enabled(),
              "deterministic_backward": options.deterministic_backward,
              "steps": [], "parameter_shapes": [], "shared_weights": [],
              "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                  for name in ("megatron/training/training.py", "megatron/core/optimizer/clip_grads.py",
                               "tests/integration/megatron_fidelity/audit_old_dense_work.py")}}
    current = None
    config = None
    moe_tensors = None

    def begin_step():
        nonlocal current
        if moe_tensors is not None:
            moe_tensors.clear()
        args = get_args()
        current = {"iteration": args.iteration, "current_iter": args.current_iter,
                   "simu_start": args.simu_start, "forward_count": 0, "backward_count": 0,
                   "batches": [], "pipeline": [], "finalization_count": 0, "optimizer_count": 0}
        report["steps"].append(current)

    def observe_batch(function):
        @wraps(function)
        def observed(*args, **kwargs):
            values = list(function(*args, **kwargs))
            if current is not None:
                current["batches"].append({name: tensor_identity(value) for name, value in
                    zip(("tokens", "labels", "loss_mask", "attention_mask", "position_ids"), values)})
            return values
        return observed

    entry.get_batch = observe_batch(entry.get_batch)
    fake_work.sim_get_batch = observe_batch(fake_work.sim_get_batch)

    def first_tensor(value):
        return value[0] if isinstance(value, list) else value

    def observe_work(function, kind, fake=False):
        @wraps(function)
        def observed(*args, **kwargs):
            if fake and kind == "forward" and (current is None or "optimizer" in current):
                begin_step()
            microbatch = current[kind + "_count"]
            current[kind + "_count"] += 1
            resolved = get_args()
            rank = resolved.fake_current_rank_id if fake else resolved.rank
            step = len(report["steps"]) - 1
            directory = options.native_replay_directory
            if kind == "backward":
                gradient = first_tensor(args[3] if fake else args[2])
                current["pipeline"][microbatch]["output_gradient"] = tensor_identity(gradient)
                if directory is not None and not fake and gradient is not None:
                    torch.save(gradient.detach().cpu(), directory /
                        f"grad_to_rank{rank}_iter{step}_mb{microbatch}.pt")
            with deterministic_backward(options.deterministic_backward and kind == "backward"):
                if kind == "backward":
                    current.setdefault("backward_deterministic_modes", []).append(
                        torch.are_deterministic_algorithms_enabled())
                result = function(*args, **kwargs)
            if kind == "forward":
                output = first_tensor(result[0] if fake else result)
                input_tensor = first_tensor(result[1] if fake else args[4])
                current["pipeline"].append({"microbatch": microbatch,
                    "input": tensor_identity(input_tensor), "output": tensor_identity(output)})
                if directory is not None and not fake and input_tensor is not None:
                    torch.save(input_tensor.detach().cpu(), directory /
                        f"activation_to_rank{rank}_iter{step}_mb{microbatch}.pt")
            return result
        return observed

    schedules.forward_step = observe_work(schedules.forward_step, "forward")
    schedules.backward_step = observe_work(schedules.backward_step, "backward")
    fake_work.sim_forward_step = observe_work(fake_work.sim_forward_step, "forward", fake=True)
    fake_work.sim_backward_step = observe_work(fake_work.sim_backward_step, "backward", fake=True)
    original_train_step = training.train_step

    @wraps(original_train_step)
    def train_step(*args, **kwargs):
        begin_step()
        return original_train_step(*args, **kwargs)
    training.train_step = train_step
    original_setup = training.setup_model_and_optimizer

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal config, moe_tensors
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        config = get_model_config(model[0])
        resolved = get_args()
        if options.native_replay_directory is not None and not resolved.is_scaling_mode:
            moe_tensors = []
        observe_module_work(unwrap_model(model), lambda: current, MoELayer, moe_tensors)
        if options.native_reduction_directory is not None and resolved.is_scaling_mode:
            raise ValueError("Native reduction capture requires real distributed execution")
        if options.native_replay_directory is not None:
            if resolved.is_scaling_mode:
                shutil.copytree(options.native_replay_directory,
                                resolved.scaling_replay_cache_dir, dirs_exist_ok=True)
            else:
                options.native_replay_directory.mkdir(parents=True, exist_ok=True)
        report["arguments"] = {name: str(value) for name, value in vars(resolved).items()
                               if name not in ("stage_operations_trace", "global_model_params_dict")}
        report["logical_rank"] = resolved.fake_current_rank_id if resolved.is_scaling_mode else resolved.rank
        report["physical_rank"] = torch.distributed.get_rank()
        report["device"] = torch.cuda.get_device_name()
        for chunk in unwrap_model(model):
            if chunk.share_embeddings_and_output_weights:
                weight = chunk.shared_embedding_or_output_weight().detach()
                report["shared_weights"].append({"pre_process": chunk.pre_process,
                    "post_process": chunk.post_process, "shape": list(weight.shape),
                    "norm": float(weight.norm()),
                    "first_values": weight.flatten()[:16].cpu().tolist(),
                    "sha256": tensor_identity(weight)["sha256"]})
            report["parameter_shapes"].extend({"name": name, **tensor_identity(param)}
                                             for name, param in chunk.named_parameters())
        def gradient_identities(local_scaling=False):
            return [{"name": name, **tensor_identity(param.main_grad,
                        chunk.param_to_buffer[param].gradient_scaling_factor if local_scaling else None)}
                    for chunk, module in zip(model, unwrap_model(model))
                    for name, param in module.named_parameters()
                    if hasattr(param, "main_grad")]

        for model_chunk in model:
            original_finish = model_chunk.finish_grad_sync

            def finish_grad_sync(original=original_finish):
                current["finalization_count"] += 1
                current["pre_dp_grads"] = gradient_identities()
                expected = gradient_identities(local_scaling=True) if resolved.is_scaling_mode else None
                result = original()
                current["post_dp_grads"] = gradient_identities()
                if expected is not None:
                    current["local_gradient_scaling_matches"] = current["post_dp_grads"] == expected
                current["dp_communication_issued"] = all(bucket.communication_issued
                    for chunk in model for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets)
                return result
            model_chunk.finish_grad_sync = finish_grad_sync

        report["gradient_scaling_factors"] = [bucket.gradient_scaling_factor
            for chunk in model for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets]
        if options.native_reduction_directory is not None:
            original_all_reduce = torch.distributed.all_reduce
            model_parallel_group = optimizer.get_model_parallel_group()

            @wraps(original_all_reduce)
            def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
                observe = current is not None and group is model_parallel_group and tensor.numel() == 1
                if observe:
                    reduction = {"op": str(op), "input": tensor.detach().cpu().tolist(),
                                 "group_size": torch.distributed.get_world_size(group)}
                result = original_all_reduce(tensor, op=op, group=group, async_op=async_op)
                if observe:
                    if async_op:
                        raise ValueError("Native scalar audit requires synchronous reductions")
                    reduction["output"] = tensor.detach().cpu().tolist()
                    current.setdefault("model_parallel_scalar_reductions", []).append(reduction)
                return result
            torch.distributed.all_reduce = all_reduce

        original_step = optimizer.step
        unscale_calls = 0
        scaler_updates = []
        if resolved.fp16:
            original_unscale = optimizer._unscale_main_grads_and_check_for_nan
            original_scaler_update = optimizer.grad_scaler.update

            @wraps(original_unscale)
            def unscale():
                nonlocal unscale_calls
                unscale_calls += 1
                return original_unscale()
            optimizer._unscale_main_grads_and_check_for_nan = unscale

            @wraps(original_scaler_update)
            def scaler_update(found_inf):
                scaler_updates.append(bool(found_inf))
                return original_scaler_update(found_inf)
            optimizer.grad_scaler.update = scaler_update

        @wraps(original_step)
        def optimizer_step(*step_args, **step_kwargs):
            current["optimizer_count"] += 1
            current["grads_before_optimizer"] = gradient_identities()
            if options.native_reduction_directory is not None:
                rank = resolved.rank
                destination = options.native_reduction_directory / f"rank{rank}" / f"step{len(report['steps']) - 1}.pt"
                parameters = ((name, param) for chunk in unwrap_model(model)
                              for name, param in chunk.named_parameters())
                current["reduction_snapshot"] = save_gradient_snapshot(parameters, destination,
                    rank, len(report["steps"]) - 1)
            result = original_step(*step_args, **step_kwargs)
            successful, norm, zeros = result
            value = None if norm is None else float(norm)
            current["optimizer"] = {"unscale_calls_total": unscale_calls, "scaler_updates": list(scaler_updates),
                "update_successful": bool(successful), "grad_norm": value if value is None or math.isfinite(value) else str(value),
                "grad_norm_finite": None if value is None else math.isfinite(value),
                "num_zeros": None if zeros is None else float(zeros),
                "grad_scale_func_set": config.grad_scale_func is not None,
                "loss_scale": float(optimizer.get_loss_scale()),
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2}
            if moe_tensors:
                step = len(report["steps"]) - 1
                destination = options.native_replay_directory / "moe" / f"rank{resolved.rank}" / f"step{step}.pt"
                current["native_moe_snapshot"] = save_moe_snapshot(
                    moe_tensors, destination, resolved.rank, step)
            if options.optimizer_state_fingerprints:
                current["optimizer_state"] = optimizer_state_identities(optimizer)
                current["model_weights_after_optimizer"] = [
                    {"name": name, **tensor_identity(param)} for chunk in unwrap_model(model)
                    for name, param in chunk.named_parameters()]
                current["scheduler_before_step"] = scheduler.state_dict()
            return result
        optimizer.step = optimizer_step
        return model, optimizer, scheduler
    training.setup_model_and_optimizer = setup
    original_shared_init = training._initialize_scaling_shared_embeddings

    @wraps(original_shared_init)
    def shared_init(model, optimizer, *args, **kwargs):
        result = original_shared_init(model, optimizer, *args, **kwargs)
        report["shared_weights_after_replay"] = []
        for chunk in unwrap_model(model):
            if chunk.share_embeddings_and_output_weights:
                weight = chunk.shared_embedding_or_output_weight().detach()
                model_params, main_params = optimizer._get_model_and_main_params_data_float16()
                main = next(main_param for model_param, main_param in zip(model_params, main_params)
                            if model_param.data_ptr() == weight.data_ptr())
                report["shared_weights_after_replay"].append({"norm": float(weight.norm()),
                    "first_values": weight.flatten()[:16].cpu().tolist(),
                    "fp32_main_matches_model": torch.equal(main, weight.float()),
                    "sha256": tensor_identity(weight)["sha256"]})
        return result
    training._initialize_scaling_shared_embeddings = shared_init
    entry.train_valid_test_datasets_provider.is_distributed = True
    try:
        entry.pretrain(entry.train_valid_test_datasets_provider, entry.model_provider,
                       ModelType.encoder_or_decoder, entry.forward_step,
                       args_defaults={"tokenizer_type": "NullTokenizer"})
        report["execution_completed"] = True
    finally:
        report["optimizer_norms_finite"] = bool(report["steps"]) and all(
            step.get("optimizer", {}).get("grad_norm_finite") is True for step in report["steps"])
        options.output_directory.mkdir(parents=True, exist_ok=True)
        destination = options.output_directory / ("rank" + os.environ["RANK"] + ".json")
        destination.write_text(json.dumps(report, indent=2) + "\n")
        print("DENSE_WORK_AUDIT", destination, "optimizer_norms_finite=", report["optimizer_norms_finite"], flush=True)


if __name__ == "__main__":
    main()
