"""Observe dense native/fake work identity before accepting timing comparisons."""

import argparse
from functools import wraps
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import sys


def tensor_identity(tensor, scale=None):
    """Compare finite values while preserving the original storage fingerprint."""
    if tensor is None:
        return None
    cpu = tensor.detach().contiguous().cpu()
    if scale is not None:
        cpu = cpu * scale
    array = cpu.numpy()
    raw_sha256 = hashlib.sha256(array.tobytes()).hexdigest()
    if cpu.is_floating_point():
        array = array.copy()
        array[array == 0] = 0
    return {"shape": list(cpu.shape), "dtype": str(cpu.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "raw_sha256": raw_sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--native-replay-directory", type=Path)
    options, training_args = parser.parse_known_args()
    if options.native_replay_directory is not None:
        options.native_replay_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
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

    report = {"scope": "Work identity audit with tensor copies; not timing acceptance.",
              "source": str(root), "python": sys.version, "torch": torch.__version__,
              "steps": [], "parameter_shapes": [], "shared_weights": []}
    current = None
    config = None

    def begin_step():
        nonlocal current
        args = get_args()
        current = {"iteration": args.iteration, "current_iter": args.current_iter,
                   "simu_start": args.simu_start, "forward_count": 0, "backward_count": 0,
                   "batches": [], "pipeline": []}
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
        nonlocal config
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        config = get_model_config(model[0])
        resolved = get_args()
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
                current["pre_dp_grads"] = gradient_identities()
                expected = gradient_identities(local_scaling=True) if resolved.is_scaling_mode else None
                result = original()
                current["post_dp_grads"] = gradient_identities()
                if expected is not None:
                    current["local_gradient_scaling_matches"] = current["post_dp_grads"] == expected
                current["dp_communication_issued"] = all(bucket.communication_issued
                    for chunk in model for buffer in chunk.buffers for bucket in buffer.buckets)
                return result
            model_chunk.finish_grad_sync = finish_grad_sync

        report["gradient_scaling_factors"] = [bucket.gradient_scaling_factor
            for chunk in model for buffer in chunk.buffers for bucket in buffer.buckets]
        original_step = optimizer.step
        original_unscale = optimizer._unscale_main_grads_and_check_for_nan
        original_scaler_update = optimizer.grad_scaler.update
        unscale_calls = 0
        scaler_updates = []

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
            current["grads_before_optimizer"] = gradient_identities()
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
