"""Observe dense native/fake work identity before accepting timing comparisons."""

import argparse
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def tensor_identity(tensor):
    """Compare finite values while preserving the original storage fingerprint."""
    if tensor is None:
        return None
    cpu = tensor.detach().contiguous().cpu()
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
    options, training_args = parser.parse_known_args()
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
                   "batches": []}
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

    def observe_work(function, kind, starts_step=False):
        @wraps(function)
        def observed(*args, **kwargs):
            if starts_step and (current is None or "optimizer" in current):
                begin_step()
            if current is not None:
                current[kind + "_count"] += 1
            return function(*args, **kwargs)
        return observed

    schedules.forward_step = observe_work(schedules.forward_step, "forward")
    schedules.backward_step = observe_work(schedules.backward_step, "backward")
    fake_work.sim_forward_step = observe_work(fake_work.sim_forward_step, "forward", starts_step=True)
    fake_work.sim_backward_step = observe_work(fake_work.sim_backward_step, "backward")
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
