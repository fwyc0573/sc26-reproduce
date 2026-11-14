"""Record native complete-step time with optional Nsight observation and no tensor copies."""

import argparse
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    options, training_args = parser.parse_known_args()
    options.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    sys.argv = ["pretrain_llama.py", *training_args]

    import torch
    import pretrain_llama as entry
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.core.pipeline_parallel.schedules as schedules
    from megatron.core.enums import ModelType
    from megatron.profiler.cmd import CMD

    report = {"scope": "Native complete-step timing controls; matched fake compute remains separate.",
              "python": sys.version, "torch": torch.__version__, "source": str(root),
              "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                  for name in ("pretrain_llama.py", "megatron/training/training.py",
                               "megatron/profiler/cmd.py", "megatron/core/optimizer/optimizer.py",
                               "tests/integration/megatron_fidelity/capture_old_dense_native_controls.py")},
              "warmup_steps": options.warmup_steps, "samples": []}
    current = None
    engine_nvtx = None
    original_train_step = training.train_step
    original_setup = training.setup_model_and_optimizer
    original_cmd_exit = CMD.__exit__

    @wraps(original_cmd_exit)
    def cmd_exit(cmd, *args):
        result = original_cmd_exit(cmd, *args)
        if current is not None and cmd._is_timing_enabled():
            current["commands"].append({"name": cmd.name_cmd, "duration_ms": cmd.duration,
                "sub_operations": list(cmd.sub_operations), "trace": str(cmd)})
        return result

    CMD.__exit__ = cmd_exit

    def count_work(function, kind):
        @wraps(function)
        def counted(*args, **kwargs):
            current[kind + "_count"] += 1
            return function(*args, **kwargs)
        return counted

    schedules.forward_step = count_work(schedules.forward_step, "forward")
    schedules.backward_step = count_work(schedules.backward_step, "backward")

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal engine_nvtx
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if resolved.is_scaling_mode:
            raise ValueError("Native timing controls require real distributed execution")
        if resolved.trace_kernel_boundary_sync_mode != "none":
            raise ValueError("Native timing controls require no per-operation observation synchronization")
        if resolved.trace_kernel_ground_truth_phase:
            engine_nvtx = torch.autograd.profiler.emit_nvtx()
            engine_nvtx.__enter__()
        report["cmd_timing_enabled"] = bool(resolved.do_trace)
        report["rank"] = resolved.rank
        report["arguments"] = {name: str(value) for name, value in vars(resolved).items()
            if name not in ("stage_operations_trace", "global_model_params_dict")}
        report["device"] = torch.cuda.get_device_name()
        original_optimizer_step = optimizer.step

        @wraps(original_optimizer_step)
        def optimizer_step(*step_args, **step_kwargs):
            result = original_optimizer_step(*step_args, **step_kwargs)
            success, norm, zeros = result
            current["optimizer_count"] += 1
            current["optimizer"] = {"update_successful": bool(success),
                                    "grad_norm": None if norm is None else float(norm),
                                    "grad_norm_finite": norm is not None and math.isfinite(float(norm)),
                                    "num_zeros": zeros}
            return result
        optimizer.step = optimizer_step
        return model, optimizer, scheduler

    @wraps(original_train_step)
    def train_step(*args, **kwargs):
        nonlocal current
        resolved = get_args()
        ordinal = len(report["samples"])
        current = {"ordinal": ordinal, "measured": ordinal >= options.warmup_steps,
                   "forward_count": 0, "backward_count": 0, "optimizer_count": 0, "commands": []}
        report["samples"].append(current)
        torch.cuda.synchronize()
        step_range = None
        if resolved.trace_kernel_ground_truth:
            step_range = torch.cuda.nvtx.range_start(
                f"dense_native_sample|rank={resolved.rank}|sample={ordinal}")
        started = time.perf_counter()
        result = original_train_step(*args, **kwargs)
        torch.cuda.synchronize()
        current["wall_ms"] = (time.perf_counter() - started) * 1000
        if step_range is not None:
            torch.cuda.nvtx.range_end(step_range)
        current = None
        return result

    training.setup_model_and_optimizer = setup
    training.train_step = train_step
    entry.train_valid_test_datasets_provider.is_distributed = True
    try:
        entry.pretrain(entry.train_valid_test_datasets_provider, entry.model_provider,
                       ModelType.encoder_or_decoder, entry.forward_step,
                       args_defaults={"tokenizer_type": "NullTokenizer"})
        report["execution_completed"] = True
    finally:
        if engine_nvtx is not None:
            engine_nvtx.__exit__(*sys.exc_info())
        options.output_directory.mkdir(parents=True, exist_ok=True)
        destination = options.output_directory / f"rank{get_args().rank}.json"
        with destination.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
        print("DENSE_NATIVE_CONTROLS", destination, flush=True)


if __name__ == "__main__":
    main()
