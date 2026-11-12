"""Measure complete fake steps without asserting native optimizer-state identity."""

import argparse
from functools import wraps
import hashlib
import json
import math
import shutil
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-replay-directory", type=Path)
    options, training_args = parser.parse_known_args()
    options.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.native_replay_directory is not None:
        options.native_replay_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    sys.argv = ["pretrain_llama.py", *training_args]

    import torch
    import pretrain_llama as entry
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.profiler.utils as fake_work
    from megatron.profiler.cmd import CMD
    from megatron.core.enums import ModelType

    report = {"scope": "Complete-step fake timing; strict native input qualification is reported separately.",
              "python": sys.version, "torch": torch.__version__, "source": str(root),
              "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                  for name in ("megatron/training/training.py", "megatron/profiler/utils.py",
                               "megatron/profiler/cmd.py", "megatron/core/optimizer/optimizer.py")},
              "samples": []}
    current = None
    started = None
    sample_range = None
    engine_nvtx = None
    original_forward = fake_work.sim_forward_step

    @wraps(original_forward)
    def forward(*args, **kwargs):
        nonlocal current, started, sample_range
        resolved = get_args()
        if current is None:
            torch.cuda.synchronize()
            current = {"ordinal": len(report["samples"]), "measured": bool(resolved.simu_start),
                       "iteration": resolved.iteration, "current_iter": resolved.current_iter,
                       "commands": [], "forward_count": 0, "backward_count": 0,
                       "finalization_count": 0, "optimizer_count": 0,
                       "trace_start_index": len(resolved.stage_operations_trace.get(
                           resolved.fake_current_rank_id, []))}
            report["samples"].append(current)
            if resolved.trace_kernel_ground_truth:
                sample_range = torch.cuda.nvtx.range_start("dense_fake_sample|rank=" + str(resolved.fake_current_rank_id)
                                          + "|sample=" + str(current["ordinal"]))
            started = time.perf_counter()
        current["forward_count"] += 1
        return original_forward(*args, **kwargs)
    fake_work.sim_forward_step = forward
    original_backward = fake_work.sim_backward_step

    @wraps(original_backward)
    def backward(*args, **kwargs):
        current["backward_count"] += 1
        return original_backward(*args, **kwargs)
    fake_work.sim_backward_step = backward
    original_exit = CMD.__exit__

    @wraps(original_exit)
    def exit_cmd(self, *args):
        result = original_exit(self, *args)
        if current is not None and self._is_timing_enabled():
            current["commands"].append({"name": self.name_cmd, "duration_ms": self.duration,
                "sub_operations": list(self.sub_operations), "trace": str(self)})
        return result
    CMD.__exit__ = exit_cmd
    original_setup = training.setup_model_and_optimizer

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal engine_nvtx
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if resolved.trace_kernel_ground_truth_phase:
            engine_nvtx = torch.autograd.profiler.emit_nvtx()
            engine_nvtx.__enter__()
        if options.native_replay_directory is not None:
            shutil.copytree(options.native_replay_directory,
                            resolved.scaling_replay_cache_dir, dirs_exist_ok=True)
        for model_chunk in model:
            original_finish = model_chunk.finish_grad_sync

            def finish(original=original_finish):
                current["finalization_count"] += 1
                return original()
            model_chunk.finish_grad_sync = finish
        report["arguments"] = {name: str(value) for name, value in vars(resolved).items()
            if name not in ("stage_operations_trace", "global_model_params_dict")}
        report["device"] = torch.cuda.get_device_name()
        original_step = optimizer.step
        original_zero = optimizer.zero_grad

        @wraps(original_step)
        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            if current is not None:
                current["optimizer_count"] += 1
                success, norm, zeros = result
                value = None if norm is None else float(norm)
                current["optimizer"] = {"update_successful": bool(success),
                    "grad_norm": value if value is None or math.isfinite(value) else str(value),
                    "grad_norm_finite": value is not None and math.isfinite(value)}
            return result

        @wraps(original_zero)
        def zero(*args, **kwargs):
            nonlocal current
            result = original_zero(*args, **kwargs)
            if current is not None:
                torch.cuda.synchronize()
                current["wall_ms"] = (time.perf_counter() - started) * 1000
                if sample_range is not None:
                    torch.cuda.nvtx.range_end(sample_range)
                resolved = get_args()
                records = resolved.stage_operations_trace.get(resolved.fake_current_rank_id, [])
                current["trace_records"] = records[current["trace_start_index"]:]
                current = None
            return result
        optimizer.step = step
        optimizer.zero_grad = zero
        return model, optimizer, scheduler
    training.setup_model_and_optimizer = setup
    entry.train_valid_test_datasets_provider.is_distributed = True
    try:
        entry.pretrain(entry.train_valid_test_datasets_provider, entry.model_provider,
                       ModelType.encoder_or_decoder, entry.forward_step,
                       args_defaults={"tokenizer_type": "NullTokenizer"})
        report["execution_completed"] = True
    finally:
        if engine_nvtx is not None:
            engine_nvtx.__exit__(*sys.exc_info())
        options.output.parent.mkdir(parents=True, exist_ok=True)
        for sample in report["samples"]:
            if sample.get("trace_records"):
                path = options.output.with_name(options.output.stem + "_sample"
                    + str(sample["ordinal"]) + "_trace.txt")
                with path.open("x") as output:
                    output.write("\n".join(sample["trace_records"]) + "\n")
                sample["trace_path"] = str(path)
        options.output.write_text(json.dumps(report, indent=2) + "\n")
        print("DENSE_ORIGINAL_CONTROLS", options.output, flush=True)


if __name__ == "__main__":
    main()
