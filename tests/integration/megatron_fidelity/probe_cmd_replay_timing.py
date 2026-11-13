"""Verify replay exclusion against independent CUDA events on the real device."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def measure(source, sleep_cycles, delay_seconds):
    import torch

    spec = importlib.util.spec_from_file_location("replay_timing_cmd", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    command_type = module.CMD
    args = SimpleNamespace(do_trace=True, trace_cmd_sync_mode="global",
                           trace_kernel_ground_truth=False,
                           trace_kernel_ground_truth_phase=False)
    command = command_type(rank_id=0, mg_state="finalize", name_cmd="dp_allreduce",
                           use_cuda=True, stage_operations_trace_dict={},
                           micro_batch_ids_dict={"dp_allreduce": -1}, stage_id=0,
                           simu_start=True, trace_start=1, current_iter=0, args=args)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    torch.cuda._sleep(sleep_cycles)
    torch.cuda.synchronize()
    command_type.set_current_cmd(command)
    with command:
        events[0].record()
        torch.cuda._sleep(sleep_cycles)
        events[1].record()
        with command_type.replay_io_range(args):
            time.sleep(delay_seconds)
            torch.cuda._sleep(sleep_cycles)
        events[2].record()
        torch.cuda._sleep(sleep_cycles)
        events[3].record()
    compute = events[0].elapsed_time(events[1]) + events[2].elapsed_time(events[3])
    raw = command.start_event.elapsed_time(command.stop_event)
    return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "command_ms": command.duration, "independent_compute_ms": compute,
            "raw_command_window_ms": raw, "excluded_ms": raw - command.duration,
            "compute_absolute_difference_ms": abs(command.duration - compute),
            "compute_relative_difference_percent": abs(command.duration - compute) / compute * 100,
            "trace": command.stage_operations_trace_dict[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cmd", type=Path, required=True)
    parser.add_argument("--sleep-cycles", type=int, required=True)
    parser.add_argument("--delay-seconds", type=float, required=True)
    parser.add_argument("--absolute-tolerance-ms", type=float, required=True)
    parser.add_argument("--cloud-report", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    if min(options.sleep_cycles, options.delay_seconds, options.absolute_tolerance_ms) <= 0:
        parser.error("The GPU workload, replay delay and tolerance must be positive")
    options.cloud_report.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    import torch

    corrected_source = Path(__file__).resolve().parents[3] / "megatron/profiler/cmd.py"
    baseline = measure(options.baseline_cmd, options.sleep_cycles, options.delay_seconds)
    corrected = measure(corrected_source, options.sleep_cycles, options.delay_seconds)
    qualified = (abs(baseline["command_ms"] - baseline["raw_command_window_ms"])
                 <= options.absolute_tolerance_ms
                 and baseline["compute_absolute_difference_ms"] > options.delay_seconds * 1000 / 2
                 and corrected["compute_absolute_difference_ms"] <= options.absolute_tolerance_ms
                 and corrected["excluded_ms"] > options.delay_seconds * 1000 / 2)
    report = {"scope": "Real CUDA timer regression only; full-model timing acceptance remains pending.",
              "python": sys.version, "torch": torch.__version__,
              "nvidia_smi": subprocess.check_output(["nvidia-smi", "-L"], text=True),
              "device": torch.cuda.get_device_name(), "sleep_cycles": options.sleep_cycles,
              "delay_seconds": options.delay_seconds, "absolute_tolerance_ms": options.absolute_tolerance_ms,
              "baseline": baseline, "corrected": corrected, "qualified": qualified}
    for path in (options.cloud_report, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
    print("CMD_REPLAY_TIMING", json.dumps(report), flush=True)
    return 0 if qualified else 1


if __name__ == "__main__":
    raise SystemExit(main())
