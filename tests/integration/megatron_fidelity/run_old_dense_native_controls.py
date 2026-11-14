"""Run the accepted native 5/10/3 off/Nsight controls before matched fake acceptance."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


def summarize_ranks(ranks, warmup_steps, measured_steps, world_size=4, microbatches=4):
    """Keep rank samples and form distributed step maxima before taking medians."""
    complete = len(ranks) == world_size and {rank["rank"] for rank in ranks} == set(range(world_size))
    for rank in ranks:
        samples = rank["samples"]
        complete = complete and rank.get("execution_completed", False)
        complete = complete and len(samples) == warmup_steps + measured_steps
        complete = complete and all(sample["ordinal"] == ordinal
            and sample["measured"] == (ordinal >= warmup_steps)
            and sample["forward_count"] == sample["backward_count"] == microbatches
            and sample["optimizer_count"] == 1
            and sample.get("optimizer", {}).get("update_successful") is True
            and sample.get("optimizer", {}).get("grad_norm_finite") is True
            for ordinal, sample in enumerate(samples))
    if not complete:
        raise ValueError("Native timing controls have incomplete or unsuccessful work")
    steps = [max(rank["samples"][ordinal]["wall_ms"] for rank in ranks)
             for ordinal in range(warmup_steps, warmup_steps + measured_steps)]
    return {"qualified_work": True, "ranks": ranks, "distributed_step_ms": steps,
            "distributed_step_median_ms": median(steps),
            "distributed_step_min_ms": min(steps), "distributed_step_max_ms": max(steps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=("off", "on", "nvtx", "on_nvtx"), default=("off", "nvtx"))
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps, options.repetitions) <= 0:
        parser.error("warmup, measurement and repetition counts must be positive")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[2]
    fit = json.loads(subprocess.check_output([sys.executable, str(scripts / "old_dense_fit.py"),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--initial-loss-scale", "128", "--dry-run"], text=True))
    common = fit["commands"][1]
    common[common.index(str(root / "pretrain_llama.py"))] = str(scripts / "capture_old_dense_native_controls.py")
    common[common.index("--train-iters") + 1] = str(options.warmup_steps + options.measured_steps)
    common[common.index("--trace-start") + 1] = str(options.warmup_steps + 1)
    common.extend(["--warmup-steps", str(options.warmup_steps),
                   "--trace-kernel-boundary-sync-mode", "none"])
    commands = []
    for repetition in range(options.repetitions):
        for mode in options.modes:
            tag = f"repetition{repetition}_{mode}"
            command = [*common, "--output-directory", str(cloud / (tag + "_samples"))]
            if mode in ("on", "on_nvtx"):
                command[command.index("--do-trace") + 1] = "True"
            if mode in ("nvtx", "on_nvtx"):
                command.extend(["--trace-kernel-ground-truth", "--trace-kernel-ground-truth-phase"])
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                           "--output=" + str(cloud / tag), *command]
            commands.append({"tag": tag, "mode": mode, "repetition": repetition, "command": command})
    report = {"scope": "Native unperturbed step reference and Nsight perturbation; fake/compute acceptance pending.",
              "python": sys.version, "source": str(root), "commands": commands,
              "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
              "repetitions": options.repetitions}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    def write_report():
        for destination in (cloud / "native_controls.json", options.local_report):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2) + "\n")

    for item in commands:
        with (cloud / (item["tag"] + ".log")).open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        write_report()
        if result.returncode:
            print("DENSE_NATIVE_CONTROLS_FAIL", item["tag"], flush=True)
            return result.returncode
        ranks = [json.loads((cloud / (item["tag"] + "_samples") / f"rank{rank}.json").read_text())
                 for rank in range(4)]
        item["results"] = summarize_ranks(ranks, options.warmup_steps, options.measured_steps)
        write_report()
    report["execution_completed"] = True
    report["mode_medians_ms"] = {mode: median(item["results"]["distributed_step_median_ms"]
        for item in commands if item["mode"] == mode) for mode in options.modes}
    if "off" in options.modes and "nvtx" in options.modes:
        actual = report["mode_medians_ms"]["off"]
        observed = report["mode_medians_ms"]["nvtx"]
        report["nsight_perturbation"] = {"off_step_ms": actual, "nsight_step_ms": observed,
            "signed_difference_ms": observed - actual, "absolute_difference_ms": abs(observed - actual),
            "relative_difference": None if actual == 0 else abs(observed - actual) / actual}
    write_report()
    print("DENSE_NATIVE_CONTROLS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
