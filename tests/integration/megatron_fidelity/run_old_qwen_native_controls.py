"""Run the approved Qwen native step controls using retained workload arguments."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from run_old_dense_native_controls import summarize_ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--modes", nargs="+", choices=("off", "nvtx"), default=("off", "nvtx"))
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps, options.repetitions) <= 0:
        parser.error("warmup, measured steps and repetitions must be positive")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[2]
    native = json.loads(options.native_command_report.read_text())
    names = {case["case"] for case in native["cases"]}
    selected = set(options.cases)
    if not selected <= names or len(selected) != len(options.cases):
        parser.error("cases must be unique names from the native command report")
    steps = options.warmup_steps + options.measured_steps
    commands = []
    for case in native["cases"]:
        if case["case"] not in selected:
            continue
        saved = case["resolved_argv"]
        entry = next(index for index, value in enumerate(saved) if Path(value).name == "pretrain_llama.py")
        arguments = list(saved[entry + 1:])
        for flag, value in (("--train-iters", steps), ("--lr-decay-iters", steps),
                            ("--trace-start", options.warmup_steps + 1)):
            arguments[arguments.index(flag) + 1] = str(value)
        common = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node",
                  str(case["world_size"]), str(scripts / "capture_old_dense_native_controls.py"),
                  *arguments, "--warmup-steps", str(options.warmup_steps),
                  "--trace-kernel-boundary-sync-mode", "none"]
        for repetition in range(options.repetitions):
            for mode in options.modes:
                tag = case["case"] + "_repetition" + str(repetition) + "_" + mode
                command = [*common, "--output-directory", str(cloud / (tag + "_samples"))]
                if mode == "nvtx":
                    command.extend(["--trace-kernel-ground-truth", "--trace-kernel-ground-truth-phase"])
                    command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                               "--output=" + str(cloud / tag), *command]
                commands.append({"tag": tag, "case": case["case"], "mode": mode,
                                 "repetition": repetition, "world_size": case["world_size"],
                                 "microbatches": case["microbatches"], "command": command})
    report = {"scope": "Native unperturbed step and Nsight controls; routing/work identity and fake accuracy remain separate.",
              "source": str(root), "python": sys.version, "native_command_report": str(options.native_command_report),
              "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
              "repetitions": options.repetitions, "commands": commands}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "native_controls.json").write_text(text)
        options.local_report.write_text(text)

    for item in commands:
        with (cloud / (item["tag"] + ".log")).open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        save()
        if result.returncode:
            return result.returncode
        ranks = [json.loads((cloud / (item["tag"] + "_samples") / ("rank" + str(rank) + ".json")).read_text())
                 for rank in range(item["world_size"])]
        item["results"] = summarize_ranks(ranks, options.warmup_steps, options.measured_steps,
                                          world_size=item["world_size"], microbatches=item["microbatches"])
        save()
    report["execution_completed"] = True
    report["cases"] = {}
    for case in options.cases:
        medians = {mode: median(item["results"]["distributed_step_median_ms"] for item in commands
                               if item["case"] == case and item["mode"] == mode) for mode in options.modes}
        result = {"mode_medians_ms": medians}
        if "off" in medians and "nvtx" in medians:
            actual, observed = medians["off"], medians["nvtx"]
            result["nsight_perturbation"] = {
                "off_step_ms": actual, "nsight_step_ms": observed,
                "absolute_difference_ms": abs(observed - actual),
                "relative_difference": None if actual == 0 else abs(observed - actual) / actual,
            }
        report["cases"][case] = result
    save()
    print("QWEN_NATIVE_CONTROLS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
