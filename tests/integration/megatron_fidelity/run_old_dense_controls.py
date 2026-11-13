"""Capture complete dense fake controls and scoped Nsight diagnostics."""

import argparse
import json
import os
from statistics import median
from pathlib import Path
import subprocess
import sys


def summarize_strict_samples(samples, replay, native_steps, warmup_steps, measured_steps):
    """Qualify every complete step against the actual native reduction operands."""
    steps = warmup_steps + measured_steps
    if len(samples) != steps or len(native_steps) != steps or len(replay["steps"]) != steps:
        raise ValueError("Fake timing samples have incomplete or mismatched native work")
    qualified = replay.get("completed")
    for ordinal, sample in enumerate(samples):
        qualified = qualified and sample["ordinal"] == ordinal
        qualified = qualified and sample["measured"] == (ordinal >= warmup_steps)
        qualified = qualified and sample["forward_count"] == sample["backward_count"] == 4
        qualified = qualified and sample["finalization_count"] == sample["optimizer_count"] == 1
        qualified = qualified and sample["optimizer"]["update_successful"] and sample["optimizer"]["grad_norm_finite"]
        qualified = qualified and sample["optimizer"]["grad_norm"] == native_steps[ordinal]["optimizer_norm"]
        reductions = replay["steps"][ordinal]
        qualified = qualified and reductions["step"] == ordinal and len(reductions["collectives"]) == 4
        qualified = qualified and all(row["local_input_exact"] and row["output_exact"]
            for row in reductions["collectives"])
    if not qualified:
        raise ValueError("Fake timing samples have incomplete or mismatched native work")
    measured = samples[warmup_steps:]
    return {"qualified_work": True, "wall_samples_ms": [sample["wall_ms"] for sample in measured],
        "wall_median_ms": median(sample["wall_ms"] for sample in measured),
        "wall_min_ms": min(sample["wall_ms"] for sample in measured),
        "wall_max_ms": max(sample["wall_ms"] for sample in measured),
        "scope": "Complete local/reduced work and norms; replay I/O is included in fake wall time."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--native-replay-source", type=Path)
    parser.add_argument("--initial-loss-scale", type=float)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--measured-steps", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--strict-reductions", action="store_true")
    parser.add_argument("--ranks", nargs="+", type=int, choices=range(4), default=tuple(range(4)),
                        help="Logical Dense ranks to capture; defaults to all four ranks.")
    parser.add_argument("--modes", nargs="+", choices=("off", "on", "nvtx", "on_nvtx"),
                        default=("off", "on", "nvtx"))
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps, options.repetitions) <= 0:
        parser.error("warmup, measured and repetition counts must be positive")
    if options.strict_reductions and options.native_replay_source is None:
        parser.error("--strict-reductions requires --native-replay-source")
    if len(set(options.ranks)) != len(options.ranks):
        parser.error("--ranks must not contain duplicate ranks")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.native_replay_source is not None:
        options.native_replay_source.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    scripts = root / "tests/integration/megatron_fidelity"
    fit = subprocess.run([sys.executable, str(scripts / "old_dense_fit.py"),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--dry-run"], check=True, capture_output=True, text=True)
    fit_configuration = json.loads(fit.stdout)
    common = fit_configuration["commands"][-1]
    common[common.index(str(root / "pretrain_llama.py"))] = str(scripts / (
        "replay_old_dense_reductions.py" if options.strict_reductions else "capture_old_dense_controls.py"))
    common[common.index("--train-iters") + 1] = str(options.warmup_steps + options.measured_steps)
    common[common.index("--trace-start") + 1] = str(options.warmup_steps + 1)
    common[common.index("--scaling-min-warmup-iters") + 1] = str(options.warmup_steps)
    common[common.index("--scaling-profile-iters") + 1] = str(options.measured_steps)
    if options.strict_reductions:
        common.extend(["--timing-controls", "--native-reduction-input-directory",
                       str(options.native_replay_source / "native_reduction_inputs")])
    if options.initial_loss_scale is not None:
        common.extend(["--initial-loss-scale", str(options.initial_loss_scale)])
    if options.native_replay_source is not None:
        common.extend(["--native-replay-directory", str(options.native_replay_source / "native_pipeline_replay"),
                       "--scaling-strict-grad-replay"])
    commands = []
    for repetition in range(options.repetitions):
        for rank in options.ranks:
            for mode in options.modes:
                tag = (f"repetition{repetition}_" if options.repetitions > 1 else "") + "rank" + str(rank) + "_" + mode
                command = list(common)
                command[command.index("--fake-current-rank-id") + 1] = str(rank)
                command[command.index("--scaling-replay-cache-tag") + 1] = cloud.name + "_" + str(repetition) + "_" + mode
                command[command.index("--do-trace") + 1] = str(mode in ("on", "on_nvtx"))
                command.extend(["--output", str(cloud / tag / "samples.json") if options.strict_reductions else str(cloud / (tag + ".json"))])
                if mode in ("nvtx", "on_nvtx"):
                    command.extend(["--trace-kernel-ground-truth", "--trace-kernel-ground-truth-phase"])
                    command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                        "--output=" + str(cloud / tag), *command]
                commands.append({"tag": tag, "command": command, "rank": rank, "mode": mode, "repetition": repetition})
                if mode in ("nvtx", "on_nvtx"):
                    commands.append({"tag": tag + "_export", "command": ["nsys", "export", "--type=sqlite",
                        "--output=" + str(cloud / (tag + ".sqlite")), str(cloud / (tag + ".nsys-rep"))]})
    report = {"scope": "Complete fake controls; formal work requires strict native reductions and matched windows.",
              "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
              "repetitions": options.repetitions, "strict_reductions": options.strict_reductions,
              "source": str(root), "commands": commands}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    native_inputs = None
    if options.strict_reductions:
        native_inputs = json.loads((options.native_replay_source / "matched_inputs.json").read_text())
        if not native_inputs.get("qualified_inputs") or native_inputs["warmup_steps"] != options.warmup_steps or native_inputs["measured_steps"] != options.measured_steps:
            raise ValueError("Strict timing requires qualified native inputs for the same window")
    cloud.mkdir(parents=True, exist_ok=False)
    report["python"] = sys.version
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env.update(fit_configuration["fake_distributed_environment"])
    for item in commands:
        with (cloud / (item["tag"] + ".log")).open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        if result.returncode == 0 and options.strict_reductions and "rank" in item:
            capture = json.loads((cloud / item["tag"] / "samples.json").read_text())
            replay = json.loads((cloud / item["tag"] / "reduction_replay.json").read_text())
            native = next(rank for rank in native_inputs["ranks"] if rank["rank"] == item["rank"])
            item["results"] = summarize_strict_samples(capture["samples"], replay, native["steps"],
                options.warmup_steps, options.measured_steps)
        options.local_report.write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print("DENSE_ORIGINAL_CONTROLS_FAIL", item["tag"], flush=True)
            return result.returncode
    report["execution_completed"] = True
    report["strict_work_qualified"] = options.strict_reductions and all(
        item["results"]["qualified_work"] for item in commands if "rank" in item)
    options.local_report.write_text(json.dumps(report, indent=2) + "\n")
    print("DENSE_ORIGINAL_CONTROLS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
