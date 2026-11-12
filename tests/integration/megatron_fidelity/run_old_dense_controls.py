"""Capture complete dense fake controls and scoped Nsight diagnostics."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--native-replay-source", type=Path)
    parser.add_argument("--initial-loss-scale", type=float)
    parser.add_argument("--modes", nargs="+", choices=("off", "on", "nvtx", "on_nvtx"),
                        default=("off", "on", "nvtx"))
    options = parser.parse_args()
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
    common[common.index(str(root / "pretrain_llama.py"))] = str(scripts / "capture_old_dense_controls.py")
    if options.initial_loss_scale is not None:
        common.extend(["--initial-loss-scale", str(options.initial_loss_scale)])
    if options.native_replay_source is not None:
        common.extend(["--native-replay-directory", str(options.native_replay_source / "native_pipeline_replay"),
                       "--scaling-strict-grad-replay"])
    commands = []
    for rank in range(4):
        for mode in options.modes:
            tag = "rank" + str(rank) + "_" + mode
            command = list(common)
            command[command.index("--fake-current-rank-id") + 1] = str(rank)
            command[command.index("--scaling-replay-cache-tag") + 1] = cloud.name + "_" + mode
            command[command.index("--do-trace") + 1] = str(mode in ("on", "on_nvtx"))
            command.extend(["--output", str(cloud / (tag + ".json"))])
            if mode in ("nvtx", "on_nvtx"):
                command.extend(["--trace-kernel-ground-truth", "--trace-kernel-ground-truth-phase"])
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                    "--output=" + str(cloud / tag), *command]
            commands.append({"tag": tag, "command": command})
            if mode in ("nvtx", "on_nvtx"):
                commands.append({"tag": tag + "_export", "command": ["nsys", "export", "--type=sqlite",
                    "--output=" + str(cloud / (tag + ".sqlite")), str(cloud / (tag + ".nsys-rep"))]})
    report = {"scope": "One-warmup/one-measured complete-step diagnostic; not formal 5/10/3 acceptance.",
              "source": str(root), "commands": commands}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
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
        options.local_report.write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print("DENSE_ORIGINAL_CONTROLS_FAIL", item["tag"], flush=True)
            return result.returncode
    print("DENSE_ORIGINAL_CONTROLS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
