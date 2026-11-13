"""Run retained native Qwen commands under a CPU-qualified per-rank debugger."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native = options.native_source / "tests/integration/megatron_fidelity/run_old_qwen_native_controls.py"
    built = subprocess.check_output([sys.executable, str(native),
        "--native-command-report", str(options.native_command_report), "--cloud-directory", str(cloud),
        "--local-report", str(options.local_report), "--cases", *options.cases,
        "--warmup-steps", str(options.warmup_steps), "--measured-steps", str(options.measured_steps),
        "--repetitions", str(options.repetitions), "--modes", "off", "--dry-run"], text=True)
    report = json.loads(built)
    report["scope"] = "Native abort diagnosis under gdb; explicitly perturbed and never timing acceptance."
    wrapper = Path(__file__).with_name("native_gdb_rank.py")
    for item in report["commands"]:
        command = item["command"]
        entry = next(index for index, value in enumerate(command)
                     if Path(value).name == "capture_old_dense_native_controls.py")
        item["native_command"] = command
        item["command"] = [*command[:entry], "--no-python", sys.executable, str(wrapper),
            "--runtime", str(options.runtime), "--log-directory", str(cloud / (item["tag"] + "_gdb")),
            "--inferior", sys.executable, *command[entry:]]
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    for item in report["commands"]:
        with (cloud / (item["tag"] + ".launcher.log")).open("x") as log:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        options.local_report.write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            return result.returncode
    report["execution_completed"] = True
    options.local_report.write_text(json.dumps(report, indent=2) + "\n")
    print("QWEN_NATIVE_EXIT_DIAGNOSTIC_COMPLETED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
