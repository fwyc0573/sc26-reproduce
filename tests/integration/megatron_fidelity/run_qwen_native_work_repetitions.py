"""Capture independent native Qwen input windows through the existing work runner."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def prepare(options):
    """Keep each case and repetition in a separate native capture directory."""
    native = json.loads(options.native_command_report.read_text())
    cases = {row["case"]: row for row in native["cases"]}
    if len(set(options.cases)) != len(options.cases) or not set(options.cases) <= cases.keys():
        raise ValueError("Cases must be unique names from the native command report")
    if min(options.warmup_steps, options.measured_steps, options.repetitions) <= 0:
        raise ValueError("Warmup, measured steps and repetitions must be positive")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    runner = Path(__file__).with_name("run_old_qwen_native_work.py")
    commands = []
    for name in options.cases:
        case = cases[name]
        for repetition in range(options.repetitions):
            directory = cloud / name / f"repetition{repetition}"
            output = directory / "native_work.json"
            invocation = [sys.executable, "-u", str(runner),
                "--native-command-report", str(options.native_command_report),
                "--cloud-directory", str(directory / "capture"),
                "--local-report", str(output), "--cases", name,
                "--warmup-steps", str(options.warmup_steps),
                "--measured-steps", str(options.measured_steps),
                "--reduction-input-directory", str(directory / "collectives"),
                "--reduction-output-directory", str(directory / "reduced")]
            if options.deterministic_backward:
                invocation.append("--deterministic-backward")
            if case["expected_options"]["--tensor-model-parallel-size"] == "2":
                invocation.extend(["--parallel-input-directory", str(directory / "parallel")])
            prepared = json.loads(subprocess.check_output([*invocation, "--dry-run"], text=True))
            if len(prepared["commands"]) != 1 or prepared["commands"][0]["case"] != name:
                raise ValueError("The native runner did not select exactly the requested case")
            commands.append({"case": name, "repetition": repetition,
                "world_size": case["world_size"], "microbatches": case["microbatches"],
                "directory": str(directory), "work_report": str(output),
                "invocation": invocation, "native_command": prepared["commands"][0]["command"]})
    return {"scope": "Native workload/input observation at independent complete windows; not unperturbed timing acceptance.",
        "source": str(Path(__file__).resolve().parents[3]), "python": sys.version,
        "native_command_report": str(options.native_command_report),
        "native_command_report_sha256": hashlib.sha256(options.native_command_report.read_bytes()).hexdigest(),
        "cloud_directory": str(cloud), "warmup_steps": options.warmup_steps,
        "measured_steps": options.measured_steps, "repetitions": options.repetitions,
        "deterministic_backward": options.deterministic_backward, "commands": commands,
        "execution_completed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--deterministic-backward", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    report = prepare(options)
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud = Path(report["cloud_directory"])
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]

    def save():
        text = json.dumps(report, indent=2) + "\n"
        for destination in (options.local_report, cloud / "native_work_repetitions.json"):
            destination.write_text(text)

    save()
    for row in report["commands"]:
        directory = Path(row["directory"])
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "native_work.log").open("x") as output:
            result = subprocess.run(row["invocation"], cwd=report["source"], env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        row["returncode"] = result.returncode
        save()
        if result.returncode:
            return result.returncode
        raw = Path(row["work_report"]).read_bytes()
        work = json.loads(raw)
        if (not work.get("execution_completed") or len(work["commands"]) != 1
                or work["commands"][0]["command"] != row["native_command"]):
            raise ValueError("The completed native input window differs from its prepared command")
        row["work_report_sha256"] = hashlib.sha256(raw).hexdigest()
        row["ranks"] = work["commands"][0]["ranks"]
        save()
        print("QWEN_NATIVE_WINDOW_COMPLETE", row["case"], row["repetition"], flush=True)
    report["execution_completed"] = True
    save()
    print("QWEN_NATIVE_WORK_REPETITIONS_COMPLETE", len(report["commands"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
