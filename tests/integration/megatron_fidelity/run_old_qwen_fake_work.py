"""Audit all requested fake ranks on separate GPUs using the qualified fit runner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--ranks", nargs="+", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--native-pipeline-ready", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps) <= 0:
        parser.error("warmup and measured steps must be positive")
    native = json.loads(options.native_command_report.read_text())
    cases = {case["case"]: case for case in native["cases"]}
    if len(set(options.cases)) != len(options.cases) or not set(options.cases) <= cases.keys():
        parser.error("cases must be unique names from the native command report")
    if len(set(options.ranks)) != len(options.ranks) or any(
        rank < 0 or rank >= cases[case]["world_size"]
        for case in options.cases for rank in options.ranks
    ):
        parser.error("ranks must be unique members of each selected topology")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    runner = Path(__file__).with_name("run_old_qwen_fit.py")
    report = {"scope": "Parallel fake work audit only; independent GPUs do not qualify timing accuracy.",
              "created_at": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "source": str(root),
              "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
              "workers": [], "case_ranks": []}
    for device, rank in enumerate(options.ranks):
        directory = cloud / ("rank" + str(rank))
        command = [sys.executable, "-u", str(runner),
                   "--native-command-report", str(options.native_command_report),
                   "--cloud-directory", str(directory), "--local-report", str(directory / "fit.json"),
                   "--cases", *options.cases, "--ranks", str(rank),
                   "--warmup-steps", str(options.warmup_steps),
                   "--measured-steps", str(options.measured_steps), "--audit-work"]
        if options.native_pipeline_ready is not None:
            command.extend(["--native-pipeline-ready", str(options.native_pipeline_ready)])
        report["workers"].append({"rank": rank, "device_ordinal": device,
                                  "report": str(directory / "fit.json"), "command": command})
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    devices = list(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(","))
    if devices == [""]:
        devices = [str(index) for index in range(len(report["nvidia_smi"].splitlines()))]
    if len(devices) < len(options.ranks):
        raise ValueError("Each concurrent fake rank requires its own visible GPU")

    def run(worker):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = devices[worker["device_ordinal"]]
        env["OMP_NUM_THREADS"] = "1"
        with (cloud / ("rank" + str(worker["rank"]) + ".log")).open("x") as log:
            result = subprocess.run(worker["command"], cwd=root, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        return result.returncode

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "work.json").write_text(text)
        options.local_report.write_text(text)

    save()
    with ThreadPoolExecutor(max_workers=len(options.ranks)) as executor:
        futures = [executor.submit(run, worker) for worker in report["workers"]]
        for worker, future in zip(report["workers"], futures):
            worker["returncode"] = future.result()
            if worker["returncode"] == 0:
                path = Path(worker["report"])
                raw = path.read_bytes()
                result = json.loads(raw)
                worker["report_sha256"] = hashlib.sha256(raw).hexdigest()
                worker["execution_completed"] = bool(result.get("execution_completed"))
                for command in result["commands"]:
                    report["case_ranks"].append({
                        "case": command["case"], "rank": command["rank"],
                        "functional_fit_pass": command["functional_fit_pass"],
                        "audit": str(path.parent / command["tag"] / "rank0.json"),
                        "complete_steps": len(command["audit"]["steps"]),
                        "source_sha256": command["source_sha256"],
                    })
            save()
    completed = all(worker["returncode"] == 0 and worker["execution_completed"]
                    for worker in report["workers"])
    completed = completed and len(report["case_ranks"]) == len(options.cases) * len(options.ranks)
    completed = completed and all(row["functional_fit_pass"] for row in report["case_ranks"])
    report["execution_completed"] = bool(completed)
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    if not completed:
        return 1
    print("QWEN_ALL_FAKE_WORK_PASS", len(report["case_ranks"]), "case/ranks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
