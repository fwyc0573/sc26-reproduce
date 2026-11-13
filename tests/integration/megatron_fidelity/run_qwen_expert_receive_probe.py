"""Exercise the first complete fake Qwen step with strict native EP receive replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_qwen_work_audits import compare_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--native-pipeline-ready", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, required=True)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    native = json.loads(options.native_command_report.read_text())
    case = next(row for row in native["cases"] if row["case"] == "expert_replicas")
    ranks = list(range(case["world_size"]))
    fit = json.loads(subprocess.check_output([
        sys.executable, str(scripts / "run_old_qwen_fit.py"),
        "--native-command-report", str(options.native_command_report),
        "--native-pipeline-ready", str(options.native_pipeline_ready),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--cases", "expert_replicas", "--ranks", *[str(rank) for rank in ranks],
        "--warmup-steps", "5", "--measured-steps", "10", "--audit-work", "--dry-run"], text=True))
    for row in fit["commands"]:
        command = row["command"]
        entry = command.index(str(scripts / "audit_old_dense_work.py"))
        command[entry] = str(scripts / "replay_qwen_expert_receives.py")
        for flag, value in (("--trace-start", "1"), ("--scaling-min-warmup-iters", "0"),
                            ("--scaling-profile-iters", "1")):
            command[command.index(flag) + 1] = value
        command.extend(["--native-expert-audit-directory", str(options.native_expert_audit_directory),
                        "--native-expert-ready", str(options.native_expert_ready)])
    report = {"scope": "First complete-step EP receive diagnostic only; 5/10/3 timing, TP2 and DP state remain unqualified.",
              "python": sys.version, "commands": fit["commands"], "ranks": []}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    ready = json.loads(options.native_expert_ready.read_text())
    if not ready["passed"] or {row["rank"] for row in ready["boundaries"]} != set(ranks):
        raise ValueError("Native expert receive inputs must pass the CPU assembly checks before GPU execution")
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if devices == [""]:
        devices = [str(index) for index in range(len(report["nvidia_smi"].splitlines()))]
    if len(devices) != len(report["commands"]):
        raise ValueError("This probe requires one physical GPU for each selected fake rank")

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "expert_receive_probe.json").write_text(text)
        options.local_report.write_text(text)

    def run(row):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[row["rank"]], OMP_NUM_THREADS="1",
                   CUDA_DEVICE_MAX_CONNECTIONS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        with (cloud / (row["tag"] + ".log")).open("x") as log:
            return subprocess.run(row["command"], cwd=cloud, env=env, stdout=log, stderr=subprocess.STDOUT).returncode

    save()
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(run, row) for row in report["commands"]]
        for row, future in zip(report["commands"], futures):
            row["returncode"] = future.result()
            directory = cloud / row["tag"]
            receipt = directory / "expert_receive_replay.json"
            audit_path = directory / "rank0.json"
            result = {"rank": row["rank"], "returncode": row["returncode"], "receipt": str(receipt)}
            if receipt.exists():
                replay = json.loads(receipt.read_text())
                result.update(completed=replay["completed"], exchanges=replay["exchanges"], rejected=replay["rejected"])
            if audit_path.exists():
                fake = json.loads(audit_path.read_text())
                native = json.loads((options.native_expert_audit_directory / ("rank" + str(row["rank"]) + ".json")).read_text())
                result["successful_step"] = (fake.get("execution_completed") and len(fake["steps"]) == 1
                    and all(step["forward_count"] == step["backward_count"] == case["microbatches"]
                            and step["finalization_count"] == step["optimizer_count"] == 1
                            and step["optimizer"]["update_successful"] and step["optimizer"]["grad_norm_finite"]
                            for step in fake["steps"]))
                result["audit"] = str(audit_path)
                if fake.get("execution_completed"):
                    result["comparison"] = compare_rank(dict(native, steps=native["steps"][:1]), fake, warmup_steps=0)
                else:
                    result["partial_work"] = [{"forward_count": step["forward_count"],
                                               "backward_count": step["backward_count"],
                                               "moe_boundaries_started": len(step.get("moe", []))}
                                              for step in fake["steps"]]
            report["ranks"].append(result)
            save()
    report["execution_completed"] = all(row["returncode"] == 0 and row.get("completed") and row.get("successful_step")
                                        for row in report["ranks"])
    save()
    print("QWEN_EXPERT_RECEIVE_PROBE", report["execution_completed"], len(report["ranks"]), flush=True)
    return 0 if report["execution_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
