"""Exercise matched fake Qwen steps with qualified TP/EP inputs and exact state checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_qwen_work_audits import compare_rank
from compare_dense_state import compare_state
from qualify_qwen_optimizer_inputs import load_qualified_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--ranks", type=int, nargs="+")
    parser.add_argument("--native-pipeline-ready", type=Path, required=True)
    parser.add_argument("--native-expert-ready", type=Path, nargs="+")
    parser.add_argument("--native-parallel-ready", type=Path)
    parser.add_argument("--native-optimizer-ready", type=Path)
    parser.add_argument("--native-expert-audit-directory", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--native-reduction-input-directory", type=Path)
    parser.add_argument("--native-reduction-ring-schedule", type=Path)
    options = parser.parse_args()
    parallel_ready = (json.loads(options.native_parallel_ready.read_text())
                      if options.native_parallel_ready is not None else None)
    optimizer_ready = (load_qualified_inputs(options.native_optimizer_ready, check_files=not options.dry_run)
                       if options.native_optimizer_ready is not None else None)
    if parallel_ready is not None:
        if (options.native_expert_ready is not None or options.native_reduction_ring_schedule is not None
                or optimizer_ready is None or options.native_reduction_input_directory is None):
            parser.error("TP2 replay requires parallel/optimizer qualification and reduction operands")
        if (not parallel_ready["passed"] or not parallel_ready["execution_completed"]
                or parallel_ready["native_work_sha256"] != optimizer_ready["native_work_sha256"]):
            raise ValueError("Parallel and optimizer qualification must cover the same complete native work")
        if options.native_reduction_input_directory.resolve() != Path(optimizer_ready["native_input_directory"]).resolve():
            raise ValueError("Optimizer qualification belongs to a different native reduction directory")
    else:
        if not options.native_expert_ready or optimizer_ready is not None:
            parser.error("TP1 replay requires qualified expert boundaries")
        if (options.native_reduction_input_directory is None) != (options.native_reduction_ring_schedule is None):
            parser.error("Qwen reduction replay requires both native operands and a qualified ring schedule")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    native = json.loads(options.native_command_report.read_text())
    case_name = "tensor_parallel" if parallel_ready is not None else "expert_replicas"
    case = next(row for row in native["cases"] if row["case"] == case_name)
    native_work = json.loads(options.native_work_report.read_text())
    native_case = next(row for row in native_work["commands"] if row["case"] == case["case"])
    if not native_work["execution_completed"] or native_case["world_size"] != case["world_size"]:
        raise ValueError("The native work report must cover the selected topology completely")
    ranks = list(range(case["world_size"])) if options.ranks is None else options.ranks
    if len(set(ranks)) != len(ranks) or any(rank < 0 or rank >= case["world_size"] for rank in ranks):
        parser.error("ranks must be unique members of the native topology")
    steps = native_work["warmup_steps"] + native_work["measured_steps"]
    if parallel_ready is not None:
        if (parallel_ready["steps"] != steps or optimizer_ready["steps"] != steps
                or sorted(parallel_ready["ranks"]) != list(range(case["world_size"]))
                or parallel_ready["native_work_sha256"] != hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()):
            raise ValueError("TP2 qualification does not cover the selected native ranks and steps")
    else:
        readiness = [json.loads(path.read_text()) for path in options.native_expert_ready]
        if sorted(row["step"] for row in readiness) != list(range(steps)):
            raise ValueError("Expert readiness must qualify every complete native step exactly once")
        if any(not row["passed"] or not set(ranks) <= {item["rank"] for item in row["boundaries"]}
               for row in readiness):
            raise ValueError("Native expert receive inputs must pass CPU assembly checks for all selected ranks and steps")
    deterministic = native_work["deterministic_backward"]
    expected_audits = {rank: options.native_expert_audit_directory / ("rank" + str(rank) + ".json")
                       for rank in range(case["world_size"])}
    actual_audits = {row["rank"]: Path(row["raw_audit"]) for row in native_case["ranks"]}
    if actual_audits != expected_audits:
        raise ValueError("Expert audit operands do not belong to the selected native work report")
    pipeline = json.loads(options.native_pipeline_ready.read_text())
    if pipeline["native_work_sha256"] != hashlib.sha256(options.native_work_report.read_bytes()).hexdigest():
        raise ValueError("Pipeline readiness belongs to a different native work report")
    fit = json.loads(subprocess.check_output([
        sys.executable, str(scripts / "run_old_qwen_fit.py"),
        "--native-command-report", str(options.native_command_report),
        "--native-pipeline-ready", str(options.native_pipeline_ready),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--cases", case_name, "--ranks", *[str(rank) for rank in ranks],
        "--warmup-steps", str(native_work["warmup_steps"]),
        "--measured-steps", str(native_work["measured_steps"]), "--audit-work", "--dry-run"], text=True))
    for row in fit["commands"]:
        command = row["command"]
        entry = command.index(str(scripts / "audit_old_dense_work.py"))
        command[entry] = str(scripts / "replay_qwen_expert_receives.py")
        for flag, value in (("--trace-start", "1"), ("--scaling-min-warmup-iters", "0"),
                            ("--scaling-profile-iters", str(steps))):
            command[command.index(flag) + 1] = value
        command.extend(["--native-expert-audit-directory", str(options.native_expert_audit_directory)])
        if parallel_ready is not None:
            command.extend(["--native-parallel-ready", str(options.native_parallel_ready),
                            "--native-optimizer-ready", str(options.native_optimizer_ready)])
        else:
            command.extend(["--native-expert-ready", *[str(path) for path in options.native_expert_ready]])
        if options.native_reduction_input_directory is not None:
            command.extend(["--native-reduction-input-directory", str(options.native_reduction_input_directory)])
        if options.native_reduction_ring_schedule is not None:
            command.extend(["--native-reduction-ring-schedule", str(options.native_reduction_ring_schedule)])
        if deterministic:
            command.append("--deterministic-backward")
        for flag in ("--train-iters", "--lr-decay-iters"):
            if command[command.index(flag) + 1] != native_case["command"][native_case["command"].index(flag) + 1]:
                raise ValueError("Fake and native scheduler configuration differs: " + flag)
    report = {"scope": "Complete native-step TP/EP receive and optimizer-state diagnostic; formal timing remains unqualified.",
              "python": sys.version, "commands": fit["commands"], "ranks": [], "steps": steps,
              "native_work_report": str(options.native_work_report), "deterministic_backward": deterministic}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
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

    def run(row, device):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                   CUDA_DEVICE_MAX_CONNECTIONS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        with (cloud / (row["tag"] + ".log")).open("x") as log:
            return subprocess.run(row["command"], cwd=cloud, env=env, stdout=log, stderr=subprocess.STDOUT).returncode

    save()
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(run, row, device) for row, device in zip(report["commands"], devices)]
        for row, future in zip(report["commands"], futures):
            row["returncode"] = future.result()
            directory = cloud / row["tag"]
            receipt = directory / "expert_receive_replay.json"
            audit_path = directory / "rank0.json"
            result = {"rank": row["rank"], "returncode": row["returncode"], "receipt": str(receipt)}
            if receipt.exists():
                replay = json.loads(receipt.read_text())
                result.update(completed=replay["completed"], exchanges=replay["exchanges"], rejected=replay["rejected"],
                              parallel_steps=replay.get("parallel_steps", []))
            if audit_path.exists():
                fake = json.loads(audit_path.read_text())
                native = json.loads((options.native_expert_audit_directory / ("rank" + str(row["rank"]) + ".json")).read_text())
                result["successful_step"] = (fake.get("execution_completed")
                    and fake["deterministic_backward"] == deterministic and len(fake["steps"]) == steps
                    and all(step["forward_count"] == step["backward_count"] == case["microbatches"]
                            and step["finalization_count"] == step["optimizer_count"] == 1
                            and step["backward_deterministic_modes"] == [deterministic] * case["microbatches"]
                            and step["optimizer"]["update_successful"] and step["optimizer"]["grad_norm_finite"]
                            for step in fake["steps"]))
                result["audit"] = str(audit_path)
                if fake.get("execution_completed"):
                    reference = native
                    result["comparison"] = compare_rank(reference, fake, warmup_steps=0)
                    if options.native_reduction_input_directory is not None:
                        reductions = json.loads((directory / "reduction_replay.json").read_text())
                        result["state_comparison"] = compare_state(reference, fake, reductions)
                else:
                    result["partial_work"] = [{"forward_count": step["forward_count"],
                                               "backward_count": step["backward_count"],
                                               "moe_boundaries_started": len(step.get("moe", []))}
                                              for step in fake["steps"]]
            report["ranks"].append(result)
            save()
    report["execution_completed"] = all(row["returncode"] == 0 and row.get("completed") and row.get("successful_step")
                                        for row in report["ranks"])
    if options.native_reduction_input_directory is not None:
        report["exact_state"] = bool(report["ranks"]) and all(
            row.get("state_comparison", {}).get("exact") for row in report["ranks"])
    save()
    print("QWEN_EXPERT_RECEIVE_PROBE", report["execution_completed"], len(report["ranks"]), flush=True)
    return 0 if report["execution_completed"] and (
        options.native_reduction_input_directory is None or report["exact_state"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
