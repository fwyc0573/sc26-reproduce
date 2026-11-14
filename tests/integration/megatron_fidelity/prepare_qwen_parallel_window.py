"""Qualify one native Qwen parallel window and prepare its existing fake command."""

import argparse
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
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--native-work-sha256", required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--fake-cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("threads must be positive")
    cloud = options.cloud_directory.resolve()
    fake_cloud = options.fake_cloud_directory.resolve()
    for path in (cloud, fake_cloud):
        path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[2]
    work_bytes = options.native_work_report.read_bytes()
    work_sha = hashlib.sha256(work_bytes).hexdigest()
    if work_sha != options.native_work_sha256:
        raise ValueError("Completed native window changed before CPU qualification")
    work = json.loads(work_bytes)
    if not work["execution_completed"] or len(work["commands"]) != 1:
        raise ValueError("One completed native window is required")
    case = work["commands"][0]
    if case["case"] != "tensor_parallel" or case["returncode"] != 0:
        raise ValueError("The window must contain completed native tensor-parallel work")
    steps = work["warmup_steps"] + work["measured_steps"]
    expected_ranks = list(range(case["world_size"]))
    if (sorted(row["rank"] for row in case["ranks"]) != expected_ranks
            or any(row["complete_steps"] != steps for row in case["ranks"])):
        raise ValueError("Native window lacks complete ranks or steps")
    audit_directories = {str(Path(row["raw_audit"]).parent) for row in case["ranks"]}
    if len(audit_directories) != 1:
        raise ValueError("Native rank audits have different directories")
    cloud.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS=str(options.threads),
               MKL_NUM_THREADS=str(options.threads), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    report = {"scope": "Complete native-window CPU input qualification and fake command preparation; GPU work/state and timing remain separate.",
              "python": sys.version, "started_at": datetime.now(timezone.utc).isoformat(),
              "native_work_report": str(options.native_work_report), "native_work_sha256": work_sha,
              "commands": [], "execution_completed": False, "passed": False}

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "business.json").write_text(text)
        options.local_report.write_text(text)

    def execute(name, command):
        log_path = cloud / (name + ".log")
        with log_path.open("x") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["commands"].append({"name": name, "command": command,
                                   "returncode": result.returncode, "log": str(log_path)})
        save()
        if result.returncode:
            raise RuntimeError("Native window qualification failed: " + name)
        print("QWEN_PARALLEL_WINDOW_COMMAND", name, result.returncode, flush=True)

    save()
    try:
        pipeline_path = cloud / "pipeline_ready.json"
        execute("pipeline", [sys.executable, "-u", str(scripts / "prepare_qwen_pipeline_replay.py"),
            "--native-work-report", str(options.native_work_report), "--cloud-directory", str(cloud / "pipeline"),
            "--local-report", str(pipeline_path)])
        pipeline = json.loads(pipeline_path.read_text())
        expected_tensors = case["world_size"] * steps * case["microbatches"]
        if (not pipeline["execution_completed"] or pipeline["native_work_sha256"] != work_sha
                or pipeline["tensor_count"] != expected_tensors):
            raise ValueError("Pipeline qualification does not cover the native window")
        parallel_path = cloud / "parallel_ready.json"
        execute("parallel", [sys.executable, "-u", str(scripts / "qualify_qwen_parallel_inputs.py"),
            "--native-work-report", str(options.native_work_report), "--output", str(parallel_path)])
        parallel = json.loads(parallel_path.read_text())
        optimizer_path = cloud / "optimizer_ready.json"
        execute("optimizer", [sys.executable, "-u", str(scripts / "qualify_qwen_optimizer_inputs.py"),
            "--native-work-report", str(options.native_work_report), "--output", str(optimizer_path),
            "--threads", str(options.threads)])
        optimizer = json.loads(optimizer_path.read_text())
        if any(not value["passed"] or not value["execution_completed"] or value["steps"] != steps
               or value["native_work_sha256"] != work_sha for value in (parallel, optimizer)):
            raise ValueError("Parallel and optimizer qualification must cover the complete native window")
        if sorted(parallel["ranks"]) != expected_ranks:
            raise ValueError("Parallel qualification covers different native ranks")
        invocation = [sys.executable, "-u", str(scripts / "run_qwen_expert_receive_probe.py"),
            "--native-command-report", str(options.native_command_report), "--native-work-report", str(options.native_work_report),
            "--native-pipeline-ready", str(pipeline_path), "--native-parallel-ready", str(parallel_path),
            "--native-optimizer-ready", str(optimizer_path), "--native-expert-audit-directory", next(iter(audit_directories)),
            "--native-reduction-input-directory", str(Path(work["reduction_input_directory"]) / case["case"]),
            "--cloud-directory", str(fake_cloud), "--local-report", str(fake_cloud / "full_probe.json")]
        generated = json.loads(subprocess.check_output([*invocation, "--dry-run"], cwd=root, env=env, text=True))
        if (generated["steps"] != steps or generated["deterministic_backward"] != work["deterministic_backward"]
                or [row["rank"] for row in generated["commands"]] != expected_ranks):
            raise ValueError("Prepared fake command window differs from native")
        native_flags = {"--fake-tp": "--tensor-model-parallel-size", "--fake-pp": "--pipeline-model-parallel-size",
                        "--fake-exp": "--expert-model-parallel-size", "--train-iters": "--train-iters",
                        "--lr-decay-iters": "--lr-decay-iters"}
        for row in generated["commands"]:
            argv = row["command"]
            for fake_flag, native_flag in native_flags.items():
                if argv[argv.index(fake_flag) + 1] != case["command"][case["command"].index(native_flag) + 1]:
                    raise ValueError("Prepared fake/native configuration differs: " + fake_flag)
            if (argv[argv.index("--fake-current-rank-id") + 1] != str(row["rank"])
                    or argv[argv.index("--trace-start") + 1] != "1"
                    or argv[argv.index("--scaling-profile-iters") + 1] != str(steps)
                    or "--standalone" not in argv or argv[argv.index("--nproc-per-node") + 1] != "1"):
                raise ValueError("Prepared fake rank must cover every step in an independent singleton process")
        commands_path = cloud / "fake_commands.json"
        commands_path.write_text(json.dumps(generated, indent=2) + "\n")
        report.update(execution_completed=True, passed=True, finished_at=datetime.now(timezone.utc).isoformat(),
            pipeline_tensors=pipeline["tensor_count"], parallel_collectives=parallel["collective_count"],
            operation_counts=parallel["operation_counts"], optimizer_payloads=optimizer["inspection"]["payload_count"],
            fake_invocation=invocation, prepared_commands=str(commands_path),
            ready_reports_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (pipeline_path, parallel_path, optimizer_path, commands_path)})
        save()
        print("QWEN_PARALLEL_WINDOW_READY", report["pipeline_tensors"], report["parallel_collectives"],
              report["optimizer_payloads"], flush=True)
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
