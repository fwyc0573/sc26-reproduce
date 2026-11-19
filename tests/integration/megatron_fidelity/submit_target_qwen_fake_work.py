"""Submit one target Qwen strict fake rank after completed CPU qualification."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess

from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
from steptron.utils.stepmind_control import RJobWorkers

from submit_qwen_parallel_capture import inspect
from submit_target_qwen_native_work import verify_hashes
from submit_target_qwen_operands import completed_native


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-submission", type=Path, required=True)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--qualification-submission", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--case", choices=("expert_replicas", "tensor_parallel"), required=True)
    parser.add_argument("--rank", type=int, choices=range(8), required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--resource-receipts", type=Path, nargs="+", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--memory-gb", type=int, required=True)
    parser.add_argument("--timing-mode", choices=("off", "on", "nvtx", "on_nvtx"))
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--timing-readiness-report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if min(options.cpu, options.memory_gb) <= 0:
        parser.error("CPU and memory must be positive")
    if options.timing_mode is not None and options.timing_readiness_report is None:
        parser.error("Timing requires the completed CPU replay/capture readiness report")
    options.submission_report = options.submission_report.resolve()
    options.local_report = options.local_report.resolve()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native = json.loads(options.native_submission.read_text())
    business = json.loads(options.native_work_report.read_text())
    worker = Path(__file__).with_name("run_target_qwen_fake_work.py").resolve()
    command = ["/data/ycfeng/envs/megatron-core020-cu130/bin/python", "-u", str(worker),
        "--submission-report", str(options.submission_report), "--cloud-directory", str(cloud),
        "--local-report", str(options.local_report)]
    native_directory = Path(business["commands"][0]["directory"]).parent
    native_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    recipe = native["command"][2].split("exec ", 1)[0].replace(native_directory.name, cloud.name)
    recipe += f"export OMP_NUM_THREADS={options.cpu}\nexport MKL_NUM_THREADS={options.cpu}\n"
    worker_command = ["/bin/bash", "-c", recipe + "exec " + shlex.join(command)]
    config = ResourceConfig(cpu=options.cpu, gpu=1, mem_gb=options.memory_gb, replica=1,
        image=native["image"], positive_tags=["H800"], extra_requirements=[], custom_resources=[],
        mounts=["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"], envs={},
        command="{COMMAND}", pull_code=False, preemptible=False, task_specs={"default": {"is_critical": True}})
    if options.dry_run:
        job = RJob("target-qwen-strict-fake", "codesign", cfg=config, exp_id="target-qwen-strict-fake")
        job.add(shlex.join(worker_command), task_name="default", cfg=config, charged_group="codesign")
        payload = job.job.to_k8s_template(namespace="shai-core")["spec"]["taskSpecs"]["default"]
        print(json.dumps({"resources": payload["template"]["spec"]["containers"][0]["resources"],
            "replicas": payload["replicas"], "command": worker_command,
            "scope": "SDK preparation only; no qualification check, submission or fake verdict."}, indent=2))
        return 0
    qualified = json.loads(options.qualification_report.read_text())
    qualification_owner = json.loads(options.qualification_submission.read_text())
    if not (native["freeze_released"] and native["owner_exit_code"] == 0
            and native["terminal"]["phase"] == "Succeeded"
            and qualification_owner["freeze_released"] and qualification_owner["owner_exit_code"] == 0
            and qualification_owner["terminal"]["phase"] == "Succeeded"):
        raise ValueError("Native and CPU qualification readers must have succeeded and released")
    if not (qualified["passed"] and qualified["execution_completed"] and qualified["case"] == options.case
            and qualification_owner["case"] == options.case and qualified["native_directory"] == str(native_directory)
            and qualified["native_business_sha256"] == hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()):
        raise ValueError("Complete source-bound native Qwen operand qualification is required")
    native_sources = native["source_sha256"]
    if options.timing_mode is not None:
        readiness = json.loads(options.timing_readiness_report.read_text())
        if not (readiness["passed"] and readiness["execution_completed"]
                and readiness["parallel_replay"]["timed_parallel_replay_boundaries_exact"] == 40
                and readiness["parallel_replay"]["timed_parallel_metadata_records"] == 40
                and readiness["dense_replay"]["passed"]):
            raise ValueError("Qwen timing replay/capture CPU admission is incomplete")
        verify_hashes(readiness["source_sha256"])
        # Original observer versions remain provenance of the accepted capture.
        # Execution uses the CPU-qualified current observer and immutable target.
        target_source = Path(business["target_source"]).resolve()
        native_sources = {name: digest for name, digest in native_sources.items()
                          if Path(name).is_relative_to(target_source)}
    verify_hashes(native_sources)
    verify_hashes(qualified["source_sha256"])
    if os.environ["STEPMIND_BACKEND"] != "rjob":
        raise ValueError("Strict Qwen fake requires the personal Python backend")
    client = get_rjob_client()
    prerequisite_completion = [completed_native(client, owner) for owner in (native, qualification_owner)]
    committed = 0
    resource_jobs = {}
    for path in options.resource_receipts:
        receipt = json.loads(path.read_text())
        if receipt["name"] in resource_jobs:
            continue
        job = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
            namespace=client.namespace, plural=client.plural, name=receipt["name"], _request_timeout=15)
        if job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] != "i-fengyicheng":
            raise ValueError("GPU resource dependency belongs to another creator")
        phase = job["status"]["phase"]
        resource_jobs[receipt["name"]] = {"phase": phase, "gpu": receipt["gpu"]}
        if phase in ("Pending", "Starting", "Running"):
            committed += receipt["gpu"]
    if committed + 1 > 8:
        raise ValueError("Strict Qwen fake would exceed the accepted eight-H800 B ceiling")
    sources = dict(native_sources)
    sources.update(qualified["source_sha256"])
    for name in ("run_target_qwen_fake_work.py", "submit_target_qwen_fake_work.py", "target_qwen_fake_work.py",
                 "target_qwen_parallel_replay.py", "parallel_collective_replay.py", "target_dense_fake_work.py",
                 "target_dense_replay.py", "target_moe_work_audit.py", "target_qwen_work_audit.py",
                 "submit_target_qwen_operands.py", "capture_target_qwen_parallel_inputs.py"):
        path = Path(__file__).with_name(name).resolve()
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (options.native_work_report.resolve(), options.qualification_report.resolve()):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    row = next(row for row in business["commands"] if row["case"] == options.case)
    if options.timing_mode is not None:
        if not 0 <= options.warmup_steps < row["steps"]:
            raise ValueError("Timing warmup must leave at least one measured native step")
        for path in (ROOT / "megatron/profiler/core020_capture.py", ROOT / "megatron/profiler/cmd.py",
                     options.timing_readiness_report.resolve()):
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    qualification_command = shlex.split(qualification_owner["command"][2])
    qualification_directory = Path(qualification_command[qualification_command.index("--output") + 1]).parent
    qualification_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "gpu": 1, "workers": 1,
        "case": options.case, "rank": options.rank, "expected_steps": row["steps"],
        "image": native["image"], "charged_group": "codesign", "command": worker_command,
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        "cpu_per_worker": options.cpu, "mem_gb_per_worker": options.memory_gb,
        "aggregate_committed_gpus_including_this": committed + 1, "resource_jobs": resource_jobs,
        "prerequisite_completion": prerequisite_completion,
        "native_directory": str(native_directory), "target_source": business["target_source"],
        "qualification_directory": str(qualification_directory),
        "native_business_sha256": qualified["native_business_sha256"],
        "qualification_sha256": hashlib.sha256(options.qualification_report.read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": sources, "freeze_released": False,
        "scope": "Actual one-rank target Qwen strict fake work/state; no timing acceptance."}
    if options.timing_mode is not None:
        report.update(timing_mode=options.timing_mode, warmup_steps=options.warmup_steps,
            timing_readiness_report=str(options.timing_readiness_report.resolve()),
            native_submission=str(options.native_submission.resolve()),
            scope="Target Qwen timing replay after CPU admission; accepted native inputs reused, formal accuracy is separate.")
    with options.submission_report.open("x") as output:
        json.dump(report, output, indent=2)

    def save():
        options.submission_report.write_text(json.dumps(report, indent=2) + "\n")

    previous_wait = RJobWorkers.wait

    def record(workers):
        report["name"] = workers.rjob.meta.name
        save()
        return previous_wait(workers)

    RJobWorkers.wait = record
    os.chdir("/data/ycfeng")
    os.environ["EXP_ID"] = "megatron-target-qwen-strict-fake"
    try:
        spawn_tasks(config, command=shlex.join(worker_command), charged_group="codesign", use_image=True,
                    code_mount_point="/data/ycfeng")
    finally:
        RJobWorkers.wait = previous_wait
        if "name" in report:
            job, replicas = inspect(client, report["name"])
            report["terminal"] = {"phase": job["status"]["phase"], "replicas": replicas}
            verify_hashes(report["source_sha256"])
            report["source_hashes_unchanged"] = True
            save()
            print("TARGET_QWEN_STRICT_FAKE_TERMINAL", report["name"], job["status"]["phase"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
