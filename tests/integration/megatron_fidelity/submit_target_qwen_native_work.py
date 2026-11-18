"""Submit target Qwen native work only after CPU readiness and the resource window."""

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


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"


def verify_hashes(hashes):
    for name, expected in hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Qualified source changed: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prerequisite-records", type=Path, required=True)
    parser.add_argument("--parallel-readiness", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--work-report", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--case", choices=("expert_replicas", "tensor_parallel"))
    parser.add_argument("--resource-receipts", type=Path, nargs="+", default=[])
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    options.submission_report = options.submission_report.resolve()
    options.work_report = options.work_report.resolve()
    options.cloud_directory = options.cloud_directory.resolve()
    options.cloud_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    original = options.prerequisite_records.resolve()
    configuration_path = original / "target_qwen_configs_cpu_1115gk.json"
    datasets_path = original / "target_qwen_datasets_cpu_1115gq.json"
    configs = json.loads(configuration_path.read_text())
    datasets = json.loads(datasets_path.read_text())
    if not all(row["passed"] and row["execution_completed"] for row in (configs, datasets)):
        raise ValueError("Qwen configuration/dataset CPU readiness is incomplete")
    verify_hashes(configs["source_sha256"])
    verify_hashes(datasets["source_sha256"])
    for row in datasets["cases"]:
        prepared = Path(row["prepared"])
        verify_hashes({str(prepared): row["prepared_sha256"]})
        verify_hashes(json.loads(prepared.read_text())["source_sha256"])
    for path in (TASK / "target_qwen_audit_integration_verified_1115ib.json", options.parallel_readiness):
        ready = json.loads(path.read_text())
        if not ready["passed"]:
            raise ValueError("Qwen audit/parallel CPU integration is incomplete")
        verify_hashes(ready["source_sha256"])
    constructors = json.loads((original / "target_qwen_constructors_submission_1115gu.json").read_text())
    if not (constructors["freeze_released"] and constructors["owner_exit_code"] == 0
            and constructors["terminal"]["phase"] == "Succeeded"):
        raise ValueError("Native Qwen constructors have not passed and released")
    verify_hashes(constructors["source_sha256"])
    prior = json.loads((original / "target_dense_operand_submission_1115fk.json").read_text())
    runner = ROOT / "tests/integration/megatron_fidelity/run_target_qwen_native_work.py"
    command = ["/data/ycfeng/envs/megatron-core020-cu130/bin/python", "-u", str(runner),
        "--configuration-report", str(configuration_path), "--cloud-directory", str(options.cloud_directory),
        "--local-report", str(options.work_report), "--warmup-steps", str(options.warmup_steps),
        "--submission-report", str(options.submission_report)]
    if options.case is not None:
        command.extend(("--case", options.case))
    recipe = prior["command"][2].split("exec ", 1)[0].replace("target_dense_operands_1115fk", options.cloud_directory.name)
    recipe += "export CUBLAS_WORKSPACE_CONFIG=:4096:8\n"
    recipe += "export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING\n"
    recipe += "export NCCL_DEBUG_FILE=" + shlex.quote(str(options.cloud_directory / "nccl.%h.%p.log")) + "\n"
    recipe += "exec " + shlex.join(command)
    worker_command = ["/bin/bash", "-c", recipe]
    config = ResourceConfig(cpu=64, gpu=8, mem_gb=256, replica=1, image=prior["image"],
        positive_tags=["H800"], extra_requirements=[], mounts=["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"],
        envs={}, command="{COMMAND}", pull_code=False, preemptible=False,
        task_specs={"default": {"is_critical": True}})
    if options.dry_run:
        job = RJob("target-qwen-native-work", "codesign", cfg=config, exp_id="target-qwen-native-work")
        job.add(shlex.join(worker_command), task_name="default", cfg=config, charged_group="codesign")
        payload = job.job.to_k8s_template(namespace="shai-core")["spec"]["taskSpecs"]["default"]
        print(json.dumps({"resources": payload["template"]["spec"]["containers"][0]["resources"],
            "replicas": payload["replicas"], "command": worker_command,
            "readiness_checked": True, "scope": "SDK/CPU preparation only; no submission."}, indent=2))
        return 0
    if os.environ["STEPMIND_BACKEND"] != "rjob":
        raise ValueError("Native Qwen requires the personal Python RJob backend")
    client = get_rjob_client()
    committed = 0
    resource_jobs = {}
    resource_receipts = (original / "dense_cmd_gpu_submission_1115as.json",
        TASK / "target_dense_strict_fake_submission_1115hr.json", *options.resource_receipts)
    for path in resource_receipts:
        if path not in options.resource_receipts and not path.exists():
            continue
        receipt = json.loads(path.read_text())
        if receipt["name"] in resource_jobs:
            continue
        job = client.api.get_namespaced_custom_object(
            group=client.group, version=client.version, namespace=client.namespace,
            plural=client.plural, name=receipt["name"], _request_timeout=15)
        if job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] != "i-fengyicheng":
            raise ValueError("Resource dependency belongs to another creator")
        phase = job["status"]["phase"]
        resource_jobs[receipt["name"]] = {"phase": phase, "gpu": receipt["gpu"]}
        if phase in ("Pending", "Starting", "Running"):
            committed += receipt["gpu"]
    if committed + 8 > 8:
        raise RuntimeError("Target Qwen8GPU must wait for all current task GPU allocations to end")
    paths = list(Path(configs["target_source"]).rglob("*.py"))
    paths += [Path(__file__), runner, configuration_path, datasets_path, options.parallel_readiness.resolve()]
    paths += [ROOT / "tests/integration/megatron_fidelity" / name for name in (
        "capture_target_qwen_parallel_inputs.py", "capture_target_native.py", "target_work_audit.py",
        "target_qwen_work_audit.py", "target_moe_work_audit.py", "target_reduction_capture.py",
        "dense_reduction_replay.py", "audit_old_dense_work.py", "parallel_collective_replay.py")]
    paths += [ROOT / "megatron/profiler" / name for name in ("cmd.py", "core020_capture.py", "core020_process_groups.py")]
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "gpu": 8, "workers": 1,
        "cpu_per_worker": 64, "mem_gb_per_worker": 256, "image": prior["image"], "charged_group": "codesign",
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        "target_commit": prior["target_commit"], "command": worker_command, "freeze_released": False,
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "scope": "Target native Qwen initialized work/state and original TP/EP/DP/pipeline operands; no timing acceptance.",
        "case": options.case, "resource_jobs": resource_jobs,
        "aggregate_committed_gpus_including_this": committed + 8}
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
    os.environ["EXP_ID"] = "megatron-target-qwen-native-work"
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
            print("TARGET_QWEN_NATIVE_TERMINAL", report["name"], job["status"]["phase"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
