"""Submit CPU-only qualification of one completed target Qwen native case."""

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
import target_dense_timing_matrix as timing


ROOT = Path(__file__).resolve().parents[3]


def qualification_terminal_evidence(client, report, job, replicas):
    """Return live evidence only for one successful, unrestarted CPU owner."""
    phase = job.get("status", {}).get("phase")
    timing.require(phase == "Succeeded", "Qwen qualification owner did not succeed")
    labels = job.get("metadata", {}).get("labels", {})
    timing.require(labels.get("kubebrain.brainpp.cn/creator") == "i-fengyicheng",
                   "Qwen qualification owner belongs to an unapproved creator")
    timing.require(report.get("terminal", {}).get("job_uid") == job.get("metadata", {}).get("uid"),
                   "Saved Qwen qualification job identity differs from the live owner")
    containers = [container for row in replicas
                  for container in row.get("status", {}).get("containerStatuses", [])]
    timing.require(len(replicas) == 1 and len(containers) == 1,
                   "Expected exactly one Qwen qualification replica and container")
    container = containers[0]
    terminated = container.get("state", {}).get("terminated")
    timing.require(container.get("restartCount") == 0 and terminated is not None
                   and terminated.get("exitCode") == 0,
                   "Qwen qualification container did not complete successfully")
    spec = json.dumps(job.get("spec", {}))
    timing.require(report.get("image") and report["image"] in spec
                   and report.get("expected_nfs") and report["expected_nfs"] in spec
                   and "/mnt/codesign-exp" in spec,
                   "Qwen qualification image, NFS or cloud mount is not verified")
    source_hashes = timing.execution_source_hashes(report.get("source_sha256", {}))
    timing.require(report.get("source_hashes_unchanged") is True
                   and source_hashes and all(timing.verify_hashes(source_hashes).values()),
                   "Qwen qualification sources changed before release")
    return {"name": report["name"], "uid": job["metadata"]["uid"],
        "current_phase": phase, "creator": labels["kubebrain.brainpp.cn/creator"],
        "image_verified": True, "nfs_verified": True, "cloud_mount_verified": True,
        "container_evidence": "live terminal CPU receipt",
        "saved_replica_names": [row.get("name") for row in replicas]}


def completed_native(client, receipt):
    """Verify current job completion and the saved terminal container evidence."""
    job = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
        namespace=client.namespace, plural=client.plural, name=receipt["name"], _request_timeout=15)
    if job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] != "i-fengyicheng":
        raise ValueError("Native Qwen prerequisite belongs to another creator")
    terminal = receipt["terminal"]
    if job["status"]["phase"] != "Succeeded" or terminal["phase"] != "Succeeded":
        raise ValueError("Native Qwen must have succeeded before CPU qualification")
    replicas = terminal["replicas"]
    if not replicas or any(not row["status"].get("containerStatuses") or any(
            container["state"].get("terminated", {}).get("exitCode") != 0
            for container in row["status"]["containerStatuses"]) for row in replicas):
        raise ValueError("Saved native Qwen containers have not completed successfully")
    return {"name": receipt["name"], "current_phase": job["status"]["phase"],
        "job_uid": job["metadata"]["uid"], "container_evidence": "saved native terminal receipt",
        "saved_replica_names": [row["name"] for row in replicas]}


def finalize_receipt(report, client, owner_exit_code, reader=inspect):
    """Persist the CPU qualification receipt and release it only after all checks pass."""
    report["freeze_released"] = False
    report.pop("source_release_evidence", None)
    report.pop("qualification_sha256", None)
    report["source_hashes_unchanged"] = False
    report["owner_exit_code"] = owner_exit_code if type(owner_exit_code) is int else 1
    try:
        if not report.get("name"):
            raise ValueError("Qwen qualification owner name was not recorded")
        job, replicas = reader(client, report["name"])
        phase = job.get("status", {}).get("phase")
        report["terminal"] = {"phase": phase, "replicas": replicas,
                               "job_uid": job.get("metadata", {}).get("uid"),
                               "container_evidence": "live terminal CPU receipt"}
        if report["owner_exit_code"] != 0:
            raise ValueError("Qwen qualification owner process returned non-zero")
        verify_hashes(report["source_sha256"])
        report["source_hashes_unchanged"] = True
        qualification = json.loads(Path(report["qualification_report"]).read_text())
        timing.require(qualification.get("passed") is True
                       and qualification.get("execution_completed") is True
                       and qualification.get("case") == report["case"]
                       and qualification.get("ranks") == 8
                       and qualification.get("steps") == 15
                       and qualification.get("total_rank_steps") == 8 * 15
                       and qualification.get("native_business_sha256") == report["native_business_sha256"],
                       "Qwen qualification report is incomplete or bound to different operands")
        evidence = qualification_terminal_evidence(client, report, job, replicas)
        report["qualification_sha256"] = hashlib.sha256(Path(report["qualification_report"]).read_bytes()).hexdigest()
        report["source_release_evidence"] = evidence
        report["source_release_checked_at"] = datetime.now(timezone.utc).isoformat()
        report["freeze_released"] = True
        report.pop("release_error", None)
        return True
    except Exception as error:
        report["owner_exit_code"] = report["owner_exit_code"] if report["owner_exit_code"] != 0 else 1
        report["source_hashes_unchanged"] = False
        report.pop("source_release_evidence", None)
        report.pop("qualification_sha256", None)
        report["freeze_released"] = False
        report["release_error"] = {"type": type(error).__name__, "message": str(error)}
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-submission", type=Path, required=True)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--case", choices=("expert_replicas", "tensor_parallel"), required=True)
    parser.add_argument("--ring-schedule", type=Path)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    options.submission_report = options.submission_report.resolve()
    if min(options.threads, options.chunk_elements) <= 0:
        parser.error("threads and chunk-elements must be positive")
    if (options.case == "expert_replicas") != (options.ring_schedule is not None):
        parser.error("The expert-replicas case requires its fixed ring hypothesis")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    receipt = json.loads(options.native_submission.read_text())
    business = json.loads(options.native_work_report.read_text())
    verify_hashes(receipt["source_sha256"])
    native_directory = Path(business["commands"][0]["directory"]).parent
    native_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    script = Path(__file__).with_name("qualify_target_qwen_operands.py")
    command = ["/data/ycfeng/envs/megatron-core020-cu130/bin/python", "-u", str(script),
        "--target-source", business["target_source"], "--native-directory", str(native_directory),
        "--case", options.case, "--threads", str(options.threads), "--chunk-elements", str(options.chunk_elements),
        "--output", str(cloud / "qualification.json"), "--local-report", str(options.local_report.resolve())]
    if options.ring_schedule:
        command.extend(["--ring-schedule", str(options.ring_schedule.resolve())])
    recipe = receipt["command"][2].split("exec ", 1)[0]
    recipe = recipe.replace(native_directory.name, cloud.name)
    worker_command = ["/bin/bash", "-c", recipe + "exec " + shlex.join(command)]
    config = ResourceConfig(cpu=options.threads, gpu=0, mem_gb=64, replica=1, image=receipt["image"],
        positive_tags=[], extra_requirements=[], custom_resources=[], envs={}, command="{COMMAND}",
        mounts=list(timing.phase_m_mounts()), pull_code=False,
        preemptible=False, task_specs={"default": {"is_critical": True}})
    if options.dry_run:
        job = RJob("target-qwen-operands", "codesign", cfg=config, exp_id="target-qwen-operands")
        job.add(shlex.join(worker_command), task_name="default", cfg=config, charged_group="codesign")
        payload = job.job.to_k8s_template(namespace="shai-core")["spec"]["taskSpecs"]["default"]
        print(json.dumps({"resources": payload["template"]["spec"]["containers"][0]["resources"],
            "command": worker_command, "replicas": payload["replicas"], "source_readiness_checked": True,
            "native_completed": business["execution_completed"], "scope": "SDK preparation only; no submission or operand verdict."}, indent=2))
        return 0
    if not (business["execution_completed"] and business["qualified_native_operands"]):
        raise ValueError("Complete native Qwen business is required before CPU submission")
    if os.environ["STEPMIND_BACKEND"] != "rjob":
        raise ValueError("CPU qualification requires the personal Python RJob backend")
    client = get_rjob_client()
    native_completion = completed_native(client, receipt)
    sources = timing.execution_source_hashes(receipt["source_sha256"])
    for name in ("qualify_target_qwen_operands.py", "qualify_target_dense_operands.py", "compare_dense_work_audits.py",
                 "qwen_parallel_replay.py", "submit_target_qwen_operands.py", "submit_qwen_parallel_capture.py",
                 "dense_reduction_replay.py", "parallel_collective_replay.py", "audit_old_dense_work.py",
                 "target_work_audit.py"):
        path = Path(__file__).with_name(name).resolve()
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources[str(options.native_work_report.resolve())] = hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()
    if options.ring_schedule:
        path = options.ring_schedule.resolve()
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    native_business_sha256 = hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "case": options.case, "gpu": 0,
        "cpu_per_worker": options.threads, "mem_gb_per_worker": 64, "workers": 1,
        "image": receipt["image"], "charged_group": "codesign", "command": worker_command,
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        "source_sha256": sources, "freeze_released": False, "owner_exit_code": None,
        "source_hashes_unchanged": False, "qualification_report": str(options.local_report.resolve()),
        "qualification_sha256": None, "native_business": str(options.native_work_report.resolve()),
        "native_business_sha256": native_business_sha256,
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "native_job": receipt["name"], "native_completion": native_completion,
        "scope": "CPU-only original Qwen operand qualification; no GPU, fake state or timing acceptance."}
    with options.submission_report.open("x") as output:
        json.dump(report, output, indent=2)

    def save():
        options.submission_report.write_text(json.dumps(report, indent=2) + "\n")

    previous_wait = RJobWorkers.wait
    previous_cwd = Path.cwd()
    previous_exp = os.environ.get("EXP_ID")
    owner_exit_code = 0

    def record(workers):
        report["name"] = workers.rjob.meta.name
        save()
        return previous_wait(workers)

    RJobWorkers.wait = record
    try:
        os.chdir("/data/ycfeng")
        os.environ["EXP_ID"] = "megatron-target-qwen-operands"
        result = spawn_tasks(config, command=shlex.join(worker_command), charged_group="codesign", use_image=True,
            code_mount_point="/data/ycfeng")
        if isinstance(result, int):
            owner_exit_code = result
    except BaseException:
        owner_exit_code = owner_exit_code or 1
        raise
    finally:
        RJobWorkers.wait = previous_wait
        os.chdir(previous_cwd)
        if previous_exp is None:
            os.environ.pop("EXP_ID", None)
        else:
            os.environ["EXP_ID"] = previous_exp
        finalize_receipt(report, client, owner_exit_code)
        save()
        if "name" in report:
            print("TARGET_QWEN_OPERANDS_TERMINAL", report["name"], report.get("terminal", {}).get("phase"), flush=True)
    timing.require(report["owner_exit_code"] == 0 and report.get("freeze_released") is True,
                   "Qwen qualification worker/release failed; inspect receipt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
