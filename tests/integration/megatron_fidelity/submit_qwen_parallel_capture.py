"""Submit the prepared native TP2 case after the existing Dense GPU allocation ends."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
from steptron.utils.stepmind_control import RJobWorkers


ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
MOUNT = Path("/data/ycfeng")


def inspect(client, name):
    job = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
        namespace=client.namespace, plural=client.plural, name=name, _request_timeout=15)
    if job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] != "i-fengyicheng":
        raise ValueError("Native capture requires the approved personal job owner")
    replicas = []
    for rows in client.get_rjob_infos(name).values():
        for row in rows:
            replica = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
                namespace=client.namespace, plural="replicas", name=row["name"], _request_timeout=15)
            replicas.append({"name": row["name"], "status": replica["status"]})
    return job, replicas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-submission", type=Path, required=True)
    parser.add_argument("--preflight-submission", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--work-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    dense = json.loads(options.dense_submission.read_text())
    command = ["/opt/conda/envs/megatron_env/bin/python", "-u",
        str(ROOT / "tests/integration/megatron_fidelity/run_old_qwen_native_work.py"),
        "--native-command-report", str(RECORDS / "old_qwen_b_commands_1113.json"),
        "--cloud-directory", str(cloud), "--local-report", str(options.work_report),
        "--cases", "tensor_parallel", "--warmup-steps", "1", "--measured-steps", "1",
        "--deterministic-backward", "--reduction-input-directory", str(cloud / "collectives"),
        "--reduction-output-directory", str(cloud / "reduced"),
        "--parallel-input-directory", str(cloud / "parallel")]
    envs = {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    config = ResourceConfig(cpu=64, gpu=8, mem_gb=256, replica=1, image=dense["image"],
        positive_tags=["H800"], extra_requirements=[],
        mounts=["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"],
        envs=envs, command="{COMMAND}", pull_code=False, preemptible=False,
        task_specs={"default": {"is_critical": True}})
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Two complete native TP2/PP2/EP2 steps with actual sends and full state; not timing acceptance.",
        "phase": "waiting_for_cpu_preflight_and_dense_gpu_release", "gpu": 8, "cpu": 64, "mem_gb": 256,
        "image": dense["image"], "charged_group": "codesign", "envs": envs, "command": command,
        "resource_dependency": {"name": dense["name"], "submission": str(options.dense_submission),
            "reason": "The existing oneGPU Dense allocation must end before native8GPU; total ceiling8."},
        "preflight_submission": str(options.preflight_submission), "freeze_released": True,
        "owner_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:{MOUNT}:{MOUNT}"}
    if options.dry_run:
        job = RJob("qwen-parallel-capture-preflight", "codesign", cfg=config, exp_id="qwen-parallel-capture-preflight")
        job.add(shlex.join(command), task_name="default", cfg=config, charged_group="codesign")
        payload = job.job.to_k8s_template(namespace="shai-core")
        report["serialized_resources"] = payload["spec"]["taskSpecs"]["default"]["template"]["spec"]["containers"][0]["resources"]
        print(json.dumps(report, indent=2))
        return 0
    if os.environ["STEPMIND_BACKEND"] != "rjob":
        raise ValueError("Native capture must use the personal Python RJob backend")
    with options.submission_report.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")

    def save():
        options.submission_report.write_text(json.dumps(report, indent=2) + "\n")

    try:
        client = get_rjob_client()
        while True:
            preflight = json.loads(options.preflight_submission.read_text())
            if preflight.get("terminal", {}).get("phase") in ("Failed", "Stopped"):
                raise RuntimeError("CPU prerequisite did not succeed; preserve its failure before native submission")
            if (preflight.get("terminal", {}).get("phase") == "Succeeded"
                    and preflight.get("owner_exit_code") == 0 and preflight.get("freeze_released")):
                if not preflight.get("source_hashes_unchanged"):
                    raise ValueError("CPU capture source changed while its prerequisite ran")
                for name, expected in preflight["source_sha256"].items():
                    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                        raise ValueError("CPU-qualified capture source changed before native submission: " + name)
                break
            time.sleep(30)
        while True:
            job = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
                namespace=client.namespace, plural=client.plural, name=dense["name"], _request_timeout=15)
            if job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] != "i-fengyicheng":
                raise ValueError("Dense resource dependency belongs to another creator")
            saved = json.loads(options.dense_submission.read_text())
            terminal = job["status"]["phase"] in ("Succeeded", "Failed", "Stopped")
            snapshot = saved.get("terminal", {})
            replicas = snapshot.get("replicas", [])
            ended = (snapshot.get("phase") == job["status"]["phase"] and replicas and all(
                row["status"].get("containerStatuses") and all("terminated" in container["state"]
                for container in row["status"]["containerStatuses"]) for row in replicas))
            report["dense_observation"] = {"observed_at": datetime.now(timezone.utc).isoformat(),
                "phase": job["status"]["phase"], "containers_ended": bool(ended)}
            save()
            if terminal and ended:
                break
            time.sleep(30)
        for name, expected in preflight["source_sha256"].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError("CPU-qualified capture source changed during the resource wait: " + name)
        report["preflight_source_rechecked_at"] = datetime.now(timezone.utc).isoformat()
        report["preflight_source_hash_count"] = len(preflight["source_sha256"])
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != report["owner_script_sha256"]:
            raise ValueError("Deferred launcher source changed while its owner was waiting")
        report["phase"] = "native_capture_prepared_for_submission"
        paths = list((ROOT / "megatron").rglob("*.py")) + [Path(__file__),
            ROOT / "pretrain_llama.py", ROOT / "pretrain_gpt.py", RECORDS / "old_qwen_b_commands_1113.json"]
        paths += [ROOT / "tests/integration/megatron_fidelity" / name for name in (
            "run_old_qwen_native_work.py", "capture_qwen_parallel_inputs.py", "parallel_collective_replay.py",
            "capture_old_dense_reduction_inputs.py", "dense_reduction_replay.py", "audit_old_dense_work.py")]
        report["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        report["source_commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        report["freeze_released"] = False
        report["task_gpu_commitment_before_submission"] = 0
        report["task_gpu_commitment_after_submission"] = 8
        save()
        original_wait = RJobWorkers.wait

        def record_wait(worker):
            report["name"] = worker.rjob.meta.name
            report["phase"] = "native_parallel_capture_running"
            save()
            return original_wait(worker)

        RJobWorkers.wait = record_wait
        os.chdir(MOUNT)
        os.environ["EXP_ID"] = "megatron-qwen-parallel-native-capture"
        try:
            spawn_tasks(config, command=shlex.join(command), charged_group="codesign", use_image=True,
                        code_mount_point=str(MOUNT))
        finally:
            RJobWorkers.wait = original_wait
            if "name" in report:
                job, replicas = inspect(client, report["name"])
                mounts = {key: value["template"]["metadata"]["annotations"]["kubebrain.brainpp.cn/filestore-volume"]
                          for key, value in job["spec"]["taskSpecs"].items()}
                if any(value != report["expected_nfs"] for value in mounts.values()):
                    raise ValueError("Native worker source mount differs from the prepared local NFS")
                report["terminal"] = {"phase": job["status"]["phase"], "creator": "i-fengyicheng",
                                      "mounts": mounts, "replicas": replicas}
                report["source_hashes_unchanged"] = all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
                    for name, expected in report["source_sha256"].items())
                report["phase"] = "native_parallel_capture_ended"
                save()
                print("QWEN_PARALLEL_NATIVE_TERMINAL", report["name"], job["status"]["phase"], flush=True)
    except Exception as error:
        report["phase"] = "native_parallel_capture_failed"
        report["error_type"] = type(error).__name__
        if isinstance(error, (ValueError, RuntimeError)):
            report["error"] = str(error)
        save()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
