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
from submit_target_qwen_native_work import (
    container_evidence, terminal_release_evidence, verify_hashes,
)
from submit_target_qwen_operands import completed_native
import target_dense_timing_matrix as timing


ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_input_evidence(receipt):
    native_path = Path(receipt["native_work_report"])
    qualification_path = Path(receipt["qualification_report"])
    if sha256(native_path) != receipt["native_business_sha256"]:
        raise ValueError("Native Qwen business changed after fake submission")
    if sha256(qualification_path) != receipt["qualification_sha256"]:
        raise ValueError("Qwen qualification changed after fake submission")
    native = json.loads(native_path.read_text())
    qualification = json.loads(qualification_path.read_text())
    if not (native.get("execution_completed") is True
            and native.get("qualified_native_operands") is True):
        raise ValueError("Native Qwen input business is incomplete")
    if not (qualification.get("passed") is True
            and qualification.get("execution_completed") is True
            and qualification.get("case") == receipt["case"]
            and qualification.get("native_business_sha256") == receipt["native_business_sha256"]
            and qualification.get("native_directory") == receipt["native_directory"]):
        raise ValueError("Qwen qualification input is incomplete or bound to different native work")
    return {
        "native_business": str(native_path),
        "native_business_sha256": receipt["native_business_sha256"],
        "qualification_report": str(qualification_path),
        "qualification_sha256": receipt["qualification_sha256"],
        "qualification_case": qualification["case"],
        "qualification_native_directory": qualification["native_directory"],
    }


def qualification_release_evidence(receipt):
    """Validate the selected CPU report and its separately released historical owner."""
    owner_receipt_path = Path(receipt.get("qualification_submission", "")).resolve()
    selected_path = Path(receipt["qualification_report"]).resolve()
    if not owner_receipt_path.is_file():
        raise ValueError("Qwen qualification owner receipt is missing")
    if not selected_path.is_file():
        raise ValueError("Qwen selected qualification report is missing")
    owner = json.loads(owner_receipt_path.read_text())
    historical_path = Path(owner.get("qualification_report", "")).resolve()
    if not historical_path.is_file():
        raise ValueError("Qwen historical qualification report is missing")
    if not (owner.get("case") == receipt["case"]
            and owner.get("qualification_sha256") == sha256(historical_path)
            and owner.get("freeze_released") is True
            and owner.get("owner_exit_code") == 0
            and owner.get("terminal", {}).get("phase") == "Succeeded"
            and owner.get("source_hashes_unchanged") is True
            and owner.get("source_release_evidence") is not None):
        raise ValueError("Qwen qualification owner is not successfully released")
    if receipt.get("qualification_sha256") != sha256(selected_path):
        raise ValueError("Qwen selected qualification report changed after submission")
    selected = json.loads(selected_path.read_text())
    if not (selected.get("passed") is True
            and selected.get("execution_completed") is True
            and selected.get("case") == receipt["case"]
            and selected.get("ranks") == 8
            and selected.get("steps") == 15
            and selected.get("total_rank_steps") == 8 * 15
            and selected.get("native_business_sha256") == receipt["native_business_sha256"]
            and selected.get("native_directory") == receipt["native_directory"]):
        raise ValueError("Qwen selected qualification is incomplete or bound to different native work")
    return {
        "qualification_owner": str(owner_receipt_path),
        "qualification_owner_sha256": sha256(owner_receipt_path),
        "qualification_report": str(selected_path),
        "qualification_sha256": sha256(selected_path),
        "qualification_historical_report": str(historical_path),
        "qualification_historical_sha256": sha256(historical_path),
        "qualification_case": selected["case"],
        "qualification_ranks": selected["ranks"],
        "qualification_steps": selected["steps"],
    }


def fake_business_evidence(receipt):
    path = Path(receipt["local_report"])
    if not path.is_file():
        raise ValueError("Fake Qwen local report is missing")
    business = json.loads(path.read_text())
    if not (business.get("execution_completed") is True and business.get("passed") is True
            and business.get("returncode") == 0 and business.get("case") == receipt["case"]
            and business.get("rank") == receipt["rank"]):
        raise ValueError("Fake Qwen local report is incomplete or failed")
    if receipt.get("timing_mode") is None:
        if business.get("state_steps") != receipt["expected_steps"]:
            raise ValueError("Fake Qwen state-step summary differs from the submission")
    else:
        if (business.get("timing_mode") != receipt["timing_mode"]
                or business.get("recorded_steps") != receipt["expected_steps"]):
            raise ValueError("Fake Qwen timing summary differs from the submission")
    rank_business = Path(business.get("rank_business", ""))
    if not rank_business.is_file() or sha256(rank_business) != business.get("rank_business_sha256"):
        raise ValueError("Fake Qwen rank business report is missing or changed")
    return {
        "business": str(path),
        "business_sha256": sha256(path),
        "rank_business": str(rank_business),
        "rank_business_sha256": business["rank_business_sha256"],
        "execution_completed": True,
        "passed": True,
    }


def finalize_receipt(report, client, owner_exit_code, reader=inspect):
    """Persist a terminal fake receipt and release it only after all bindings pass."""
    report["freeze_released"] = False
    report.pop("source_release_evidence", None)
    report["source_hashes_unchanged"] = False
    report["owner_exit_code"] = owner_exit_code if type(owner_exit_code) is int else 1
    try:
        if not report.get("name"):
            raise ValueError("Qwen fake owner name was not recorded")
        job, replicas = reader(client, report["name"])
        phase = job.get("status", {}).get("phase")
        report["terminal"] = {"phase": phase, "replicas": replicas,
                               "job_uid": job.get("metadata", {}).get("uid"),
                               **container_evidence(replicas)}
        verify_hashes(report["source_sha256"])
        report["source_hashes_unchanged"] = True
        if report["owner_exit_code"] != 0:
            raise ValueError("Qwen fake owner process returned non-zero")
        terminal = terminal_release_evidence(report, job, replicas, report["owner_exit_code"])
        qualification = qualification_release_evidence(report)
        inputs = fake_input_evidence(report)
        business = fake_business_evidence(report)
        report["qualification_sha256"] = qualification["qualification_sha256"]
        report["source_release_evidence"] = {**terminal, **qualification, **inputs, **business}
        report["source_release_checked_at"] = datetime.now(timezone.utc).isoformat()
        report["freeze_released"] = True
        report.pop("release_error", None)
        return True
    except Exception as error:
        report["owner_exit_code"] = report["owner_exit_code"] if report["owner_exit_code"] != 0 else 1
        report["source_hashes_unchanged"] = False
        report.pop("source_release_evidence", None)
        report.pop("qualification_sha256", None)
        report["release_error"] = {"type": type(error).__name__, "message": str(error)}
        report["freeze_released"] = False
        return False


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
        mounts=list(timing.phase_m_mounts()), envs={},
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
            and native.get("source_hashes_unchanged") is True
            and native.get("source_release_evidence") is not None
            and qualification_owner["freeze_released"] and qualification_owner["owner_exit_code"] == 0
            and qualification_owner["terminal"]["phase"] == "Succeeded"
            and qualification_owner.get("source_hashes_unchanged") is True
            and qualification_owner.get("source_release_evidence") is not None):
        raise ValueError("Native and CPU qualification readers must have succeeded and released")
    timing.require_qualification_release(
        timing.get_case(options.case),
        {"qualification": options.qualification_report, "native_business": options.native_work_report},
        qualification_owner, qualified,
        owner_report_path=qualification_owner["qualification_report"],
        native_business_digest=hashlib.sha256(options.native_work_report.read_bytes()).hexdigest())
    if qualified["native_directory"] != str(native_directory):
        raise ValueError("Complete source-bound native Qwen operand qualification is required")
    native_sources = timing.execution_source_hashes(native["source_sha256"])
    if options.timing_mode is not None:
        readiness = json.loads(options.timing_readiness_report.read_text())
        if not (readiness["passed"] and readiness["execution_completed"]
                and readiness["parallel_replay"]["timed_parallel_replay_boundaries_exact"] == 40
                and readiness["parallel_replay"]["timed_parallel_metadata_records"] == 40
                and readiness["dense_replay"]["passed"]):
            raise ValueError("Qwen timing replay/capture CPU admission is incomplete")
        verify_hashes(timing.execution_source_hashes(readiness["source_sha256"]))
        # Original observer versions remain provenance of the accepted capture.
        # Execution uses the CPU-qualified current observer and immutable target.
        target_source = Path(business["target_source"]).resolve()
        native_sources = {name: digest for name, digest in native_sources.items()
                          if Path(name).is_relative_to(target_source)}
    verify_hashes(native_sources)
    verify_hashes(timing.execution_source_hashes(qualified["source_sha256"]))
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
    sources.update(timing.execution_source_hashes(qualified["source_sha256"]))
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
    sources = timing.execution_source_hashes(sources)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "gpu": 1, "workers": 1,
        "case": options.case, "rank": options.rank, "expected_steps": row["steps"],
        "image": native["image"], "charged_group": "codesign", "command": worker_command,
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        "cpu_per_worker": options.cpu, "mem_gb_per_worker": options.memory_gb,
        "aggregate_committed_gpus_including_this": committed + 1, "resource_jobs": resource_jobs,
        "prerequisite_completion": prerequisite_completion,
        "native_directory": str(native_directory), "target_source": business["target_source"],
        "qualification_directory": str(qualification_directory),
        "native_submission": str(options.native_submission.resolve()),
        "native_work_report": str(options.native_work_report.resolve()),
        "qualification_submission": str(options.qualification_submission.resolve()),
        "qualification_report": str(options.qualification_report.resolve()),
        "local_report": str(options.local_report),
        "native_business_sha256": qualified["native_business_sha256"],
        "qualification_sha256": hashlib.sha256(options.qualification_report.read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": sources, "freeze_released": False, "owner_exit_code": None,
        "source_hashes_unchanged": False,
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
        os.environ["EXP_ID"] = "megatron-target-qwen-strict-fake"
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
        if report.get("name"):
            print("TARGET_QWEN_STRICT_FAKE_TERMINAL", report["name"],
                  report.get("terminal", {}).get("phase"), flush=True)
    if report["owner_exit_code"] != 0 or not report["freeze_released"]:
        raise RuntimeError("Target Qwen fake owner/release failed; inspect receipt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
