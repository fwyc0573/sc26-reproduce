"""Prepare or submit one source-bound full-profile fake training rank."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess

from submit_target_dense_timing_matrix import (
    account_gpus,
    container_evidence,
    excluded_node_templates,
    exclusions_serialized,
    inspect_job,
    require_admission,
    serialize_job,
)
import target_dense_timing_matrix as timing
from capture_target_native import rank_sources
from simulate_trace_step import simulator_source_hashes
from target_timing_cases import IMAGE, worker_recipe


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
CONFIGURATION = TASK / "full_model_target_configuration_20261121recompute.json"
QUALIFICATION = TASK / "target_full_profile_cpu_qualification_20261121recompute.json"
TARGET_IDENTITY = TASK / "target_source.json"
WORKER_ENV_SUBMISSION = TASK / "target_qwen_tp_native_work_submission_20261118r.json"
TARGET = Path("/data/ycfeng/tmp/megatron-target-685fb8b")
MOUNTS = list(timing.phase_m_mounts())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_hashes():
    qualification = json.loads(QUALIFICATION.read_text())
    paths = {Path(path).resolve() for path in qualification["target_source_sha256"]}
    paths.update({
        CONFIGURATION.resolve(), QUALIFICATION.resolve(),
        TARGET_IDENTITY.resolve(),
        WORKER_ENV_SUBMISSION.resolve(),
        Path(__file__).resolve(),
        Path(__file__).with_name("run_target_full_profile_fake.py").resolve(),
        Path(__file__).with_name("simulate_trace_step.py").resolve(),
        Path(__file__).with_name("capture_target_native.py").resolve(),
        Path(__file__).with_name("target_timing_cases.py").resolve(),
        ROOT / "megatron/profiler/core020_capture.py",
        ROOT / "megatron/profiler/cmd.py",
        ROOT / "megatron/profiler/core020_process_groups.py",
        TARGET / "megatron/core/parallel_state.py",
    })
    # Reuse the capture entry's manifest for path-loaded modules such as cp_primitives.
    paths.update(rank_sources(ROOT, TARGET, None))
    paths.update(map(Path, simulator_source_hashes()))
    paths = timing.execution_source_paths(paths)
    return {str(path): sha256(path) for path in sorted(paths)}


def prepare(case, rank, marker, output_directory, submission_report):
    configuration = json.loads(CONFIGURATION.read_text())
    target_identity = json.loads(TARGET_IDENTITY.read_text())
    qualification = json.loads(QUALIFICATION.read_text())
    require(configuration["target_commit"] == "685fb8bd970185e9ac3283fe32a5d6667bf4b268",
            "Full-profile configuration target changed")
    require(target_identity["commit"] == configuration["target_commit"]
            and Path(target_identity["extracted_path"]).resolve() == TARGET.resolve()
            and Path(qualification["target_source"]).resolve() == TARGET.resolve(),
            "Extracted target identity differs from the pinned source manifest")
    require(qualification.get("passed") is True
            and qualification.get("execution_completed") is True,
            "Full-profile CPU qualification is incomplete")
    require(qualification["target_commit"] == configuration["target_commit"]
            and Path(qualification["target_source"]).resolve() == TARGET.resolve()
            and qualification["target_source_sha256"] == configuration["target_source_sha256"],
            "CPU qualification target identity changed")
    require(qualification["configuration_sha256"] == sha256(CONFIGURATION),
            "Full-profile configuration changed after CPU admission")
    require(case in configuration["cases"], "Unknown full-profile case")
    qualified_case = next((row for row in qualification["cases"] if row["case"] == case), None)
    require(qualified_case is not None and qualified_case["all_ranks_passed"]
            and any(row["rank"] == rank for row in qualified_case["ranks"]),
            "Selected case/rank is not covered by the completed CPU qualification")
    qualified_rank = next(row for row in qualified_case["ranks"] if row["rank"] == rank)
    profile = configuration["cases"][case]
    expected = profile["expected"]
    for field in ("world_size", "dp", "tp", "pp", "ep", "layers", "hidden", "experts",
                  "seq", "batch", "microbatches", "recompute_granularity",
                  "recompute_method", "recompute_num_layers"):
        require(qualified_rank[field] == expected[field],
                "CPU qualification differs from configuration for " + field)
    require(rank in expected["ranks"], "Rank is not one of the admitted representatives")
    arguments = profile["target_sample_argv"]
    require(Path(arguments[0]).resolve() == TARGET / "pretrain_gpt.py",
            "Profile training entry differs from the pinned target")
    require("--fake-process-group" in arguments and "--overlap-grad-reduce" in arguments,
            "Profile must retain fake process groups and overlap-grad-reduce")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", marker) is not None, "Invalid run marker")
    output_directory = Path(output_directory).resolve()
    output_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    require(not output_directory.exists(), "Full-profile output already exists")
    submission_report = Path(submission_report).resolve()
    submission_report.relative_to(TASK.resolve())
    require(not submission_report.exists(), "Full-profile submission receipt already exists")

    runner = Path(__file__).with_name("run_target_full_profile_fake.py").resolve()
    command = ["/data/ycfeng/envs/megatron-core020-cu130/bin/python", "-u", str(runner),
               "--configuration", str(CONFIGURATION), "--cpu-qualification", str(QUALIFICATION),
               "--case", case, "--rank", str(rank), "--output-directory", str(output_directory),
               "--submission-report", str(submission_report)]
    prior_environment = json.loads(WORKER_ENV_SUBMISSION.read_text())
    temporary = f"/tmp/megatron-full-profile-{marker}"
    recipe = worker_recipe(prior_environment, temporary, str(output_directory), cpu=8)
    recipe += "export PYTHONPATH=\"${PYTHONPATH}:" + shlex.quote(str(ROOT)) + "\"\n"
    worker_command = ["/bin/bash", "-c", recipe + "exec " + shlex.join(command)]
    hashes = source_hashes()
    require(all(timing.verify_hashes(hashes).values()), "A full-profile source failed identity hashing")
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "marker": marker,
        "case": case,
        "rank": rank,
        "world_size": expected["world_size"],
        "gpu": 1,
        "cpu": 32,
        "mem_gb": 256,
        "workers": 1,
        "image": IMAGE,
        "target_identity": str(TARGET_IDENTITY.resolve()),
        "target_identity_sha256": sha256(TARGET_IDENTITY),
        "worker_business": str(output_directory / "business.json"),
        "submission_report": str(submission_report),
        "charged_group": "codesign",
        "mounts": MOUNTS,
        "command": worker_command,
        "output_directory": str(output_directory),
        "configuration": str(CONFIGURATION.resolve()),
        "configuration_sha256": sha256(CONFIGURATION),
        "qualification": str(QUALIFICATION.resolve()),
        "qualification_sha256": sha256(QUALIFICATION),
        "target_commit": configuration["target_commit"],
        "source_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": hashes,
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        "scope": "single_gpu_fake_capture_stage_replicated_offline_sim_smoke",
        "formal_timing_fidelity": False,
        "freeze_released": False,
    }


def worker_business_evidence(report):
    """Validate the worker's durable business report before releasing the owner."""
    path = Path(report["worker_business"])
    require(path.is_file(), "Full-profile worker business report is missing")
    business = json.loads(path.read_text())
    require(business.get("passed") is True and business.get("execution_completed") is True,
            "Full-profile worker business report is incomplete")
    require(business.get("case") == report["case"] and business.get("rank") == report["rank"],
            "Full-profile worker business report is bound to another case or rank")
    require(business.get("worker_returncode") == 0,
            "Full-profile worker returned a non-zero business status")
    require(business.get("source_hashes_unchanged") is True
            and business.get("source_sha256") == report["source_sha256"],
            "Full-profile worker source release evidence is incomplete")
    return {"business": str(path), "business_sha256": sha256(path),
            "business_passed": True, "execution_completed": True,
            "worker_returncode": 0, "source_hashes_unchanged": True}


def execute(report, dry_run, client, resource_type, job_type, task_type,
            workers_type, spawn, reader=inspect_job):
    config = resource_type(cpu=report["cpu"], gpu=report["gpu"], mem_gb=report["mem_gb"],
        replica=1, image=report["image"], positive_tags=["H800"], extra_requirements=[],
        custom_resources=[], mounts=report["mounts"], envs={}, command="{COMMAND}",
        pull_code=False, preemptible=False, task_specs={"default": {"is_critical": True}})
    audit = account_gpus(client, TASK, requested=report["gpu"], reader=reader, limit=None)
    with excluded_node_templates(task_type, audit["excluded_nodes"]):
        serialized = serialize_job(job_type, config, report["command"])
    payload = serialized["spec"]["taskSpecs"]["default"]
    affinity = payload["template"]["spec"].get("affinity", {})
    require(exclusions_serialized(affinity, audit["excluded_nodes"]),
            "Active task GPU nodes are not excluded")
    resources = payload["template"]["spec"]["containers"][0]["resources"]
    require(payload["replicas"] == 1 and "H800" in payload.get("positiveTags", []),
            "Full-profile resource geometry changed")
    require(all(float(row.get("nvidia.com/gpu", 0)) == 1 for row in resources.values()),
            "Full-profile worker must request one H800")
    if dry_run:
        return {"dry_run": True, "job_created": False, "gpu_admission": audit,
                "resource_template": payload, "source_bound": True,
                "configuration_sha256": report["configuration_sha256"],
                "qualification_sha256": report["qualification_sha256"],
                "submission_report": report["submission_report"],
                "worker_submission_report_argument": report["submission_report"]}
    require_admission(audit)
    require(os.environ.get("STEPMIND_BACKEND") == "rjob",
            "Use the personal StepMind Python RJobBackend")
    receipt_path = Path(report["submission_report"])
    require(receipt_path.is_relative_to(TASK.resolve()) and not receipt_path.exists(),
            "Submission receipt path is outside the task or already exists")
    report["freeze_released"] = False
    report.pop("source_release_evidence", None)
    report.pop("source_release_checked_at", None)
    report.pop("release_error", None)
    timing.write_json(receipt_path, report, exclusive=True)
    previous_wait = workers_type.wait

    def record_name(workers):
        report["name"] = workers.rjob.meta.name
        timing.write_json(receipt_path, report)
        return previous_wait(workers)

    workers_type.wait = record_name
    previous_cwd = Path.cwd()
    previous_exp = os.environ.get("EXP_ID")
    owner_exit = 0
    try:
        os.chdir("/data/ycfeng")
        os.environ["EXP_ID"] = "target-full-profile-fake"
        with excluded_node_templates(task_type, audit["excluded_nodes"]):
            result = spawn(config, command=shlex.join(report["command"]),
                           charged_group="codesign", use_image=True,
                           code_mount_point="/data/ycfeng")
        if isinstance(result, int):
            owner_exit = result
    except BaseException:
        owner_exit = 1
        raise
    finally:
        workers_type.wait = previous_wait
        os.chdir(previous_cwd)
        if previous_exp is None:
            os.environ.pop("EXP_ID", None)
        else:
            os.environ["EXP_ID"] = previous_exp
        report["owner_exit_code"] = owner_exit
        report["source_hashes_unchanged"] = all(timing.verify_hashes(report["source_sha256"]).values())
        report["freeze_released"] = False
        report.pop("source_release_evidence", None)
        report.pop("source_release_checked_at", None)
        if report.get("name"):
            try:
                job, replicas = reader(client, report["name"], replicas=True)
                phase = job["status"]["phase"]
                report["terminal"] = {"phase": phase, "replicas": replicas,
                                       **container_evidence(replicas)}
                require(owner_exit == 0 and phase == "Succeeded",
                        "Full-profile owner did not complete successfully")
                require(report["source_hashes_unchanged"]
                        and report["terminal"].get("replica_exit_codes") == [0]
                        and report["terminal"].get("restart_counts") == [0],
                        "Full-profile owner terminal evidence is incomplete")
                live_spec = json.dumps(job["spec"])
                require(report["image"] in live_spec and report["expected_nfs"] in live_spec
                        and "/mnt/codesign-exp" in live_spec,
                        "Full-profile owner image, source mount or cloud mount differs")
                business = worker_business_evidence(report)
                report["source_release_evidence"] = {
                    "name": report["name"],
                    "uid": job.get("metadata", {}).get("uid"),
                    "live_phase": phase,
                    "owner_exit_code": owner_exit,
                    "source_mount_verified": True,
                    "image_verified": True,
                    **business,
                }
                report["source_release_checked_at"] = datetime.now(timezone.utc).isoformat()
                report["freeze_released"] = True
            except Exception as error:
                report["release_error"] = {"type": type(error).__name__, "message": str(error)}
        elif not report.get("release_error"):
            report["release_error"] = {"type": "RuntimeError", "message": "Full-profile owner name was not recorded"}
        timing.write_json(receipt_path, report)
    require(owner_exit == 0 and report.get("freeze_released")
            and report.get("terminal", {}).get("phase") == "Succeeded"
            and report["terminal"].get("replica_exit_codes") == [0]
            and report["terminal"].get("restart_counts") == [0],
            "Full-profile worker failed, container outcome was unsuccessful, or source release is unverified")
    return {"job_created": True, "name": report["name"], "receipt": str(receipt_path),
            "terminal": report["terminal"]["phase"], "freeze_released": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("gpt175b", "qwen3_a30b"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    report = prepare(options.case, options.rank, options.marker,
                     options.output_directory, options.submission_report)
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    client = get_rjob_client()
    result = execute(report, options.dry_run, client, ResourceConfig, RJob, Task,
                     RJobWorkers, spawn_tasks)
    print(json.dumps(result, indent=2))
    return 2 if result.get("gpu_admission", {}).get("blockers") else 0


if __name__ == "__main__":
    raise SystemExit(main())
