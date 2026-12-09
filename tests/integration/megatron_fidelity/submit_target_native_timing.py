"""Source-bound native off/NVTX timing with shared receipt accounting and isolation."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import socket

from release_target_dense_timing_matrix import verify_release
import target_timing_admission as resource_admission
from target_timing_admission import (
    admission_lock, repository, reserve_staged_budget, require_staged_budget,
    verify_staged_config, verify_staged_serialized_resources,
)
from submit_target_dense_timing_matrix import (
    account_gpus, container_evidence, excluded_node_templates, exclusions_serialized,
    inspect_job, require_admission, serialize_job,
)
import target_dense_timing_matrix as timing
from target_timing_cases import CASES, IMAGE, get_case, socket_path, training_arguments, worker_recipe


MOUNTS = list(timing.phase_m_mounts())


def native_commands(case, business, cloud):
    case = get_case(case)
    arguments = training_arguments(case, business)
    return [native_command(case, arguments, cloud, mode, repetition)
            for mode in ("off", "nvtx") for repetition in range(3)]


def native_command(case, arguments, cloud, mode, repetition, *, entry=None, extra=(), warmup=5):
    if entry is None:
        entry = Path(__file__).with_name("capture_target_native_timing.py")
        if case.attention_deterministic:
            extra = ["--case", case.name, *extra]
    tag = f"repetition{repetition}_{mode}"
    directory = Path(cloud) / (tag + "_samples")
    command = [timing.PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(case.world),
        str(entry), *extra,
        *( ["--record-overlap-events"] if case.overlap_grad_reduce else [] ),
        *(["--deterministic-backward"] if case.deterministic_backward else []),
        "--target-source", str(timing.TARGET),
        "--output-directory", str(directory), "--warmup-steps", str(warmup), "--timing-mode", mode, *arguments]
    profile = Path(cloud) / (tag + ".nsys-rep") if mode == "nvtx" else None
    if profile:
        command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--output=" + str(Path(cloud) / tag), *command]
    return {"case": case.name, "mode": mode, "repetition": repetition, "tag": tag,
        "world_size": case.world, "directory": str(directory), "command": command,
        "profile": str(profile) if profile else None}


def prepare_plan(case, marker, task=None, *, prerequisite_records=None):
    case = get_case(case)
    task = Path(task or timing.TASK)
    timing.require(timing.re.fullmatch(r"[A-Za-z0-9_-]+", marker), "Invalid native marker")
    if case.dense_te:
        timing.require(marker == case.native_timing_marker, "Native timing requires its registry marker")
    records = task if prerequisite_records is None else Path(prerequisite_records).resolve(strict=True)
    paths = timing.source_paths(case, records)
    evidence = timing.prerequisites(paths, case, records)
    files = timing.operand_evidence(case, records)
    business = json.loads(files["native_business"].read_text())
    prior = json.loads(files["native_submission"].read_text())
    cloud = timing.CLOUD / f"{case.prefix}_native_timing_{marker}"
    paths.extend(timing.task_module_sources([
        Path(__file__),
        Path(__file__).with_name("run_target_native_timing.py"),
        Path(__file__).with_name("capture_target_native_timing.py"),
    ]))
    paths = sorted(timing.execution_source_paths(paths))
    timing.verify_readable(paths)
    plan = {"case": case.name, "marker": marker, "image": IMAGE, "gpu": case.world,
        "cpu": 8 * case.world, "memory_gb": 256, "mounts": MOUNTS, "cloud_directory": str(cloud),
        "protocol": {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3},
        "resource_stage": "native_timing", "resource_allocation_id": "whole",
        "commands": native_commands(case, business, cloud), "configuration_matching": evidence,
        "prerequisite_records": str(records),
        "source_sha256": {str(path): timing.sha256(path) for path in paths},
        "plan_path": str(task / f"{case.prefix}_native_timing_plan_{marker}.json"),
        "receipt_path": str(task / f"{case.prefix}_native_timing_submission_{marker}.json"),
        "local_report": str(task / f"{case.prefix}_native_timing_business_{marker}.json"),
        "verified_path": str(task / f"{case.prefix}_native_timing_verified_{marker}.json"),
        "recipe": worker_recipe(prior, f"/tmp/q6-n{case.tp}", cloud, 8, case=case),
        "routing_observability": {
            "fake": "exact per-step native MoE snapshot references and original parallel operand checks",
            "native": "configuration, step/rank labels and enclosing aten/NVTX launch ranges; no per-step routing tensors/counts are captured without the work audit",
            "exact_native_timing_routes_available": False}}
    if case.overlap_grad_reduce:
        del plan["routing_observability"]
        temporary = "/tmp/b3-dense-native"
        plan["recipe"] = worker_recipe(prior, temporary, cloud, 8, case=case)
        plan["bucket_event_observability"] = {
            "source": "native DDP grad_data bucket layout",
            "timing_domain": "actual",
            "records_per_rank_step": {str(rank): len(evidence["bucket_layouts"][str(rank)])
                for rank in range(case.world)},
            "capture_flag": "--record-overlap-events"}
    else:
        if case.family == "dense":
            del plan["routing_observability"]
        temporary = f"/tmp/q6-n{case.tp}"
    timing.require(len(socket_path(temporary + "/00").encode()) <= 107, "Native AF_UNIX path too long")
    for key in ("plan_path", "receipt_path", "local_report", "verified_path"):
        timing.require(not Path(plan[key]).exists(), "Native marker already exists: " + plan[key])
    return plan


def release_native(client, receipt, owner_exit_code, reader=inspect_job):
    receipt["freeze_released"] = False
    receipt.pop("source_release_evidence", None)
    receipt.pop("source_release_checked_at", None)
    receipt.pop("release_error", None)
    evidence = verify_release(client, receipt, owner_exit_code, reader)
    job, _ = reader(client, receipt["name"], replicas=True)
    payload = job["spec"]["taskSpecs"]["default"]
    resources = payload["template"]["spec"]["containers"][0]["resources"]
    timing.require(payload["replicas"] == 1 and all(float(values.get("nvidia.com/gpu", 0)) == receipt["gpu"]
        for values in resources.values()), "Native release GPU allocation changed")
    timing.require("/mnt/codesign-exp" in json.dumps(job["spec"]), "Native cloud mount absent")
    if owner_exit_code == 0:
        business = json.loads(Path(receipt["local_report"]).read_text())
        case = get_case(receipt["case"])
        timing.require(business["execution_completed"] and business["source_hashes_unchanged"] and len(business["commands"]) == 6
            and all(row["returncode"] == 0 and row["results"]["qualified_work"] for row in business["commands"]),
            "Native release needs six complete work-qualified windows")
        if case.dense_te:
            timing.require(business.get('case') == case.name and all(row.get('case') == case.name
                           for row in business['commands']), 'Foreign native timing release')
        if case.overlap_grad_reduce:
            layouts = receipt["configuration_matching"]["bucket_layouts"]
            timing.require(set(layouts) == {str(rank) for rank in range(case.world)}
                and all(layouts[str(rank)] for rank in range(case.world)),
                "Native overlap release lacks the frozen all-rank bucket layouts")
            expected_events = sum(15 * len(layouts[str(rank)]) for rank in range(case.world))
            timing.require(all(row.get("ddp_grad_comm_timing_domain") == "actual"
                and row.get("ddp_grad_comm_event_count") == expected_events for row in business["commands"]),
                "Native overlap release needs exact actual-domain DDP bucket events in all six windows")
        verified = {"passed": True, "business_sha256": timing.sha256(receipt["local_report"]),
            "release_evidence": evidence, "step_rule": "maximum corresponding rank completion"}
        if Path(receipt["verified_path"]).exists():
            existing = json.loads(Path(receipt["verified_path"]).read_text())
            timing.require(existing["passed"] and existing["business_sha256"] == verified["business_sha256"],
                "Existing native verification differs from current business")
        else:
            timing.write_json(receipt["verified_path"], verified, exclusive=True)
    if owner_exit_code == 0:
        receipt.update(freeze_released=True, owner_exit_code=owner_exit_code, source_release_evidence=evidence,
            source_release_checked_at=datetime.now(timezone.utc).isoformat())
    return evidence


def execute(plan, dry_run, resource_type, job_type, task_type, workers_type, spawn, client, reader=inspect_job,
            *, worker_entry="run_target_native_timing.py", release=release_native, staged_authorization=None):
    timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Native timing sources changed")
    timing.verify_readable(plan["source_sha256"])
    authorization = None if dry_run else require_staged_budget(
        plan, plan["resource_stage"], plan["resource_allocation_id"], 0, Path(plan["receipt_path"]).parent)
    if staged_authorization is not None:
        timing.require(staged_authorization["approval_sha256"] == authorization["approval_sha256"],
                       "Staged resource approval changed before executor entry")
    command = ["/bin/bash", "-c", plan["recipe"] + "exec " + shlex.join([
        timing.PYTHON, "-u", str(Path(__file__).with_name(worker_entry)), "--plan", plan["plan_path"]])]
    config = resource_type(cpu=plan["cpu"], gpu=plan["gpu"], mem_gb=plan["memory_gb"], replica=1,
        image=plan["image"], positive_tags=["H800"], extra_requirements=[], custom_resources=[],
        mounts=list(plan["mounts"]), envs={}, command="{COMMAND}", pull_code=False, preemptible=False,
        task_specs={"default": {"is_critical": True}})
    if authorization is not None:
        verify_staged_config(config, authorization)
    lock, directories = repository() if not dry_run else (None, [])
    context = admission_lock(lock) if not dry_run else nullcontext()
    with context:
        audit = account_gpus(client, Path(plan["receipt_path"]).parent, requested=plan["gpu"], reader=reader,
                             limit=resource_admission.task_gpu_limit(plan["case"]))
        with excluded_node_templates(task_type, audit["excluded_nodes"]):
            for task_name, task_config in config:
                timing.require(task_name == "default", "Native timing requires the default task")
                serialized = serialize_job(job_type, task_config, command)
                if authorization is not None:
                    verify_staged_config(task_config, authorization)
        payload = serialized["spec"]["taskSpecs"]["default"]
        affinity = payload["template"]["spec"].get("affinity", {})
        timing.require(exclusions_serialized(affinity, audit["excluded_nodes"]), "Native serialized exclusions missing")
        timing.require(payload["replicas"] == 1 and "H800" in payload.get("positiveTags", []), "Native resources/tags changed")
        resources = payload["template"]["spec"]["containers"][0]["resources"]
        timing.require(all(float(values.get("nvidia.com/gpu", 0)) == plan["gpu"] for values in resources.values()),
            "Native serialized GPU count changed")
        if dry_run:
            return {"dry_run": True, "job_created": False, "plan": plan, "serialized_task": payload,
                "command": command, "gpu_admission": audit}
        require_admission(audit)
        verify_staged_serialized_resources(payload, authorization)
        staged_reservation = reserve_staged_budget(plan, plan["resource_stage"], plan["resource_allocation_id"], 0,
                                                    directories, Path(plan["receipt_path"]).parent,
                                                    client=client, reader=reader)
        timing.write_json(plan["plan_path"], plan, exclusive=True)
        receipt = dict(plan, created_at=datetime.now(timezone.utc).isoformat(), command=command,
            matrix=plan["plan_path"], matrix_sha256=timing.sha256(plan["plan_path"]), gpu_admission=audit,
            staged_budget_reservation=staged_reservation, excluded_nodes=audit["excluded_nodes"], workers=1,
            expected_nfs=f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng", freeze_released=False,
            gpu=plan["gpu"], reservation=True)
        timing.write_json(plan["receipt_path"], receipt, exclusive=True)
    original_wait = workers_type.wait

    def wait(workers):
        return resource_admission.wait_with_staged_budget(workers, original_wait, plan["receipt_path"], receipt,
                                                           staged_reservation, client, reader)

    workers_type.wait = wait
    previous_cwd, previous_exp = Path.cwd(), os.environ.get("EXP_ID")
    owner_exit_code = 0
    try:
        os.chdir("/data/ycfeng")
        os.environ["EXP_ID"] = "target-native-timing"
        with excluded_node_templates(task_type, audit["excluded_nodes"]):
            result = spawn(config, command=shlex.join(command), charged_group="codesign", use_image=True, code_mount_point="/data/ycfeng")
        if isinstance(result, int):
            owner_exit_code = result
    except BaseException:
        owner_exit_code = 1
        raise
    finally:
        workers_type.wait = original_wait
        os.chdir(previous_cwd)
        if previous_exp is None:
            os.environ.pop("EXP_ID", None)
        else:
            os.environ["EXP_ID"] = previous_exp
        receipt["owner_exit_code"] = owner_exit_code
        receipt["source_hashes_unchanged"] = all(timing.verify_hashes(receipt["source_sha256"]).values())
        receipt["freeze_released"] = False
        receipt.pop("source_release_evidence", None)
        receipt.pop("source_release_checked_at", None)
        if "name" in receipt:
            try:
                job, replicas = reader(client, receipt["name"], replicas=True)
                phase = job["status"]["phase"]
                if phase in timing.TERMINAL_PHASES:
                    receipt["terminal"] = {"phase": phase, "replicas": replicas, **container_evidence(replicas)}
                release(client, receipt, owner_exit_code, reader)
            except Exception as failure:
                receipt["release_error"] = {"type": type(failure).__name__, "message": str(failure)}
        elif not receipt.get("release_error"):
            receipt["release_error"] = {"type": "RuntimeError", "message": "Native owner name was not recorded"}
        timing.write_json(plan["receipt_path"], receipt)
    timing.require(owner_exit_code == 0 and receipt["freeze_released"], "Native owner/release failed; inspect receipt")
    return {"job_created": True, "receipt": plan["receipt_path"], "name": receipt["name"], "freeze_released": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--prerequisite-records", type=Path,
                        help="Read immutable operand records from their original task directory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--release-owner-exit-code", type=int)
    options = parser.parse_args()
    if options.release_owner_exit_code is not None:
        timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
        from steptron.utils.stepmind import get_rjob_client
        case = get_case(options.case)
        path = timing.TASK / f"{case.prefix}_native_timing_submission_{options.marker}.json"
        receipt = json.loads(path.read_text())
        try:
            result = release_native(get_rjob_client(), receipt, options.release_owner_exit_code)
        except Exception as error:
            receipt["freeze_released"] = False
            receipt.pop("source_release_evidence", None)
            receipt.pop("source_release_checked_at", None)
            receipt["release_error"] = {"type": type(error).__name__, "message": str(error)}
            timing.write_json(path, receipt)
            raise
        timing.write_json(path, receipt)
    else:
        plan = prepare_plan(options.case, options.marker, prerequisite_records=options.prerequisite_records)
        authorization = None if options.dry_run else require_staged_budget(
            plan, plan["resource_stage"], plan["resource_allocation_id"], 0, timing.TASK)
        timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
        from brainpp.rjob.struct import Task
        from steptron.exp.base_exp import ResourceConfig
        from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
        from steptron.utils.stepmind_control import RJobWorkers
        result = execute(plan, options.dry_run, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks,
                         get_rjob_client(), staged_authorization=authorization)
    print(json.dumps(result, indent=2))
    return 2 if result.get("gpu_admission", {}).get("blockers") else 0


if __name__ == "__main__":
    raise SystemExit(main())
