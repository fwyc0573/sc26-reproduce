"""Prepare or submit one isolated, source-frozen H800 Dense timing unit."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

import target_dense_timing_matrix as timing
import target_timing_admission as resource_admission
from target_timing_admission import (
    admission_lock, audit_jobs, repository, reserve_staged_budget, require_staged_budget,
    verify_staged_config, verify_staged_serialized_resources,
)
from target_timing_release import MatrixRelease, attempt_rows, utc
from target_timing_cases import socket_path, worker_recipe


def inspect_job(client, name, replicas=False):
    job = client.api.get_namespaced_custom_object(
        group=client.group, version=client.version, namespace=client.namespace,
        plural=client.plural, name=name, _request_timeout=15)
    timing.require(job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] == "i-fengyicheng",
                   "Timing requires the approved personal job owner")
    rows = []
    if replicas:
        for group in client.get_rjob_infos(name).values():
            for member in group:
                replica = client.api.get_namespaced_custom_object(group=client.group, version=client.version,
                    namespace=client.namespace, plural="replicas", name=member["name"], _request_timeout=15)
                meta = replica["metadata"]
                timing.require(any(owner["uid"] == job["metadata"]["uid"] and owner["name"] == name
                                   for owner in meta["ownerReferences"]), "Replica belongs to another owner")
                rows.append({"name": meta["name"], "uid": meta["uid"], "status": replica["status"]})
    return job, rows


def worktree_roots():
    listing = subprocess.check_output(['git', '-C', str(timing.ROOT), 'worktree', 'list', '--porcelain'])
    return [Path(os.fsdecode(field.removeprefix(b'worktree '))) for field in listing.splitlines()
            if field.startswith(b'worktree ')]


def receipt_roots(task):
    task = Path(task).resolve()
    if task.is_relative_to(timing.ROOT):
        relative = task.relative_to(timing.ROOT)
        roots = worktree_roots()
    else:
        # A frozen executor can publish to the budget owner's task in a sibling checkout.
        if task.name != timing.TASK.name:
            return [task]
        relative = timing.TASK.relative_to(timing.ROOT)
        roots = worktree_roots()
        if task not in {root / relative for root in roots}:
            return [task]
    return [root / relative for root in roots if (root / relative).is_dir()]


def account_gpus(client, task, requested=1, reader=inspect_job, *, limit=resource_admission.TASK_GPU_LIMIT):
    jobs, blockers, ignored = {}, [], []
    for path in sorted(path for root in receipt_roots(task) for path in root.glob("*.json")):
        text = path.read_text()
        try:
            receipt = json.loads(text)
        except ValueError:
            if '"name"' in text and '"gpu"' in text:
                blockers.append(f"Malformed possible GPU receipt: {path.name}")
            else:
                ignored.append(path.name)
            continue
        if not isinstance(receipt, dict) or "gpu" not in receipt:
            continue
        if not receipt.get("name"):
            if receipt.get("reservation") is True and receipt["gpu"] != 0:
                blockers.append(f"Outstanding unbound GPU reservation: {path}")
            continue
        gpu, name = receipt["gpu"], receipt["name"]
        if type(gpu) is not int or gpu < 0 or not isinstance(name, str):
            if resource_admission.is_cuda_sample_report(path, receipt):
                continue
            blockers.append(f"Invalid GPU allocation/job name: {path.name}")
            continue
        terminal = receipt.get("terminal") or {}
        if isinstance(terminal, dict) and terminal.get("phase") in timing.TERMINAL_PHASES:
            continue
        if gpu == 0:
            continue
        if name in jobs:
            if jobs[name]["gpu"] != gpu:
                blockers.append(f"Conflicting GPU allocations: {name}")
            jobs[name]["receipts"].append(str(path))
            continue
        entry = {"gpu": gpu, "receipts": [str(path)]}
        jobs[name] = entry
        try:
            job, _ = reader(client, name)
            phase = job["status"]["phase"]
            entry["phase"] = phase
            if phase in timing.TERMINAL_PHASES:
                entry["active"] = False
                continue
            timing.require(phase in timing.LIVE_PHASES, f"Unknown live phase {phase}")
            entry["active"] = True
            job, replicas = reader(client, name, replicas=True)
            current_phase = job["status"]["phase"]
            if current_phase in timing.TERMINAL_PHASES:
                entry.update(active=False, phase=current_phase)
                continue
            timing.require(current_phase in timing.LIVE_PHASES, f"Unknown live phase {current_phase}")
            entry["phase"] = current_phase
            entry["nodes"] = sorted({row["status"]["nodeName"] for row in replicas
                                     if row["status"].get("nodeName")})
            if not replicas or any(not row["status"].get("nodeName") for row in replicas):
                blockers.append(f"Non-terminal task GPU job is unbound: {name} ({current_phase})")
        except Exception as error:
            if getattr(error, "status", None) == 404:
                entry.update(active=False, absent=True, phase="absent", nodes=[], query_status=404)
                continue
            entry["query_error"] = {"type": type(error).__name__, "status": getattr(error, "status", None)}
            blockers.append(f"Cannot establish live phase/nodes: {name} ({type(error).__name__}, status={getattr(error, 'status', None)})")
    active = sum(entry["gpu"] for entry in jobs.values() if entry.get("active"))
    excluded = sorted({node for entry in jobs.values() if entry.get("active")
                       for node in entry.get("nodes", [])})
    if limit is not None and active + requested > limit:
        blockers.append(f"Task ceiling exceeded: {active} active + {requested} requested > {limit}")
    unknown = any("query_error" in entry for entry in jobs.values()) or any(
        error.startswith(("Malformed", "Invalid", "Conflicting", "Outstanding")) for error in blockers)
    return {"known_active_task_gpu": active, "requested_gpu": requested,
            "aggregate_task_gpu": None if unknown else active + requested,
            "gpu_limit": limit, "resource_jobs": jobs, "excluded_nodes": excluded,
            "absent_jobs": sorted(name for name, entry in jobs.items() if entry.get("absent")),
            "blockers": blockers, "ignored_malformed_nonreceipt_json": ignored}


def require_admission(audit):
    timing.require(not audit["blockers"], "; ".join(audit["blockers"]))


def worker_command(release, rank, unit, attempt):
    plan = release.plan
    directory, rows = attempt_rows(plan, rank, unit, attempt)
    prior = json.loads(release.case.evidence(timing.TASK)["native_submission"].read_text())
    runtime = plan["policy"]["runtime"]
    timing.require(prior["image"] == runtime["image"], "Unqualified image")
    temporary = f"/workspace/tmp/r{release.sha[:10]}-{rank}-{unit}-{attempt}"
    timing.require(len(socket_path(temporary + "/00").encode()) <= 107, "Worker AF_UNIX socket path too long")
    recipe = worker_recipe(prior, temporary, directory, cpu=runtime["cpu"], case=release.case)
    recipe += f"export REPLAY_IMAGE={shlex.quote(runtime['image'])}\n"
    recipe += "exec " + shlex.join([runtime["interpreter"], "-B", "-u", str(Path(__file__).with_name("run_target_dense_timing_matrix.py")),
        "--matrix", str(release.path), "--matrix-sha256", release.sha, "--rank", str(rank), "--unit", unit, "--attempt", str(attempt)])
    return ["/bin/bash", "-c", recipe]


def container_evidence(replicas):
    containers = [container for row in replicas for container in row["status"].get("containerStatuses", [])]
    return {"replica_exit_codes": [container.get("state", {}).get("terminated", {}).get("exitCode")
                                   for container in containers],
            "restart_counts": [container.get("restartCount") for container in containers]}


def serialize_job(job_type, config, command):
    job = job_type("target-dense-timing-matrix", "codesign", cfg=config, exp_id="target-dense-timing-matrix")
    job.add(shlex.join(command), task_name="default", cfg=config, charged_group="codesign")
    return job.job.to_k8s_template(namespace="shai-core")


@contextmanager
def excluded_node_templates(task_type, excluded_nodes):
    if not excluded_nodes:
        yield
        return
    original_template = task_type.to_k8s_template

    def template(task, *args, **kwargs):
        result = original_template(task, *args, **kwargs)
        affinity = result["template"]["spec"].setdefault("affinity", {}).setdefault("nodeAffinity", {})
        required = affinity.setdefault("requiredDuringSchedulingIgnoredDuringExecution", {"nodeSelectorTerms": [{}]})
        for term in required["nodeSelectorTerms"]:
            term.setdefault("matchFields", []).extend(
                {"key": "metadata.name", "operator": "NotIn", "values": [node]} for node in excluded_nodes)
        return result

    task_type.to_k8s_template = template
    try:
        yield
    finally:
        task_type.to_k8s_template = original_template


def exclusions_serialized(affinity, excluded_nodes):
    if not excluded_nodes:
        return True
    terms = affinity.get("nodeAffinity", {}).get("requiredDuringSchedulingIgnoredDuringExecution", {}).get("nodeSelectorTerms", [])
    names = [[field for field in term.get("matchFields", []) if field.get("key") == "metadata.name"] for term in terms]
    return bool(terms) and all(
        all(len(field.get("values", [])) == 1 for field in fields)
        and {field["values"][0] for field in fields if field.get("operator") == "NotIn"} >= set(excluded_nodes)
        for fields in names)


def serialized_checks(payload, plan, excluded, blockers):
    affinity = payload['template']['spec'].get('affinity', {})
    check = {'mechanism': 'metadata.name NotIn per excluded node in every required nodeSelectorTerm',
             'excluded_nodes_enforced': exclusions_serialized(affinity, excluded),
             'h800_required': 'H800' in (payload.get('positiveTags') or [])}
    if not check['excluded_nodes_enforced']:
        blockers.append('Actual serialized job does not enforce every excluded task node')
    if not check['h800_required']:
        blockers.append('Actual serialized job does not require the H800 positive tag')
    try:
        verify_task(payload, plan, excluded)
    except ValueError as error:
        blockers.append(str(error))
    return {'affinity': affinity, 'node_exclusion_check': check, 'serialized_task': payload,
            'serialized_resources': payload['template']['spec']['containers'][0]['resources'],
            'positive_tags': payload.get('positiveTags'), 'replicas': payload['replicas']}


def memory_bytes(quantity):
    if not isinstance(quantity, str):
        return None
    for suffix, factor in (("Ki", 1024), ("Mi", 1024**2), ("Gi", 1024**3), ("Ti", 1024**4)):
        if quantity.endswith(suffix) and quantity[:-len(suffix)].isdigit():
            return int(quantity[:-len(suffix)]) * factor
    return int(quantity) if quantity.isdigit() else None


def verify_task(payload, plan, excluded):
    resources = plan["resources"]
    container, = payload["template"]["spec"]["containers"]
    limits = container["resources"]["limits"]
    timing.require(payload["replicas"] == resources["replicas"] and int(limits["cpu"]) == resources["cpu"]
                   and int(limits["nvidia.com/gpu"]) == resources["gpu"]
                   and memory_bytes(limits["memory"]) == resources["memory_mi"] * 1024 * 1024
                   and container["image"] == plan["policy"]["runtime"]["image"], "Serialized unit allocation differs")
    timing.require(exclusions_serialized(payload["template"]["spec"].get("affinity", {}), excluded)
                   and payload.get("positiveTags") == resources["positive_tags"], "Missing serialized node exclusions or H800 tag")


def preview(release, rank, unit, attempt, audit):
    key = f"rank{rank}/{unit}"
    _, rows = attempt_rows(release.plan, rank, unit, attempt)
    return {**release.identity(rank, unit, attempt), "job_created": False,
            "resources": release.plan["resources"], "gpu_admission": audit,
            "source_count": len(release.plan["source_sha256"]), "command": worker_command(release, rank, unit, attempt),
            "worker_commands": [row["command"] for row in rows], "minutes": release.plan["units"][key]["minutes"],
            "limit_minutes": timing.elapsed_limit(release.plan["policy"]), "dependency": release.plan["units"][key]["dependency"]}


def reserve(release, key, client, reader, lock, directories, serialize, staged_authorization=None):
    path = release.file("submission", *key)
    with admission_lock(lock):
        timing.require(not path.exists() and not release.file("unit", *key[:2]).exists(), "Unit or attempt already claimed")
        loss = release.attempt(*key)
        dependency = release.dependency(*key[:2])
        audit = audit_jobs(client, directories, release.plan["policy"]["aggregate_gpu_limit"], reader)
        require_admission(audit)
        command = worker_command(release, *key)
        payload = serialize(command, audit['excluded_nodes'])
        checks = serialized_checks(payload, release.plan, audit['excluded_nodes'], audit['blockers'])
        require_admission(audit)
        allocation_id = f"rank{key[0]}/{key[1]}"
        staged_reservation = reserve_staged_budget(release.plan, "replay_unit", allocation_id, key[2],
                                                   directories, release.path.parent, client=client, reader=reader)
        if staged_authorization is not None:
            timing.require(staged_authorization["approval_sha256"] == staged_reservation["approval_sha256"],
                           "Staged resource approval changed before reservation")
        verify_staged_serialized_resources(payload, staged_reservation)
        report = {**release.identity(*key), "created_at": utc(), "gpu": 1, "reservation": True,
                  "matrix": str(release.path), "source_sha256": release.plan["source_sha256"],
                  "loss": loss, "dependency": dependency, "image": release.plan["policy"]["runtime"]["image"],
                  "gpu_admission": audit, "staged_budget_reservation": staged_reservation,
                  "excluded_nodes": audit["excluded_nodes"], "command": command, **checks,
                  "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng"}
        timing.write_json(path, report, exclusive=True)
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-sha256", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Show the audited serialized job on RJob; otherwise project the plan offline")
    args = parser.parse_args()
    release = MatrixRelease(args.matrix, args.matrix_sha256)
    plan = release.plan
    key = (args.rank, args.unit, args.attempt)
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Prepared matrix sources changed")
    if args.dry_run and os.environ.get("STEPMIND_BACKEND") != "rjob":
        audit = {"basis": "offline empty inventory; live admission required", "excluded_nodes": [], "aggregate_task_gpu": 1}
        print(json.dumps(preview(release, *key, audit), indent=2))
        return 0
    timing.require(args.dry_run or release.path == timing.TASK / f"{release.case.prefix}_timing_plan_{release.marker}.json",
                   "Live submissions require canonical task plan")
    timing.verify_readable([release.path, *plan["source_sha256"]])
    allocation_id = f"rank{args.rank}/{args.unit}"
    staged_authorization = require_staged_budget(plan, "replay_unit", allocation_id, args.attempt,
                                                  release.path.parent)
    timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use the real StepMind RJob environment")
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers

    client = get_rjob_client()
    resources = plan["resources"]
    config = ResourceConfig(cpu=resources["cpu"], gpu=resources["gpu"], mem_gb=resources["memory_mi"]//1000,
        replica=resources["replicas"], image=plan["policy"]["runtime"]["image"], positive_tags=resources["positive_tags"],
        extra_requirements=[], custom_resources=[], mounts=resources["mounts"],
        envs={}, command="{COMMAND}", pull_code=False, preemptible=False, task_specs={"default": {"is_critical": True}})
    verify_staged_config(config, staged_authorization)

    def serialize(command, excluded):
        with excluded_node_templates(Task, excluded):
            payload = serialize_job(RJob, config, command)["spec"]["taskSpecs"]["default"]
        return payload

    lock, directories = repository()
    if args.dry_run:
        with admission_lock(lock):
            audit = audit_jobs(client, directories, plan['policy']['aggregate_gpu_limit'], inspect_job)
            projection = preview(release, *key, audit)
            payload = serialize(projection['command'], audit['excluded_nodes'])
            checks = serialized_checks(payload, plan, audit['excluded_nodes'], audit['blockers'])
            verify_staged_serialized_resources(payload, staged_authorization)
        print(json.dumps({**projection, **checks, 'dry_run': True, 'excluded_nodes': audit['excluded_nodes'],
                          'absent_jobs': audit['absent_jobs'], 'gpu_admission': audit}, indent=2), flush=True)
        return 2 if audit['blockers'] else 0
    path, report = reserve(release, key, client, inspect_job, lock, directories, serialize, staged_authorization)
    previous_wait = RJobWorkers.wait

    def await_replica(workers, name):
        while True:
            job, replicas = inspect_job(client, name, replicas=True)
            timing.require(job["metadata"]["uid"] == report["uid"], "Owner UID changed")
            if replicas:
                replica, = replicas
                report.update(replica=replica["name"], replica_uid=replica["uid"])
                timing.write_json(path, report)
                break
            timing.require(job["status"]["phase"] in timing.LIVE_PHASES, "Owner terminated without replica")
            time.sleep(2)
        print("TIMING_UNIT_SUBMITTED", key, name, flush=True)

    def wait(workers):
        return resource_admission.wait_with_staged_budget(workers, previous_wait, path, report,
            report["staged_budget_reservation"], client, inspect_job, before_wait=await_replica)

    RJobWorkers.wait = wait
    os.chdir("/data/ycfeng")
    os.environ["EXP_ID"] = "megatron-target-dense-timing-matrix"
    code = 1
    try:
        with excluded_node_templates(Task, report["excluded_nodes"]):
            result = spawn_tasks(config, command=shlex.join(report["command"]), charged_group="codesign", use_image=True,
                                 code_mount_point="/data/ycfeng")
        code = result if type(result) is int else 0
    finally:
        RJobWorkers.wait = previous_wait
        if "name" in report:
            job, replicas = inspect_job(client, report["name"], replicas=True)
            timing.require(job["metadata"]["uid"] == report["uid"] and len(replicas) == 1, "Owner/replica unresolved")
            timing.require(replicas[0]["uid"] == report["replica_uid"], "Replica UID changed")
            phase = job["status"]["phase"]
            report.update(replica=replicas[0]["name"], replica_uid=replicas[0]["uid"],
                          terminal={"phase": phase, **container_evidence(replicas)}, owner_exit_code=code,
                          source_hashes_unchanged=all(timing.verify_hashes(plan["source_sha256"]).values())
                          and timing.sha256(release.path) == release.sha)
            timing.write_json(path, report)
    timing.require(report["terminal"]["phase"] == "Succeeded" and code == 0, "Unit owner did not succeed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
