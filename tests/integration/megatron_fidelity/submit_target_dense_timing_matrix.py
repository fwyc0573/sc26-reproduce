"""Prepare or submit one isolated, source-frozen H800 Dense timing rank job."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess

import target_dense_timing_matrix as timing
from target_timing_cases import CASES, IMAGE, get_case, socket_path, worker_recipe


def inspect_job(client, name, replicas=False):
    job = client.api.get_namespaced_custom_object(
        group=client.group, version=client.version, namespace=client.namespace,
        plural=client.plural, name=name, _request_timeout=15)
    timing.require(job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] == "i-fengyicheng",
                   "Timing requires the approved personal job owner")
    rows = []
    if replicas:
        from submit_qwen_parallel_capture import inspect

        job, rows = inspect(client, name)
    return job, rows


def worktree_roots():
    listing = subprocess.check_output(['git', '-C', str(timing.ROOT), 'worktree', 'list', '--porcelain'])
    return [Path(os.fsdecode(field.removeprefix(b'worktree '))) for field in listing.splitlines()
            if field.startswith(b'worktree ')]


def receipt_roots(task):
    task = Path(task).resolve()
    if not task.is_relative_to(timing.ROOT):  # Standalone receipt directory (e.g. an offline audit).
        return [task]
    relative = task.relative_to(timing.ROOT)
    return [root / relative for root in worktree_roots() if (root / relative).is_dir()]


def account_gpus(client, task, requested=1, reader=inspect_job):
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
        if not isinstance(receipt, dict) or not receipt.get("name") or "gpu" not in receipt:
            continue
        terminal = receipt.get("terminal") or {}
        if isinstance(terminal, dict) and terminal.get("phase") in timing.TERMINAL_PHASES:
            continue
        gpu, name = receipt["gpu"], receipt["name"]
        if type(gpu) is not int or gpu < 0 or not isinstance(name, str):
            blockers.append(f"Invalid GPU allocation/job name: {path.name}")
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
    if active + requested > 8:
        blockers.append(f"Eight-GPU task ceiling exceeded: {active} active + {requested} requested > 8")
    unknown = any("query_error" in entry for entry in jobs.values()) or any(
        error.startswith(("Malformed", "Invalid", "Conflicting")) for error in blockers)
    return {"known_active_task_gpu": active, "requested_gpu": requested,
            "aggregate_task_gpu": None if unknown else active + requested,
            "gpu_limit": 8, "resource_jobs": jobs, "excluded_nodes": excluded,
            "absent_jobs": sorted(name for name, entry in jobs.items() if entry.get("absent")),
            "blockers": blockers, "ignored_malformed_nonreceipt_json": ignored}


def require_admission(audit):
    timing.require(not audit["blockers"], "; ".join(audit["blockers"]))


def worker_command(matrix_path, matrix, rank):
    case = get_case(matrix.get("case", "dense"))
    if case.family != "dense":
        prior = json.loads(case.evidence(timing.TASK)["native_submission"].read_text())
        temporary = f"/tmp/q6-{case.tp}-r{rank}"
        timing.require(len(socket_path(temporary + "/00").encode()) <= 107, "Worker AF_UNIX socket path too long")
        recipe = worker_recipe(prior, temporary, Path(matrix["cloud_directory"]) / f"rank{rank}")
        recipe += "exec " + shlex.join([timing.PYTHON, "-u", str(Path(__file__).with_name("run_target_dense_timing_matrix.py")),
            "--matrix", str(matrix_path), "--rank", str(rank)])
        timing.require(prior["image"] == IMAGE, "Timing image is not the accepted digest")
        return prior, ["/bin/bash", "-c", recipe]
    if case.configuration is not None:
        prior = json.loads(case.evidence(timing.TASK)["native_submission"].read_text())
        temporary = f"/tmp/b3-dense-overlap-r{rank}"
        timing.require(len(socket_path(temporary + "/00").encode()) <= 107,
                       "Worker AF_UNIX socket path too long")
        recipe = worker_recipe(prior, temporary, Path(matrix["cloud_directory"]) / f"rank{rank}")
        recipe += "export OMP_NUM_THREADS=8\nexport MKL_NUM_THREADS=8\n"
        recipe += "exec " + shlex.join([timing.PYTHON, "-u", str(Path(__file__).with_name("run_target_dense_timing_matrix.py")),
            "--matrix", str(matrix_path), "--rank", str(rank)])
        timing.require(prior["image"] == IMAGE, "Timing image is not the accepted digest")
        return prior, ["/bin/bash", "-c", recipe]
    prior = json.loads((timing.ORIGINAL / "target_dense_operand_submission_1115fk.json").read_text())
    recipe = prior["command"][2].split("exec ", 1)[0].replace(
        "target_dense_operands_1115fk", f"target_dense_timing_{matrix['marker']}_rank{rank}")
    recipe += "export OMP_NUM_THREADS=8\nexport MKL_NUM_THREADS=8\n"
    recipe += "exec " + shlex.join([timing.PYTHON, "-u", str(Path(__file__).with_name("run_target_dense_timing_matrix.py")),
                                     "--matrix", str(matrix_path), "--rank", str(rank)])
    return prior, ["/bin/bash", "-c", recipe]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--marker")
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--rank", type=int, choices=range(8), required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    case = get_case(options.case)
    matrix_path = (options.matrix or timing.TASK / f"{case.prefix}_timing_plan_{options.marker or case.marker}.json").resolve()
    matrix = json.loads(matrix_path.read_text())
    timing.validate_matrix(matrix)
    case = get_case(matrix.get("case", "dense"))
    timing.require(options.rank in range(case.world), "Rank outside timing case")
    timing.require(all(timing.verify_hashes(matrix["source_sha256"]).values()), "Prepared matrix source hashes changed; refresh before submission")
    timing.verify_readable([matrix_path, *matrix["source_sha256"]])
    timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use the real StepMind RJob environment")
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers

    client = get_rjob_client()
    audit = account_gpus(client, timing.TASK)
    prior, command = worker_command(matrix_path, matrix, options.rank)
    config = ResourceConfig(cpu=8, gpu=1, mem_gb=128, replica=1, image=prior["image"], positive_tags=["H800"],
                            extra_requirements=[], custom_resources=[],
                            mounts=["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"], envs={},
                            command="{COMMAND}", pull_code=False, preemptible=False,
                            task_specs={"default": {"is_critical": True}})
    with excluded_node_templates(Task, audit["excluded_nodes"]):
        serialized = serialize_job(RJob, config, command)
    payload = serialized["spec"]["taskSpecs"]["default"]
    affinity = payload["template"]["spec"].get("affinity", {})
    exclusion_check = {"mechanism": "Task.to_k8s_template single-value matchFields metadata.name NotIn per excluded node in every required nodeSelectorTerm",
                       "excluded_nodes_enforced": exclusions_serialized(affinity, audit["excluded_nodes"]),
                       "h800_required": "H800" in (payload.get("positiveTags") or [])}
    if not exclusion_check["excluded_nodes_enforced"]:
        audit["blockers"].append("Actual serialized job does not enforce every excluded task node")
    if not exclusion_check["h800_required"]:
        audit["blockers"].append("Actual serialized job does not require the H800 positive tag")
    commands = [row for row in matrix["commands"] if row["rank"] == options.rank]
    if options.dry_run:
        print(json.dumps({"dry_run": True, "job_created": False, "rank": options.rank,
                          "resources": payload["template"]["spec"]["containers"][0]["resources"],
                          "replicas": payload["replicas"], "positive_tags": payload.get("positiveTags"),
                          "excluded_nodes": audit["excluded_nodes"], "absent_jobs": audit["absent_jobs"],
                          "affinity": affinity, "node_exclusion_check": exclusion_check,
                          "command": command, "worker_commands": [shlex.join(row["command"]) for row in commands],
                          "source_count": len(matrix["source_sha256"]),
                          "gpu_admission": {**{key: value for key, value in audit.items() if key != "resource_jobs"},
                                            "queried_job_count": len(audit["resource_jobs"]),
                                            "unresolved_job_count": sum("query_error" in entry for entry in audit["resource_jobs"].values())}},
                         indent=2), flush=True)
        return 2 if audit["blockers"] else 0
    require_admission(audit)
    receipt_path = timing.TASK / f"{case.prefix}_timing_submission_{matrix['marker']}_rank{options.rank}.json"
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "rank": options.rank, "gpu": 1,
              "workers": 1, "cpu_per_worker": 8, "mem_gb_per_worker": 128,
              "image": prior["image"], "charged_group": "codesign", "command": command,
              "worker_commands": commands, "matrix": str(matrix_path), "matrix_sha256": timing.sha256(matrix_path),
              "cloud_directory": matrix["cloud_directory"], "gpu_admission": audit,
              "aggregate_committed_gpus_including_this": audit["aggregate_task_gpu"],
              "excluded_nodes": audit["excluded_nodes"], "absent_jobs": audit["absent_jobs"],
              "node_exclusion_check": exclusion_check,
              "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
              "source_sha256": matrix["source_sha256"], "freeze_released": False}
    if case.family != "dense" or case.dense_te:
        report["case"] = case.name
    timing.write_json(receipt_path, report, exclusive=True)
    previous_wait = RJobWorkers.wait

    def record(workers):
        report["name"] = workers.rjob.meta.name
        timing.write_json(receipt_path, report)
        print("TARGET_DENSE_TIMING_MATRIX_SUBMITTED", options.rank, report["name"], flush=True)
        return previous_wait(workers)

    RJobWorkers.wait = record
    os.chdir("/data/ycfeng")
    os.environ["EXP_ID"] = "megatron-target-dense-timing-matrix"
    try:
        with excluded_node_templates(Task, audit["excluded_nodes"]):
            spawn_tasks(config, command=shlex.join(command), charged_group="codesign", use_image=True, code_mount_point="/data/ycfeng")
    finally:
        RJobWorkers.wait = previous_wait
        verdict = timing.verify_hashes(report["source_sha256"])
        report.update(source_hash_verdict=verdict, source_hashes_unchanged=all(verdict.values()),
                      matrix_hash_unchanged=timing.sha256(matrix_path) == report["matrix_sha256"])
        if "name" in report:
            try:
                job, replicas = inspect_job(client, report["name"], replicas=True)
                phase = job["status"]["phase"]
                report["last_observed_phase"] = phase
                if phase in timing.TERMINAL_PHASES:
                    report["terminal"] = {"phase": phase, "replicas": replicas, **container_evidence(replicas)}
                report["terminal_observed"] = phase in timing.TERMINAL_PHASES
            except Exception as error:
                report["terminal_query_error"] = {"type": type(error).__name__, "status": getattr(error, "status", None)}
        timing.write_json(receipt_path, report)
    timing.require(report.get("terminal_observed") and report["terminal"]["phase"] == "Succeeded", "Timing rank did not finish Succeeded")
    timing.require(report["source_hashes_unchanged"] and report["matrix_hash_unchanged"], "Timing sources changed while job active")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
