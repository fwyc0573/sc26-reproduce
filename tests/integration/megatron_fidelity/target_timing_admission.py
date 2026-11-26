"""One admission lock for the repository; GPU owners remain in their originating checkout."""

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

import target_dense_timing_matrix as timing
from target_dense_timing_matrix import require


def repository():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(timing.ROOT), *args], text=True).strip()
    lock = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    roots = [Path(field[9:]) for field in git("worktree", "list", "--porcelain").splitlines() if field.startswith("worktree ")]
    require(timing.ROOT in roots and all(root.is_dir() for root in roots), "Cannot enumerate participating checkouts")
    return lock, [root / timing.TASK.relative_to(timing.ROOT) for root in roots]


@contextmanager
def admission_lock(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def allocation(job):
    specs = job["spec"]["taskSpecs"].values()
    return sum(int(spec["replicas"]) * sum(int(c["resources"]["limits"].get("nvidia.com/gpu", 0))
               for c in spec["template"]["spec"]["containers"]) for spec in specs)


def ended_without_job(path, receipt):
    # Pre-reservation launchers can have a failed local owner without ever creating an RJob.
    evidence = receipt.get("freeze_release_evidence")
    if not receipt.get("freeze_released") or not isinstance(evidence, str):
        return False
    proof = path.with_name(Path(evidence).name)
    if not proof.is_file():
        return False
    owners = [r for r in json.loads(proof.read_text())["owners"] if Path(r["receipt"]).name == path.name]
    return len(owners) == 1 and owners[0]["source_freeze_released"] is True and owners[0]["jobs"] == [] and (
        type(owners[0]["owner_exit_code"]) is int and not owners[0]["hash_mismatches"])


def inventory(directories):
    owners, blockers = {}, []
    for directory in directories:
        for path in Path(directory).rglob("*.json"):
            text = path.read_text()
            if '"gpu"' not in text:
                continue
            try:
                receipt = json.loads(text)
            except ValueError:
                if '"name"' in text or '"reservation"' in text:
                    blockers.append(f"Unreadable possible GPU owner: {path}")
                continue
            if not isinstance(receipt, dict) or "gpu" not in receipt:
                continue
            name = receipt.get("name")
            if not name and (receipt.get("reservation") or (receipt.get("gpu") and "_submission_" in path.name
                            and "expected_nfs" in receipt and not receipt.get("dry_run") and not ended_without_job(path, receipt))):
                blockers.append(f"Outstanding unbound reservation: {path}")
            if not name or not receipt["gpu"]:
                continue
            gpu = receipt["gpu"]
            if type(gpu) is not int or gpu < 0 or not isinstance(name, str):
                blockers.append(f"Invalid GPU receipt: {path}")
                continue
            uid = receipt.get("uid") or (receipt.get("source_release_evidence") or {}).get("uid")
            terminal = (receipt.get("terminal") or {}).get("phase") in timing.TERMINAL_PHASES
            row = owners.setdefault(name, {"gpu": gpu, "uid": uid, "terminal": terminal})
            if gpu != row["gpu"] or uid and row["uid"] and row["uid"] != uid:
                blockers.append(f"Conflicting job identity: {name}")
            row["uid"] = row["uid"] or uid
            # A stale nonterminal copy must be reconciled with the live owner.
            row["terminal"] &= terminal
    return owners, blockers


def audit_jobs(client, directories, limit, reader):
    owners, blockers = inventory(directories)
    active, excluded, absent, terminal = 0, set(), [], []
    identities = {}
    queried = unresolved = 0
    for name, row in owners.items():
        if row["terminal"]:
            terminal.append(name)
            continue
        queried += 1
        try:
            # Only a missing RJob can be absent; a 404 for its replica is unresolved.
            try:
                job, _ = reader(client, name, replicas=False)
            except Exception as error:
                if getattr(error, "status", None) == 404 and not row["uid"]:
                    absent.append(name)
                    continue
                raise
            uid = job["metadata"]["uid"]
            require(uid and (not row["uid"] or row["uid"] == uid), "Job UID changed")
            identities[name] = uid
            if job["status"]["phase"] in timing.TERMINAL_PHASES:
                terminal.append(name)
                continue
            job, replicas = reader(client, name, replicas=True)
            require(job["metadata"]["uid"] == uid, "Job UID changed during admission")
            if job["status"]["phase"] in timing.TERMINAL_PHASES:
                terminal.append(name)
                continue
            gpu = allocation(job)
            require(job["status"]["phase"] in timing.LIVE_PHASES and gpu == row["gpu"], "Unresolved GPU allocation")
            active += gpu
            nodes = [replica["status"].get("nodeName") for replica in replicas]
            require(len(nodes) == sum(int(s["replicas"]) for s in job["spec"]["taskSpecs"].values()) and all(nodes),
                    "Non-terminal task GPU job is unbound")
            excluded.update(nodes)
        except Exception as error:
            unresolved += 1
            blockers.append(f"{name}: {error}")
    if active + 1 > limit:
        blockers.append(f"Task ceiling exceeded: {active} active + 1 requested > {limit}")
    return {"known_active_task_gpu": active, "aggregate_task_gpu": active + 1, "gpu_limit": limit,
            "excluded_nodes": sorted(excluded), "absent_jobs": sorted(absent), "terminal_jobs": sorted(terminal),
            "uids": identities, "blockers": blockers, "requested_gpu": 1,
            "queried_job_count": queried, "unresolved_job_count": unresolved}


def instant(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(stamp.tzinfo is not None, "Placement time must include UTC offset")
    return stamp


def isolation(client, owner, directories, reader, node, start, finish):
    require(instant(start) <= instant(finish), "Invalid allocation window")
    owners, blockers = inventory(directories)
    require(not blockers, "; ".join(blockers))
    prior = owner["gpu_admission"]
    # These jobs were already gone or terminal before the reservation. Recheck
    # every other owner, including new sibling jobs which have since finished.
    skip = {owner["name"], *prior["terminal_jobs"], *prior["absent_jobs"]}
    checked = {}
    for name in sorted(owners.keys() - skip):
        job, replicas = reader(client, name, replicas=True)
        uid = job["metadata"]["uid"]
        require(uid == (prior["uids"].get(name) or owners[name]["uid"] or uid), "Timeline owner UID changed")
        if instant(job["metadata"]["creationTimestamp"]) >= instant(finish):
            continue
        checked[name] = uid
        require(replicas or job["status"]["phase"] == "Pending", "Unknown allocation timeline")
        for replica in replicas:
            status = replica["status"]
            require(status.get("nodeName") or status["phase"] == "Pending", "Unknown replica placement")
            if status.get("nodeName") != node:
                continue
            # The whole allocation window matters, including initialization.
            end = job["status"].get("finishTime")
            require(end and instant(end) <= instant(start), f"Task jobs share node {node}: {name}")
    return checked
