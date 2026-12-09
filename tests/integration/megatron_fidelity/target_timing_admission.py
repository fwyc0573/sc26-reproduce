"""One admission lock for the repository; GPU owners remain in their originating checkout."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import re
import os
from pathlib import Path
import subprocess
import threading
import time

import target_dense_timing_matrix as timing
from target_dense_timing_matrix import require



STAGED_BUDGET_SCHEMA = "target-timing-resource-budget-v1"
STAGED_BUDGET_RECEIPT_KEY = "staged_budget_reservation"
TASK_GPU_LIMIT = 8
STOP_SCRIPT = Path("/data/ycfeng/steptron/playground/users/ycfeng/tools/rjob_stop.sh")


def task_gpu_limit(case):
    return None if case in timing.registry.PHASE_M_TIMING_CASES else TASK_GPU_LIMIT


def canonical_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def plan_contract_sha256(plan):
    fields = ("format", "schema_version", "protocol", "policy", "method", "capture_policy",
              "transport_policy", "target_commit", "configuration_sha256", "configuration_matching",
              "recording_marker", "purpose", "recording_identity")
    identity = {field: plan[field] for field in fields if field in plan}
    return canonical_sha256(identity)


def plan_resource_identity(plan, stage):
    if stage == "replay_unit":
        resources = plan["resources"]
        require("mounts" in resources, "Replay plan does not bind its cloud mount")
        return {"cpu": resources["cpu"], "gpu": resources["gpu"],
                "memory_mi": resources["memory_mi"], "replicas": resources["replicas"],
                "positive_tags": resources["positive_tags"], "mounts": resources["mounts"],
                "image": plan["policy"]["runtime"]["image"]}
    require(stage in {"transport_acquisition", "formal_operands", "operand_diagnostic",
                      "structural_exchange_capture", "native_timing"}, "Unknown staged budget type")
    return {"cpu": plan["cpu"], "gpu": plan["gpu"], "memory_gb": plan["memory_gb"],
            "replicas": 1, "image": plan["image"], "mounts": plan["mounts"],
            "positive_tags": [plan.get("tag", "H800")]}


def _budget_registry():
    from target_timing_resource_approvals import STAGED_BUDGET_APPROVALS
    return STAGED_BUDGET_APPROVALS


def _registered_budgets(task):
    registry = _budget_registry()
    require(isinstance(registry, dict), "Staged budget approval table is invalid")
    budgets = []
    task = Path(task).resolve()
    for digest, raw_path in registry.items():
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                "Staged budget registry has an invalid digest")
        path = Path(raw_path)
        require(not path.is_symlink(), "Staged budget document cannot be a symlink")
        path = path.resolve(strict=True)
        require(path.is_relative_to(task) and path.is_file(), "Staged budget document is outside the task record")
        require(timing.sha256(path) == digest, f"Registered staged budget changed: {path.name}")
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read registered staged budget: {path}") from error
        require(isinstance(document, dict), "Staged budget document must be an object")
        budgets.append((digest, path, document))
    return budgets


def _validate_budget_document(document, digest, plan, stage, allocation_id, attempt, approval_path):
    required = {"schema", "approval_reference", "approved_at", "stage", "case", "marker", "plan_sha256",
                "contract_sha256", "source_sha256", "cloud_directory", "resources", "max_concurrent_gpu",
                "max_submission_count", "max_gpu_minutes", "max_cpu_minutes", "max_storage_bytes",
                "retention_policy", "stop_condition", "replacement_authorized", "allocations"}
    require(set(document) == required, "Staged budget document fields differ from the approved schema")
    require(document["schema"] == STAGED_BUDGET_SCHEMA, "Unsupported staged budget schema")
    require(isinstance(document["approval_reference"], str) and document["approval_reference"].strip(),
            "Staged budget lacks its user decision reference")
    require(isinstance(document["retention_policy"], str) and document["retention_policy"].strip()
            and isinstance(document["stop_condition"], str) and document["stop_condition"].strip(),
            "Staged budget lacks retention or stop conditions")
    try:
        timestamp = datetime.fromisoformat(document["approved_at"].replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Staged budget approval time must be ISO-8601") from error
    require(timestamp.tzinfo is not None, "Staged budget approval time must include a UTC offset")
    require(document["stage"] == stage and document["case"] == plan.get("case")
            and document["marker"] == plan.get("marker"), "Staged budget stage, case or marker differs")
    require(document["plan_sha256"] == canonical_sha256(plan), "Prepared plan differs from staged budget")
    require(document["contract_sha256"] == plan_contract_sha256(plan), "Plan contract differs from staged budget")
    sources = plan.get("source_sha256")
    require(isinstance(sources, dict) and sources and document["source_sha256"] == sources,
            "Prepared source/input identities differ from staged budget")
    require(all(isinstance(path, str) and path and isinstance(value, str)
                and re.fullmatch(r"[0-9a-f]{64}", value) for path, value in sources.items()),
            "Prepared plan has an invalid source digest")
    cloud = plan.get("cloud_directory")
    require(isinstance(cloud, str) and cloud.startswith("/mnt/codesign-exp/ycfeng/")
            and ".." not in cloud.split("/") and len(Path(cloud).parts) > 4,
            "Prepared artifact path is outside the personal cloud subtree")
    require(document["cloud_directory"] == cloud, "Staged budget cloud path differs from prepared plan")
    resources = plan_resource_identity(plan, stage)
    limit = task_gpu_limit(plan["case"])
    integer_fields = ("cpu", "gpu", "replicas", "memory_mi" if "memory_mi" in resources else "memory_gb")
    require(all(type(resources[field]) is int and resources[field] > 0 for field in integer_fields)
            and (limit is None or resources["gpu"] <= limit)
            and isinstance(resources["image"], str) and resources["image"]
            and isinstance(resources["positive_tags"], list) and resources["positive_tags"]
            and all(isinstance(tag, str) and tag for tag in resources["positive_tags"])
            and isinstance(resources["mounts"], list) and resources["mounts"]
            and all(isinstance(mount, str) and mount for mount in resources["mounts"]),
            "Prepared plan has invalid staged resource values")
    require(document["resources"] == resources, "Staged budget resources differ from prepared plan")
    limits = ("max_concurrent_gpu", "max_submission_count", "max_gpu_minutes", "max_cpu_minutes", "max_storage_bytes")
    require(all(type(document[key]) is int and document[key] > 0 for key in limits),
            "Staged budget limits must be positive integers")
    require(limit is None or document["max_concurrent_gpu"] <= limit, "Staged budget exceeds the task GPU ceiling")
    require(type(document["replacement_authorized"]) is bool, "Staged budget replacement decision must be explicit")
    allocations = document["allocations"]
    require(isinstance(allocations, dict) and allocations, "Staged budget has no permitted allocations")
    submission_count = 0
    gpu_minutes = cpu_minutes = storage_bytes = 0
    requested = None
    for key, allocation_row in allocations.items():
        require(isinstance(key, str) and key and isinstance(allocation_row, dict)
                and set(allocation_row) == {"resources", "attempts", "max_elapsed_minutes", "expected_artifact_bytes",
                                           "cloud_directory"}, "Invalid staged allocation entry")
        require(allocation_row["resources"] == resources and allocation_row["cloud_directory"] == cloud,
                "Staged allocation resources or artifact path differ from plan")
        attempts = allocation_row["attempts"]
        require(isinstance(attempts, list) and attempts and all(type(value) is int and value >= 0 for value in attempts)
                and attempts == sorted(set(attempts)), "Staged allocation attempts must be unique nonnegative integers")
        require(document["replacement_authorized"] or attempts == [0],
                "Staged budget does not authorize replacement attempts")
        elapsed = allocation_row["max_elapsed_minutes"]
        artifact_bytes = allocation_row["expected_artifact_bytes"]
        require(type(elapsed) is int and elapsed > 0 and type(artifact_bytes) is int and artifact_bytes > 0,
                "Staged allocation time and artifact estimates must be positive integers")
        if stage == "replay_unit":
            require(key in plan["units"], "Staged replay allocation is absent from the prepared matrix")
            require(elapsed >= plan["units"][key]["minutes"], "Staged elapsed cap is below the prepared unit bound")
        count = len(attempts)
        submission_count += count
        gpu_minutes += resources["gpu"] * elapsed * count
        cpu_minutes += resources["cpu"] * elapsed * count
        storage_bytes += artifact_bytes * count
        if key == allocation_id and attempt in attempts:
            requested = {"resources": resources, "max_elapsed_minutes": elapsed,
                         "expected_artifact_bytes": artifact_bytes, "attempts": attempts}
    require(submission_count == document["max_submission_count"],
            "Staged submission count does not match its permitted allocation inventory")
    require(gpu_minutes <= document["max_gpu_minutes"] and cpu_minutes <= document["max_cpu_minutes"]
            and storage_bytes <= document["max_storage_bytes"], "Staged allocation inventory exceeds its total budget")
    require(resources["gpu"] <= document["max_concurrent_gpu"], "Allocation exceeds staged concurrency limit")
    require(requested is not None, "Requested stage, unit or attempt is not explicitly approved")
    return {"approval_sha256": digest, "approval_path": str(approval_path),
            "plan_sha256": document["plan_sha256"], "stage": stage,
            "case": document["case"], "marker": document["marker"], "allocation_id": allocation_id,
            "attempt": attempt, "gpu": resources["gpu"], "resources": resources,
            "gpu_minutes": resources["gpu"] * requested["max_elapsed_minutes"],
            "cpu_minutes": resources["cpu"] * requested["max_elapsed_minutes"],
            "storage_bytes": requested["expected_artifact_bytes"],
            "max_elapsed_minutes": requested["max_elapsed_minutes"],
            "max_submission_count": document["max_submission_count"],
            "max_gpu_minutes": document["max_gpu_minutes"], "max_cpu_minutes": document["max_cpu_minutes"],
            "max_storage_bytes": document["max_storage_bytes"], "max_concurrent_gpu": document["max_concurrent_gpu"]}


def require_staged_budget(plan, stage, allocation_id="whole", attempt=0, task=None):
    require(isinstance(allocation_id, str) and allocation_id and type(attempt) is int and attempt >= 0,
            "Invalid staged allocation identity")
    require(plan.get("resource_stage") == stage, "Prepared plan resource stage differs from request")
    if stage == "replay_unit":
        require(allocation_id in plan.get("units", {}),
                "Requested replay allocation is absent from the prepared matrix")
    else:
        require(plan.get("resource_allocation_id") == allocation_id,
                "Requested allocation differs from the prepared plan")
    task = Path(task or timing.TASK).resolve()
    wanted = canonical_sha256(plan)
    matches = []
    for digest, path, document in _registered_budgets(task):
        if document.get("plan_sha256") == wanted:
            matches.append(_validate_budget_document(document, digest, plan, stage, allocation_id, attempt, path))
    require(len(matches) == 1, "No unique registered staged budget approves this prepared allocation")
    return matches[0]


def _budget_receipt_rows(directories, approval_sha256):
    rows, blockers = [], []
    for directory in directories:
        for path in Path(directory).glob("*submission*.json"):
            try:
                receipt = json.loads(path.read_text())
            except (OSError, ValueError):
                try:
                    text = path.read_text()
                except OSError:
                    continue
                if STAGED_BUDGET_RECEIPT_KEY in text:
                    blockers.append(f"Unreadable staged budget receipt: {path}")
                continue
            reservation = receipt.get(STAGED_BUDGET_RECEIPT_KEY) if isinstance(receipt, dict) else None
            if not isinstance(reservation, dict) or reservation.get("approval_sha256") != approval_sha256:
                continue
            rows.append((path, receipt, reservation))
    return rows, blockers


def reserve_staged_budget(plan, stage, allocation_id="whole", attempt=0, directories=(), task=None,
                          client=None, reader=None):
    authorization = require_staged_budget(plan, stage, allocation_id, attempt, task)
    rows, blockers = _budget_receipt_rows(directories, authorization["approval_sha256"])
    require(not blockers, "; ".join(blockers))
    claimed = set()
    active_gpu = 0
    for path, receipt, reservation in rows:
        identity = (reservation.get("allocation_id"), reservation.get("attempt"))
        require(isinstance(identity[0], str) and type(identity[1]) is int,
                f"Invalid staged budget reservation identity: {path}")
        require(identity not in claimed, f"Duplicate staged budget reservation: {identity}")
        claimed.add(identity)
        prior = require_staged_budget(plan, stage, identity[0], identity[1], task)
        for field in ("approval_sha256", "plan_sha256", "stage", "case", "marker", "allocation_id", "attempt",
                      "gpu", "gpu_minutes", "cpu_minutes", "storage_bytes", "max_elapsed_minutes"):
            require(reservation.get(field) == prior[field],
                    f"Staged budget receipt changed {field}: {path}")
        if _staged_reservation_is_active(path, receipt, client, reader):
            active_gpu += prior["gpu"]
    current = (allocation_id, attempt)
    require(current not in claimed, "Staged allocation attempt is already reserved or consumed")
    require(active_gpu + authorization["gpu"] <= authorization["max_concurrent_gpu"],
            "Staged concurrent GPU budget exhausted")
    return {**authorization, "reserved_at": datetime.now(timezone.utc).isoformat()}




def _staged_reservation_is_active(path, receipt, client, reader):
    name, uid = receipt.get("name"), receipt.get("uid")
    if not name:
        return not ended_without_job(path, receipt)
    require(isinstance(name, str) and name and isinstance(uid, str) and uid,
            f"Staged job receipt lacks its immutable platform identity: {path}")
    require(client is not None and reader is not None,
            "Inspect staged jobs before reusing their concurrency budget")
    try:
        job, _ = reader(client, name, replicas=False)
    except Exception as error:
        if getattr(error, "status", None) == 404:
            return False
        raise ValueError(f"Cannot inspect staged budget job {name}: {type(error).__name__}") from error
    require(job.get("metadata", {}).get("uid") == uid, f"Staged job UID changed: {name}")
    phase = job.get("status", {}).get("phase")
    if phase in timing.TERMINAL_PHASES:
        return False
    require(phase in timing.LIVE_PHASES, f"Unknown staged job phase {phase!r}: {name}")
    return True


def verify_staged_config(config, authorization):
    resources = authorization["resources"]
    require(config.cpu == resources["cpu"] and config.gpu == resources["gpu"]
            and config.replica == resources["replicas"] and config.image == resources["image"]
            and list(config.positive_tags) == resources["positive_tags"]
            and list(config.mounts) == resources["mounts"],
            "RJob configuration differs from staged budget")
    expected_mem_gb = resources["memory_gb"] if "memory_gb" in resources else resources["memory_mi"] // 1000
    require(config.mem_gb == expected_mem_gb,
            "RJob memory differs from staged budget")


def wait_with_staged_budget(workers, wait, receipt_path, receipt, authorization, client, reader,
                            before_wait=None, poll_seconds=5):
    """Keep the launcher alive, enforce the approved running-time cap, and retain its result."""
    name = workers.rjob.meta.name
    job, _ = reader(client, name, replicas=False)
    uid = job["metadata"]["uid"]
    require(uid, "Submitted staged job has no UID")
    receipt.update(name=name, uid=uid, gpu=authorization["gpu"],
                   staged_budget_reservation={**authorization, "job_uid": uid})
    timing.write_json(receipt_path, receipt)
    finished = threading.Event()
    monitor_record = {"max_elapsed_minutes": authorization["max_elapsed_minutes"],
                      "clock_start": "first observed Running phase", "stop_script": str(STOP_SCRIPT)}
    clock = {"started": None}

    def request_stop():
        reason = (f"approved staged budget {authorization['approval_sha256']} elapsed cap "
                  f"{authorization['max_elapsed_minutes']} minutes exceeded")
        try:
            stopped = subprocess.run(["bash", str(STOP_SCRIPT), "--creator", "i-fengyicheng",
                "--reason", reason, name], check=False, capture_output=True, text=True, timeout=120)
            monitor_record.update(stop_requested=True, stop_exit_code=stopped.returncode, stop_reason=reason)
        except Exception as error:
            monitor_record.update(stop_requested=True, stop_error_type=type(error).__name__, stop_reason=reason)
        timing.write_json(receipt_path, receipt)

    def monitor():
        while not finished.wait(poll_seconds):
            try:
                current, _ = reader(client, name, replicas=False)
                require(current["metadata"]["uid"] == uid, "Staged job UID changed during budget monitoring")
                phase = current.get("status", {}).get("phase")
                if phase in timing.TERMINAL_PHASES:
                    monitor_record.update(ended_before_cap=True, terminal_phase=phase)
                    return
                if clock["started"] is not None and time.monotonic() - clock["started"] >= authorization["max_elapsed_minutes"] * 60:
                    request_stop()
                    return
                if phase == "Running" and clock["started"] is None:
                    clock["started"] = time.monotonic()
                    monitor_record["running_observed_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as error:
                monitor_record["last_inspection_error"] = {"type": type(error).__name__,
                                                            "message": str(error)}

    watcher = threading.Thread(target=monitor, name=f"staged-budget-{name}", daemon=True)
    watcher.start()
    result, error = None, None
    try:
        if before_wait is not None:
            before_wait(workers, name)
        result = wait(workers)
        return result
    except BaseException as failure:
        error = failure
        raise
    finally:
        finished.set()
        watcher.join(timeout=poll_seconds + 2)
        if watcher.is_alive():
            monitor_record["monitor_join_timeout"] = True
        try:
            current, replicas = reader(client, name, replicas=True)
            require(current["metadata"]["uid"] == uid, "Staged job UID changed at owner completion")
            phase = current.get("status", {}).get("phase")
            if phase in timing.TERMINAL_PHASES:
                receipt["terminal"] = {"phase": phase, "replicas": replicas}
            else:
                monitor_record["terminal_phase"] = phase
                monitor_record["terminal_unresolved"] = True
        except Exception as failure:
            monitor_record["terminal_read_error"] = {"type": type(failure).__name__,
                                                      "message": str(failure)}
        if clock["started"] is not None:
            elapsed = max(0.0, time.monotonic() - clock["started"])
            monitor_record["observed_running_seconds_upper_bound"] = elapsed
            monitor_record["gpu_seconds_upper_bound"] = elapsed * authorization["gpu"]
            monitor_record["cpu_core_seconds_upper_bound"] = elapsed * authorization["resources"]["cpu"]
        monitor_record["owner_exit_code"] = (result if type(result) is int else 0) if error is None else 1
        receipt["budget_watchdog"] = monitor_record
        timing.write_json(receipt_path, receipt)


def verify_staged_serialized_resources(payload, authorization):
    resources = authorization["resources"]
    container, = payload["template"]["spec"]["containers"]
    limits = container["resources"]["limits"]
    require(payload["replicas"] == resources["replicas"]
            and int(limits["cpu"]) == resources["cpu"]
            and int(limits["nvidia.com/gpu"]) == resources["gpu"]
            and container["image"] == resources["image"],
            "Serialized job differs from staged CPU/GPU/image allocation")
    memory = limits.get("memory")
    if "memory_mi" in resources:
        from submit_target_dense_timing_matrix import memory_bytes
        require(memory_bytes(memory) == resources["memory_mi"] * 1024 * 1024,
                "Serialized memory differs from staged allocation")
    else:
        expected_memory = resources["memory_gb"] * 1000 * 1024**2
        from submit_target_dense_timing_matrix import memory_bytes
        require(memory_bytes(memory) == expected_memory, "Serialized memory differs from staged allocation")
    require(payload.get("positiveTags") == resources["positive_tags"],
            "Serialized hardware tag differs from staged allocation")
    mounts = resources["mounts"]
    require(mounts and all(isinstance(mount, str) and mount.startswith("juicefs+s3://")
                          and ";" not in mount for mount in mounts),
            "Unsupported staged cloud mount")
    expected_mounts = {mount.removeprefix("juicefs+") for mount in mounts}
    require(len(expected_mounts) == len(mounts), "Duplicate staged cloud mount")
    annotations = payload["template"].get("metadata", {}).get("annotations", {})
    mount_annotations = {key: value for key, value in annotations.items() if key.startswith("mount.brainpp.cn/")}
    require(set(mount_annotations) == {"mount.brainpp.cn/juicefs"},
            "Serialized cloud mount differs from staged allocation")
    value = mount_annotations["mount.brainpp.cn/juicefs"]
    require(isinstance(value, str), "Serialized cloud mount differs from staged allocation")
    actual_mounts = value.split(";")
    require(len(actual_mounts) == len(mounts) and set(actual_mounts) == expected_mounts,
            "Serialized cloud mount differs from staged allocation")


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


def is_cuda_sample_report(path, report):
    """The CUDA sample's two evidence files describe a device; its receipt counts it."""
    stem, sep, role = path.stem.rpartition("_")
    if not sep or role not in {"business", "verified"} or not isinstance(report.get("gpu"), str):
        return False
    if {"reservation", "terminal", "receipt_path", STAGED_BUDGET_RECEIPT_KEY} & report.keys():
        return False
    submission = path.with_name(stem + "_submission.json")
    try:
        owner = json.loads(submission.read_bytes())
        if owner["format"] != "cuda-event-sampling-diagnostic-v1" or type(owner["gpu"]) is not int or owner["gpu"] != 1:
            return False
        original = Path(owner["receipt_path"])
        business_path = original.with_name(stem + "_business.json")
        if (original.name != submission.name or not original.is_absolute() or
                Path(owner["local_report"]) != business_path or original.read_bytes() != submission.read_bytes()):
            return False
        payload = business_path.read_bytes()
        business = json.loads(payload)
        verified = json.loads(original.with_name(stem + "_verified.json").read_bytes())
        identity = owner["name"], owner["uid"]
        release = owner["source_release_evidence"]
        replica, = owner["terminal"]["replicas"]
        return (all(isinstance(v, str) and v for v in identity) and
                all((row["name"], row["uid"]) == identity for row in (business, verified, release)) and
                owner["freeze_released"] is True and verified["creator"] == "i-fengyicheng" and
                owner["terminal"]["phase"] == release["live_phase"] == replica["status"]["phase"] ==
                verified["job_phase"] == verified["replica_phase"] == "Succeeded" and
                business["replica"] == replica["name"] and verified["gpu"] == business["gpu"] and
                owner["business_sha256"] == hashlib.sha256(payload).hexdigest() and
                verified["originals"] == business["artifacts"] and
                report == (business if role == "business" else verified))
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
                if is_cuda_sample_report(path, receipt):
                    continue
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
    if limit is not None and active + 1 > limit:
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
