"""Independently verify a terminal timing owner before releasing its source freeze."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from submit_target_dense_timing_matrix import container_evidence, inspect_job, verify_task
import target_dense_timing_matrix as timing
from target_timing_admission import admission_lock, allocation, instant, isolation, repository
from target_timing_release import MatrixRelease, attempt_rows, ref, utc


def verify_release(client, receipt, owner_exit_code, reader=inspect_job):
    """Release a source freeze only after an independently successful owner.

    A terminal platform phase is evidence of completion, not success.  The owner
    process, job, replica and container must all report the same successful result;
    any failed, stopped, empty or non-zero path remains unreleased.
    """
    timing.require(type(owner_exit_code) is int and owner_exit_code == 0,
                   "Owner process failed; source freeze remains unreleased")
    job, replicas = reader(client, receipt["name"], replicas=True)
    phase = job["status"]["phase"]
    timing.require(phase == "Succeeded" and receipt["terminal"]["phase"] == "Succeeded",
                   "Owner job did not succeed; source freeze remains unreleased")
    containers = [container for row in replicas for container in row["status"].get("containerStatuses", [])]
    timing.require(len(containers) == 1,
                   "Expected exactly one terminal timing container")
    container = containers[0]
    timing.require(container.get("restartCount") == 0 and "terminated" in container.get("state", {}),
                   "Timing container is not terminal with zero restarts")
    timing.require(container["state"]["terminated"].get("exitCode") == 0,
                   "Timing container exited non-zero; source freeze remains unreleased")
    spec = json.dumps(job["spec"])
    timing.require(receipt["image"] in spec and receipt["expected_nfs"] in spec, "Frozen image/NFS mount not found")
    timing.require(receipt["source_hashes_unchanged"] and all(timing.verify_hashes(receipt["source_sha256"]).values())
                   and timing.sha256(receipt["matrix"]) == receipt["matrix_sha256"], "Source/matrix freeze changed")
    return {"name": receipt["name"], "uid": job["metadata"]["uid"], "live_phase": phase,
            "owner_exit_code": owner_exit_code, "source_count": len(receipt["source_sha256"]),
            "source_mount_verified": True, "image_verified": True, **container_evidence(replicas)}


def owner_objects(client, release, key, reader):
    owner = release.read(release.file("submission", *key))
    release.identified(owner, *key)
    timing.require(owner["matrix"] == str(release.path) and owner["source_sha256"] == release.plan["source_sha256"] and
                   owner["source_hashes_unchanged"] and all(timing.verify_hashes(owner["source_sha256"]).values()),
                   "Source/matrix freeze changed")
    job, replicas = reader(client, owner["name"], replicas=True)
    timing.require(job["metadata"]["uid"] == owner["uid"] and len(replicas) == 1 and replicas[0]["uid"] == owner["replica_uid"]
                   and replicas[0]["name"] == owner["replica"] and owner["terminal"]["phase"] == job["status"]["phase"],
                   "Live/saved job or replica identity differs")
    return owner, job, replicas[0]


def seal_unit(client, release, key, directories, reader=inspect_job):
    owner, job, replica = owner_objects(client, release, key, reader)
    proof = verify_release(client, owner, owner["owner_exit_code"], lambda *a, **kw: (job, [replica]))
    timing.require(proof["live_phase"] == "Succeeded" and proof["owner_exit_code"] == 0, "Stopped or failed owner")
    container, = replica["status"]["containerStatuses"]
    spec = job["spec"]["taskSpecs"]["default"]
    verify_task(spec, release.plan, owner["excluded_nodes"])
    machine = release.plan["policy"]["runtime"]
    timing.require(container["imageID"] == owner["image"] == machine["image"] and "/mnt/codesign-exp" in json.dumps(job["spec"])
                   and allocation(job) == release.plan["resources"]["gpu"], "Unqualified image/mount/allocation")
    node = replica["status"]["nodeName"]
    timing.require(node not in owner["excluded_nodes"], "Occupied task node")
    window = container["state"]["terminated"]
    peers = isolation(client, owner, directories, reader, node, replica["status"]["startTime"], window["finishedAt"])
    proof.update(replica=replica["name"], replica_uid=replica["uid"], node=node, start=window["startedAt"],
                 finish=window["finishedAt"], isolation_verified=True, reconciled=peers)
    business = release.read(release.file("business", *key))
    unit = {**release.identity(*key), "sealed_at": utc(), "submission": ref(release.file("submission", *key)),
            "business": ref(release.file("business", *key)), "loss": owner["loss"], "terminal": proof,
            "initial_sha256": business["initial_sha256"], "placement": business["placement"], "dependency": owner["dependency"]}
    release.check_unit(*key[:2], unit)
    timing.write_json(release.file("unit", *key[:2]), unit, exclusive=True)


def decide_loss(client, release, key, evidence, unseen, reader=inspect_job):
    rank, unit, attempt = key
    owner, job, replica = owner_objects(client, release, key, reader)
    timing.require(attempt == 0 and 1 in release.plan["units"][f"rank{rank}/{unit}"]["attempts"]
                   and not release.file("unit", rank, unit).exists() and not release.file("submission", rank, unit, 1).exists()
                   and not release.file("loss", *key).exists(), "Replacement is not available")
    timing.require(unseen and job["status"]["phase"] in ("Stopped", "Failed") and
                   instant(job["status"]["finishTime"]) <= instant(utc()), "Loss must be external, terminal and results unseen")
    timing.require(evidence["rjob_uid"] == owner["uid"] and evidence["replica_uid"] == replica["uid"] and
                   evidence["job"] == owner["name"] and evidence["replica"] == replica["name"], "Foreign interruption evidence")
    cause = evidence["cause"]
    timing.require(cause in release.plan["policy"]["external_causes"], "Unknown external interruption")
    event = evidence["event"]
    if cause == "controller_stop":
        timing.require(event["resource_name"] == replica["name"] and event["operation"] == "stop" and
                       event["result"] == "succeeded" and event["subject"]["subject_id"] == "system:serviceaccount:kubebrain:cleanpolicy"
                       and event["receipt"] and instant(job["metadata"]["creationTimestamp"]).timestamp() <= event["timestamp"] <=
                       instant(job["status"]["finishTime"]).timestamp(), "No successful external controller stop")
    else:
        timing.require(event["reason"] == cause and event["involvedObject"]["uid"] == replica["uid"] and
                       event["involvedObject"]["name"] == replica["name"] and event["metadata"]["uid"], "No explicit eviction/preemption")
    container, = replica["status"]["containerStatuses"]
    timing.require(container["restartCount"] == 0, "Restarted replica")
    ended = container["state"].get("terminated")
    if ended is None:
        # A stop audit by itself is not independent confirmation that the old container is gone.
        pod = evidence["terminal_pod"]
        timing.require(pod["kind"] == "Pod" and any(ref["uid"] == replica["uid"] for ref in pod["metadata"]["ownerReferences"])
                       and pod["status"]["phase"] in ("Failed", "Succeeded"), "No independent terminal pod")
        observed, = pod["status"]["containerStatuses"]
        timing.require(container["containerID"] and observed["containerID"] == container["containerID"] and
                       observed["state"]["terminated"]["finishedAt"], "Prior container could still execute")
        ended = observed["state"]["terminated"]
    timing.require(ended["finishedAt"] and instant(ended["finishedAt"]) <= instant(utc()), "Container is not terminal")
    work = release.read(release.file("business", *key))
    release.identified(work, *key)
    _, rows = attempt_rows(release.plan, *key)
    timing.require(work["uid"] == owner["uid"] and work["replica_uid"] == owner["replica_uid"] and
                   work["name"] == owner["name"] and work["replica"] == owner["replica"] and
                   not work.get("failed_command") and not work.get("error") and not work["execution_completed"] and
                   not work["passed"] and [r["tag"] for r in work["commands"]] == [r["tag"] for r in rows] and
                   all(r["verdict"] in ("NOT_RUN", "RUNNING", "PASS") and r.get("returncode") in (None, 0)
                       for r in work["commands"]), "Prior worker has failed, unknown or successful outcome")
    timing.require(owner["dependency"] == work["dependency"] == release.dependency(rank, unit), "Lost strict dependency changed")
    # Inspect the interrupted child's published verdict too: it may have written a
    # mismatch before its parent could save FAIL. This gate needs mounted evidence.
    for row, result in zip(rows, work["commands"], strict=True):
        if result["verdict"] == "RUNNING":
            timing.require(Path(row["log"]).is_file(), "Cannot inspect interrupted command on worker volume")
            with Path(row["log"]).open(errors="replace") as stream:
                timing.require(not any("Traceback (most recent call last)" in line for line in stream),
                               "Interrupted command logged an exception")
            path = Path(row["rank_business"])
            if path.exists():
                verdict = json.loads(path.read_text())
                timing.require(verdict.get("passed") is True, "Interrupted child reported a failure")
                binding = release.context_binding(rank)
                if unit == "strict":
                    from target_timing_release import strict_verdict
                    strict_verdict(release.case, rank, verdict, json.loads(Path(row["audit"]).read_text()), binding)
                else:
                    trace = Path(row['trace'])
                    if binding:
                        timing.require(verdict.get('trace_sha256') == timing.sha256(trace), 'Interrupted CP trace differs from its sidecar')
                    timing.validate_capture(verdict, row, trace.read_text().splitlines(), binding=binding)
    stamp = utc()
    decision = {**release.identity(*key), "decided_at": stamp, "sample_values_unseen": True, "cause": cause,
                "terminal": {"phase": job["status"]["phase"], "uid": owner["uid"], "replica_uid": replica["uid"],
                             "finished_at": job["status"]["finishTime"], "container": ended},
                "dependency": owner["dependency"], "submission": ref(release.file("submission", *key)),
                "business": ref(release.file("business", *key))}
    path = release.file("interrupt", *key)
    timing.write_json(path, evidence, exclusive=True)
    decision["interrupt"] = ref(path)
    timing.write_json(release.file("loss", *key), decision, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("unit", "loss", "rank", "matrix"))
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-sha256", required=True)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--unit")
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--interruption", type=Path)
    parser.add_argument("--sample-values-unseen", action="store_true")
    args = parser.parse_args()
    release = MatrixRelease(args.matrix, args.matrix_sha256)
    timing.require(all(timing.verify_hashes(release.plan["source_sha256"]).values()), "Matrix freeze changed")
    if args.kind == "rank":
        timing.require(args.rank in range(release.case.world), "Rank required")
        timing.write_json(release.file("rank", args.rank), release.rank(args.rank), exclusive=True)
    elif args.kind == "matrix":
        timing.write_json(release.file("matrix"), release.matrix(), exclusive=True)
    else:
        timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use the StepMind RJob environment")
        from steptron.utils.stepmind import get_rjob_client
        key = (args.rank, args.unit, args.attempt)
        lock, directories = repository()
        with admission_lock(lock):
            if args.kind == "unit":
                seal_unit(get_rjob_client(), release, key, directories)
            else:
                decide_loss(get_rjob_client(), release, key, json.loads(args.interruption.read_text()), args.sample_values_unseen)
    print(json.dumps(release.identity(args.rank, args.unit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
