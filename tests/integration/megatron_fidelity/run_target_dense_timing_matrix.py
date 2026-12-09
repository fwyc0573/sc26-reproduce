"""Execute a single frozen attempt. All placement and file checks are outside training."""

import argparse
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from time import monotonic_ns

from replay_costs import CHILD, ReplayCosts, worker_receipt, write_cost

import target_dense_timing_matrix as timing
from target_timing_cases import socket_path
from target_timing_release import MatrixRelease, attempt_rows, check_board, check_placement, ref, strict_verdict, utc


def placement(plan):
    fields = ["name", "uuid", "driver_version", "clocks.current.sm", "power.limit", "pci.device_id", "memory.total"]
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader"], text=True).strip()
    timing.require(len(line.splitlines()) == 1, "Worker needs one physical GPU")
    model, uuid, driver, clock, power, pci, memory = line.split(", ")
    policy = plan["policy"]["runtime"]
    # CPU quota and the image digest are independently checked on the live task spec.
    runtime = {"model": model, "driver": driver, "image": os.environ["REPLAY_IMAGE"], "interpreter": sys.executable,
               "python": platform.python_version(), "libraries": {k: version(k) for k in policy["libraries"]},
               "cpu": int(os.environ["POD_CPU_LIMIT"]), "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
               "mkl_threads": int(os.environ["MKL_NUM_THREADS"])}
    observed = {"node": os.environ["KUBEBRAIN_NODE_NAME"], "uuid": uuid, "runtime": runtime,
                "pci_device_id": pci, "memory": memory, "sm_clock": clock, "power_limit": power}
    check_placement(observed, plan)
    return observed


def same_device(before, after):
    timing.require(all(before[k] == after[k] for k in ("node", "uuid", "runtime", "pci_device_id", "memory")),
                   "Unit changed node, GPU or runtime")


def partial_capture(row):
    """Retain any child evidence published before a failed command; it cannot pass a unit."""
    observed = {}
    for key in ('profile', 'rank_business', 'trace'):
        path = Path(row[key]) if row.get(key) else None
        if path is None or not path.is_file():
            continue
        if key == 'profile':
            observed['profile_bytes'] = path.stat().st_size
        elif key == 'rank_business':
            observed['rank_business_sha256'] = timing.sha256(path)
            business = json.loads(path.read_bytes())
            samples = business.get('samples', [])
            observed.update(recorded_steps=business.get('recorded_steps'), pipeline_receives=business.get('pipeline_receives'),
                            measured_steps=sum(bool(sample.get('measured')) for sample in samples),
                            coarse_records=sum(len(sample.get('commands', [])) for sample in samples),
                            strict_reductions=len(business.get('reductions', [])))
        else:
            names = Counter(line.split(':', 2)[2].partition('(')[0] for line in path.read_text().splitlines()
                            if line.startswith('rank:') and line.count(':') >= 2)
            observed.update(raw_records=sum(names.values()), pp_records=sum(names[name] for name in
                            ('send_forward', 'recv_forward', 'send_backward', 'recv_backward')))
    return observed


def run_commands(rows, report, save, runner=subprocess.run, observe=None, *, binding=None, operand_task=None):
    for ordinal, row in enumerate(rows):
        opened = monotonic_ns()
        result = report["commands"][ordinal]
        try:
            strict = row["tag"] == "strict"
            directory = Path(row["log"]).parent
            if not strict:
                directory.mkdir(parents=True, exist_ok=False)
            temporary = Path(os.environ["TMPDIR"]) / f"{ordinal:02d}"
            if row.get("case") or strict:
                timing.require(len(socket_path(temporary).encode()) <= 107, "Worker AF_UNIX socket path too long")
            temporary.mkdir(parents=True, exist_ok=False)
            env = dict(os.environ, TMPDIR=str(temporary), TRITON_CACHE_DIR=str(temporary / "triton"),
                       TORCHINDUCTOR_CACHE_DIR=str(temporary / "inductor"), PYTHONDONTWRITEBYTECODE="1")
            if observe:
                result["placement"] = observe()
                same_device(report["placement"], result["placement"])
            result.update(verdict="RUNNING", started_at=utc())
            save()
            launched = monotonic_ns()
            with Path(row["log"]).open("x") as output:
                result["returncode"] = runner(row["command"], cwd=timing.TARGET, env=env,
                                            stdout=output, stderr=subprocess.STDOUT).returncode
            joined = monotonic_ns()
            timing.require(result["returncode"] == 0, f"Replay failed; log={row['log']}")
            business = json.loads(Path(row["rank_business"]).read_text())
            names = ["log", "rank_business"]
            if strict:
                audit = json.loads(Path(row["audit"]).read_text())
                result["audit_window"] = strict_verdict(timing.get_case(report["case"]), report["rank"], business, audit, binding)
                result["strict_business"] = business
                names.append("audit")
            else:
                result.update(timing.validate_capture(business, row, Path(row["trace"]).read_text().splitlines(),
                                                     binding=binding, operand_task=operand_task))
                names.append("trace")
                if row["profile"]:
                    timing.require(Path(row["profile"]).stat().st_size > 0, "Empty Nsight profile")
                    names.append("profile")
            result["artifacts"] = {
                name: {**ref(row[name]), "bytes": Path(row[name]).stat().st_size}
                for name in names
            }
            result["rank_business_sha256"] = result["artifacts"]["rank_business"]["sha256"]
            result["profile_bytes"] = Path(row["profile"]).stat().st_size if "profile" in names else 0
            if not strict:
                if binding:
                    timing.require(result.get('trace_sha256') == result['artifacts']['trace']['sha256'],
                                   'CP raw trace differs from sidecar')
                else:
                    result["trace_sha256"] = result["artifacts"]["trace"]["sha256"]
            if observe:
                result["finished_placement"] = observe()
                same_device(report["placement"], result["finished_placement"])
            result.update(verdict="PASS", passed=True)
            result["finished_at"] = utc()
            case_name = report.get('case', row.get('case'))
            if case_name is not None and timing.get_case(case_name).context_operands:
                cost = directory / 'worker-replay-cost.json'
                result['worker_replay_cost'] = str(cost)
                validated = monotonic_ns()
                written = save()
                write_cost(cost, worker_receipt(Path(row['rank_business']).parent / CHILD,
                    rank=report['rank'], mode='strict' if strict else row['mode'], opened=opened, launched=launched,
                    joined=joined, validated=validated, published=monotonic_ns(), published_bytes=written,
                    artifacts={name: row[name] for name in names}, case=timing.get_case(case_name)))
        except Exception as error:
            result.update(verdict="FAIL", passed=False, error_type=type(error).__name__, error=str(error))
            try:
                result.update(partial_capture(row))
            except (OSError, ValueError, TypeError, AttributeError) as partial_error:
                result['partial_capture_error'] = str(partial_error)
            report.update(passed=False, execution_completed=False, failed_command=row["tag"])
            return result.get("returncode") or 1
        finally:
            result["finished_at"] = utc()
            save()
    report.update(passed=True, execution_completed=True)
    save()
    return 0


def main():
    worker_entry = monotonic_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-sha256", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    release = MatrixRelease(args.matrix, args.matrix_sha256, cloud=True)
    plan = release.plan
    worker_cost = ReplayCosts(args.rank, 'worker', 0, worker_entry, case=release.case) if release.case.context_operands else None
    key = (args.rank, args.unit, args.attempt)
    directory, rows = attempt_rows(plan, *key)
    owner = release.read(release.file("submission", *key))
    deadline = time.monotonic() + timing.REPLICA_IDENTITY_WAIT_SECONDS
    while not owner.get("replica_uid") and time.monotonic() < deadline:
        time.sleep(1)
        owner = json.loads(release.file("submission", *key).read_text())
    release.identified(owner, *key)
    directory.mkdir(parents=True, exist_ok=False)
    path = release.file("business", *key)
    report = {**release.identity(*key), "started_at": utc(), "passed": False, "execution_completed": False,
              "name": os.environ["KUBEBRAIN_RJOB_NAME"], "replica": os.environ["KUBEBRAIN_REPLICA_NAME"],
              "uid": owner["uid"], "replica_uid": owner["replica_uid"], "dependency": owner["dependency"], "loss": owner["loss"],
              "commands": [dict(row, verdict="NOT_RUN", returncode=None) for row in rows]}
    timing.write_json(path, report, exclusive=True)

    def save():
        timing.write_json(path, report)
        return path.stat().st_size

    try:
        with worker_cost.sources() if worker_cost else nullcontext():
            timing.require(owner["name"] == report["name"] and owner["replica"] == report["replica"] and owner["source_sha256"] == plan["source_sha256"] and
                       all(timing.verify_hashes(plan["source_sha256"]).values()), "Worker owner or source freeze changed")
        report["placement"] = placement(plan)
        timing.require(report["placement"]["node"] not in owner["excluded_nodes"], "Excluded task node")
        timing.require(owner["loss"] == release.attempt(*key) and owner["dependency"] == release.dependency(*key[:2]),
                       "Worker strict certificate or replacement decision changed")
        if owner["dependency"]:
            strict = release.linked(owner["dependency"], release.file("unit", args.rank, "strict"))
            check_board(strict["placement"], report["placement"])
        initial = release.artifacts.get(plan["rank_inputs"][str(args.rank)]["initial"]["path"])
        with worker_cost.sources() if worker_cost else nullcontext():
            report["initial_sha256"] = release.inputs(args.rank, initial)
            binding = release.context_binding(args.rank)
        return run_commands(rows, report, save, observe=lambda: placement(plan), binding=binding)
    except Exception as error:
        report.update(error=str(error), passed=False, execution_completed=False)
        return 1
    finally:
        report["finished_at"] = utc()
        with worker_cost.phase('final_publication') if worker_cost else nullcontext():
            written = save()
            if worker_cost:
                worker_cost.bytes['final_publication']['written'] += written
        if worker_cost:
            write_cost(directory / 'worker-window-cost.json', worker_cost.receipt())


if __name__ == "__main__":
    raise SystemExit(main())
