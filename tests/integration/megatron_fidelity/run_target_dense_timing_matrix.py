"""Run one formal Dense rank's twelve fresh processes and retain strict verdicts."""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic_ns

from replay_costs import CHILD, ReplayCosts, worker_receipt, write_cost

import target_dense_timing_matrix as timing
from target_timing_cases import get_case, socket_path


def run_strict_state_replay(matrix, rank, rows, report, save, runner=subprocess.run):
    """Require one untimed exact state replay before overlap timing windows."""
    opened = monotonic_ns()
    case = get_case(matrix["case"])
    timing.require(case.configuration is not None, "Strict state preflight requires case-bound operands")
    first = rows[0]
    command = list(first["command"])
    timing.require(command[0] == timing.PYTHON and "--timing-mode" in command,
                   "Overlap strict replay must derive from the registered fake worker command")
    del command[command.index("--timing-mode"):command.index("--timing-mode") + 2]
    strict_directory = Path(matrix["cloud_directory"]) / f"rank{rank}" / "strict_state_replay"
    output_directory = strict_directory / "samples"
    command[command.index("--output-directory") + 1] = str(output_directory)
    strict_directory.mkdir(parents=True, exist_ok=False)
    temporary = Path(os.environ.get("TMPDIR", "/workspace/tmp")) / "strict-state"
    timing.require(len(socket_path(temporary).encode()) <= 107, "Strict replay AF_UNIX socket path too long")
    temporary.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TMPDIR=str(temporary), TRITON_CACHE_DIR=str(temporary / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(temporary / "inductor"), PYTHONDONTWRITEBYTECODE="1")
    log = strict_directory / "strict.log"
    launched = monotonic_ns()
    with log.open("x") as stream:
        completed = runner(command, cwd=timing.TARGET, env=env, stdout=stream, stderr=subprocess.STDOUT)
    joined = monotonic_ns()
    timing.require(completed.returncode == 0, f"Overlap strict state replay failed; log={log}")
    business_path = output_directory / "business.json"
    audit_path = output_directory / "audit" / f"rank{rank}.json"
    timing.require(business_path.is_file() and audit_path.is_file(),
                   "Overlap strict state replay did not publish its business and audit reports")
    verdict = json.loads(business_path.read_text())
    comparison = verdict.get("comparison", {})
    steps = comparison.get("steps", [])
    if case.overlap_grad_reduce:
        policy_matches = (comparison.get("state_comparison_policy") ==
            "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions"
            and comparison.get("excluded_state_fields") == ["pre_dp_grads"])
    else:
        policy_matches = not comparison.get("excluded_state_fields") and all(
            step.get("fields_equal", {}).get("pre_dp_grads") is True for step in steps)
    timing.require(verdict.get("case") == case.name and verdict.get("passed")
                   and verdict.get("execution_completed") and comparison.get("exact")
                   and len(steps) == 15 and all(step.get("exact") for step in steps) and policy_matches,
                   "Strict replay did not exactly match native per-step state under the registered policy")
    result = {"passed": True, "execution_completed": True, "case": case.name, "rank": rank,
        "comparison": comparison, "business": str(business_path), "audit": str(audit_path),
        "business_sha256": timing.sha256(business_path), "audit_sha256": timing.sha256(audit_path),
        "command": command, "returncode": completed.returncode}
    report["strict_state_replay"] = result
    if case.context_operands:
        result["worker_replay_cost"] = str(strict_directory / "worker-replay-cost.json")
    validated = monotonic_ns()
    published_bytes = save()
    if case.context_operands:
        write_cost(strict_directory / 'worker-replay-cost.json', worker_receipt(output_directory / CHILD,
            rank=rank, mode='strict', opened=opened, launched=launched, joined=joined, validated=validated,
            published=monotonic_ns(), artifacts=dict(log=log, audit=audit_path, business=business_path),
            published_bytes=published_bytes))
    return result


def run_commands(rows, report, save, runner=subprocess.run):
    for ordinal, row in enumerate(rows):
        opened = monotonic_ns()
        result = report["commands"][ordinal]
        directory = Path(row["directory"])
        try:
            directory.mkdir(parents=True, exist_ok=False)
            temporary = Path(os.environ.get("TMPDIR", "/workspace/tmp")) / f"{ordinal:02d}"
            if row.get("case"):
                timing.require(len(socket_path(temporary).encode()) <= 107, "Worker AF_UNIX socket path too long")
            temporary.mkdir(parents=True, exist_ok=False)
            env = dict(os.environ, TMPDIR=str(temporary), TRITON_CACHE_DIR=str(temporary / "triton"),
                       TORCHINDUCTOR_CACHE_DIR=str(temporary / "inductor"), PYTHONDONTWRITEBYTECODE="1")
            result["started_at"] = datetime.now(timezone.utc).isoformat()
            launched = monotonic_ns()
            with Path(row["log"]).open("x") as output:
                completed = runner(row["command"], cwd=timing.TARGET, env=env,
                                   stdout=output, stderr=subprocess.STDOUT)
            joined = monotonic_ns()
            result["returncode"] = completed.returncode
            result["execution_completed"] = completed.returncode == 0
            profile = Path(row["profile"]) if row["profile"] else None
            result["profile_bytes"] = profile.stat().st_size if profile and profile.exists() else 0
            business = Path(row["rank_business"])
            trace = Path(row["trace"])
            if business.exists():
                verdict = json.loads(business.read_text())
                samples = verdict.get("samples", [])
                result.update(recorded_steps=verdict.get("recorded_steps"),
                              measured_steps=sum(bool(sample.get("measured")) for sample in samples),
                              coarse_records=sum(len(sample.get("commands", [])) for sample in samples),
                              pipeline_receives=verdict.get("pipeline_receives"),
                              strict_reductions=len(verdict.get("reductions", [])))
                result["rank_business_sha256"] = timing.sha256(business)
            if trace.exists():
                names = Counter(match.group(1) for line in trace.read_text().splitlines()
                                if (match := re.match(r"rank:\d+:([a-z_]+)\(", line)))
                result.update(raw_records=sum(names.values()), pp_records=sum(
                    names[name] for name in ("send_forward", "recv_forward", "send_backward", "recv_backward")))
            timing.require(completed.returncode == 0, f"Fake command exited {completed.returncode}; log={row['log']}")
            timing.require(business.is_file() and trace.is_file(), "Fake command did not publish business/trace outputs")
            result.update(timing.validate_capture(verdict, row, trace.read_text().splitlines()))
            timing.require(not row["expected"]["profile_required"] or result["profile_bytes"] > 0, "Missing/empty Nsight profile")
            result.update(verdict="PASS", passed=True)
            result["finished_at"] = datetime.now(timezone.utc).isoformat()
            if row.get('case') == 'dense_te_cp2':
                result['worker_replay_cost'] = str(directory / 'worker-replay-cost.json')
            validated = monotonic_ns()
            published_bytes = save()
            if 'worker_replay_cost' in result:
                write_cost(result['worker_replay_cost'], worker_receipt(business.parent / CHILD,
                    rank=row['rank'], mode=row['mode'], opened=opened, launched=launched, joined=joined,
                    validated=validated, published=monotonic_ns(), published_bytes=published_bytes,
                    artifacts=dict(log=row['log'], business=business, trace=trace, profile=profile)))
        except Exception as error:
            result.update(verdict="FAIL", passed=False, error_type=type(error).__name__, error=str(error),
                          finished_at=datetime.now(timezone.utc).isoformat())
            report.update(passed=False, execution_completed=False, failed_command=row["tag"])
            save()
            return result.get("returncode") or 1
    report.update(passed=True, execution_completed=True)
    save()
    return 0


def main():
    worker_entry = monotonic_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=timing.DEFAULT_MATRIX)
    parser.add_argument("--rank", type=int, choices=range(8), required=True)
    options = parser.parse_args()
    matrix_path = options.matrix.resolve()
    matrix = json.loads(matrix_path.read_text())
    timing.validate_matrix(matrix)
    case = get_case(matrix.get("case", "dense"))
    rank = options.rank
    worker_cost = ReplayCosts(rank, 'worker', 0, worker_entry) if case.context_operands else None
    timing.require(rank in range(case.world), "Rank outside case")
    directory = Path(matrix["cloud_directory"]) / f"rank{rank}"
    directory.mkdir(parents=True, exist_ok=False)
    business_path = timing.TASK / f"{case.prefix}_timing_business_{matrix['marker']}_rank{rank}.json"
    receipt_path = timing.TASK / f"{case.prefix}_timing_submission_{matrix['marker']}_rank{rank}.json"
    rows = [row for row in matrix["commands"] if row["rank"] == rank]
    report = {"rank": rank, "python": sys.version, "matrix": str(matrix_path), "receipt": str(receipt_path),
              "worker_node": os.environ.get("KUBEBRAIN_NODE_NAME"), "passed": False, "execution_completed": False,
              "scope": "Formal fake timing inputs and attribution controls; not a Q6 accuracy verdict.",
              "commands": [dict(row, verdict="NOT_RUN", passed=False, returncode=None, profile_bytes=0,
                                recorded_steps=None, measured_steps=None, coarse_records=None,
                                pp_records=None, raw_records=None, pipeline_receives=None, strict_reductions=None)
                           for row in rows]}
    timing.write_json(business_path, report, exclusive=True)

    def save():
        timing.write_json(directory / "business.json", report)
        timing.write_json(business_path, report)
        return (directory / "business.json").stat().st_size + business_path.stat().st_size

    try:
        with worker_cost.sources() if worker_cost else nullcontext():
            receipt = json.loads(receipt_path.read_text())
            timing.require(receipt["matrix_sha256"] == timing.sha256(matrix_path)
                           and receipt["source_sha256"] == matrix["source_sha256"], "Worker matrix/receipt mismatch")
            report["source_hash_verdict"] = timing.verify_hashes(receipt["source_sha256"])
            timing.require(all(report["source_hash_verdict"].values()), "Worker start source hashes changed")
            for alias, original in matrix["source_aliases"].items():
                timing.require(timing.sha256(alias) == receipt["source_sha256"][original], f"Published operand/qualification changed: {alias}")
        timing.require(report["worker_node"], "Missing KUBEBRAIN_NODE_NAME")
        timing.require(report["worker_node"] not in receipt["excluded_nodes"], "Worker scheduled on an excluded task node")
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip()
        report["gpu"] = gpu
        timing.require(len(gpu.splitlines()) == 1 and "H800" in gpu, "Worker requires exactly one H800")
        save()
        if case.configuration is not None:
            run_strict_state_replay(matrix, rank, rows, report, save)
        code = run_commands(rows, report, save)
    except Exception as error:
        report.update(passed=False, execution_completed=False, error_type=type(error).__name__, error=str(error))
        code = 1
    finally:
        with worker_cost.phase('final_publication') if worker_cost else nullcontext():
            written = save()
            if worker_cost:
                worker_cost.bytes['final_publication']['written'] += written
        if worker_cost:
            write_cost(directory / 'worker-window-cost.json', worker_cost.receipt())
    if code == 0:
        print("TARGET_DENSE_TIMING_MATRIX_WORKER_PASS", rank, 12, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
