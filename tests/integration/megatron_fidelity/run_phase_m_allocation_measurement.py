"""Observe one real diagnostic child group through the unchanged capture runner."""

from time import monotonic_ns

_ENTRY_NS = monotonic_ns()

import argparse
import json
import os
from pathlib import Path
import subprocess

from prepare_phase_m_allocation_measurement import (
    _sha256_bytes, check_plan, read, ref, timing, utc, write_validation_summary,
)
from run_target_dense_timing_matrix import placement, run_commands


def run(plan, runner=subprocess.run, observe=placement):
    entry = monotonic_ns()
    check_plan(plan)
    timing.require(read(plan["plan_path"]) == plan, "Published diagnostic plan differs")
    owner = read(plan["receipt_path"])
    name, replica = os.environ["KUBEBRAIN_RJOB_NAME"], os.environ["KUBEBRAIN_REPLICA_NAME"]
    timing.require(owner.get("name") == name and owner.get("uid")
                   and owner["source_sha256"] == plan["source_sha256"]
                   and owner["matrix_sha256"] == timing.sha256(plan["plan_path"]),
                   "Diagnostic owner is not identified or differs from plan; no GPU wait is permitted")
    checked = monotonic_ns()
    report = {key: plan[key] for key in ("format", "case", "marker", "rank", "unit",
              "residual_policy_missing", "missing_residual_policies", "declared_residual_policies", "residual_policy_evaluated")}
    report.update(passed=False, execution_completed=False, formal_accuracy_passed=False, formal_eligible=False,
        plan_sha256=timing.sha256(plan["plan_path"]), started_at=utc(),
        owner={"name": name, "uid": owner["uid"], "replica": replica},
        observations=plan["observation_path"],
        commands=[dict(row, verdict="NOT_RUN", returncode=None) for row in plan["commands"]],
        timing_scope="Monotonic worker spans are observations, not operational upper bounds. "
                     "Container startup and the tail after journal publication require the terminal container window.")
    report_path, journal_path = Path(plan["local_report"]), Path(plan["observation_path"])
    with journal_path.open("x") as journal:
        def event(kind, start, end, **fields):
            row = {"kind": kind, "start_ns": start, "end_ns": end, "elapsed_ns": end - start,
                   "plan_sha256": report["plan_sha256"], **fields}
            journal.write(json.dumps(row, allow_nan=False) + "\n")
            journal.flush()

        event("worker_entry", _ENTRY_NS, entry, pid=os.getpid(), clock="time.monotonic_ns")
        event("plan_and_owner_check", entry, checked)
        joined, validated = {}, set()
        publications = 0

        def save():
            nonlocal publications
            opened = monotonic_ns()
            for ordinal, row in enumerate(report["commands"]):
                if ordinal in joined and ordinal not in validated and row["verdict"] in ("PASS", "FAIL"):
                    event("validation", joined[ordinal], opened, ordinal=ordinal, verdict=row["verdict"],
                          capture_validation_attempted=row.get("returncode") == 0,
                          scope="After child completion through verdict: callback bookkeeping, JSON/trace readback, "
                                "strict_verdict/validate_capture and artifact hashing; child failure skips capture validation")
                    validated.add(ordinal)
            timing.write_json(report_path, report, exclusive=publications == 0)
            published = monotonic_ns()
            event("publication", opened, published, ordinal=publications, bytes=report_path.stat().st_size,
                  report=ref(report_path))
            publications += 1
            return report_path.stat().st_size

        def child(command, **kwargs):
            ordinal = next(i for i, row in enumerate(report["commands"]) if row["verdict"] == "RUNNING")
            started = monotonic_ns()
            result, error = None, None
            try:
                result = runner(command, **kwargs)
                return result
            except BaseException as failure:
                error = {"type": type(failure).__name__, "message": str(failure)}
                raise
            finally:
                finished = monotonic_ns()
                joined[ordinal] = finished
                event("child", started, finished, ordinal=ordinal, command=command, cwd=str(kwargs["cwd"]),
                      log=plan["commands"][ordinal]["log"], returncode=getattr(result, "returncode", None), error=error,
                      temporary={key: kwargs["env"][key] for key in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")},
                      scope="Full subprocess call including process startup, child publication, exit and Nsight flush")

        code = 1
        try:
            save()
            opened = monotonic_ns()
            native_business = Path(plan["native_directory"]) / "business.json"
            timing.require(timing.sha256(native_business) == plan["native_business"]["sha256"],
                           "Cloud/local native business identity differs; prepare inputs before allocation")
            qualified = read(plan["qualification_report"])
            initial, = (row for row in qualified["initial_states"] if row["rank"] == plan["rank"])
            stat = Path(initial["path"]).stat()
            timing.require((stat.st_size, stat.st_mtime_ns) == (initial["bytes"], initial["mtime_ns"])
                           and initial["model_optimizer_rng_scheduler_exact"] is True,
                           "Native initialization differs from CPU qualification")
            report["initial_state"] = initial
            report["native_business"] = ref(native_business)
            report["placement"] = observe(plan)
            timing.require(report["placement"]["node"] not in owner["excluded_nodes"], "Excluded diagnostic task node")
            event("worker_preflight", opened, monotonic_ns(), native_business=report["native_business"], initial_state=initial)
            directory = Path(plan["cloud_directory"]) / "capture"
            directory.mkdir(parents=True, exist_ok=False)
            code = run_commands(plan["commands"], report, save, runner=child, observe=lambda: observe(plan))
        except Exception as error:
            report.update(passed=False, execution_completed=False, error_type=type(error).__name__, error=str(error))
        finally:
            opened = monotonic_ns()
            report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
            report["passed"] = report["passed"] and report["source_hashes_unchanged"]
            report["execution_completed"] = report["execution_completed"] and report["source_hashes_unchanged"]
            event("source_recheck", opened, monotonic_ns(), unchanged=report["source_hashes_unchanged"])
            report["finished_at"] = utc()
            save()
            summary = None
            summary_ref = None
            journal_prefix_sha256 = None
            if report["passed"]:
                try:
                    journal_prefix_sha256 = _sha256_bytes(journal_path.read_bytes())
                    summary, summary_ref = write_validation_summary(plan, report, journal_prefix_sha256)
                except Exception as error:
                    report.update(passed=False, execution_completed=False,
                                  validation_summary_error_type=type(error).__name__,
                                  validation_summary_error=str(error))
                    save()
            completion = {"report": ref(report_path), "publication_count": publications,
                          "passed": report["passed"],
                          "scope": "Through final report publication; final journal append/close and process exit remain in container window"}
            if summary is not None:
                completion.update(summary=summary_ref, summary_sha256=summary["summary_sha256"],
                                  journal_prefix_sha256=summary["journal_prefix_sha256"])
            event("worker_report_complete", _ENTRY_NS, monotonic_ns(), **completion)
    return code if report["passed"] else (code or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    timing.require(plan["plan_path"] == str(args.plan.resolve()), "Foreign diagnostic plan path")
    return run(plan)


if __name__ == "__main__":
    raise SystemExit(main())
