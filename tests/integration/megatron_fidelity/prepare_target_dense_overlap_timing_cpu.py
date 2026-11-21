"""Prepare all-rank CPU and replay-fixture readiness for Dense overlap timing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import target_dense_timing_matrix as timing
from target_timing_cases import get_case


def run_probe(name, command, root, environment):
    log = root / f"{name}.log"
    with log.open("x") as output:
        result = subprocess.run(command, cwd=timing.ROOT, env=environment,
                                stdout=output, stderr=subprocess.STDOUT)
    timing.require(result.returncode == 0, f"{name} failed; inspect {log}")
    return {"name": name, "command": command, "returncode": result.returncode,
            "log": str(log), "log_sha256": timing.sha256(log)}


def source_paths(case, target):
    integration = Path(__file__).resolve().parent
    paths = timing.task_module_sources([Path(__file__),
        integration / "probe_target_gradient_buckets.py",
        integration / "probe_target_dense_replay.py"])
    paths.update(target.rglob("*.py"))
    paths.update(integration / name for name in (
        "prepare_target_overlap_cpu.py", "capture_target_native.py", "target_dense_replay.py",
        "dense_reduction_replay.py", "target_work_audit.py", "target_timing_cases.py",
        "probe_target_capture.py", "audit_old_dense_work.py", "compare_dense_work_audits.py"))
    root = timing.ROOT
    paths.update(root / "megatron/profiler" / name for name in ("core020_capture.py", "cmd.py"))
    paths.add(case.configuration.resolve())
    return sorted(path.resolve() for path in paths)


def prepare(case_name, target_source, temporary_directory, native_cpu_output, output):
    case = get_case(case_name)
    timing.require(case.name == "dense_overlap", "This readiness entry point is assigned to dense_overlap")
    target = Path(target_source).resolve()
    temporary = Path(temporary_directory).resolve()
    temporary.mkdir(parents=True, exist_ok=False)
    short_tmp = temporary / "tmp"
    short_tmp.mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TMPDIR"] = str(short_tmp)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(short_tmp),
                       PYTHONDONTWRITEBYTECODE="1")
    integration = Path(__file__).resolve().parent
    cpu_report = Path(native_cpu_output).resolve()
    bucket_report = temporary / "gradient-buckets.json"
    replay_report = temporary / "dense-replay.json"
    replay_directory = temporary / "dense-replay"
    commands = [
        [timing.PYTHON, "-B", str(integration / "prepare_target_overlap_cpu.py"),
         "--case", case.name, "--target-source", str(target),
         "--temporary-directory", str(temporary / "native-prepare"), "--output", str(cpu_report)],
        [timing.PYTHON, "-B", str(integration / "probe_target_gradient_buckets.py"),
         "--target-source", str(target), "--output", str(bucket_report)],
        [timing.PYTHON, "-B", str(integration / "probe_target_dense_replay.py"),
         "--target-source", str(target), "--directory", str(replay_directory),
         "--output", str(replay_report)],
    ]
    probes = [run_probe(name, command, temporary, environment) for name, command in zip(
        ("native_cpu_preparation", "gradient_bucket_fixture", "dense_state_replay_fixture"), commands, strict=True)]
    native_cpu = json.loads(cpu_report.read_text())
    bucket = json.loads(bucket_report.read_text())
    replay = json.loads(replay_report.read_text())
    timing.require(native_cpu["passed"] and native_cpu["execution_completed"]
                   and native_cpu["case"] == case.name and native_cpu["world_size"] == case.world,
                   "All-rank native CPU preparation is incomplete")
    timing.require(bucket["passed"] and bucket["execution_completed"]
                   and bucket["bucket_replay_fixture"]["passed"]
                   and bucket["bucket_replay_fixture"]["production_replay_patch_installed"]
                   and bucket["bucket_replay_fixture"]["async_work_handle_preserved"]
                   and bucket["bucket_replay_fixture"]["ddp_wait_completed_each_reduction"],
                   "Pinned target bucket replay fixture is incomplete")
    timing.require(replay["passed"] and replay["execution_completed"],
                   "Pinned target Dense state/pipeline replay fixture is incomplete")
    paths = source_paths(case, target)
    timing.verify_readable(paths)
    report = {"case": case.name, "target_source": str(target),
        "target_commit": json.loads(case.configuration.read_text())["target_commit"],
        "execution_completed": True, "passed": True,
        "native_cpu_preparation": {"passed": True, "report": str(cpu_report),
            "report_sha256": timing.sha256(cpu_report), "ranks": case.world},
        "bucket_fixture": {"passed": True, "report": str(bucket_report),
            "report_sha256": timing.sha256(bucket_report),
            "cases": len(bucket["cases"]), "replay": bucket["bucket_replay_fixture"]},
        "replay": {"passed": True, "report": str(replay_report),
            "report_sha256": timing.sha256(replay_report), "cases": len(replay["cases"])},
        "probes": probes, "python": sys.version,
        "source_sha256": {str(path): timing.sha256(path) for path in paths}}
    output_path = Path(output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timing.write_json(output_path, report, exclusive=True)
    timing.require(all(timing.verify_hashes(report["source_sha256"]).values()),
                   "CPU readiness source freeze changed during preparation")
    print("TARGET_DENSE_OVERLAP_TIMING_CPU_READY", output_path, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="dense_overlap")
    parser.add_argument("--target-source", type=Path, default=timing.TARGET)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--native-cpu-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    prepare(options.case, options.target_source, options.temporary_directory,
            options.native_cpu_output, options.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
