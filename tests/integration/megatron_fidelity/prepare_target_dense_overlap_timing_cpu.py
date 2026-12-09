"""Prepare CPU readiness for registered timing cases with frozen arguments."""

import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import target_dense_timing_matrix as timing
from target_timing_cases import fit_cpu_paths, get_case


def run_probe(name, command, root, environment):
    log = root / f"{name}.log"
    with log.open("x") as output:
        result = subprocess.run(command, cwd=timing.ROOT, env=environment,
                                stdout=output, stderr=subprocess.STDOUT)
    timing.require(result.returncode == 0, f"{name} failed; inspect {log}")
    return {"name": name, "command": command, "returncode": result.returncode,
            "log": str(log), "log_sha256": timing.sha256(log)}


def source_paths(case, target, probe_scripts, *, include_memory=False):
    paths = timing.task_module_sources([Path(__file__), *probe_scripts], include_memory=include_memory)
    # The native preparation probe runs the all-rank capture as a subprocess, so import tracing
    # cannot reach it even though the readiness evidence comes out of it.
    capture = Path(__file__).with_name("capture_target_native.py").resolve()
    paths.update(timing.task_module_sources([capture], include_memory=include_memory))
    paths.add(timing.ROOT / "megatron-sim-engine/src/core/simu_engine.py")
    paths.update(target.rglob("*.py"))
    paths.update(timing.ROOT / "megatron/profiler" / name for name in (
        "core020_capture.py", "cp_primitives.py", "cmd.py"
    ))
    paths.add(case.configuration.resolve())
    return sorted(timing.execution_source_paths(paths))


def capture_fixture_ready(capture):
    cells = Counter((row["record_overlap_events"], row["timing_mode"], row["stage"])
                    for row in capture["cases"])
    expected = Counter(product((False, True), timing.MODES, (0, 1)))
    timing.require(capture["passed"] and capture["execution_completed"] and cells == expected,
                   f"Incomplete capture seam fixture: missing {list((expected - cells).elements())}, "
                   f"extra {list((cells - expected).elements())}")


def source_manifest(paths, children):
    hashes = {str(path): timing.sha256(path) for path in paths}
    for child in children:
        for path, observed in timing.execution_source_hashes(child["source_sha256"]).items():
            timing.require(hashes.setdefault(path, observed) == observed,
                           f"CPU readiness probes observed different digests for {path}")
    for path in timing.local_execution_sources(hashes):
        if str(path) not in hashes:
            hashes[str(path)] = timing.sha256(path)
    timing.verify_readable(hashes)
    timing.require(all(timing.verify_hashes(hashes).values()),
                   "CPU readiness source freeze changed during preparation")
    return hashes


def prepare(case_name, target_source, temporary_directory, native_cpu_output, output, *, fit_preparation=False, memory_marker=None, recording_marker=None):
    case = get_case(case_name)
    if memory_marker is not None or recording_marker is not None:
        from target_timing_cases import FIT_STEPS
        window = case.operand_window(FIT_STEPS, memory_marker=memory_marker, recording_marker=recording_marker)
    timing.require(case.configuration is not None, "CPU readiness requires frozen training arguments")
    target = Path(target_source).resolve()
    cpu_report = Path(native_cpu_output).resolve()
    output_path = Path(output).resolve()
    for destination in (cpu_report, output_path):
        destination.parent.mkdir(parents=True, exist_ok=True)
        timing.verify_traversable(destination)
        timing.require(not destination.exists(), f"CPU publication already exists: {destination}")
    temporary = Path(temporary_directory).resolve()
    temporary.mkdir(parents=True, exist_ok=False)
    short_tmp = temporary / "tmp"
    short_tmp.mkdir()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(short_tmp),
                       PYTHONDONTWRITEBYTECODE="1", MASTER_ADDR="127.0.0.1")
    environment.update(case.worker_environment)
    integration = Path(__file__).resolve().parent
    capture_report = temporary / "capture-seams.json"
    bucket_report = temporary / "gradient-buckets.json"
    replay_report = temporary / ("dense-replay.json" if case.family == "dense" else "qwen-parallel-replay.json")
    replay_directory = temporary / ("dense-replay" if case.family == "dense" else "qwen-parallel-replay")
    dense_report = temporary / "qwen-overlap-replay.json"
    constructor_report = temporary / "model-constructors.json"
    commands = [[timing.PYTHON, "-B", str(integration / "prepare_target_overlap_cpu.py"),
         "--case", case.name, "--target-source", str(target),
         "--temporary-directory", str(temporary / "native-prepare"), "--output", str(cpu_report)],
        [timing.PYTHON, "-B", str(integration / "probe_target_capture.py"),
         "--target-source", str(target), "--output", str(capture_report)]]
    if recording_marker is not None:
        commands[0].extend(("--recording-marker", recording_marker))
    names = ["native_cpu_preparation", "capture_seam_fixture"]
    if case.overlap_grad_reduce:
        commands.append([timing.PYTHON, "-B", str(integration / "probe_target_gradient_buckets.py"),
            "--target-source", str(target), "--output", str(bucket_report)])
        names.append("gradient_bucket_fixture")
    if case.dense_te:
        commands.append([timing.PYTHON, "-B", str(integration / "probe_target_model_constructors.py"),
            "--target-source", str(target), "--ready-report", str(cpu_report), "--world-size", str(case.world),
            "--temporary-directory", str(short_tmp), "--output", str(constructor_report),
            *(["--fit-readback"] if fit_preparation else [])])
        names.append("model_constructors")
    if case.family == "dense":
        commands.append(
            [timing.PYTHON, "-B", str(integration / "probe_target_dense_replay.py"),
             "--target-source", str(target), "--directory", str(replay_directory),
             "--case", case.name,
             "--output", str(replay_report)])
        names.append("dense_state_replay_fixture")
    else:
        commands.extend([
            [timing.PYTHON, "-B", str(integration / "probe_target_qwen_parallel_replay.py"),
             "--target-source", str(target), "--output-directory", str(replay_directory),
             "--report", str(replay_report)],
            [timing.PYTHON, "-B", str(integration / "probe_target_qwen_overlap_replay.py"),
             "--case", case.name, "--directory", str(temporary / "qwen-overlap-replay"),
             "--output", str(dense_report)]])
        names.extend(["qwen_parallel_replay_fixture", "qwen_overlap_replay_fixture"])
    probes = [run_probe(name, command, temporary, environment)
              for name, command in zip(names, commands, strict=True)]
    native_cpu = json.loads(cpu_report.read_text())
    timing.require(native_cpu["passed"] and native_cpu["execution_completed"]
                   and native_cpu["case"] == case.name and native_cpu["world_size"] == case.world,
                   "All-rank native CPU preparation is incomplete")
    if recording_marker is not None:
        from target_timing_cases import check_operand_identity
        check_operand_identity(window, native_cpu)
    capture = json.loads(capture_report.read_text())
    capture_fixture_ready(capture)
    probe_reports = {"capture_fixture": {"passed": True, "report": str(capture_report),
            "report_sha256": timing.sha256(capture_report), "cases": len(capture["cases"])}}
    children = [native_cpu]
    if case.overlap_grad_reduce:
        bucket = json.loads(bucket_report.read_text())
        timing.require(bucket["passed"] and bucket["execution_completed"]
                       and bucket["bucket_replay_fixture"]["passed"]
                       and bucket["bucket_replay_fixture"]["production_replay_patch_installed"]
                       and bucket["bucket_replay_fixture"]["async_work_handle_preserved"]
                       and bucket["bucket_replay_fixture"]["ddp_wait_completed_each_reduction"],
                       "Pinned target bucket replay fixture is incomplete")
        children.append(bucket)
        probe_reports["bucket_fixture"] = {"passed": True, "report": str(bucket_report),
            "report_sha256": timing.sha256(bucket_report), "cases": len(bucket["cases"]),
            "replay": bucket["bucket_replay_fixture"]}
    if case.dense_te:
        constructors = json.loads(constructor_report.read_text())
        timing.require(constructors["passed"] and constructors["execution_completed"]
                       and constructors["case"] == case.name and constructors["arguments"] == native_cpu["arguments"]
                       and [s["rank"] for s in constructors["stages"]] == list(range(case.world)),
                       "Pinned target TE constructors are incomplete")
        children.append(constructors)
        probe_reports["constructors"] = constructors
    if case.family == "dense":
        replay = json.loads(replay_report.read_text())
        timing.require(replay["passed"] and replay["execution_completed"]
                       and [row["stage"] for row in replay["cases"]] == list(range(case.pp)),
                       "Pinned target Dense state/pipeline replay fixture is incomplete")
        children.append(replay)
        probe_reports.update(
            replay={"passed": True, "report": str(replay_report),
                "report_sha256": timing.sha256(replay_report), "cases": len(replay["cases"])})
        if case.pp > 2:
            probe_reports["replay"]["pipeline_receives_by_stage"] = [row["receives_preserved"] for row in replay["cases"]]
    else:
        parallel = json.loads(replay_report.read_text())
        timing.require(parallel["passed"] and parallel["execution_completed"]
                       and parallel["timed_parallel_replay_boundaries_exact"] == 40
                       and parallel["timed_parallel_metadata_records"] == 40,
                       "Pinned target Qwen parallel replay fixture is incomplete")
        dense = json.loads(dense_report.read_text())
        timing.require(dense["passed"] and dense["execution_completed"] and dense["case"] == case.name
                       and dense["cases"] and all(row["passed"] for row in dense["cases"])
                       and {row["mode"] for row in dense["cases"]} == {"operand", "timed"},
                       "Pinned target Qwen overlap reduction replay fixture is incomplete")
        children.append(parallel)
        probe_reports.update(parallel_replay={"passed": True, "report": str(replay_report),
            "report_sha256": timing.sha256(replay_report),
            "timed_parallel_replay_boundaries_exact": parallel["timed_parallel_replay_boundaries_exact"],
            "timed_parallel_metadata_records": parallel["timed_parallel_metadata_records"]},
            dense_replay={**dense, "report": str(dense_report),
                "report_sha256": timing.sha256(dense_report)})
    paths = source_paths(case, target, [Path(command[2]) for command in commands], include_memory=memory_marker is not None)
    report = {"case": case.name, "target_source": str(target),
        "target_commit": json.loads(case.configuration.read_text())["target_commit"],
        "execution_completed": True, "passed": True, "native_cpu_preparation": {
            "passed": True, "report": str(cpu_report), "report_sha256": timing.sha256(cpu_report), "ranks": case.world},
        "probes": probes, "python": sys.version, **probe_reports,
        "source_sha256": source_manifest(paths, children)}
    if memory_marker is not None:
        from memory_pilot import operand_identity
        report.update(operand_identity(case.operand_window(FIT_STEPS, memory_marker=memory_marker)))
    if recording_marker is not None:
        report.update(window.recording_identity, pilot_steps=window.steps)
    timing.write_json(output_path, report, exclusive=True)
    print("TARGET_OVERLAP_TIMING_CPU_READY", case.name, output_path, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--target-source", type=Path, default=timing.TARGET)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--fit-preparation", action="store_true",
                        help="Publish only generic CPU readiness at this fit case's worker-readable paths")
    parser.add_argument("--recording-marker", help="Prepare fresh measurement arguments, readiness and (CP2) wire proof")
    parser.add_argument("--memory-pilot", metavar="MARKER", help="Prepare this checkout for the memory protocol")
    parser.add_argument("--native-cpu-output", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if (options.memory_pilot or options.recording_marker is not None) and not options.fit_preparation:
        parser.error("marked readiness requires --fit-preparation")
    if options.fit_preparation:
        if options.native_cpu_output or options.output:
            parser.error("--fit-preparation uses the registered argument and aggregate destinations")
        options.native_cpu_output, options.output = fit_cpu_paths(
            options.case, memory_marker=options.memory_pilot, recording_marker=options.recording_marker)
    elif not (options.native_cpu_output and options.output):
        parser.error("provide --native-cpu-output and --output, or use --fit-preparation")
    prepare(options.case, options.target_source, options.temporary_directory,
            options.native_cpu_output, options.output, fit_preparation=options.fit_preparation, memory_marker=options.memory_pilot,
            recording_marker=options.recording_marker)
    if options.recording_marker is not None and get_case(options.case).context_operands:
        from fit_wire_preparation import prepare_wire
        case = get_case(options.case)
        prepare_wire(case, dict(cpu_arguments_path=options.native_cpu_output, cpu_readiness_path=options.output),
                     None, options.temporary_directory, window=case.operand_window(2, recording_marker=options.recording_marker))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
