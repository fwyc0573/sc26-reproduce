"""Compare every prepared Dense step with its unperturbed native reference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

from analyze_old_dense_controls import aggregate_runs, difference
from run_old_dense_native_controls import summarize_ranks


TRACE_MODES = {"on": ("event_on",), "on_nvtx": ("event_on_nvtx", "active_on_nvtx")}


def matched_steps(inputs, native, trace_root, required_modes=tuple(TRACE_MODES)):
    """Require the complete input matrix and select only native trace-off samples."""
    if not inputs.get("execution_completed") or not native.get("execution_completed"):
        raise ValueError("Complete prepared traces and native controls are required")
    for field in ("warmup_steps", "measured_steps", "repetitions"):
        if inputs[field] != native[field]:
            raise ValueError("Prepared traces and native windows differ: " + field)
    if (not required_modes or len(set(required_modes)) != len(required_modes)
            or not set(required_modes).issubset(TRACE_MODES)):
        raise ValueError("Simulation modes must be unique supported timed captures")
    warmup, measured, repetitions = (inputs[field] for field in
        ("warmup_steps", "measured_steps", "repetitions"))
    expected = {(rep, ordinal, rank, mode) for rep in range(repetitions)
                for ordinal in range(warmup, warmup + measured)
                for rank in range(4) for mode in required_modes}
    identities = [(row["repetition"], row["ordinal"], row["rank"], row["mode"])
                  for row in inputs["samples"]]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("Prepared traces have missing, duplicate or unexpected samples")
    controls = [row for row in native["commands"] if row["mode"] == "off"]
    if (len(controls) != repetitions
            or {row["repetition"] for row in controls} != set(range(repetitions))):
        raise ValueError("Native trace-off repetitions are incomplete or duplicated")
    references = {}
    for control in controls:
        if control["returncode"] != 0 or not control["results"]["qualified_work"]:
            raise ValueError("Native trace-off execution is unqualified")
        result = summarize_ranks(control["results"]["ranks"], warmup, measured)
        for ordinal, value in enumerate(result["distributed_step_ms"], start=warmup):
            references[control["repetition"], ordinal] = value
    records = defaultdict(list)
    for row in inputs["samples"]:
        identity = f"repetition{row['repetition']}_sample{row['ordinal']}"
        for mode in TRACE_MODES[row["mode"]]:
            field = "active_directory" if mode == "active_on_nvtx" else "event_directory"
            relative = Path(mode) / identity
            if Path(row[field]).parts[-2:] != relative.parts:
                raise ValueError("Prepared trace directory has a different sample identity")
            path = trace_root / relative
            if not (path / f"rank{row['rank']}.txt").is_file():
                raise ValueError("Prepared trace file is missing: " + str(path))
            records[mode, row["repetition"], row["ordinal"]].append(row["rank"])
    return [{"mode": mode, "repetition": rep, "ordinal": ordinal,
             "trace_directory": str(trace_root / mode / f"repetition{rep}_sample{ordinal}"),
             "actual_ms": references[rep, ordinal]}
            for mode, rep, ordinal in sorted(records)]


def summarize_comparisons(samples, tolerance):
    """Keep modes separate and retain run spread alongside median comparisons."""
    groups = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        groups[sample["mode"]][sample["repetition"]].append(sample)
    result = {}
    for mode, repetitions in groups.items():
        runs = [{"repetition": rep, "samples": rows}
                for rep, rows in sorted(repetitions.items())]
        predicted = aggregate_runs(runs, lambda sample: sample["predicted_ms"])
        actual = aggregate_runs(runs, lambda sample: sample["actual_ms"])
        comparison = difference(predicted["median_ms"], actual["median_ms"])
        relative = comparison["relative_difference_percent"]
        result[mode] = {"predicted": predicted, "actual": actual, "comparison": comparison,
                        "within_step_tolerance": relative is not None and relative <= tolerance * 100}
    return result


def execute_step(sample, schedule_directory, output_directory, allreduce_measurements=None):
    """Use a fresh simulator process for each step and retain its complete timeline."""
    destination = output_directory / sample["mode"] / (
        f"repetition{sample['repetition']}_sample{sample['ordinal']}")
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / "simulation.json"
    command = [sys.executable, str(Path(__file__).with_name("simulate_trace_step.py")),
               "--trace-directory", sample["trace_directory"],
               "--schedule-directory", str(schedule_directory), "--report", str(report_path),
               "--world-size", "4", "--local-size", "4", "--pp-size", "2", "--tp-size", "1",
               "--exp-size", "1", "--microbatches", "4"]
    if allreduce_measurements is not None:
        command[1] = str(Path(__file__).with_name("simulate_dense_measured_allreduce.py"))
        command[2:2] = ["--allreduce-measurements", str(allreduce_measurements.resolve())]
    with (destination / "simulation.log").open("x") as output:
        subprocess.run(command, cwd=destination, stdout=output, stderr=subprocess.STDOUT, check=True)
    simulation = json.loads(report_path.read_text())
    if not simulation["execution_completed"] or {row["rank"] for row in simulation["ranks"]} != set(range(4)):
        raise ValueError("Simulator did not complete all four ranks")
    return dict(sample, **difference(simulation["distributed_step_ms"], sample["actual_ms"]),
                command=command, simulation_report=str(report_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-inputs", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--native-controls", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=tuple(TRACE_MODES), default=tuple(TRACE_MODES))
    parser.add_argument("--step-relative-tolerance", type=float, default=0.10)
    parser.add_argument("--allreduce-measurements", type=Path)
    options = parser.parse_args()
    inputs = json.loads(options.simulation_inputs.read_text())
    native = json.loads(options.native_controls.read_text())
    steps = matched_steps(inputs, native, options.trace_root.resolve(), options.modes)
    output_directory = options.output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=False)
    report = {"scope": "Step comparisons only; compute qualification and observer/replay RCA remain separate.",
              "python": sys.version, "simulation_inputs": str(options.simulation_inputs.resolve()),
              "native_controls": str(options.native_controls.resolve()),
              "native_mode": "off", "step_relative_tolerance": options.step_relative_tolerance,
              "expected_steps": len(steps), "samples": []}
    if options.allreduce_measurements is not None:
        report["allreduce_measurements"] = str(options.allreduce_measurements.resolve())
    for sample in steps:
        report["samples"].append(execute_step(sample, options.schedule_directory.resolve(), output_directory,
                                              options.allreduce_measurements))
        (output_directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        print("DENSE_STEP_COMPARED", sample["mode"], sample["repetition"], sample["ordinal"], flush=True)
    report["modes"] = summarize_comparisons(report["samples"], options.step_relative_tolerance)
    report["execution_completed"] = True
    (output_directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with options.local_report.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
