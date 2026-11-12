"""Compare complete Dense fake controls with qualified native GPU activity."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sqlite3
import sys

from analyze_nsys_launches import analyze, summarize
from analyze_old_dense_native_controls import PHASE_OPERATIONS
from build_active_compute_trace import trace_utils


MODES = ("off", "on", "nvtx", "on_nvtx")
PHASE_BY_OPERATION = {op: phase for phase, ops in PHASE_OPERATIONS.items() for op in ops}


def difference(predicted, actual):
    """Keep zero-reference relative differences undefined."""
    signed = predicted - actual
    return {"predicted_ms": predicted, "actual_ms": actual,
            "signed_difference_ms": signed, "absolute_difference_ms": abs(signed),
            "relative_difference_percent": abs(signed) / abs(actual) * 100 if actual else None}


def trace_totals(lines):
    """Report existing coarse event spans without interpreting them as GPU active time."""
    phases = {phase: 0.0 for phase in PHASE_OPERATIONS}
    operations = defaultdict(float)
    for line in lines:
        _, name, fields = trace_utils.parse_trace_line(line)
        if name in PHASE_BY_OPERATION:
            duration = fields["duration"]
            if duration is None:
                raise ValueError("A timed fake trace has an undefined command duration")
            operations[name] += duration
            phases[PHASE_BY_OPERATION[name]] += duration
    return {"total_ms": sum(phases.values()), "phases_ms": phases,
            "operations_ms": dict(operations),
            "scope": "Raw CMD elapsed spans; strict experimental replay may occur inside them."}


def summarize_step(step, trace_lines):
    """Keep the all-step active union independent of overlapping phase totals."""
    unclassified = [row for row in step["activities"]
                    if row["kind"] == "compute" and row["op"] not in PHASE_BY_OPERATION]
    phases = {phase: summarize([row for row in step["activities"]
        if row["kind"] == "compute" and row["op"] in operations])
        for phase, operations in PHASE_OPERATIONS.items()}
    by_command = defaultdict(list)
    for row in step["activities"]:
        if row["kind"] == "compute":
            by_command[row["cmd_uid"]].append(row)
    commands = []
    for line in trace_lines:
        _, name, fields = trace_utils.parse_trace_line(line)
        if name not in PHASE_BY_OPERATION:
            continue
        activities = by_command[fields["cmd_uid"]]
        active = summarize(activities)["active_ms"]
        span = ((max(row["end_ns"] for row in activities)
                 - min(row["start_ns"] for row in activities)) / 1e6 if activities else 0.0)
        commands.append({"name": name, "cmd_uid": fields["cmd_uid"],
            "event_ms": fields["duration"], "compute_active_ms": active,
            "compute_execution_span_ms": span,
            "event_minus_compute_active_ms": fields["duration"] - active})
    return {"qualified": step["qualified"] and not unclassified,
            "compute": step["compute"], "phases": phases,
            "communication": step["communication"], "replay_io": step["replay_io"],
            "unknown_activity_count": len(step["unknown_activities"]),
            "unclassified_compute_count": len(unclassified),
            "unknown_activity_examples": step["unknown_activities"][:8],
            "unclassified_compute_examples": unclassified[:8],
            "same_capture_commands": commands}


def validate_controls(fake, native, native_compute):
    """Require all accepted repetitions, ranks, modes and matched windows."""
    if not (fake.get("execution_completed") and fake.get("strict_work_qualified")
            and native.get("execution_completed") and native_compute.get("qualified_compute")):
        raise ValueError("Complete strict fake and qualified native controls are required")
    for field in ("warmup_steps", "measured_steps", "repetitions"):
        if fake[field] != native[field]:
            raise ValueError("Native/fake measurement windows differ: " + field)
    if len(native_compute["repetitions"]) != native["repetitions"]:
        raise ValueError("Native compute repetitions are incomplete")
    ranks = {row["rank"] for row in native_compute["repetitions"][0]["ranks"]}
    for repetition in native_compute["repetitions"]:
        identities = [row["rank"] for row in repetition["ranks"]]
        if len(identities) != len(ranks) or set(identities) != ranks:
            raise ValueError("Native compute ranks are incomplete or duplicated")
    expected = {(repetition, rank, mode) for repetition in range(fake["repetitions"])
                for rank in ranks for mode in MODES}
    captures = [row for row in fake["commands"] if "rank" in row]
    identities = [(row["repetition"], row["rank"], row["mode"]) for row in captures]
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError("Fake controls have missing, duplicate or unexpected captures")
    if any(row.get("returncode") != 0 for row in fake["commands"]):
        raise ValueError("A fake capture or Nsight export did not complete")
    if any(not row["results"]["qualified_work"] for row in captures):
        raise ValueError("A fake capture has unmatched native work")
    return captures, sorted(ranks)


def aggregate_runs(runs, field):
    """Form complete-step totals before within-run and across-run medians."""
    medians = [median(field(sample) for sample in run["samples"]) for run in runs]
    return {"median_ms": median(medians), "run_medians_ms": medians,
            "run_ranges_ms": [[min(field(sample) for sample in run["samples"]),
                               max(field(sample) for sample in run["samples"])] for run in runs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-controls", type=Path, required=True)
    parser.add_argument("--native-controls", type=Path, required=True)
    parser.add_argument("--native-compute", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--compute-relative-tolerance", type=float, required=True)
    options = parser.parse_args()
    if options.compute_relative_tolerance < 0:
        parser.error("compute tolerance must be nonnegative")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    fake = json.loads(options.fake_controls.read_text())
    native = json.loads(options.native_controls.read_text())
    native_compute = json.loads(options.native_compute.read_text())
    captures, ranks = validate_controls(fake, native, native_compute)
    report = {"python": sys.version, "fake_controls": str(options.fake_controls),
        "native_controls": str(options.native_controls),
        "native_compute": str(options.native_compute), "runs": [], "ranks": [],
        "compute_relative_tolerance": options.compute_relative_tolerance,
        "scope": "Active-time numerical comparison; observer uncertainty and simulator step acceptance remain separate."}
    for item in captures:
        capture = json.loads((cloud / item["tag"] / "samples.json").read_text())
        samples = capture["samples"]
        if [row["ordinal"] for row in samples] != list(range(fake["warmup_steps"] + fake["measured_steps"])):
            raise ValueError("Capture sample identities are incomplete: " + item["tag"])
        if any(row["measured"] != (row["ordinal"] >= fake["warmup_steps"]) for row in samples):
            raise ValueError("Capture measurement window differs: " + item["tag"])
        observed = {}
        if item["mode"] in ("nvtx", "on_nvtx"):
            with sqlite3.connect("file:" + str(cloud / (item["tag"] + ".sqlite")) + "?mode=ro", uri=True) as conn:
                analysis = analyze(conn, "dense_fake_sample")
            for step in analysis["steps"]:
                fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
                ordinal = int(fields["sample"])
                if int(fields["rank"]) != item["rank"] or ordinal in observed:
                    raise ValueError("Nsight sample rank or identity differs: " + item["tag"])
                observed[ordinal] = step
        selected = []
        for sample in samples[fake["warmup_steps"]:]:
            row = {"ordinal": sample["ordinal"], "wall_ms": sample["wall_ms"]}
            if item["mode"] in ("on", "on_nvtx"):
                row["trace"] = trace_totals(sample["trace_records"])
            if item["mode"] in ("nvtx", "on_nvtx"):
                row["gpu"] = summarize_step(observed[sample["ordinal"]], sample["trace_records"])
            selected.append(row)
        report["runs"].append({key: item[key] for key in ("tag", "rank", "mode", "repetition")}
                              | {"samples": selected})
        print("DENSE_FAKE_ANALYZED", item["tag"], flush=True)
    for rank in ranks:
        modes = {mode: [row for row in report["runs"] if row["rank"] == rank and row["mode"] == mode]
                 for mode in MODES}
        native_runs = [next(row for row in repetition["ranks"] if row["rank"] == rank)
                       for repetition in native_compute["repetitions"]]
        native_values = {"total": median(row["compute_active_median_ms"] for row in native_runs)}
        native_values.update({phase: median(row["phase_active_medians_ms"][phase] for row in native_runs)
                              for phase in PHASE_OPERATIONS})
        wall = {mode: aggregate_runs(runs, lambda row: row["wall_ms"]) for mode, runs in modes.items()}
        row = {"rank": rank, "wall": wall,
            "trace_on_vs_off_wall": difference(wall["on"]["median_ms"], wall["off"]["median_ms"]),
            "active_comparisons": {}, "raw_trace_diagnostics": {}}
        for mode, runs in modes.items():
            if mode in ("on", "on_nvtx"):
                row["raw_trace_diagnostics"][mode] = {phase: aggregate_runs(runs,
                    lambda sample, phase=phase: sample["trace"]["total_ms"] if phase == "total"
                    else sample["trace"]["phases_ms"][phase]) for phase in native_values}
            if mode in ("nvtx", "on_nvtx"):
                complete = all(sample["gpu"]["qualified"] for run in runs for sample in run["samples"])
                comparisons = {}
                for phase, actual in native_values.items():
                    measured = aggregate_runs(runs, lambda sample, phase=phase:
                        sample["gpu"]["compute"]["active_ms"] if phase == "total"
                        else sample["gpu"]["phases"][phase]["active_ms"])
                    comparison = difference(measured["median_ms"], actual)
                    relative = comparison["relative_difference_percent"]
                    comparison.update(measured=measured, qualified_activity=complete,
                        within_compute_tolerance=(complete and relative is not None
                            and relative <= options.compute_relative_tolerance * 100))
                    comparisons[phase] = comparison
                row["active_comparisons"][mode] = comparisons
        report["ranks"].append(row)
    report["execution_completed"] = True
    report["qualified_fake_activity"] = all(comparison["qualified_activity"]
        for rank in report["ranks"] for mode in rank["active_comparisons"].values()
        for comparison in mode.values())
    for path in (cloud / "matched_compute.json", options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
    print("DENSE_MATCHED_COMPUTE_ANALYZED", report["qualified_fake_activity"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
