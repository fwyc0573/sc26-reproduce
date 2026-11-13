"""Inspect a completed Dense repetition without qualifying an unfinished matrix."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import sqlite3
import sys

from analyze_old_dense_controls import (
    MODES,
    PHASE_OPERATIONS,
    aggregate_runs,
    analyze,
    difference,
    summarize_step,
    trace_totals,
)


def inspect(fake, native_compute, repetition):
    """Reuse the formal accounting for completed inputs and retain their limits."""
    if not native_compute.get("qualified_compute"):
        raise ValueError("The native compute reference must be qualified")
    if not 0 <= repetition < fake["repetitions"]:
        raise ValueError("The requested repetition is outside the planned matrix")
    native_runs = native_compute["repetitions"]
    if len(native_runs) != fake["repetitions"]:
        raise ValueError("The native compute repetitions are incomplete")
    ranks = {row["rank"] for row in native_runs[0]["ranks"]}
    expected = {(rank, mode) for rank in ranks for mode in MODES}
    captures = [row for row in fake["commands"]
                if "rank" in row and row["repetition"] == repetition]
    identities = [(row["rank"], row["mode"]) for row in captures]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("The requested repetition has missing or duplicate captures")
    if any(row.get("returncode") != 0 or not row["results"]["qualified_work"]
           for row in captures):
        raise ValueError("The requested repetition has unfinished or unmatched work")
    exports = {row["tag"]: row for row in fake["commands"] if "rank" not in row}
    runs = []
    sources = []
    for item in captures:
        command = item["command"]
        capture_path = Path(command[command.index("--output") + 1])
        capture_path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
        raw = capture_path.read_bytes()
        capture = json.loads(raw)
        samples = capture["samples"]
        count = fake["warmup_steps"] + fake["measured_steps"]
        if ([row["ordinal"] for row in samples] != list(range(count))
                or any(row["measured"] != (row["ordinal"] >= fake["warmup_steps"])
                       for row in samples)):
            raise ValueError("A capture has a different sample identity or window")
        observed = {}
        source = {"tag": item["tag"], "capture": str(capture_path),
                  "capture_sha256": hashlib.sha256(raw).hexdigest()}
        if item["mode"] in ("nvtx", "on_nvtx"):
            if exports[item["tag"] + "_export"].get("returncode") != 0:
                raise ValueError("The requested repetition has an unfinished Nsight export")
            database = capture_path.parent.parent / (item["tag"] + ".sqlite")
            with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as connection:
                analysis = analyze(connection, "dense_fake_sample")
            for step in analysis["steps"]:
                fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
                ordinal = int(fields["sample"])
                if int(fields["rank"]) != item["rank"] or ordinal in observed:
                    raise ValueError("Nsight sample identities differ or are duplicated")
                observed[ordinal] = step
            if set(observed) != set(range(count)):
                raise ValueError("Nsight does not cover every capture sample")
            source["sqlite"] = str(database)
        selected = []
        for sample in samples[fake["warmup_steps"]:]:
            row = {"ordinal": sample["ordinal"], "wall_ms": sample["wall_ms"]}
            if item["mode"] in ("on", "on_nvtx"):
                row["trace"] = trace_totals(sample["trace_records"])
            if item["mode"] in ("nvtx", "on_nvtx"):
                row["gpu"] = summarize_step(observed[sample["ordinal"]], sample["trace_records"])
            selected.append(row)
        runs.append({key: item[key] for key in ("tag", "rank", "mode", "repetition")}
                    | {"samples": selected})
        sources.append(source)
        print("DENSE_COMPLETED_CAPTURE_INSPECTED", item["tag"], file=sys.stderr, flush=True)
    summaries = []
    for rank in sorted(ranks):
        references = [next(row for row in run["ranks"] if row["rank"] == rank)
                      for run in native_runs]
        actual = {"total": median(row["compute_active_median_ms"] for row in references)}
        actual.update({phase: median(row["phase_active_medians_ms"][phase] for row in references)
                       for phase in PHASE_OPERATIONS})
        modes = {}
        for mode in MODES:
            selected = [row for row in runs if row["rank"] == rank and row["mode"] == mode]
            values = {"wall": aggregate_runs(selected, lambda sample: sample["wall_ms"])}
            if mode in ("on", "on_nvtx"):
                values["raw_cmd_vs_native_active"] = {phase: difference(
                    median(sample["trace"]["total_ms"] if phase == "total"
                           else sample["trace"]["phases_ms"][phase]
                           for sample in selected[0]["samples"]), reference)
                    for phase, reference in actual.items()}
                names = sorted({name for sample in selected[0]["samples"]
                                for name in sample["trace"]["operations_ms"]})
                values["raw_command_medians_ms"] = {name: median(
                    sample["trace"]["operations_ms"].get(name, 0.0)
                    for sample in selected[0]["samples"]) for name in names}
            if mode in ("nvtx", "on_nvtx"):
                values["qualified_activity"] = all(sample["gpu"]["qualified"]
                                                    for sample in selected[0]["samples"])
                values["fake_active_vs_native_active"] = {phase: difference(
                    median(sample["gpu"]["compute"]["active_ms"] if phase == "total"
                           else sample["gpu"]["phases"][phase]["active_ms"]
                           for sample in selected[0]["samples"]), reference)
                    for phase, reference in actual.items()}
            modes[mode] = values
        summaries.append({"rank": rank, "native_active_medians_ms": actual, "modes": modes})
    return {"scope": "One completed original-baseline repetition; no formal acceptance or unperturbed fake wall-time claim.",
            "observed_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "repetition": repetition, "planned_repetitions": fake["repetitions"],
            "warmup_steps": fake["warmup_steps"], "measured_steps": fake["measured_steps"],
            "native_reference_repetitions": len(native_runs), "formal_acceptance_complete": False,
            "sources": sources, "runs": runs, "ranks": summaries, "diagnostic_completed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-controls", type=Path, required=True)
    parser.add_argument("--native-compute", type=Path, required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    fake_bytes = options.fake_controls.read_bytes()
    native_bytes = options.native_compute.read_bytes()
    report = inspect(json.loads(fake_bytes), json.loads(native_bytes), options.repetition)
    report.update(fake_controls=str(options.fake_controls), native_compute=str(options.native_compute),
                  fake_controls_sha256=hashlib.sha256(fake_bytes).hexdigest(),
                  native_compute_sha256=hashlib.sha256(native_bytes).hexdigest(),
                  query_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    options.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    selected = {key: value for key, value in report.items() if key != "runs"}
    selected["cloud_report"] = str(options.output)
    with options.local_report.open("x") as output:
        output.write(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    main()
