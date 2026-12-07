"""Compare native CMD events with GPU activity from the same completed capture."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sqlite3

from analyze_old_dense_controls import summarize_step, trace_totals
from analyze_nsys_launches import summarize
from build_active_compute_trace import trace_utils
from run_old_dense_native_controls import summarize_ranks


def optimizer_scalar_observations(step, commands, synchronizations):
    """Identify computation already queued when each scalar collective starts."""
    command = next(row for row in reversed(commands) if row["name"] == "optimizer_step")
    _, _, fields = trace_utils.parse_trace_line(command["trace"])
    records = [{key: trace_utils.parse_trace_value(value)
                for key, value in trace_utils.split_top_level_trace_fields(text)}
               for text in fields["sub_operations"]]
    phases = sorted((row for row in step["phase_ranges"]
                     if row["fields"].get("cmd_uid") == fields["cmd_uid"]
                     and row["fields"].get("phase") == "comm"), key=lambda row: row["start"])
    if len(records) != len(phases) or any(row["group"] != "mp" for row in records):
        raise ValueError("Optimizer scalar records and communication phases disagree")
    observations = []
    for index, (record, phase) in enumerate(zip(records, phases)):
        parents = [row for row in step["phase_ranges"]
                   if row["fields"].get("cmd_uid") == fields["cmd_uid"]
                   and row["fields"].get("phase") == "compute"
                   and row["start"] <= phase["start"] and phase["end"] <= row["end"]]
        if not parents:
            raise ValueError("Optimizer compute phase does not enclose its scalar collective")
        limit = min(row["end"] for row in parents)
        if index + 1 < len(phases):
            limit = min(limit, phases[index + 1]["start"])
        following = [row for row in synchronizations
                     if row[2] == phase["tid"] and row[0] >= phase["end"] and row[1] <= limit]
        if not following:
            raise ValueError("Native scalar global synchronization is absent")
        sync_start, sync_end, _ = min(following, key=lambda row: row[0])
        clipped = []
        communication = []
        for activity in step["activities"]:
            left = max(activity["start_ns"], phase["start"])
            right = min(activity["end_ns"], sync_end)
            if left >= right:
                continue
            row = dict(activity, start_ns=left, end_ns=right)
            if activity["kind"] == "compute" and activity["launch_ns"] < phase["start"]:
                clipped.append(row)
            if activity["kind"] == "comm":
                communication.append(row)
        observations.append({"reported_scalar_span_ms": record["duration"],
                             "comm_phase_host_ms": (phase["end"] - phase["start"]) / 1e6,
                             "phase_start_to_sync_end_ms": (sync_end - phase["start"]) / 1e6,
                             "global_sync_host_ms": (sync_end - sync_start) / 1e6,
                             "prequeued_compute_active_ms": summarize(clipped)["active_ms"],
                             "communication_active_ms": summarize(communication)["active_ms"]})
    return observations


def compare(controls, compute):
    """Preserve all native samples and keep elapsed spans distinct from active unions."""
    if not controls.get("execution_completed") or not compute.get("execution_completed"):
        raise ValueError("Native capture and GPU activity analysis must both complete")
    runs = [row for row in controls["commands"] if row["mode"] == "on_nvtx"]
    expected_repetitions = set(range(controls["repetitions"]))
    if len(runs) != len(expected_repetitions) or {row["repetition"] for row in runs} != expected_repetitions:
        raise ValueError("Native CMD/Nsight repetitions are missing or duplicated")
    analyses = compute["repetitions"]
    if len(analyses) != len(expected_repetitions) or {row["repetition"] for row in analyses} != expected_repetitions:
        raise ValueError("Native GPU activity repetitions are missing or duplicated")
    analyses = {row["repetition"]: row for row in analyses}
    samples = []
    grouped = defaultdict(list)
    raw_paths = []
    for run in runs:
        if run["returncode"] != 0 or not run["results"]["qualified_work"]:
            raise ValueError("Native CMD/Nsight capture has incomplete work")
        ranks = run["results"]["ranks"]
        summarize_ranks(ranks, controls["warmup_steps"], controls["measured_steps"])
        projection = analyses[run["repetition"]]
        if projection["tag"] != run["tag"] or not projection["complete_steps"]:
            raise ValueError("Native activity does not match its capture")
        path = Path(projection["launches"])
        raw_paths.append(path)
        raw = json.loads(path.read_text())
        database = Path(projection["sqlite"])
        with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as connection:
            synchronizations = list(connection.execute(
                "SELECT r.start,r.end,r.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaDeviceSynchronize%'"))
        steps = {}
        for step in raw["steps"]:
            fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
            key = (int(fields["rank"]), int(fields["sample"]))
            if key in steps:
                raise ValueError("Native raw activity has duplicate samples")
            steps[key] = step
        expected = {(rank["rank"], ordinal) for rank in ranks
                    for ordinal in range(controls["warmup_steps"] + controls["measured_steps"])}
        if set(steps) != expected:
            raise ValueError("Native raw activity has missing or unexpected samples")
        for rank in ranks:
            if not rank["cmd_timing_enabled"]:
                raise ValueError("Native CMD timer was disabled")
            for sample in rank["samples"][controls["warmup_steps"]:]:
                key = (rank["rank"], sample["ordinal"])
                lines = [command["trace"] for command in sample["commands"]]
                activity = summarize_step(steps[key], lines)
                trace = trace_totals(lines)
                row = {"repetition": run["repetition"], "rank": key[0], "ordinal": key[1],
                       "wall_ms": sample["wall_ms"], "trace": trace, "activity": activity,
                       "optimizer_scalars": optimizer_scalar_observations(
                           steps[key], sample["commands"], synchronizations),
                       "elapsed_minus_compute_active_ms": trace["total_ms"] - activity["compute"]["active_ms"]}
                samples.append(row)
                grouped[run["repetition"], key[0]].append(row)
    summaries = []
    for (repetition, rank), rows in sorted(grouped.items()):
        summaries.append({"repetition": repetition, "rank": rank,
                          "qualified_samples": sum(row["activity"]["qualified"] for row in rows),
                          "sample_count": len(rows),
                          "optimizer_scalars": {name: median(sum(scalar[name] for scalar in row["optimizer_scalars"])
                                                              for row in rows)
                                                for name in rows[0]["optimizer_scalars"][0]},
                          "elapsed_median_ms": median(row["trace"]["total_ms"] for row in rows),
                          "compute_active_median_ms": median(row["activity"]["compute"]["active_ms"] for row in rows),
                          "elapsed_minus_active_median_ms": median(row["elapsed_minus_compute_active_ms"] for row in rows),
                          "phases": {phase: {
                              "elapsed_median_ms": median(row["trace"]["phases_ms"][phase] for row in rows),
                              "compute_active_median_ms": median(row["activity"]["phases"][phase]["active_ms"] for row in rows)}
                              for phase in rows[0]["trace"]["phases_ms"]}})
    return {"execution_completed": True,
            "qualified_activity": all(row["activity"]["qualified"] for row in samples),
            "samples": samples, "summaries": summaries, "raw_launch_paths": raw_paths,
            "formal_acceptance_passed": False,
            "scope": "Same-capture native CMD elapsed, GPU active unions and execution spans. Differences include communication and gaps; they are not capture bias or a correction factor. No fake/unperturbed timing acceptance is established."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-controls", type=Path, required=True)
    parser.add_argument("--native-compute", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sources = [options.native_controls, options.native_compute]
    controls, compute = [json.loads(path.read_text()) for path in sources]
    report = compare(controls, compute)
    sources.extend(report["raw_launch_paths"])
    report["inputs_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2, default=str) + "\n")
    print("NATIVE_CMD_ACTIVITY_COMPARISON_COMPLETED", len(report["samples"]),
          "qualified", report["qualified_activity"], flush=True)


if __name__ == "__main__":
    main()
