"""Inspect native event-timed optimizer scalars against their captured CUDA activity."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sqlite3

from analyze_nsys_launches import summarize
from analyze_old_dense_controls import summarize_step, trace_totals
from build_active_compute_trace import trace_utils
from run_old_dense_native_controls import summarize_ranks


def scalar_event_observations(step, commands, synchronizations):
    """Keep event elapsed time separate from the host wait for preceding computation."""
    command = next(row for row in reversed(commands) if row["name"] == "optimizer_step")
    _, _, fields = trace_utils.parse_trace_line(command["trace"])
    records = [{key: trace_utils.parse_trace_value(value)
                for key, value in trace_utils.split_top_level_trace_fields(text)}
               for text in fields["sub_operations"]]
    phases = sorted((row for row in step["phase_ranges"]
                     if row["fields"].get("cmd_uid") == fields["cmd_uid"]
                     and row["fields"].get("phase") == "comm"), key=lambda row: row["start"])
    if len(records) != len(phases) or not records or any(row["group"] != "mp" for row in records):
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
        if len(following) != 1:
            raise ValueError("Each scalar requires its own unambiguous CUDA event synchronization")
        sync_start, sync_end, _ = following[0]
        prequeued, communication = [], []
        for activity in step["activities"]:
            left, right = max(activity["start_ns"], phase["start"]), min(activity["end_ns"], sync_end)
            if left >= right:
                continue
            clipped = dict(activity, start_ns=left, end_ns=right)
            if activity["kind"] == "compute" and activity["launch_ns"] < phase["start"]:
                prequeued.append(clipped)
            if activity["kind"] == "comm":
                communication.append(clipped)
        observations.append({"reported_scalar_event_ms": record["duration"],
                             "comm_phase_host_ms": (phase["end"] - phase["start"]) / 1e6,
                             "phase_start_to_sync_end_ms": (sync_end - phase["start"]) / 1e6,
                             "event_sync_host_ms": (sync_end - sync_start) / 1e6,
                             "prequeued_compute_active_ms": summarize(prequeued)["active_ms"],
                             "communication_active_ms": summarize(communication)["active_ms"]})
    return observations


def compare(controls, compute):
    """Preserve every measured rank-step and all three repetitions."""
    if not controls.get("execution_completed") or not compute.get("qualified_compute"):
        raise ValueError("Complete native event controls and qualified activity are required")
    runs = [row for row in controls["commands"] if row["mode"] == "on_nvtx"]
    analyses = compute["repetitions"]
    expected_repetitions = set(range(controls["repetitions"]))
    for rows in (runs, analyses):
        if len(rows) != len(expected_repetitions) or {row["repetition"] for row in rows} != expected_repetitions:
            raise ValueError("Native event repetitions are missing or duplicated")
    analyses = {row["repetition"]: row for row in analyses}
    samples, inputs = [], []
    grouped = defaultdict(list)
    for run in runs:
        if run["returncode"] != 0 or not run["results"]["qualified_work"]:
            raise ValueError("Native event capture has incomplete work")
        ranks = run["results"]["ranks"]
        summarize_ranks(ranks, controls["warmup_steps"], controls["measured_steps"])
        projection = analyses[run["repetition"]]
        if projection["tag"] != run["tag"] or not projection["complete_steps"]:
            raise ValueError("Native event activity does not match its capture")
        path = Path(projection["launches"])
        inputs.extend([path, Path(projection["sqlite"])])
        raw = json.loads(path.read_text())
        with sqlite3.connect("file:" + str(projection["sqlite"]) + "?mode=ro", uri=True) as connection:
            synchronizations = list(connection.execute(
                "SELECT r.start,r.end,r.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaEventSynchronize%'"))
        steps = {}
        for step in raw["steps"]:
            fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
            key = (int(fields["rank"]), int(fields["sample"]))
            if key in steps:
                raise ValueError("Native event activity has duplicate rank-steps")
            steps[key] = step
        expected = {(rank["rank"], ordinal) for rank in ranks
                    for ordinal in range(controls["warmup_steps"] + controls["measured_steps"])}
        if set(steps) != expected:
            raise ValueError("Native event activity has missing or unexpected rank-steps")
        for rank in ranks:
            if (not rank["cmd_timing_enabled"] or rank["arguments"]["trace_subop_sync_mode"] != "event"
                    or rank["arguments"]["trace_cmd_sync_mode"] != "global"):
                raise ValueError("Native capture did not use event scalars and global parent CMD")
            for sample in rank["samples"][controls["warmup_steps"]:]:
                key = (rank["rank"], sample["ordinal"])
                lines = [command["trace"] for command in sample["commands"]]
                row = {"repetition": run["repetition"], "rank": key[0], "ordinal": key[1],
                       "wall_ms": sample["wall_ms"], "trace": trace_totals(lines),
                       "activity": summarize_step(steps[key], lines),
                       "optimizer_scalars": scalar_event_observations(
                           steps[key], sample["commands"], synchronizations)}
                samples.append(row)
                grouped[run["repetition"], key[0]].append(row)
    summaries = []
    for (repetition, rank), rows in sorted(grouped.items()):
        summaries.append({"repetition": repetition, "rank": rank, "sample_count": len(rows),
                          "qualified_samples": sum(row["activity"]["qualified"] for row in rows),
                          "optimizer_scalars": {name: median(sum(scalar[name] for scalar in row["optimizer_scalars"])
                                                              for row in rows)
                                                for name in rows[0]["optimizer_scalars"][0]},
                          "phases": {phase: {
                              "elapsed_median_ms": median(row["trace"]["phases_ms"][phase] for row in rows),
                              "compute_active_median_ms": median(row["activity"]["phases"][phase]["active_ms"] for row in rows)}
                              for phase in rows[0]["trace"]["phases_ms"]}})
    return {"execution_completed": True, "qualified_activity": all(row["activity"]["qualified"] for row in samples),
            "samples": samples, "summaries": summaries, "activity_inputs": inputs,
            "formal_acceptance_passed": False,
            "scope": "Same-capture event elapsed, host event wait, queued compute and GPU activity. No scalar deduction, ordinary-gap removal or fake/unperturbed timing acceptance."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-controls", type=Path, required=True)
    parser.add_argument("--native-compute", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sources = [options.native_controls, options.native_compute]
    report = compare(*[json.loads(path.read_text()) for path in sources])
    sources.extend(report.pop("activity_inputs"))
    report["inputs_sha256"] = {str(path): _sha256(path) for path in sources}
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("NATIVE_EVENT_ACTIVITY_COMPLETED", len(report["samples"]), "qualified", report["qualified_activity"], flush=True)
    return 0


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
