"""Attribute CUDA kernels and memory operations through launches and explicit NVTX phases."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys


source = Path(__file__).resolve().parents[3] / "tests/performance/analyze_nsys_cmd_kernel_breakdown.py"
spec = importlib.util.spec_from_file_location("fidelity_nsys_breakdown", source)
breakdown = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = breakdown
spec.loader.exec_module(breakdown)


ACTIVITY_TABLES = {
    "kernel": "CUPTI_ACTIVITY_KIND_KERNEL",
    "memcpy": "CUPTI_ACTIVITY_KIND_MEMCPY",
    "memset": "CUPTI_ACTIVITY_KIND_MEMSET",
}


def summarize(activities):
    intervals = [(row["start_ns"], row["end_ns"]) for row in activities]
    return {
        "kernel_ms": sum(end - start for row, (start, end) in zip(activities, intervals)
                         if row["activity"] == "kernel") / 1e6,
        "memory_ms": sum(end - start for row, (start, end) in zip(activities, intervals)
                         if row["activity"] != "kernel") / 1e6,
        "gpu_activity_ms": sum(end - start for start, end in intervals) / 1e6,
        "active_ms": breakdown.merged_length_ns(intervals) / 1e6,
    }


def analyze(conn, step_prefix, cmd_prefix="cmd_trace"):
    ranges = []
    steps = []
    columns = {row[1] for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
    text_column = "COALESCE(n.text,s.value)" if "textId" in columns else "n.text"
    text_join = " LEFT JOIN StringIds s ON n.textId=s.id" if "textId" in columns else ""
    for start, end, tid, text in conn.execute(
        "SELECT n.start,n.end,n.globalTid," + text_column +
        " FROM NVTX_EVENTS n" + text_join + " WHERE n.end>n.start ORDER BY n.start"
    ):
        if text is None:
            continue
        row = {"start": start, "end": end, "tid": tid, "text": text}
        if text.startswith(step_prefix + "|"):
            steps.append(row)
        fields = breakdown.parse_cmd_nvtx_label(text, cmd_prefix)
        if fields is not None:
            ranges.append(dict(row, fields=fields))
    if not steps:
        raise ValueError("No complete step NVTX ranges for " + step_prefix)
    pids = {breakdown.derive_global_pid(step["tid"]) for step in steps}
    placeholders = ",".join("?" for _ in pids)
    available = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    api_queries = ["SELECT start,globalTid,correlationId FROM " + table
                   for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
                   if table in available]
    if not api_queries:
        raise ValueError("No CUDA runtime or driver launch provenance")
    api_query = " UNION ALL ".join(api_queries)
    rows = []
    activity_tables = {}
    for activity, table in ACTIVITY_TABLES.items():
        if table not in available:
            continue
        activity_tables[activity] = table
        rows.extend((activity, *row) for row in conn.execute(f"""
            SELECT k.rowid,k.start,k.end,k.streamId,k.globalPid,k.correlationId,
                   api.start,api.globalTid
            FROM {table} k
            LEFT JOIN ({api_query}) api
              ON api.correlationId=k.correlationId
             AND (api.globalTid & ?) = k.globalPid
            WHERE k.globalPid IN ({placeholders})
            ORDER BY k.start
        """, [~breakdown.GLOBAL_TID_LOCAL_MASK, *sorted(pids)]))
    ids = [(row[0], row[1]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Ambiguous CUDA launch correlation within a process")
    orphans = [row[6] for row in rows if row[7] is None]
    results = []
    for step in steps:
        activities = []
        phase_intervals = defaultdict(list)
        compute = []
        communication = []
        unknown = []
        for activity, activity_id, start, end, stream, pid, correlation, launch, tid in rows:
            if launch is None or pid != breakdown.derive_global_pid(step["tid"]):
                continue
            if not step["start"] <= launch < step["end"]:
                continue
            enclosing = [r for r in ranges if r["tid"] == tid and r["start"] <= launch < r["end"]]
            parents = [r for r in enclosing if "phase" not in r["fields"]]
            parent = min(parents, key=lambda r: r["end"] - r["start"]) if parents else None
            phases = [r for r in enclosing if r["fields"].get("phase") in ("compute", "comm")]
            phase = min(phases, key=lambda r: r["end"] - r["start"]) if phases else None
            kind = phase["fields"]["phase"] if phase else None
            op = parent["fields"]["op"] if parent else None
            record = {
                "activity": activity, "activity_id": activity_id,
                "correlation_id": correlation, "launch_tid": tid,
                "start_ns": start, "end_ns": end, "launch_ns": launch,
                "stream": stream, "op": op, "kind": kind,
                "outlives_cmd": bool(parent and end > parent["end"]),
            }
            if activity == "kernel":
                record["kernel_id"] = activity_id
            activities.append(record)
            if kind == "compute" and op is not None:
                compute.append(record)
                phase_intervals[op].append(record)
            elif kind == "comm":
                communication.append(record)
            else:
                unknown.append(record)
        results.append({
            "label": step["text"], "host_ms": (step["end"] - step["start"]) / 1e6,
            "compute": summarize(compute), "communication": summarize(communication),
            "phases": {op: summarize(intervals) for op, intervals in phase_intervals.items()},
            "activities": activities,
            "kernels": [row for row in activities if row["activity"] == "kernel"],
            "unknown_activities": unknown,
            "unknown_kernels": [row for row in unknown if row["activity"] == "kernel"],
            "qualified": bool(activities) and not unknown and not orphans,
        })
    return {"steps": results, "activity_tables": activity_tables,
            "orphan_correlations": orphans, "qualified": all(row["qualified"] for row in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--step-prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect("file:" + str(args.sqlite.resolve()) + "?mode=ro", uri=True) as conn:
        report = analyze(conn, args.step_prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"qualified": report["qualified"], "steps": len(report["steps"])}))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
