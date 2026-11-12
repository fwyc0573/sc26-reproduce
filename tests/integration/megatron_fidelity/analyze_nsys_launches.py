"""Attribute complete CUDA kernels through runtime launches and explicit NVTX phases."""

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


def summarize(intervals):
    return {
        "kernel_ms": sum(end - start for start, end in intervals) / 1e6,
        "active_ms": breakdown.merged_length_ns(intervals) / 1e6,
    }


def analyze(conn, step_prefix, cmd_prefix="cmd_trace"):
    ranges = []
    steps = []
    for start, end, tid, text in conn.execute(
        "SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE end>start ORDER BY start"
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
    # Select complete execution intervals, including kernels that outlive the host ranges.
    rows = conn.execute(f"""
        SELECT k.rowid,k.start,k.end,k.streamId,k.globalPid,k.correlationId,
               api.start,api.globalTid
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME api
          ON api.correlationId=k.correlationId
         AND (api.globalTid & ?) = k.globalPid
        WHERE k.globalPid IN ({placeholders})
        ORDER BY k.start
    """, [~breakdown.GLOBAL_TID_LOCAL_MASK, *sorted(pids)]).fetchall()
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Ambiguous CUDA runtime correlation within a process")
    orphans = [row[5] for row in rows if row[6] is None]
    results = []
    for step in steps:
        kernels = []
        phase_intervals = defaultdict(list)
        compute = []
        communication = []
        unknown = []
        for kernel_id, start, end, stream, pid, correlation, launch, tid in rows:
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
                "kernel_id": kernel_id, "correlation_id": correlation,
                "start_ns": start, "end_ns": end, "launch_ns": launch,
                "stream": stream, "op": op, "kind": kind,
                "outlives_cmd": bool(parent and end > parent["end"]),
            }
            kernels.append(record)
            if kind == "compute" and op is not None:
                compute.append((start, end))
                phase_intervals[op].append((start, end))
            elif kind == "comm":
                communication.append((start, end))
            else:
                unknown.append(record)
        results.append({
            "label": step["text"], "host_ms": (step["end"] - step["start"]) / 1e6,
            "compute": summarize(compute), "communication": summarize(communication),
            "phases": {op: summarize(intervals) for op, intervals in phase_intervals.items()},
            "kernels": kernels, "unknown_kernels": unknown,
            "qualified": bool(kernels) and not unknown and not orphans,
        })
    return {"steps": results, "orphan_correlations": orphans, "qualified": all(row["qualified"] for row in results)}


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
