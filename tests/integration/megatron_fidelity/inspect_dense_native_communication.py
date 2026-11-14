"""Inspect native NCCL activity and its placement in existing Dense step profiles."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-compute", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    native = json.loads(options.native_compute.read_text())
    if not native["execution_completed"] or not native["qualified_compute"]:
        raise ValueError("Complete qualified native profiles are required")
    report = {"scope": "Native NCCL activity, including arrival waits; observed spans are not pure backend latency.",
              "python": sys.version, "observed_at": datetime.now(timezone.utc).isoformat(),
              "native_compute": str(options.native_compute), "profiles": [], "execution_completed": False}
    for profile in native["repetitions"]:
        database = Path(profile["sqlite"])
        launches = Path(profile["launches"])
        for path in (database, launches):
            path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
        with sqlite3.connect("file:" + str(database.resolve()) + "?mode=ro", uri=True) as conn:
            tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            kernel_names = dict(conn.execute("""
                SELECT k.rowid,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.demangledName WHERE lower(s.value) LIKE '%nccl%'
            """))
            columns = {row[1] for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
            text = "COALESCE(n.text,s.value)" if "textId" in columns else "n.text"
            join = " LEFT JOIN StringIds s ON n.textId=s.id" if "textId" in columns else ""
            ranges = [{"start": start, "end": end, "tid": tid, "text": label}
                      for start, end, tid, label in conn.execute(
                          "SELECT n.start,n.end,n.globalTid," + text + " FROM NVTX_EVENTS n" + join +
                          " WHERE n.end>n.start AND (" + text + " LIKE 'dense_native_sample|%' OR " +
                          text + " LIKE 'c10d::%' OR " + text + " LIKE 'nccl:%') ORDER BY n.start")]
        steps = {row["text"]: row for row in ranges if row["text"].startswith("dense_native_sample|")}
        collectives = [row for row in ranges if not row["text"].startswith("dense_native_sample|")]
        analysis = json.loads(launches.read_text())
        samples = []
        for step in analysis["steps"]:
            identity = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
            rank, ordinal = int(identity["rank"]), int(identity["sample"])
            expected_rank = next(row for row in profile["ranks"] if row["rank"] == rank)
            if ordinal not in {row["ordinal"] for row in expected_rank["samples"] if row["measured"]}:
                continue
            boundary = steps[step["label"]]
            records = []
            for activity in step["activities"]:
                name = kernel_names.get(activity["activity_id"]) if activity["activity"] == "kernel" else None
                if activity["kind"] != "comm" and name is None:
                    continue
                row = dict(activity, kernel=name,
                           start_ms=(activity["start_ns"] - boundary["start"]) / 1e6,
                           end_ms=(activity["end_ns"] - boundary["start"]) / 1e6,
                           launch_ms=(activity["launch_ns"] - boundary["start"]) / 1e6,
                           duration_ms=(activity["end_ns"] - activity["start_ns"]) / 1e6)
                enclosing = [r for r in collectives if r["tid"] == activity["launch_tid"]
                             and r["start"] <= activity["launch_ns"] < r["end"]]
                row["native_collective_scopes"] = [r["text"] for r in enclosing]
                records.append(row)
            samples.append({"rank": rank, "ordinal": ordinal, "host_ms": step["host_ms"],
                            "activity_count": len(records), "nccl_kernel_count": sum(row["kernel"] is not None for row in records),
                            "attributed_operation_counts": dict(Counter(row["op"] for row in records)),
                            "nccl_kernels_outside_comm_phase": [row for row in records if row["kernel"] and row["kind"] != "comm"],
                            "activities": records})
        expected = {(rank["rank"], sample["ordinal"]) for rank in profile["ranks"]
                    for sample in rank["samples"] if sample["measured"]}
        actual = [(row["rank"], row["ordinal"]) for row in samples]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("Native communication inspection omitted a measured rank step")
        report["profiles"].append({"tag": profile["tag"], "sqlite": str(database), "launches": str(launches),
                                   "nccl_tables": [name for name in tables if "nccl" in name.lower()],
                                   "samples": samples})
        del analysis
        print("DENSE_NATIVE_COMMUNICATION_PROFILE", profile["tag"], len(samples), flush=True)
    report["execution_completed"] = True
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
