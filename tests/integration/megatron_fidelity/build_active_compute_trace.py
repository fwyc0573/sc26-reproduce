"""Convert qualified overlap-off capture durations into the existing trace format."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sqlite3


root = Path(__file__).resolve().parents[3]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oracle = load_module("active_trace_oracle", Path(__file__).with_name("analyze_nsys_launches.py"))
trace_utils = load_module("active_trace_fields",
    root / "megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py")


def replace_fields(text, replacements):
    fields = trace_utils.split_top_level_trace_fields(text)
    missing = replacements.keys() - {key for key, _ in fields}
    if missing:
        raise ValueError(f"Trace is missing fields to replace: {sorted(missing)}")
    return ",".join(f"{key}={replacements.get(key, value)}" for key, value in fields)


def convert_trace(lines, step):
    """Keep all records and project compute and communication boundaries by launch order."""
    if not step["qualified"]:
        raise ValueError("Compute conversion requires a qualified complete step")
    parsed = [trace_utils.parse_trace_line(line) for line in lines]
    if any(name == "ddp_grad_comm" or fields.get("op_semantics") in
           ("wait_flush_only", "metadata_placeholder") for _, name, fields in parsed):
        raise ValueError("DDP overlap offsets require separate active-time qualification")
    by_uid = defaultdict(list)
    for activity in step["activities"]:
        if activity["kind"] == "compute":
            if not activity["cmd_uid"]:
                raise ValueError("Compute activity has no command identity")
            by_uid[activity["cmd_uid"]].append(activity)
    trace_uids = [fields["cmd_uid"] for _, _, fields in parsed]
    if len(trace_uids) != len(set(trace_uids)):
        raise ValueError("Select one complete step with unique command identities")
    if by_uid.keys() - set(trace_uids):
        raise ValueError("Compute commands are absent from the complete profiler trace")
    intervals = [[(a["start_ns"], a["end_ns"]) for a in rows] for rows in by_uid.values()]
    total_ns = oracle.breakdown.merged_length_ns([pair for rows in intervals for pair in rows])
    command_sum_ns = sum(oracle.breakdown.merged_length_ns(rows) for rows in intervals)
    total = total_ns / 1e6
    if command_sum_ns != total_ns:
        raise ValueError("Concurrent compute commands need explicit simulator dependencies")
    scopes = defaultdict(list)
    compute_uids = set(by_uid)
    for scope in step["phase_ranges"]:
        uid = scope["fields"].get("cmd_uid")
        if scope["fields"]["phase"] == "comm":
            scopes[uid].append(scope)
        elif scope["fields"]["phase"] == "compute":
            compute_uids.add(uid)
    corrected = []
    commands = []
    for line, (_, name, fields) in zip(lines, parsed):
        uid = fields["cmd_uid"]
        if uid not in compute_uids:
            if fields["duration"] != 0:
                raise ValueError(f"Timed command is outside the selected GPU step: {uid}")
            corrected.append(line)
            continue
        activities = by_uid[uid]
        active = oracle.summarize(activities)["active_ms"]
        replacements = {"duration": active}
        if fields.get("finalize_base_duration_ms") is not None:
            replacements["finalize_base_duration_ms"] = active
        sub_operations = fields["sub_operations"]
        boundaries = sorted(scopes[uid], key=lambda row: row["start"])
        if sub_operations:
            if len(boundaries) != len(sub_operations):
                raise ValueError(f"Communication scopes do not match sub-ops for {uid}")
            prefixes = []
            sub_operations = []
            origin = float(fields["timestamp"]) - active
            for original, boundary in zip(fields["sub_operations"], boundaries):
                prefix = oracle.summarize([a for a in activities
                    if a["launch_ns"] < boundary["start"]])["active_ms"]
                prefixes.append(prefix)
                sub_operations.append(replace_fields(original,
                    {"duration": 0.0, "timestamp": origin + prefix}))
            if prefixes != sorted(prefixes):
                raise ValueError(f"Overlapping launches cannot form serial compute for {uid}")
            replacements["sub_operations"] = repr(sub_operations)
        prefix, payload = line.split("(", 1)
        corrected.append(prefix + "(" + replace_fields(payload[:-1], replacements) + ")")
        commands.append({"name": name, "cmd_uid": uid,
            "event_ms": fields["duration"], "active_ms": active,
            "activity_count": len(activities), "sub_operation_count": len(sub_operations)})
    return corrected, {"label": step["label"], "compute_active_ms": total,
        "replay_io": step["replay_io"], "commands": commands,
        "record_count": len(lines), "unchanged_record_count": len(lines) - len(commands),
        "scope": "Same-capture active-duration extraction; native and overlap accuracy remain unqualified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--step-prefix", required=True)
    parser.add_argument("--step-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect("file:" + str(args.sqlite.resolve()) + "?mode=ro", uri=True) as conn:
        report = oracle.analyze(conn, args.step_prefix)
    step = next(row for row in report["steps"] if row["label"] == args.step_label)
    corrected, result = convert_trace(args.trace.read_text().splitlines(), step)
    result.update(trace=str(args.trace.resolve()), sqlite=str(args.sqlite.resolve()))
    for path in (args.output, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write("\n".join(corrected) + "\n")
    with args.report.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"compute_active_ms": result["compute_active_ms"], "records": len(corrected)}))


if __name__ == "__main__":
    main()
