"""Attribute CUDA kernels and memory operations through launches and explicit NVTX phases."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import importlib.util
import json
import re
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


def step_ordinal(label):
    for part in label.split("|")[1:]:
        if part.startswith("sample="):
            return int(part.split("=", 1)[1])
    return None


def innermost(ranges):
    return min(ranges, key=lambda r: r['end'] - r['start'], default=None)


def launch_phase(enclosing):
    phases = [r for r in enclosing if r['fields'].get('phase') in ('compute', 'comm', 'replay_io')]
    return innermost([r for r in phases if 'native_call' not in r['fields']] or phases)


def cmd_identity(command):
    return tuple(command['fields'].get(k) for k in ('rank', 'stage', 'iter', 'op', 'cmd_uid'))


def analyze(conn, step_prefix, cmd_prefix="cmd_trace", warmup_steps=0, *, budget=None):
    if budget is not None:
        from context_budget_analysis import PROTOCOL, attribute_step, launch_ownership
        commands_by_thread = defaultdict(list)
        uid_uses = Counter()
        explicit_commands = set()
    landmarks = []
    ranges = []
    engine_ranges = []
    forward_calls = []
    native_calls = []
    native_collectives = []
    c10d_nccl_collectives = []
    steps = []
    provenance_ranges = defaultdict(list)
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
        if budget is not None and text.startswith(PROTOCOL + '|'):
            landmarks.append(dict(row, fields=dict(field.split('=', 1) for field in text.split('|')[1:])))
        provenance_ranges[tid].append((start, end, text))
        if text.startswith(step_prefix + "|"):
            steps.append(row)
        if re.fullmatch(r"\d+_(?:wm|sd)_mixed_forward_step_-?\d+", text):
            forward_calls.append(row)
        if re.fullmatch(r"\d+_finalize_model_grads_func", text):
            native_calls.append(dict(row, fields={"op": "finalize_model_grads", "native_call": text}))
        if re.fullmatch(r"(?:c10d::allreduce_|nccl:all_reduce)(?:,.*)?", text):
            native_collectives.append(row)
        if re.fullmatch(
            r"(?:c10d::(?:allreduce|allgather|_allgather_base|reduce_scatter|_reduce_scatter_base|alltoall|alltoall_base|broadcast"
            r"|(?:allreduce|allgather|allgather_into_tensor|reduce_scatter_tensor)_coalesced)_"
            r"|nccl:(?:all_reduce|all_gather|_all_gather_base|reduce_scatter|_reduce_scatter_base|all_to_all|broadcast"
            r"|allreduce_coalesced|all_gather_into_tensor_coalesced|reduce_scatter_tensor_coalesced|coalesced))"
            r"(?:,.*)?",
            text,
        ):
            c10d_nccl_collectives.append(row)
        if text.startswith("autograd::engine::evaluate_function: "):
            engine_ranges.append(row)
        if text.startswith("scaling_replay_io|"):
            ranges.append(dict(row, fields={"phase": "replay_io"}))
        fields = breakdown.parse_cmd_nvtx_label(text, cmd_prefix)
        if fields is not None:
            command = dict(row, fields=fields)
            ranges.append(command)
            if budget is not None:
                commands_by_thread[tid].append(command)
                pid = breakdown.derive_global_pid(tid)
                uid_uses[pid, fields.get('cmd_uid')] += 1
                if 'phase' not in fields and 'autograd_node' not in fields:
                    explicit_commands.add((pid, cmd_identity(command)))
    for call in native_calls:
        ranges.append(call)
        ranges.append(dict(call, fields=dict(call["fields"], phase="compute")))
        for collective in native_collectives:
            if (collective["tid"] == call["tid"] and call["start"] <= collective["start"]
                    and collective["end"] <= call["end"]):
                ranges.append(dict(collective, fields=dict(call["fields"], phase="comm")))
    forward_commands = defaultdict(list)
    for row in ranges:
        if row["fields"].get("op") == "forward_step" and "phase" not in row["fields"]:
            forward_commands[row["tid"]].append(row)
    for call in forward_calls:
        commands = [row for row in forward_commands[call["tid"]]
                    if call["start"] <= row["start"] and row["end"] <= call["end"]]
        command_ids = {row["fields"].get("cmd_uid") for row in commands}
        if len(command_ids) == 1 and None not in command_ids:
            fields = commands[0]["fields"]
            ranges.append(dict(call, fields=dict(fields)))
            ranges.append(dict(call, fields=dict(fields, phase="compute")))
    nodes = [row for row in ranges if "autograd_node" in row["fields"]
             and "phase" not in row["fields"]]
    nodes_by_thread = defaultdict(list)
    for node in nodes:
        nodes_by_thread[node["tid"]].append(node)
    node_starts = {tid: [node["start"] for node in rows]
                   for tid, rows in nodes_by_thread.items()}
    for engine in engine_ranges:
        thread_nodes = nodes_by_thread[engine["tid"]]
        starts = node_starts.get(engine["tid"], [])
        children = [node for node in thread_nodes[
            bisect_left(starts, engine["start"]):bisect_right(starts, engine["end"])]
                    if node["end"] <= engine["end"]]
        command_ids = {node["fields"].get("cmd_uid") for node in children}
        if len(command_ids) == 1 and None not in command_ids:
            fields = children[0]["fields"]
            ranges.append(dict(engine, fields=dict(fields)))
            ranges.append(dict(engine, fields=dict(fields, phase="compute")))
    parent_ops = ("get_batch", "forward_step", "backward_step", "loss_func", "dp_allreduce", "optimizer_step")
    parent_commands_by_tid = defaultdict(list)
    for row in ranges:
        if ("phase" not in row["fields"]
                and row["fields"].get("op") in parent_ops
                and row["fields"].get("cmd_uid") is not None):
            parent_commands_by_tid[row["tid"]].append(row)
    parent_index = {}
    for tid, thread_cmds in parent_commands_by_tid.items():
        ordered = sorted(thread_cmds, key=lambda cmd: cmd["start"])
        max_ends = []
        max_end = 0
        for cmd in ordered:
            max_end = max(max_end, cmd["end"])
            max_ends.append(max_end)
        parent_index[tid] = ([cmd["start"] for cmd in ordered], max_ends, ordered)
    for collective in c10d_nccl_collectives:
        tid = collective["tid"]
        starts, max_ends, ordered = parent_index.get(tid, ([], [], []))
        idx = bisect_right(starts, collective["start"]) - 1
        enclosing_identities = set()
        while idx >= 0 and max_ends[idx] >= collective["end"]:
            cmd = ordered[idx]
            if cmd["start"] <= collective["start"] and collective["end"] <= cmd["end"]:
                enclosing_identities.add((cmd["fields"]["op"], cmd["fields"]["cmd_uid"]))
            idx -= 1
        if len(enclosing_identities) == 1:
            op, _ = next(iter(enclosing_identities))
            # Omit cmd_uid and native_call so explicit comm beats phase=compute
            # without adding an extra boundary to fake sub_operations conversion.
            ranges.append(dict(collective, fields={"op": op, "phase": "comm"}))
    ranges_by_thread = defaultdict(list)
    for row in ranges:
        ranges_by_thread[row["tid"]].append(row)
    range_index = {}
    for tid, thread_ranges in ranges_by_thread.items():
        ordered = sorted(thread_ranges, key=lambda row: row["start"])
        ends = []
        for row in ordered:
            ends.append(max(ends[-1] if ends else row["end"], row["end"]))
        range_index[tid] = ([row["start"] for row in ordered], ends, ordered)

    def enclosing_ranges(tid, launch):
        starts, ends, ordered = range_index.get(tid, ([], [], []))
        index = bisect_right(starts, launch) - 1
        enclosing = []
        while index >= 0 and ends[index] > launch:
            row = ordered[index]
            if launch < row["end"]:
                enclosing.append(row)
            index -= 1
        return enclosing

    if not steps:
        raise ValueError("No complete step NVTX ranges for " + step_prefix)
    provenance_index = {}
    for tid, thread_ranges in provenance_ranges.items():
        ordered = sorted(thread_ranges, key=lambda entry: entry[0])
        maximum_end = 0
        ends = []
        for _, end, _ in ordered:
            maximum_end = max(maximum_end, end)
            ends.append(maximum_end)
        provenance_index[tid] = ([entry[0] for entry in ordered], ends, ordered)

    def launch_provenance(tid, launch):
        starts, ends, ordered = provenance_index.get(tid, ([], [], []))
        index = bisect_right(starts, launch) - 1
        enclosing = []
        while index >= 0 and ends[index] > launch:
            start, end, text = ordered[index]
            if launch < end:
                enclosing.append({"start": start, "end": end, "tid": tid, "text": text})
            index -= 1
        return sorted(enclosing, key=lambda row: row["end"] - row["start"])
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
    before_window = []
    if budget is not None and orphans:
        # CoarseCapture synchronizes before opening each step. Never clip correlated executions.
        first = {}
        for step in steps:
            pid = breakdown.derive_global_pid(step['tid'])
            if step_ordinal(step['text']) >= warmup_steps:
                first.setdefault(pid, step['start'])
        unresolved = []
        for activity, _, start, end, _, pid, corr, launch, _ in rows:
            if launch is None:
                if pid in first and end <= first[pid]:
                    before_window.append(dict(activity=activity, correlation=corr, pid=pid, start_ns=start, end_ns=end))
                else:
                    unresolved.append(corr)
        if unresolved:
            raise ValueError(f'GPU activity without launch provenance: correlations {unresolved}')
    rows_by_pid = defaultdict(list)
    for order, item in enumerate(rows):
        if item[7] is not None:
            rows_by_pid[item[5]].append((item[7], order, item))
    launch_index = {}
    for pid, items in rows_by_pid.items():
        items.sort(key=lambda entry: entry[0])
        launch_index[pid] = ([entry[0] for entry in items], items)
    phase_ranges_by_pid = defaultdict(list)
    for order, row in enumerate(ranges):
        if "phase" in row["fields"]:
            phase_ranges_by_pid[breakdown.derive_global_pid(row["tid"])].append((row["start"], order, row))
    phase_range_index = {}
    for pid, items in phase_ranges_by_pid.items():
        items.sort(key=lambda entry: entry[0])
        phase_range_index[pid] = ([entry[0] for entry in items], items)
    results = []
    for step in steps:
        ordinal = step_ordinal(step["text"])
        is_warmup = warmup_steps > 0 and ordinal is not None and ordinal < warmup_steps
        activities = []
        phase_intervals = defaultdict(list)
        compute = []
        communication = []
        unknown = []
        replay = []
        step_pid = breakdown.derive_global_pid(step["tid"])
        launch_starts, launch_items = launch_index.get(step_pid, ([], []))
        matched_rows = sorted(
            launch_items[bisect_left(launch_starts, step["start"]):bisect_left(launch_starts, step["end"])],
            key=lambda entry: entry[1],
        )
        for _, _, (activity, activity_id, start, end, stream, pid, correlation, launch, tid) in matched_rows:
            enclosing = enclosing_ranges(tid, launch)
            child = None
            if budget is not None and not is_warmup:
                parent, phase, child = launch_ownership(
                    enclosing, explicit_commands, uid_uses, cmd_prefix, budget, step, ordinal, pid, tid, correlation)
                identity = parent or (phase if phase and phase['fields']['phase'] != 'replay_io' else None)
            else:
                parent = innermost(r for r in enclosing if 'phase' not in r['fields'])
                phase = launch_phase(enclosing)
                identity = phase if phase and phase['fields']['phase'] != 'replay_io' else parent
            kind = phase['fields']['phase'] if phase else None
            op = identity["fields"]["op"] if identity else None
            record = {
                "activity": activity, "activity_id": activity_id,
                "correlation_id": correlation, "launch_tid": tid,
                "start_ns": start, "end_ns": end, "launch_ns": launch,
                "stream": stream, "op": op, "kind": kind,
                "cmd_uid": identity["fields"].get("cmd_uid") if identity else None,
                "outlives_cmd": bool(parent and end > parent["end"]),
            }
            if identity and "native_call" in identity["fields"]:
                record["native_call"] = identity["fields"]["native_call"]
            if activity == "kernel":
                record["kernel_id"] = activity_id
            if budget is not None:
                if child:
                    record['collective'] = child
                record['launch_parent'] = parent['fields'].get('cmd_uid') if parent else None
                record['launch_op'] = parent['fields'].get('op') if parent else None
                record['in_replay_io'] = (any(r['fields'].get('phase') == 'replay_io' for r in enclosing)
                                          if is_warmup else kind == 'replay_io')
            activities.append(record)
            if kind == "compute" and op is not None:
                compute.append(record)
                phase_intervals[op].append(record)
            elif kind == "comm":
                communication.append(record)
            elif kind == "replay_io":
                replay.append(record)
            else:
                record["enclosing_nvtx"] = [] if is_warmup else launch_provenance(tid, launch)
                unknown.append(record)
        phase_starts, phase_items = phase_range_index.get(step_pid, ([], []))
        step_phase_ranges = [
            entry[2]
            for entry in sorted(
                phase_items[bisect_left(phase_starts, step["start"]):bisect_left(phase_starts, step["end"])],
                key=lambda entry: entry[1],
            )
        ]
        results.append({
            "label": step["text"], "host_ms": (step["end"] - step["start"]) / 1e6,
            "start_ns": step["start"], "end_ns": step["end"], "global_tid": step["tid"],
            "phase_ranges": step_phase_ranges,
            "compute": summarize(compute), "communication": summarize(communication),
            "replay_io": summarize(replay), "replay_activities": replay,
            "phases": {op: summarize(intervals) for op, intervals in phase_intervals.items()},
            "activities": activities,
            "kernels": [row for row in activities if row["activity"] == "kernel"],
            "unknown_activities": unknown,
            "unknown_kernels": [row for row in unknown if row["activity"] == "kernel"],
            "qualified": bool(activities) and not unknown and (budget is not None or not orphans),
        })
        if budget is not None and not is_warmup:
            selected = [r for r in landmarks if breakdown.derive_global_pid(r['tid']) == step_pid
                        and step['start'] <= r['start'] and r['end'] <= step['end']]
            commands = [r for r in commands_by_thread[step['tid']] if step['start'] <= r['start'] and r['end'] <= step['end']]
            sample = results[-1]
            sample['budget'] = attribute_step(sample, selected, budget, summarize, commands)
            unknown[:] = [r for r in unknown if r['budget_owner']['role'] != 'step_bookkeeping']
            sample['unknown_kernels'] = [r for r in unknown if r['activity'] == 'kernel']
            sample['qualified'] = bool(activities) and not unknown
    return {"steps": results, "activity_tables": activity_tables,
            "orphan_correlations": orphans, "orphans_before_window": before_window, "qualified": all(row["qualified"] for row in results)}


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
