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


def cuda_operation(name):
    """Return the complete driver/runtime operation without Nsight version or stream suffixes."""
    base = re.sub(r'(?:_v\d+|_ptsz|_ptds)+$', '', name or '')
    match = re.fullmatch(r'(?:cuda|cu)([A-Z]\w*)', base)
    if not match or base in ('cuDeviceSynchronize', 'cudaCtxSynchronize'):
        return ''
    return match[1]


def compatible_launch(activity, api_name):
    """Can this runtime/driver entry point submit the observed device activity?"""
    op = cuda_operation(api_name) if isinstance(api_name, str) else ''
    if op == 'GraphLaunch':
        return activity in ACTIVITY_TABLES
    if activity == 'kernel':
        return op in ('LaunchKernel', 'LaunchKernelEx', 'LaunchKernelExC', 'LaunchCooperativeKernel',
                      'LaunchCooperativeKernelMultiDevice', 'Launch', 'LaunchGrid', 'LaunchGridAsync')
    if activity == 'memcpy':
        return re.fullmatch(r'Memcpy(?:HtoD|DtoH|DtoD|HtoA|AtoH|DtoA|AtoD|AtoA|Peer|2D|3D|Batch|'
                            r'ToSymbol|FromSymbol|ToArray|FromArray|ArrayToArray|3DPeer|3DBatch|'
                            r'2DToArray|2DFromArray|2DArrayToArray|2DUnaligned)?(?:Async)?', op) is not None
    if activity == 'memset':
        return re.fullmatch(r'Memset(?:D8|D16|D32|2D|3D|D2D8|D2D16|D2D32)?(?:Async)?', op) is not None
    return False


def concrete_id(value):
    return type(value) is int and 0 <= value < 0xffffffff


def known_correlation(value):
    # CUPTI reserves zero for an unknown correlation. SQL NULL is not an identity either.
    return type(value) is int and 0 < value <= 0xffffffff


ABSENT_COLUMN = object()


def compatible_sync(operation, kind, stream, event, *, allow_missing_event=False):
    if operation == 'StreamWaitEvent':
        # An older schema may not export a target column. An explicit unknown
        # value cannot authenticate that target on either supported encoding.
        return (kind in (None, 2, 3) and (stream is ABSENT_COLUMN or concrete_id(stream)) and
                (event is ABSENT_COLUMN or concrete_id(event) or allow_missing_event and event in (None, 0xffffffff)))
    if operation == 'EventQuery':
        # Without a type the target must still identify an event poll. A stream
        # and sentinel event instead identify a stream fence on these exports.
        return (kind in (None, 1, 2) and stream == 0xffffffff and concrete_id(event) or
                kind == 1 and stream is ABSENT_COLUMN and (event is ABSENT_COLUMN or concrete_id(event)))
    # Some exporters populate the optional type on only a subset of rows.
    if kind is None:
        return operation in ('StreamSynchronize', 'EventSynchronize',
                             'CtxSynchronize', 'DeviceSynchronize', 'StreamWaitValue32', 'StreamWaitValue64', 'StreamBatchMemOp')
    if operation == 'StreamSynchronize':
        return kind == 3 and concrete_id(stream) and event == 0xffffffff
    if operation == 'EventSynchronize':
        return kind == 1
    if operation in ('CtxSynchronize', 'DeviceSynchronize'):
        return kind == 4
    return False


def sync_interval(row):
    a, b = row.get('start'), row.get('end')
    return (a, b) if type(a) is int and type(b) is int and a < b else None


def unavailable_sync_time(row):
    a, b = row.get('start'), row.get('end')
    return a is None and b is None or type(a) is type(b) is int and a == b == 0


def plausible_query(call, row):
    if (cuda_operation(call['name']) != 'EventQuery' or type(call['result']) is not int or
            call['result'] not in (0, 600) or type(call['start']) is not int or
            type(call['end']) is not int or call['end'] < call['start']):
        return False
    interval = sync_interval(row)
    if interval is None:
        return unavailable_sync_time(row)
    return call['start'] <= interval[1] and interval[0] <= call['end']


def check_api_identity(index, call):
    key = call['tid'], call['start'], call['corr']
    other = index.setdefault(key, call)
    if any(other[k] != call[k] for k in ('end', 'result', 'name')):
        raise ValueError(f'Conflicting CUDA API rows for thread, start and correlation {key}')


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


def analyze(conn, step_prefix, cmd_prefix="cmd_trace", warmup_steps=0, *, budget=None, screen=None, launch_owner=None, residual_witness=None):
    strict = budget is not None or screen is not None
    if strict:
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
            if strict:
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

    if screen is not None:
        steps = [s for s in steps if s['text'] in {
            f"{step_prefix}|rank={screen['rank']}|sample={i}" for i in screen['steps']}]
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
              ON k.correlationId between 1 and 4294967295 AND api.correlationId=k.correlationId
             AND (api.globalTid & ?) = k.globalPid
            WHERE k.globalPid IN ({placeholders})
            ORDER BY k.start
        """, [~breakdown.GLOBAL_TID_LOCAL_MASK, *sorted(pids)]))
    kernel_names = {}; copy_bytes = {}; screen_apis = defaultdict(list); api_details = {}
    if screen is not None:
        # A cut can contain a host fence without any correlated kernel or memory activity.
        details = defaultdict(dict)
        for field, table in [('sync_rows', 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'),
                             ('event_rows', 'CUPTI_ACTIVITY_KIND_CUDA_EVENT')]:
            if table in available:
                cursor = conn.execute(f'select rowid,* from {table} where globalPid in ({placeholders})', sorted(pids))
                names = [d[0] for d in cursor.description]
                for values in cursor:
                    row = dict(zip(names, values), table=table)
                    details[row['globalPid'], row['correlationId']].setdefault(field, []).append(row)
        sync_owners = defaultdict(list)
        targets = {}
        for activity, table in activity_tables.items():
            cols = [r[1] for r in conn.execute(f'pragma table_info({table})') if r[1] in ('deviceId', 'contextId')]
            if cols:
                for rowid, *target in conn.execute(f'select rowid,{",".join(cols)} from {table} where globalPid in ({placeholders})', sorted(pids)):
                    targets[activity, rowid] = dict(zip(cols, target))
        for api in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
            if api not in available:
                continue
            for rowid,a,b,tid,corr,name,result in conn.execute(
                    f'select a.rowid,a.start,a.end,a.globalTid,a.correlationId,s.value,a.returnValue from {api} a '
                    f'left join StringIds s on s.id=a.nameId where (a.globalTid & ?) in ({placeholders})',
                    [~breakdown.GLOBAL_TID_LOCAL_MASK, *sorted(pids)]):
                call = dict(table=api,rowid=rowid,start=a,end=b,tid=tid,corr=corr,name=name,result=result)
                pid = breakdown.derive_global_pid(tid)
                evidence = details.get((pid, corr), {}) if known_correlation(corr) else {}
                if 'sync_rows' in evidence:
                    sync_owners[pid, corr].append(call.copy())
                call.update(evidence)
                check_api_identity(api_details, call)
                screen_apis[pid].append(call)
        unjoined = defaultdict(list)
        process_sync = defaultdict(list)
        executions = {(r[5], r[6]) for r in rows}
        for key, record in details.items():
            sync = record.get('sync_rows', ())
            owners = sync_owners.get(key, [])
            if not owners:
                unjoined[key[0]].extend(sync)
            unique = len(sync) == len(owners) == 1 and not record.get('event_rows') and key not in executions
            for row in sync:
                process_sync[key[0]].append(dict(row=row, owners=owners, unique=unique))
        if 'bytes' in {r[1] for r in conn.execute('pragma table_info(CUPTI_ACTIVITY_KIND_MEMCPY)')}:
            copy_bytes = dict(conn.execute('select rowid,bytes from CUPTI_ACTIVITY_KIND_MEMCPY'))
        kernel_names = dict(conn.execute('select k.rowid,s.value from CUPTI_ACTIVITY_KIND_KERNEL k '
                                         'left join StringIds s on s.id=k.shortName'))
    ids = [(row[0], row[1]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Ambiguous CUDA launch correlation within a process")
    # Keep raw issuer matches in samples for a precise diagnostic, but never
    # let a foreign thread or out-of-scope nonlaunch discharge a lost launch.
    orphans = [corr for kind, _, _, _, _, pid, corr, launch, _ in rows
               if launch is None or launch_owner is not None and launch_owner(pid, corr, kind) is None]
    before_window = []
    after_window = []
    if strict and orphans:
        # CoarseCapture synchronizes before opening each step. Never clip correlated executions.
        first = {}
        for step in steps:
            pid = breakdown.derive_global_pid(step['tid'])
            if step_ordinal(step['text']) >= warmup_steps:
                first.setdefault(pid, step['start'])
        unresolved = []
        window = screen.get('calibrated_window') if screen else None
        # A later timestamp on an uncalibrated device cannot discharge a missing launch.
        located = {kind: table for kind, table in activity_tables.items() if window and
                   {'deviceId', 'contextId'}.issubset(r[1] for r in conn.execute(f'pragma table_info({table})'))}
        for activity, rowid, start, end, _, pid, corr, launch, _ in rows:
            if launch is None:
                placed = type(start) is int and type(end) is int and start < end
                on_device = not window or (activity in located and
                        conn.execute(f'select deviceId,contextId from {located[activity]} where rowid=?',
                                     (rowid,)).fetchone() == window['device_context'])
                if placed and window and start >= window['end'] and on_device:
                    after_window.append(dict(activity=activity, correlation=corr, pid=pid, start_ns=start, end_ns=end))
                elif placed and on_device and pid in first and end <= (min(first[pid], window['start']) if window else first[pid]):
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
        bookkeeping = set()
        if screen is not None and screen.get('mode') == 'native':
            commands = [r for tid, cmd in commands_by_thread.items() if breakdown.derive_global_pid(tid) == step_pid
                        for r in cmd if r['start'] < step['end'] and step['start'] < r['end']]
            parents = [r for r in commands if 'phase' not in r['fields']]
            optimizer = [r for r in parents if r['fields']['op'] == 'optimizer_step' and r['tid'] == step['tid']]
            backward_ends = [r['end'] for r in parents if r['fields']['op'] in ('backward_step', 'dp_allreduce')]
            backward_ends.extend(r['end'] for r in native_calls if r['tid'] == step['tid'] and
                                 step['start'] <= r['start'] < step['end'])
            sample_counts = []
            for r in sorted(commands, key=lambda r: r['start']):
                f = r['fields']
                if f.get('op') not in ('broadcast', 'all_reduce') or f.get('phase') != 'comm':
                    continue
                if any(p['tid'] == r['tid'] and p['start'] <= r['start'] and r['end'] <= p['end'] for p in parents):
                    continue  # Entered collective: retain the normal owner checks.
                if (len(optimizer) != 1 or r['tid'] != step['tid'] or
                        any(q is not r and q['start'] < r['end'] and r['start'] < q['end'] for q in commands)):
                    raise ValueError('standalone collective crosses commands or lacks a step owner')
                if backward_ends and max(backward_ends) <= r['start'] and r['end'] <= optimizer[0]['start']:
                    sample_counts.append(f['op'])
                elif f['op'] != 'all_reduce' or r['start'] < optimizer[0]['end']:
                    raise ValueError('standalone collective outside sample count or post-optimizer bookkeeping')
                bookkeeping.add(f.get('cmd_uid'))
                launch_ownership([r], explicit_commands, uid_uses, cmd_prefix, screen, step, ordinal,
                                 step_pid, r['tid'], f['op'], bookkeeping=bookkeeping)
            # _get_samples_seen_in_iteration: optional DP sum on the final stage, then PP broadcast.
            if sample_counts and sample_counts != ['broadcast'] and not (
                    screen['rank'] // screen['degree'] == screen['pp'] - 1 and
                    sample_counts == ['all_reduce', 'broadcast']):
                raise ValueError('unexpected standalone PP sample-count sequence')
        for _, _, (activity, activity_id, start, end, stream, pid, correlation, launch, tid) in matched_rows:
            enclosing = enclosing_ranges(tid, launch)
            child = None
            if strict and not is_warmup:
                parent, phase, child = launch_ownership(
                    enclosing, explicit_commands, uid_uses, cmd_prefix, screen if screen is not None else budget, step, ordinal, pid, tid, correlation,
                    bookkeeping=bookkeeping)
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
            if screen is not None:
                api = api_details[tid,launch,correlation]
                record.update(api_name=api['name'], api_result=api['result'], api_end=api['end'],
                              **targets.get((activity, activity_id), {}))
                if activity == 'memcpy':
                    record['bytes'] = copy_bytes.get(activity_id)
            if identity and "native_call" in identity["fields"]:
                record["native_call"] = identity["fields"]["native_call"]
            if activity == "kernel":
                record["kernel_id"] = activity_id
                if screen is not None:
                    record['kernel'] = kernel_names[activity_id]
                    if not record['kernel']:
                        raise ValueError('missing kernel short name for screen launch')
                    if record['cmd_uid'] in bookkeeping and not record['kernel'].lower().startswith('nccl'):
                        raise ValueError('standalone bookkeeping kernel is not NCCL')
                    if record['kernel'].lower().startswith('nccl') and kind != 'comm':
                        raise ValueError(f'NCCL kernel without communication owner: correlation {correlation}')
            if strict:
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
            "qualified": bool(activities) and not unknown and (strict or not orphans),
        })
        if residual_witness is not None and not is_warmup:
            starts, ends, ordered = range_index.get(step['tid'], ([], [], []))
            commands = [r for r in ordered[bisect_right(ends, step['start']):bisect_left(starts, step['end'])]
                        if r['text'].startswith(cmd_prefix + '|') and r['end'] > step['start']]
            roles = residual_witness(conn, results[-1], commands)
            for row in unknown:
                key = row['activity'], row['activity_id']
                if key in roles:
                    row['residual_role'] = roles[key]
        if screen is not None:
            results[-1]['process_sync_rows'] = process_sync[step_pid]
            results[-1]['unjoined_sync_rows'] = unjoined[step_pid]
            results[-1]['cuda_apis'] = [a for a in screen_apis[step_pid] if
                step['start'] <= a['start'] < step['end'] or a['start'] < step['start'] < a['end']]
            results[-1]['work_ranges'] = [dict(start=a,end=b,tid=tid,text=text)
                for tid, entries in provenance_ranges.items() if breakdown.derive_global_pid(tid)==step_pid
                for a,b,text in entries if a < step['end'] and step['start'] < b and
                (text.startswith(('nccl:', 'c10d::', 'aten::')) or re.search(r'(?i)wait|consumer|synchronize', text))]
            results[-1]['parent_ranges'] = [r for r in commands_by_thread[step['tid']]
                if 'phase' not in r['fields'] and 'autograd_node' not in r['fields']
                and step['start'] <= r['start'] and r['end'] <= step['end']]
            results[-1]['cmd_ranges'] = [r for tid, rows in commands_by_thread.items()
                if breakdown.derive_global_pid(tid)==step_pid for r in rows
                if r['start'] < step['end'] and step['start'] < r['end']]
            for r in results[-1]['cmd_ranges']:
                if r['fields'].get('op') != '_communicate':
                    continue
                if (r['fields'].get('phase') != 'comm' or r['tid'] != step['tid'] or
                        not step['start'] <= r['start'] < r['end'] <= step['end']):
                    raise ValueError('invalid standalone PP communication scope')
                # Validate the whole range, even when its only launch is in the gap between parents.
                if any(q is not r and q['start'] < r['end'] and r['start'] < q['end']
                       for q in commands_by_thread[r['tid']]):
                    raise ValueError('PP communication crosses another CMD owner')
                launch_ownership([r], explicit_commands, uid_uses, cmd_prefix, screen, step,
                                 ordinal, step_pid, r['tid'], '_communicate')
        if budget is not None and not is_warmup:
            selected = [r for r in landmarks if breakdown.derive_global_pid(r['tid']) == step_pid
                        and step['start'] <= r['start'] and r['end'] <= step['end']]
            commands = [r for r in commands_by_thread[step['tid']] if step['start'] <= r['start'] and r['end'] <= step['end']]
            sample = results[-1]
            sample['budget'] = attribute_step(sample, selected, budget, summarize, commands)
            unknown[:] = [r for r in unknown if r['budget_owner']['role'] != 'step_bookkeeping']
            sample['unknown_kernels'] = [r for r in unknown if r['activity'] == 'kernel']
            sample['qualified'] = bool(activities) and not unknown
    # Keep unattached activity rows as well: absence of a corresponding API is
    # distinguishable from absence of the optional CUPTI table or columns.
    raw_targets = {key: [row for record in details.values() for row in record.get(key, [])]
                   for key in ('sync_rows', 'event_rows')} if screen is not None else {}
    return {**raw_targets, "steps": results, "activity_tables": activity_tables,
            "orphan_correlations": orphans, "orphans_before_window": before_window, "orphans_after_window": after_window, "qualified": all(row["qualified"] for row in results)}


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
