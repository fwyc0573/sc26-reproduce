"""Explain event query counts in the original rank-one Qwen Nsight profiles."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def runtime_family(name):
    if name == 'cudaEventQuery':
        return 'event_query'
    if 'Synchronize' in name:
        return 'synchronize'
    if name.startswith('cudaEvent'):
        return 'event_lifecycle'
    return 'other_runtime'


def observe_completions(labels, calls, thread, hi):
    """Read the CUDA query burst following each command without assuming its length."""
    starts = [a for a, _, _ in calls]
    commands = [(a, z, text) for a, z, tid, text in labels if thread == tid
                and text.startswith('cmd_trace|') and '|phase=' not in text]
    assert len(commands) == 28
    result = []
    for i, (begin, end, label) in enumerate(commands):
        following = commands[i + 1][0] if i + 1 < len(commands) else hi
        assert end <= following
        # Backward records its markers on the autograd thread, then resolves them on the parent thread.
        replay_ends = sorted(z for a, z, _, text in labels if begin <= a and z <= end
                             and text == 'scaling_replay_io|rank=1')
        markers = [a for a, z, _, text in labels if begin <= a and z <= end
                   and text == label + '|phase=comm']
        prefix_lengths = [bisect_right(replay_ends, marker) for marker in markers]
        gap = calls[bisect_left(starts, end):bisect_left(starts, following)]
        assert gap and gap[-1][1] <= following
        sync = next(i for i, (_, _, name) in enumerate(gap) if name == 'cudaDeviceSynchronize')
        first = sync + 1
        j = first
        while j < len(gap) and gap[j][2] == 'cudaEventQuery':
            j += 1
        observed = j - first
        result.append(dict(command=label, replay_intervals=len(replay_ends),
                           marker_prefix_lengths=prefix_lengths,
                           observed_query_burst=observed,
                           query_api_ns=sum(z - a for a, z, _ in gap[first:j]),
                           first_to_last_query_ns=(gap[j - 1][1] - gap[first][0]) if observed else 0))
    return result


def completion_queries(labels, calls, thread, hi):
    commands = observe_completions(labels, calls, thread, hi)
    for cmd in commands:
        prefixes = cmd['marker_prefix_lengths']
        cmd['repeat_segment_queries'] = 2 * sum(prefixes)
        cmd['predicted_queries'] = 2 * (cmd['replay_intervals'] + 1 + len(prefixes) + sum(prefixes))
        assert cmd['predicted_queries'] == cmd['observed_query_burst'], cmd['command']
    return commands


def profile(directory, case, mode):
    plan = read(directory / 'plan.json')
    verified = read(Path(plan['plan_path'].replace('_plan.json', '_verified.json')))
    assert verified['passed'] and verified['uid'] == case['current_uid'] and plan['rank'] == 1
    original = verified['artifacts'][mode]['profile']
    db = directory / (mode + '.sqlite')
    export = read(directory / (mode + '.export.json'))
    assert sha256(db) == export['sqlite_sha256'] and sha256(directory / (mode + '.nsys-rep')) == original['sha256'] == export['profile_sha256']
    cmd_pins = {v for k, v in plan['source_sha256'].items() if k.endswith('/megatron/profiler/cmd.py')}
    assert len(cmd_pins) == 1
    return dict(profile=original, sqlite_sha256=export['sqlite_sha256'], cmd_sha256=cmd_pins.pop(),
                uid=case['current_uid'], **measure_profile(db, mode, case['comparisons']['current']['modes'][mode], completion_queries))


def measure_profile(db, mode, samples, completion_reader):
    conn = sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True)
    ranges = conn.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE text LIKE 'dense_native_sample|rank=1|sample=%' ORDER BY start").fetchall()
    assert [int(r[3].split('=')[-1]) for r in ranges] == list(range(15))
    assert all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:]))
    thread, = {r[2] for r in ranges}
    api_names = dict(conn.execute('SELECT id,value FROM StringIds'))
    metrics = []
    for step, (lo, hi, _, label) in zip(samples, ranges[5:], strict=True):
        assert int(label.split('=')[-1]) == step['ordinal']
        counts, times = Counter(), Counter()
        spans = []
        for a, z, sid in conn.execute('SELECT start,end,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start<? AND end>? ORDER BY start', (thread, hi, lo)):
            a, z = max(a, lo), min(z, hi)
            assert z >= a and (not spans or a >= spans[-1][1])
            name = api_names[sid].split('_v')[0]
            family = runtime_family(name)
            counts[family] += 1
            times[family] += z - a
            spans.append((a, z, name))
        scope = hi - lo
        outside = scope - sum(times.values())
        assert outside >= 0
        row = dict(ordinal=step['ordinal'], scope_ns=scope, counts=counts, api_ns=times,
                   outside_recorded_runtime_ns=outside)
        if mode == 'on_nvtx':
            labels = conn.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE start>=? AND end<=? AND (text LIKE 'cmd_trace|%' OR text='scaling_replay_io|rank=1') ORDER BY start", (lo, hi)).fetchall()
            commands = completion_reader(labels, spans, thread, hi)
            assert sum(len(c['marker_prefix_lengths']) for c in commands) == sum(step['sub_operations'].values())
            row['completion'] = commands
        metrics.append(row)
    has_driver = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='CUPTI_ACTIVITY_KIND_DRIVER'").fetchone())
    conn.close()
    return dict(main_tid=thread, has_driver_table=has_driver, steps=metrics)


def compare(directory, case):
    modes = {m: profile(directory, case, m) for m in ('nvtx', 'on_nvtx')}
    paired = []
    for base, timed in zip(modes['nvtx']['steps'], modes['on_nvtx']['steps'], strict=True):
        assert base['ordinal'] == timed['ordinal']
        commands = timed['completion']
        def difference(field, name):
            return timed[field].get(name, 0) - base[field].get(name, 0)
        paired.append(dict(ordinal=timed['ordinal'], queries=difference('counts', 'event_query'),
                           query_bursts=sum(c['observed_query_burst'] for c in commands),
                           repeated_queries=sum(c['repeat_segment_queries'] for c in commands),
                           query_ns=difference('api_ns', 'event_query'), lifecycle_ns=difference('api_ns', 'event_lifecycle'),
                           sync_ns=difference('api_ns', 'synchronize'), other_runtime_ns=difference('api_ns', 'other_runtime'),
                           outside_runtime_ns=timed['outside_recorded_runtime_ns'] - base['outside_recorded_runtime_ns'],
                           scope_ns=timed['scope_ns'] - base['scope_ns']))
        row = paired[-1]
        assert row['scope_ns'] == sum(row[k] for k in ('query_ns', 'lifecycle_ns', 'sync_ns', 'other_runtime_ns', 'outside_runtime_ns'))
    return dict(case=case['case'], modes=modes, paired=paired,
                medians={k: median(row[k] for row in paired) for k in paired[0] if k != 'ordinal'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wall', type=Path)
    parser.add_argument('case')
    parser.add_argument('profile_directory', type=Path)
    args = parser.parse_args()
    case, = (c for c in read(args.wall)['cases'] if c['case'] == args.case)
    print(json.dumps(compare(args.profile_directory, case), separators=(',', ':'), allow_nan=False))
