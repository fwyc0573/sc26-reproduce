"""Read existing Nsight forward launch/synchronization evidence only."""
import bisect
from collections import Counter, defaultdict
import json
from statistics import median
import sqlite3
from datetime import datetime, timezone

ROOT = '/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/'
PATHS = {
    'native_nvtx': ROOT+'old_dense_native_scoped_1113b/repetition0_nvtx.sqlite',
    'nvtx_only': ROOT+'old_dense_formal_fake_1113a/repetition0_rank0_nvtx.sqlite',
    'original_cmd_on': ROOT+'old_dense_formal_fake_1113a/repetition0_rank0_on_nvtx.sqlite',
    'corrected_cmd_on': ROOT+'old_dense_corrected_rank0_1113a/rank0_on_nvtx.sqlite',
}

def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


def intersection(left, right):
    left, right = merged(left), merged(right)
    total = index_left = index_right = 0
    while index_left < len(left) and index_right < len(right):
        first, second = left[index_left], right[index_right]
        total += max(0, min(first[1], second[1]) - max(first[0], second[0]))
        if first[1] <= second[1]:
            index_left += 1
        else:
            index_right += 1
    return total


def union(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    left, right = ordered[0]
    total = 0
    for start, end in ordered[1:]:
        if start > right:
            total += right-left
            left, right = start, end
        else:
            right = max(right, end)
    return total+right-left

report = {'observed_at': datetime.now(timezone.utc).isoformat(),
          'scope': 'Existing profiled rank0/repetition0 forward launches; excludes whole-step accuracy claims.',
          'modes': {}}
for mode, path in PATHS.items():
    connection = sqlite3.connect('file:'+path+'?mode=ro', uri=True)
    ranges = []
    for text, start, end, tid in connection.execute(
            "SELECT text,start,end,globalTid FROM NVTX_EVENTS "
            "WHERE text LIKE 'cmd_trace|rank=0|op=forward_step|%' ORDER BY start"):
        fields = dict(field.split('=', 1) for field in text.split('|')[1:])
        if 'phase' not in fields and 5 <= int(fields['iter']) < 15:
            ranges.append({'ordinal': int(fields['iter']), 'batch': int(fields['batch']),
                           'start_ns': start, 'end_ns': end, 'tid': tid,
                           'api_counts': Counter(), 'api_ns': defaultdict(int), 'activities': [],
                           'runtime': [], 'pytorch': []})
    assert len(ranges) == 40, (mode, len(ranges))
    starts = [row['start_ns'] for row in ranges]
    correlations = {}
    for start, end, tid, correlation, name in connection.execute(
            'SELECT r.start,r.end,r.globalTid,r.correlationId,s.value '
            'FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id '
            'WHERE r.start>=? AND r.start<=? ORDER BY r.start',
            (ranges[0]['start_ns'], ranges[-1]['end_ns'])):
        index = bisect.bisect_right(starts, start)-1
        if index >= 0 and end <= ranges[index]['end_ns'] and tid == ranges[index]['tid']:
            row = ranges[index]
            row['api_counts'][name] += 1
            row['api_ns'][name] += end-start
            row['runtime'].append((start, end))
            correlations[(tid & ~((1 << 24)-1), correlation)] = index
    for start, end, tid in connection.execute(
            "SELECT n.start,n.end,n.globalTid FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId=s.id "
            "WHERE n.start>=? AND n.end<=? "
            "AND COALESCE(n.text,s.value) LIKE '%op_id = %' ORDER BY n.start",
            (ranges[0]['start_ns'], ranges[-1]['end_ns'])):
        index = bisect.bisect_right(starts, start)-1
        if index >= 0 and tid == ranges[index]['tid'] and end <= ranges[index]['end_ns']:
            ranges[index]['pytorch'].append((start, end))
    for table in ['CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET']:
        for start, end, pid, correlation in connection.execute('SELECT start,end,globalPid,correlationId FROM '+table):
            if (pid, correlation) in correlations:
                ranges[correlations[pid, correlation]]['activities'].append((start, end))
    for row in ranges:
        active = merged(row['activities'])
        row['idle'] = [(first[1], second[0]) for first, second in zip(active, active[1:])]
    steps = []
    for ordinal in range(5, 15):
        rows = [row for row in ranges if row['ordinal'] == ordinal]
        activities = [interval for row in rows for interval in row['activities']]
        counts = sum((row['api_counts'] for row in rows), Counter())
        durations = Counter()
        for row in rows:
            durations.update(row['api_ns'])
        active = union(activities)/1e6
        spans = sum(max(e for s,e in row['activities'])-min(s for s,e in row['activities']) for row in rows)/1e6
        host = sum(row['end_ns']-row['start_ns'] for row in rows)
        pytorch = sum(union(row['pytorch']) for row in rows)
        covered = sum(union(row['pytorch']+row['runtime']) for row in rows)
        idle = sum(union(row['idle']) for row in rows)
        idle_pytorch = sum(intersection(row['idle'], row['pytorch']) for row in rows)
        idle_covered = sum(intersection(row['idle'], row['pytorch']+row['runtime']) for row in rows)
        idle_host = sum(intersection(row['idle'], [(row['start_ns'], row['end_ns'])]) for row in rows)
        steps.append({'ordinal': ordinal, 'forward_count': len(rows), 'activity_count': len(activities),
                      'active_ms': active, 'sum_gpu_spans_ms': spans, 'span_minus_active_ms': spans-active,
                      'sum_host_windows_ms': host/1e6,
                      'pytorch_range_count': sum(len(row['pytorch']) for row in rows),
                      'pytorch_operation_union_ms': pytorch/1e6,
                      'host_outside_pytorch_and_runtime_ms': (host-covered)/1e6,
                      'gpu_idle_sum_ms': idle/1e6,
                      'gpu_idle_inside_pytorch_ms': idle_pytorch/1e6,
                      'gpu_idle_outside_pytorch_and_runtime_ms': (idle-idle_covered)/1e6,
                      'gpu_idle_outside_host_cmd_ms': (idle-idle_host)/1e6,
                      'api_counts': dict(counts), 'api_ms': {k:v/1e6 for k,v in durations.items()}})
    report['modes'][mode] = {'source_sqlite': path, 'samples': steps,
        'medians': {key:median(row[key] for row in steps) for key in
                    ['active_ms','sum_gpu_spans_ms','span_minus_active_ms','sum_host_windows_ms','activity_count',
                     'pytorch_range_count','pytorch_operation_union_ms','host_outside_pytorch_and_runtime_ms',
                     'gpu_idle_sum_ms','gpu_idle_inside_pytorch_ms',
                     'gpu_idle_outside_pytorch_and_runtime_ms','gpu_idle_outside_host_cmd_ms']},
        'api_count_medians': {key:median(row['api_counts'].get(key,0) for row in steps)
                              for key in sorted(set(k for row in steps for k in row['api_counts']))},
        'api_ms_medians': {key:median(row['api_ms'].get(key,0) for row in steps)
                           for key in sorted(set(k for row in steps for k in row['api_ms']))}}
    connection.close()
print(json.dumps(report, indent=2))
