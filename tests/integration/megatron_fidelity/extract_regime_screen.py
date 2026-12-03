"""Criterion 7: clip owned compute to each clean CMD on its own rank's Nsight clock."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys

from analyze_nsys_launches import ABSENT_COLUMN, analyze, compatible_sync, concrete_id, cuda_operation, plausible_query, step_ordinal, sync_interval
from context_operands import protocol
from late_peer_plan import CALIBRATION_PURPOSE, PURPOSE, digest, require, string_list
from probe_target_model_constructors import check_attention
from regime_acquisition import OBSERVER, TRANSPORT, declaration, check_binding, clock_input, launch_label, load, scopes, gpu_uuid, normalize_bus_location, warmed_window
from target_timing_cases import ROOT, get_case, training_arguments

sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))

CASE = 'dense_te_cp2_s4096_pp4_det'
OPS = {'forward_step': 'forward', 'backward_step': 'backward', 'optimizer_step': 'optimizer'}
FORMAT = 'clipped-parent-regime-v1'


def union(intervals):
    out = []
    for a,b in sorted((a,b) for a,b in intervals if a < b):
        if out and a <= out[-1][1]:
            out[-1][1] = max(b,out[-1][1])
        else:
            out.append([a,b])
    return out


def length(intervals):
    return sum(b-a for a,b in intervals)


def clipped(parent, compute, cuts, host_error, gpu_error):
    """Enclose the quotient by shrinking retained sets and expanding excluded sets, then reverse."""
    require(all(type(e) is int and e >= 0 for e in (host_error,gpu_error)), 'invalid endpoint error')
    a,b = parent
    require(a < b and all(x < y for x,y in [*compute,*cuts]), 'reversed screen interval')

    def measure(sign):
        lo,hi = a-sign*host_error,b+sign*host_error
        c = union((max(lo,x-sign*gpu_error), min(hi,y+sign*gpu_error)) for x,y in compute)
        excluded = union((max(lo,x+sign*host_error), min(hi,y-sign*host_error)) for x,y in cuts)
        intersection = union((max(x,u),min(y,v)) for x,y in c for u,v in excluded)
        return length(c)-length(intersection), max(0,hi-lo)-length(excluded)

    n,d = measure(0); nl,dl = measure(-1); nh,dh = measure(1)
    require(dl > 0, 'no resolved parent duration after restore cuts')
    return dict(numerator_ns=n, denominator_ns=d, numerator_bounds_ns=[nl,nh], denominator_bounds_ns=[dl,dh],
                ratio=n/d, ratio_bounds=[nl/dh,min(1,nh/dl)], restore_cuts_ns=union(cuts),
                owned_compute_ns=union(compute), parent_ns=[a,b], host_endpoint_error_ns=host_error,
                gpu_endpoint_error_ns=gpu_error)


def disjoint(rows, reason):
    ordered = sorted(rows, key=lambda r: r['start'])
    require(all(a['end'] <= b['start'] for a,b in zip(ordered, ordered[1:])), reason)


class ThreadRanges:
    """Find every owner-thread interval intersecting a half-open cut, including crossing calls."""
    def __init__(self, rows):
        by_tid = defaultdict(list)
        for row in rows:
            by_tid[row['tid']].append(row)
        self.by_tid = {}
        for tid, rows in by_tid.items():
            rows.sort(key=lambda a:a['start'])
            ends = []
            for a in rows:
                ends.append(max(ends[-1] if ends else a['end'], a['end'], a['start']+1))
            self.by_tid[tid] = [a['start'] for a in rows], ends, rows

    def overlapping(self, r):
        starts, ends, rows = self.by_tid.get(r['tid'], ([], [], []))
        return [a for a in rows[bisect_right(ends,r['start']):bisect_left(starts,r['end'])]
                if a['start'] >= r['start'] or a['end'] > r['start']]


# copy_receive loads, fingerprints and copies the received tensor. Reduction replay
# also snapshots, reconstructs and compares operands, including chunked CPU diagnostics.
COPY_OPS = {'aten::copy_', 'aten::_to_copy', 'aten::to'}
PIPELINE_OPS = COPY_OPS | {'aten::' + n for n in (
    'empty empty_like empty_strided set_ detach contiguous clone reshape view as_strided '
    'resolve_conj resolve_neg slice eq select').split()}
REDUCTION_OPS = PIPELINE_OPS | {'aten::' + n for n in (
    'add add_ maximum minimum equal is_same_size isfinite abs ne mul all item _local_scalar_dense '
    'split narrow fill_ sum argmax index nonzero sub div where max arange remainder floor_divide '
    'stack cat unsqueeze unbind lift_fresh flatten alias expand _reshape_alias').split()}
MEMCPY = re.compile(r'Memcpy(?:DtoD|HtoD|DtoH|Peer|2D|3D)?(?:Async)?')
METADATA = {'GetDevice', 'GetLastError', 'PeekAtLastError', 'CtxGetCurrent', 'CtxGetDevice'}
GENERAL_METADATA = METADATA | {'Malloc', 'MallocAsync', 'MallocHost', 'HostAlloc', 'MemAlloc', 'MemAllocAsync',
                               'MemHostAlloc', 'MemAllocHost', 'MemGetInfo', 'GetDeviceCount', 'GetDeviceProperties',
                               'DeviceGetAttribute', 'PointerGetAttributes', 'StreamGetPriority', 'StreamGetFlags'}


class Submissions:
    def __init__(self, sample, expected_device_context=None, context_devices=None):
        self.expected = expected_device_context
        self.context_devices = context_devices
        self.calls = ThreadRanges(sample['cuda_apis'])
        self.issuer = sample['global_tid']
        self.sync = sample['process_sync_rows']
        self.cuts = []
        self.approved = {}
        self.work = ThreadRanges(sample['work_ranges'])
        self.device = defaultdict(list)
        for k in sample['activities']:
            self.device[k['launch_tid'], k['launch_ns'], k['correlation_id']].append(k)

    def activities(self, api):
        return self.device.get((api['tid'], api['start'], api['corr']), ())

    @staticmethod
    def owned_stream_fence(row, owners, unique):
        if not (unique and len(owners) == 1 and concrete_id(row.get('streamId')) and
                row.get('eventId', 0xffffffff) == 0xffffffff):
            return False
        owner, = owners
        if not (cuda_operation(owner['name']) == 'StreamSynchronize' and owner['result'] == 0 and
                type(owner.get('start')) is int and type(owner.get('end')) is int and owner['start'] <= owner['end']):
            return False
        if row.get('start') is None and row.get('end') is None:
            return True
        interval = sync_interval(row)
        return interval is not None and owner['start'] <= interval[0] and interval[1] <= owner['end']

    def sync_target(self, row, owners, *, unique=False):
        """Return foreign only when all surviving target fields permit that conclusion."""
        ctx, dev = row.get('contextId'), row.get('deviceId')
        if any(key in row and not concrete_id(row[key]) for key in ('contextId', 'deviceId')):
            return 'unresolved'
        if self.context_devices is not None and ctx in self.context_devices:
            mapped = self.context_devices[ctx]
            if len(mapped) != 1 or not all(map(concrete_id, mapped)) or dev not in (None, 0, *mapped):
                return 'unresolved'
            dev, = mapped
        elif dev == 0:
            dev = None  # The exporter also uses zero as an unspecified device.
        if self.expected is None:
            return 'unknown'
        exp_dev, exp_ctx = self.expected
        if ctx == exp_ctx:
            return 'local' if dev in (None, exp_dev) else 'unresolved'
        kind = row.get('syncType')
        wide = kind == 4 or any(cuda_operation(a['name']) in ('CtxSynchronize', 'DeviceSynchronize') for a in owners)
        if kind in (None, 0) and not wide:
            wide = ctx is None or not self.owned_stream_fence(row, owners, unique)
        if wide and dev in (None, exp_dev):
            return 'unknown'
        return 'foreign' if ctx is not None or dev not in (None, exp_dev) else 'unknown'

    def check_unjoined(self, approved, marker_fences):
        # Process-wide device rows can cross cuts on any thread. Index the cuts
        # together; an API can explain a row only after its restore was validated.
        cuts = ThreadRanges([dict(start=c['start'], end=c['end'], tid=0, scope=c) for c in self.cuts])
        for entry in self.sync:
            row = entry['row']; interval = sync_interval(row)
            target = self.sync_target(row, entry['owners'], unique=entry['unique'])
            if target == 'foreign':
                continue
            owner = entry['owners'][0] if entry['unique'] else None
            owned_scope = None
            if owner is not None and target != 'unresolved':
                op = cuda_operation(owner['name']); key = owner['table'], owner['rowid']
                # An independently validated clock marker retains the fence target
                # even when an older schema omits a column. Never replace a present field.
                stream, event = marker_fences.get(key, (ABSENT_COLUMN, ABSENT_COLUMN))
                compatible = compatible_sync(op, row.get('syncType'), row.get('streamId', stream),
                                             row.get('eventId', event))
                if compatible and plausible_query(owner, row):
                    continue
                # A blocking fence with no exported timestamps is bounded by
                # its unique synchronous host call. An enqueue has no such bound:
                # the ordered payload copy supplies the first device use instead.
                missing_time = row.get('start') is None and row.get('end') is None
                legacy_fence = ('start' not in row and 'end' not in row and owner['tid'] == self.issuer and
                                row.get('syncType') == 3)
                if (missing_time and compatible and owner['result'] == 0 and op == 'StreamSynchronize' and
                        (legacy_fence or key in marker_fences or key in approved)):
                    interval = sync_interval(owner)
                if compatible and key in approved and op != 'EventQuery':
                    scope, last = approved[key]
                    if missing_time and op == 'StreamWaitEvent' and owner['start'] < last:
                        interval = owner['start'], last
                    if interval and owner['start'] <= interval[0] < interval[1] <= last:
                        owned_scope = scope
            touched = self.cuts if interval is None else [c['scope'] for c in cuts.overlapping(
                dict(tid=0, start=interval[0], end=interval[1]))]
            if any(c is not owned_scope for c in touched):
                raise ValueError(f"unjoined CUDA synchronization in cut: correlation {row['correlationId']}")

    def bookkeeping(self, scope, label):
        self.cuts.append(scope)
        require(not self.calls.overlapping(scope), f'CUDA API inside {label}')
        require(not self.work.overlapping(scope), f'{label} overlaps transport or consumer work')

    def bind_targets(self, copy, sync_rows, event_rows):
        # Missing optional columns add no evidence. Concrete exported targets must
        # agree. Only CUPTI event/sync rows use zero as a placeholder device ID.
        devices, contexts = (set(), set()) if self.expected is None else ({self.expected[0]}, {self.expected[1]})
        streams = set()
        for row in [copy, *sync_rows, *event_rows]:
            for key, values in [('streamId', streams), ('contextId', contexts), ('deviceId', devices)]:
                if key in row:
                    v = row[key]
                    require(concrete_id(v), 'restore target is not concrete')
                    if key == 'deviceId' and row is not copy and v == 0 and self.context_devices is not None:
                        continue
                    values.add(v)
        if self.context_devices is not None:
            for ctx in contexts:
                mapped = self.context_devices.get(ctx, set())
                require(len(mapped) == 1 and all(concrete_id(d) for d in mapped), 'unresolved restore CUDA context')
                devices.update(mapped)
        require(all(len(ids) <= 1 for ids in (streams, contexts, devices)), 'conflicting restore CUDA targets')

    def general_restore(self, scope, kind):
        self.cuts.append(scope)
        ops = {'pipeline': PIPELINE_OPS, 'reduction': REDUCTION_OPS}[kind]
        ranges = self.work.overlapping(scope)
        require(all(r['text'].split(',', 1)[0] in ops and scope['start'] <= r['start'] <= r['end'] <= scope['end']
                    for r in ranges), f'{kind} restore overlaps transport or consumer work')
        previous_copy = None
        for api in self.calls.overlapping(scope):
            op = cuda_operation(api['name']); work = self.activities(api); sync = api.get('sync_rows', [])
            success = api['result'] == 0 or (op in ('EventQuery', 'StreamQuery') and api['result'] == 600)
            require(success and scope['start'] <= api['start'] <= api['end'] <= scope['end'] and
                    not api.get('event_rows'), f'{kind} restore contains a failed or crossing CUDA API or event')
            if op == 'StreamSynchronize':
                enclosing = [r for r in ranges if r['start'] <= api['start'] <= api['end'] <= r['end']]
                owner = min(enclosing, key=lambda r:r['end']-r['start'], default=None)
                require(not work and previous_copy and previous_copy['end'] <= api['start'] and
                        owner and owner['text'].split(',', 1)[0] in COPY_OPS and owner['start'] <= previous_copy['start'] and len(sync) <= 1 and
                        all('syncType' not in r or compatible_sync(op, r['syncType'], r.get('streamId'), r.get('eventId'))
                            for r in sync), f'{kind} restore contains an unowned stream fence')
                k, = self.activities(previous_copy)
                self.bind_targets(k | {'streamId': k['stream']}, sync, [])
                self.approved[api['table'], api['rowid']] = scope, api['end']
            elif op in ('EventQuery', 'StreamQuery'):
                require(not work and (not sync or len(sync) == 1 and op == 'EventQuery' and
                        compatible_sync(op, sync[0].get('syncType'), sync[0].get('streamId', ABSENT_COLUMN), sync[0].get('eventId', ABSENT_COLUMN))),
                        f'{kind} restore query has conflicting activity')
                if op == 'EventQuery':
                    self.approved[api['table'], api['rowid']] = scope, api['end']
            else:
                activity = ('memcpy' if MEMCPY.fullmatch(op) else 'memset' if re.fullmatch(r'Memset(?:D8|D16|D32)?(?:Async)?', op)
                            else 'kernel' if op in ('LaunchKernel', 'LaunchKernelEx', 'LaunchKernelExC') else None)
                if activity:
                    require(work and not sync and all(k['kind'] == 'replay_io' and k['activity'] == activity and
                            not re.search(r'nccl|collective', k.get('kernel', ''), re.I) for k in work),
                            f'{kind} restore has a conflicting launch')
                else:
                    require(not work and not sync and op in GENERAL_METADATA, f'{kind} restore contains an unexpected CUDA API: {op!r}')
            previous_copy = api if MEMCPY.fullmatch(op) and len(work) == 1 and (work[0]['bytes'] or 0) > 0 else None

    def restore(self, scope, payload):
        # ordered_copy enqueues the preloaded wait, copies once, then records ready.
        # Keep the consumer's later wait charged even when retirement is deferred.
        self.cuts.append(scope)
        calls = self.calls.overlapping(scope)
        groups = defaultdict(list)
        for api in calls:
            require(api['result'] == 0 and scope['start'] < api['start'] <= api['end'] < scope['end'],
                    'restore contains a failed or crossing CUDA API')
            name = cuda_operation(api['name'])
            activity = self.activities(api)
            sync = api.get('sync_rows', [])
            require(not api.get('event_rows') or name in ('EventRecord', 'EventRecordWithFlags'),
                    'restore contains conflicting event activity')
            if MEMCPY.fullmatch(name):
                require(len(activity) == 1 and activity[0]['kind'] == 'replay_io' and
                        activity[0]['activity'] == 'memcpy' and activity[0]['bytes'] == payload and not sync,
                        'restore requires a correlated memcpy of the qualified payload')
                groups['copy'].append(api)
            elif name == 'StreamWaitEvent':
                require(not activity and len(sync) <= 1 and all(compatible_sync(name, r.get('syncType'),
                        r.get('streamId', ABSENT_COLUMN), r.get('eventId', ABSENT_COLUMN)) for r in sync),
                        'restore wait has conflicting activity')
                groups['wait'].append(api)
            else:
                if name in ('EventCreate', 'EventCreateWithFlags'):
                    groups['create'].append(api)
                elif name in ('EventRecord', 'EventRecordWithFlags'):
                    groups['record'].append(api)
                else:
                    require(name in METADATA, f'restore contains an unexpected CUDA API: {name!r}')
                require(not activity and not sync, f'restore {name} has conflicting activity')
        require(len(groups['copy']) == 1, 'restore requires exactly one payload memcpy')
        copy, = groups['copy']
        sequence = [a for kind in ('wait', 'copy', 'create', 'record') for a in groups[kind]]
        require(all(len(g) <= 1 for g in groups.values()) and
                all(a['end'] <= b['start'] for a,b in zip(sequence, sequence[1:])),
                'restore does not follow ordered_copy')
        k, = self.activities(copy)
        sync = [r for a in groups['wait'] for r in a.get('sync_rows', [])]
        events = [r for a in groups['record'] for r in a.get('event_rows', [])]
        require(len(events) <= 1, 'ambiguous restore ready record')
        self.bind_targets(k | {'streamId': k['stream']}, sync, events)
        for wait in groups['wait']:
            self.approved[wait['table'], wait['rowid']] = scope, k['start_ns']
        ranges = self.work.overlapping(scope)
        if ranges:
            names = [r['text'].split(',', 1)[0] for r in ranges]
            require(names in (['aten::copy_'], ['aten::record_stream', 'aten::copy_']),
                    'restore overlaps transport or consumer work')
            op = ranges[-1]
            require(scope['start'] <= op['start'] <= copy['start'] <= copy['end'] <= op['end'] <= scope['end'] and
                    self.calls.overlapping(op) == [copy], 'restore overlaps transport or consumer work')
            if len(ranges) == 2:
                bookkeeping = ranges[0]
                require(scope['start'] <= bookkeeping['start'] < bookkeeping['end'] <= op['start'] and
                        all(a['end'] <= bookkeeping['start'] for a in groups['wait']) and
                        all(cuda_operation(a['name']) in METADATA for a in self.calls.overlapping(bookkeeping)),
                        'restore contains an unordered or active record_stream')


def exchange_cuts(io, contract, submissions):
    by_thread = defaultdict(list)
    for r in io:
        by_thread[r['tid']].append(r)
    for ranges in by_thread.values():
        disjoint(ranges, 'overlapping replay restore cuts')
    by_label = {r['text']: r for r in io}
    exchanges = defaultdict(list)
    for name, coord in contract['cp'].items():
        exchange, part = name.rsplit('|part=', 1)
        if part != 'validate':
            continue
        v,s,t = (by_label[exchange+'|part='+part] for part in ('validate','restore','retire'))
        require(v['tid'] == s['tid'] == t['tid'] and v['end'] < s['start'] < s['end'] <= t['start'],
                'invalid replay exchange order or thread')
        submissions.bookkeeping(v, 'replay validation')
        submissions.bookkeeping(t, 'replay retirement')
        submissions.restore(s, contract['payloads'][s['text']])
        inv,turn = map(int, exchange.split('|cp=')[1].split(':')[-2:])
        exchanges[coord].append(((inv,turn), v, s, t))
    validations = {}
    for coord, items in exchanges.items():
        ordered = sorted(items)
        for i, (_,v,s,t) in enumerate(ordered):
            end = t['start']
            if i+1 < len(ordered):
                nxt = ordered[i+1][1]
                require(s['end'] <= nxt['start'], 'invalid replay exchange order')
                end = min(end, nxt['start'])  # Retirement may follow another exchange/consumer.
            copies = [k for a in submissions.calls.overlapping(dict(tid=s['tid'],start=v['end'],end=end))
                      for k in submissions.activities(a)
                      if k['activity'] == 'memcpy' and k['bytes'] == contract['payloads'][s['text']]]
            require(len(copies) == 1, 'ambiguous payload copy for replay exchange')
        validations[coord] = [v for _,v,_,_ in ordered]
    return validations


def observer_inventory(conn, label, join, rank, samples, inventory, prefix=OBSERVER):
    pid, = {s['global_tid'] & ~0xffffff for s in samples}
    result = defaultdict(list)
    for a,b,tid,text in conn.execute(f'select start,end,globalTid,{label} from NVTX_EVENTS n {join} '
            f'where {label} like ? and ((globalTid & ?)=? or {label} like ?) order by start',
            (prefix+'|%', ~0xffffff, pid, f'{prefix}|rank={rank}|%')):
        m = re.fullmatch(rf'{prefix}\|rank={rank}\|step=(\d+)\|index=(\d+)', text)
        require(m and tid & ~0xffffff == pid and int(m[1]) in inventory and
                type(a) is int and type(b) is int and a < b, 'foreign or malformed dispatch observer range')
        result[int(m[1])].append(dict(start=a,end=b,tid=tid,index=int(m[2])))
    disjoint([r for rows in result.values() for r in rows], 'overlapping dispatch observers')
    for step, contract in inventory.items():
        rows = result[step]; count = sum(contract['calls'].values())
        require([r['index'] for r in rows] == list(range(count)), 'missing, duplicate or unordered dispatch observer')
    return result


def owned_cut(r, p, commands):
    fields = p['fields']
    owners = [q for q in commands if q['tid'] == r['tid'] and 'phase' not in q['fields'] and
              q['start'] < r['end'] and r['start'] < q['end']]
    return (p['start'] <= r['start'] < r['end'] <= p['end'] and owners and all(
        q['start'] <= r['start'] and r['end'] <= q['end'] and
        all(q['fields'].get(k) == fields[k] for k in ('rank','stage','iter','op','batch','cmd_uid')) and
        (r['tid']==p['tid'] or 'autograd_node' in q['fields']) for q in owners))


def extract_rank(conn, case, rank, prefix, steps, errors, mode, *, inventory=None, calibrated_window=None):
    # Check scopes across the whole rank capture; even its undisturbed late-peer step is instrumented.
    cols = {r[1] for r in conn.execute('pragma table_info(NVTX_EVENTS)')}
    label = 'coalesce(n.text,s.value)' if 'textId' in cols else 'n.text'
    join = 'left join StringIds s on s.id=n.textId' if 'textId' in cols else ''
    for diagnostic in (PURPOSE,CALIBRATION_PURPOSE,'cp-launch-budget-v1','cp-attention-elapsed-v2'):
        require(not conn.execute(f'select 1 from NVTX_EVENTS n {join} where {label} like ? limit 1',
                                 (diagnostic+'|%',)).fetchone(), 'instrumented profile is not a clean capture')
    if conn.execute("select 1 from sqlite_master where name='DIAGNOSTIC_EVENT'").fetchone():
        require(not conn.execute("select 1 from DIAGNOSTIC_EVENT where lower(text) like '%records dropped%' "
                                 "or lower(text) like '%events were lost%' limit 1").fetchone(), 'dropped profile activity')
    report = analyze(conn, prefix, screen=dict(mode=mode,rank=rank,degree=case.cp,pp=case.pp,steps=steps,observed_phases=True,standalone_pp=True,calibrated_window=calibrated_window))
    require('kernel' in report['activity_tables'], 'missing compute activity table')
    require(sorted(step_ordinal(s['label']) for s in report['steps']) == steps, 'missing or duplicate screen sample')
    invocations = protocol(case).invocations if inventory is not None else None
    observers = observer_inventory(conn, label, join, rank, report['steps'], inventory) if inventory is not None else {}
    transports = observer_inventory(conn, label, join, rank, report['steps'], inventory, TRANSPORT) if mode == 'native' and inventory is not None else {}
    out = []; inventories = []
    for sample in report['steps']:
        contexts = None
        if conn.execute('pragma table_info(TARGET_INFO_CUDA_CONTEXT_INFO)').fetchone():
            contexts = defaultdict(set)
            for ctx, dev in conn.execute('select contextId,deviceId from TARGET_INFO_CUDA_CONTEXT_INFO where processId=?',
                                         ((sample['global_tid'] >> 24) & 0xffffff,)):
                contexts[ctx].add(dev)
        submissions = Submissions(sample, calibrated_window['device_context'] if calibrated_window else None, contexts)
        inventories.append(submissions)
        step = step_ordinal(sample['label'])
        parents = [r for r in sample['parent_ranges'] if r['fields']['op'] in OPS]
        counts = Counter(r['fields']['op'] for r in parents)
        require(counts == dict(forward_step=case.microbatches,backward_step=case.microbatches,optimizer_step=1),
                'incomplete parent coverage')
        require(len({p['fields'].get('cmd_uid') for p in parents}) == len(parents) and
                all(x['end'] <= y['start'] for x,y in zip(parents,parents[1:])), 'ambiguous parent identity or interval')
        io = [s for s in sample['phase_ranges'] if s['fields']['phase']=='replay_io']
        require(mode=='replay' or not io, 'native profile contains replay I/O')
        expected = {}; validations = {}
        if mode == 'replay':
            require(inventory is not None and step in inventory, 'missing qualified restore inventory')
            contract = inventory[step]
            coords = {}
            for phase in ('forward', 'backward'):
                for mb, parent in enumerate(v for v in parents if OPS[v['fields']['op']] == phase):
                    coords[phase, mb] = parent['fields']['cmd_uid']
            require(all(owner is None or owner in {p['fields']['cmd_uid'] for p in parents}
                        for owner in contract['owners'].values()), 'unknown replay restore parent')
            expected = {name: coords[coord] for name, coord in contract['cp'].items()} | contract['owners']
            require(Counter(r['text'] for r in io) == Counter(expected.keys()),
                    'missing, duplicate or foreign qualified restore range')
            for r in io:
                if r['text'] in contract['owners']:
                    submissions.general_restore(r, r['text'].split('|kind=')[1].split('|')[0])
            validations = {coords[coord]: rows for coord,rows in exchange_cuts(io, contract, submissions).items()}
        observed = observers.get(step, [])
        observer_by_parent = defaultdict(list)
        for r in observed:
            owners = [p for p in parents if owned_cut(r, p, sample['cmd_ranges'])]
            require(len(owners) == 1, 'unbound dispatch observer')
            require(not any(r['start'] < q['end'] and q['start'] < r['end'] for q in io),
                    'dispatch observer overlaps replay I/O')
            submissions.bookkeeping(r, 'dispatch observer')
            if mode == 'native':
                post = transports[step][r['index']]
                require(post['tid'] == r['tid'] and r['end'] <= post['start'] and
                        (r['index']+1 == len(observed) or post['end'] <= observed[r['index']+1]['start']) and
                        owned_cut(post, owners[0], sample['cmd_ranges']), 'observer does not precede its native transport')
                require(any(k['launch_tid'] == r['tid'] and k['launch_parent'] == owners[0]['fields']['cmd_uid'] and
                            post['start'] <= k['launch_ns'] <= k['api_end'] <= post['end'] and k['api_result'] == 0 and
                            k['kind'] == 'comm' and k['activity'] == 'kernel' and 'nccl' in k['kernel'].lower() and
                            'sendrecv' in k['kernel'].lower() for k in sample['activities']),
                        'native transport lacks its correlated grouped P2P launch')
            observer_by_parent[owners[0]['fields']['cmd_uid']].append(r)
        for p in parents:
            f = p['fields']; uid = f.get('cmd_uid'); a,b = p['start'],p['end']
            require(uid and (f['rank'], f['stage'], f['iter']) == (str(rank), str(rank//case.cp), str(step)),
                    'foreign parent coordinate')
            own_phases = [r for r in sample['phase_ranges'] if r['tid'] == p['tid'] and
                          r['fields'].get('phase') == 'compute' and 'autograd_node' not in r['fields'] and
                          all(r['fields'].get(k) == f[k] for k in ('rank','stage','iter','op','cmd_uid','batch')) and
                          a <= r['start'] < r['end'] <= b]
            require(len(own_phases) == 1, 'missing or ambiguous entered CMD compute phase')
            cuts = []
            for r in io:
                if r['start'] < b and r['end'] > a:
                    require(owned_cut(r, p, sample['cmd_ranges']) and expected[r['text']] == uid,
                            'unbound replay restore cut')
                    cuts.append((r['start'],r['end']))
            require(len(cuts) == sum(owner == uid for owner in expected.values()),
                    'incomplete restore inventory for measured parent')
            callbacks = observer_by_parent[uid]
            if inventory is not None:
                require(len(callbacks) == {'forward_step':invocations,'backward_step':2*invocations,'optimizer_step':0}[f['op']],
                        'incorrect dispatch observer count for parent')
                if mode == 'replay':
                    starts = validations.get(uid, [])
                    require(len(callbacks) == len(starts) and all(o['tid'] == v['tid'] and o['end'] <= v['start']
                            and (i+1 == len(callbacks) or v['end'] <= callbacks[i+1]['start'])
                            for i,(o,v) in enumerate(zip(callbacks,starts))), 'observer does not precede its exchange validation')
            compute = []; launches = Counter()
            for k in sample['activities']:
                if k['launch_parent'] != uid:
                    # A worker-thread kernel without any launch owner could belong to this parent.
                    require(not (k['activity']=='kernel' and k['kind'] is None and a<=k['launch_ns']<b),
                            'unknown kernel ownership inside parent')
                    continue
                require(k['launch_op']==f['op'] and a<=k['launch_ns']<b and k['kind'] in ('compute','comm','replay_io'),
                        'unresolved parent launch ownership')
                launches[k['kind']+'/'+k['activity']] += 1
                if k['activity']=='kernel' and k['kind']=='compute':
                    compute.append([k['start_ns'],k['end_ns']])
            observer_cuts = [(r['start'],r['end']) for r in callbacks]
            measurement = clipped([a,b], compute, cuts + observer_cuts, errors['host_ns'], errors['gpu_ns'])
            measurement.update(restore_cuts_ns=union(cuts), observer_cuts_ns=union(observer_cuts))
            out.append(dict(rank=rank, step=step, phase=OPS[f['op']], uid=uid, batch=f['batch'], inventory=dict(launches),
                            **measurement))
    approved = {key: proof for inventory in inventories for key, proof in inventory.approved.items()}
    for inventory in inventories:
        inventory.check_unjoined(approved, (calibrated_window or {}).get('marker_fences', {}))
    return out


def cells(parents, ranks):
    grouped = defaultdict(list)
    for p in parents:
        grouped[p['rank'],p['phase']].append(p)
    require(set(grouped)=={(r,p) for r in ranks for p in OPS.values()}, 'missing rank/phase screen cell')
    out = []
    for (rank,phase),rows in sorted(grouped.items()):
        n,d = (sum(r[key] for r in rows) for key in ('numerator_ns','denominator_ns'))
        (nl,nh),(dl,dh) = ([sum(r[key][i] for r in rows) for i in (0,1)]
                           for key in ('numerator_bounds_ns','denominator_bounds_ns'))
        out.append(dict(rank=rank, phase=phase, parents=len(rows), numerator_ns=n, denominator_ns=d,
                        numerator_bounds_ns=[nl,nh], denominator_bounds_ns=[dl,dh], ratio_bounds=[nl/dh,min(1,nh/dl)],
                        threshold='at-or-above' if 100*nl >= 95*dh else 'below' if 100*nh < 95*dl else 'straddles'))
    return out


def verify_executing_gpu(conn, device, binding, rank):
    member, = [m for m in binding['members'] if m['rank'] == rank]
    require(type(device) is int and device == binding['cuda_device'] == member['cuda_device'],
            'measured CUDA device differs from process binding')
    board = binding['board']
    wanted = gpu_uuid(member['uuid']), normalize_bus_location(board['pci_bus_id'])
    seen_uuid, seen_bus = set(), set()
    match = None
    # CUPTI deviceId is process-visible. TARGET_INFO_GPU.id enumerates physical boards.
    for name, major, minor, uuid, bus in conn.execute(
            'select name,computeMajor,computeMinor,uuid,busLocation from TARGET_INFO_GPU'):
        try:
            uuid, bus = gpu_uuid(uuid), normalize_bus_location(bus)
        except ValueError as exc:
            raise ValueError(f'invalid SQLite inventory: {exc}') from exc
        require(uuid not in seen_uuid and bus not in seen_bus, 'duplicate UUID or PCI location in SQLite inventory')
        seen_uuid.add(uuid); seen_bus.add(bus)
        if (uuid, bus) == wanted:
            match = name, [major, minor]
    runtime = binding['runtime']
    require(match == (runtime['device'], runtime['capability']), 'executing GPU differs from SQLite inventory')


def calibrated_errors(receipt, conn, binding):
    """The clean run owns its calibration, which must cover the measured parents on its trace."""
    from late_peer_profile import columns, aligned_gpu_marker, measured_bounds
    ref = receipt['calibration']
    require(digest(ref['path']) == ref['sha256'], 'changed screen clock evidence')
    record = json.loads(Path(ref['path']).read_bytes())
    require(all(record[k]==receipt[k] for k in ('run','rank','sqlite_sha256')), 'foreign screen clock evidence')
    evidence = record['evidence']
    bounds = measured_bounds(evidence)
    label = 'coalesce(n.text,s.value)' if 'textId' in columns(conn,'NVTX_EVENTS') else 'n.text'
    join = 'left join StringIds s on s.id=n.textId' if 'textId' in columns(conn,'NVTX_EVENTS') else ''
    query = f'select start,end,globalTid from NVTX_EVENTS n {join} where {label}=? and end>start'
    rank = receipt['rank']
    def scope(name):
        rows = conn.execute(query,(name,)).fetchall()
        require(len(rows) == 1, 'missing or duplicate screen clock or sample scope: '+name)
        a,b,tid = rows[0]
        return dict(start=a,end=b,tid=tid)
    samples = [scope(f'{receipt["sample_prefix"]}|rank={rank}|sample={i}') for i in receipt['steps']]
    tid = samples[0]['tid']
    marks = {k: scope(f'regime-clock-v1|run={receipt["run"]}|rank={rank}|name={k}')
             for k in ('before','train0','pre','during','post','held','train1','after')}
    require(all(v['tid'] == tid for v in [*samples,*marks.values()]) and
            all(a['end'] <= b['start'] for a,b in zip(marks.values(),list(marks.values())[1:])) and
            marks['pre']['end'] <= min(v['start'] for v in samples) and
            max(v['end'] for v in samples) <= marks['post']['start'], 'calibration crosses clean samples')
    for (a,b,_),name in zip(evidence['anchors'],('before','pre','during','post','after'),strict=True):
        require([a,b] == [marks[name]['start'], marks[name]['end']], 'unbound RAW anchor')
    devices = set(); streams = set(); marker_fences = {}
    for name, record in evidence['markers'].items():
        marker = aligned_gpu_marker(conn, marks[name], (tid >> 24) & 0xffffff)
        require(marker['gpu_ns'] == record['gpu_ns'], 'unbound screen GPU marker')
        devices.add((marker['device'],marker['context'])); streams.add(marker['stream'])
        marker_fences[marker['fence']['table'], marker['fence']['rowid']] = marker['stream'], 0xffffffff
        require(cuda_operation(marker['fence']['name']) == 'StreamSynchronize', 'clean probe lacks stream fence')
    # Only use the calibration for the device/context that executed this rank's measured work.
    observed = set(conn.execute('select distinct deviceId,contextId from CUPTI_ACTIVITY_KIND_KERNEL '
                                'where globalPid=? and start<=? and end>=?',
                                (tid & ~0xffffff, evidence['span_ns'][1], evidence['span_ns'][0])))
    require(len(devices) == 1 and observed == devices, 'screen and calibration device/context differ')
    device, ctx = next(iter(devices))
    require(len(streams) == 1 and not conn.execute('select 1 from CUPTI_ACTIVITY_KIND_KERNEL where globalPid=? '
            'and contextId=? and streamId=? and start<=? and end>=? limit 1',
            (tid & ~0xffffff, ctx, next(iter(streams)), *reversed(evidence['span_ns']))).fetchone(), 'clean probe fences a measured lane')
    verify_executing_gpu(conn, device, binding, rank)
    host = max(evidence['raw_resolution_ns'], *(b-a for a,b,_ in evidence['anchors']))
    guard = host + bounds['host_gpu_error_ns']
    return (dict(host_ns=host, gpu_ns=bounds['host_gpu_error_ns']), evidence['span_ns'],
            dict(start=marks['before']['start'] - guard, end=marks['after']['end'] + guard,
                 device_context=(device, ctx), marker_fences=marker_fences))


def screen(index, *, excluded_sha256=None):
    """Read hash-bound clean acquisition receipts; both modes must cover the same declared window."""
    case = get_case(CASE).operand_window(index['pilot_steps']); steps = index['steps']
    require(index['format']==FORMAT and index['case']==case.name and steps and steps==sorted(set(steps)) and
            all(type(i) is int and 0 <= i < case.steps for i in steps), 'wrong screen case or window')
    plan_ref = index.get('plan')
    require(isinstance(plan_ref, dict) and isinstance(plan_ref.get('sha256'), str) and
            re.fullmatch('[a-f0-9]{64}', plan_ref['sha256']), 'invalid acquisition plan digest')
    plan = declaration(plan_ref,case)
    require(steps == plan['steps'] and index['warmup_steps'] == plan['warmup_steps'], 'screen window differs from acquisition plan')
    denied = set(plan['excluded_sha256'])
    if excluded_sha256 is not None:
        denied.update(string_list(excluded_sha256, 'excluded_sha256'))
    require(plan_ref['sha256'] not in denied, 'reused acceptance evidence')
    membership = runtime = None
    result = dict(plan_sha256=plan_ref['sha256'],format=FORMAT,purpose=plan['purpose'],case=case.name,pilot_steps=case.pilot_steps,warmup_steps=plan['warmup_steps'],steps=steps,threshold_percent=95,modes={})
    profiles = {}; runs = set(); matched = {}; coordinates = {}
    for mode in ('native','replay'):
        receipts = index[mode]; parents = []; lineage = []; mode_runs = set()
        require(len(receipts)==case.world, 'incomplete rank receipts')
        for rank,ref in enumerate(receipts):
            require(digest(ref['path']) == ref['sha256'], 'changed clean acquisition receipt')
            r = json.loads(Path(ref['path']).read_bytes()); path = Path(r['sqlite'])
            require(r['purpose']=='non-acceptance-regime-screen' and r['mode']==mode and r['case']==case.name and
                    r['rank']==rank and r['steps']==steps and r['configuration_sha256']==digest(case.configuration) and
                    r['gpu']==(case.world if mode=='native' else 1) and r['execution_completed'] is True and
                    r['timing_mode']=='nvtx' and r['environment']['CUDA_DEVICE_MAX_CONNECTIONS']=='1' and
                    r['run'] and r['run'] not in runs and not {'late_peer','audit','fit_memory','attention_budget_diagnostic'}.intersection(r), 'foreign screen receipt')
            argv = list(r['arguments']); expected = training_arguments(case,None)
            require(argv==expected and r['environment']['NVTE_ALLOW_NONDETERMINISTIC_ALGO']==case.attention_environment,
                    'wrong workload or attention setting')
            check_attention(case,r['attention_setting'])
            identity = (argv,r['attention_setting'],r['dispatch'],r['environment'],r['cpu'],r['workload_sha256'])
            require(matched.setdefault(rank,identity)==identity,
                    'unmatched native/replay workload or environment')
            checksum = r['sqlite_sha256']
            require(digest(path)==checksum and profiles.setdefault(checksum,(mode,r['run']))==(mode,r['run']) and
                    (mode=='native' or r['run'] not in mode_runs), 'changed or reused clean profile')
            mode_runs.add(r['run'])
            prefix = r['sample_prefix']
            require(prefix in (('dense_native_sample',) if mode=='native' else ('dense_native_sample','dense_fake_sample')),
                    'unregistered sample scope')
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
                child = load(r['producer']); record = child.get('regime_screen')
                require(isinstance(record,dict), 'producer lacks a clean acquisition record')
                binding = record['binding']
                require(record['plan']==plan_ref and all(r[k]==binding[k] for k in ('mode','purpose','rank','steps',
                        'case','run','pilot_steps','warmup_steps','runtime','board','cpu','workload_sha256','environment','attention_setting','dispatch')), 'unmatched producer receipt')
                inventory = check_binding(binding,plan_ref,plan,case,mode,rank,child)
                require(not denied.intersection([checksum,ref['sha256'],r['producer']['sha256'],r['calibration']['sha256']]),
                        'reused acceptance evidence')
                if mode=='native':
                    require(membership in (None,binding['members']), 'mixed native membership')
                    membership = binding['members']
                wrappers=scopes(conn,launch_label(binding))
                require(len(wrappers)==len(steps),'missing acquisition trace binding')
                for scope,step in zip(wrappers,steps):
                    sample, = scopes(conn,f'{prefix}|rank={rank}|sample={step}')
                    tid=sample['tid']
                    require(scope['tid']==tid and (tid>>24)&0xffffff==binding['pid'] and tid&0xffffff==binding['tid']
                            and scope['start']<=sample['start']<sample['end']<=scope['end'], 'unbound acquisition process or window')
                require(clock_input(conn,binding,record['raw'],record['raw_resolution_ns']) == load(r['calibration'])['evidence'],
                        'changed producer clock evidence')
                require(runtime in (None,binding['runtime']), 'mixed clean GPU class or runtime build')
                runtime = binding['runtime']
                errors,span,window = calibrated_errors(r,conn,binding)
                rows = extract_rank(conn,case,rank,prefix,steps,errors,mode,inventory=inventory,calibrated_window=window)
                require(mode=='native' or any(p['restore_cuts_ns'] for p in rows),'no singleton replay restores in trace')
            require(all(span[0]<=a<b<=span[1] for p in rows for a,b in [p['parent_ns'],*p['owned_compute_ns']]),
                    'screen outside calibrated window')
            schedule = [(p['step'],p['phase'],p['batch']) for p in rows]
            require(len(set(schedule)) == len(schedule) and coordinates.setdefault(rank,schedule) == schedule,
                    'unmatched native/replay parent schedule or duplicate microbatch')
            parents.extend(rows)
            lineage.append(dict(receipt_sha256=ref['sha256'], profile_sha256=checksum, calibration_sha256=r['calibration']['sha256'], run=r['run'],rank=rank))
        require(mode=='replay' or len(mode_runs)==1, 'mixed native job')
        runs.update(mode_runs)
        result['modes'][mode] = dict(parents=parents,lineage=lineage)
    result['runtime'] = runtime
    for data in result['modes'].values():
        summary = cells(data['parents'],range(case.world))
        data.update(cells=summary, candidate=warmed_window(plan) and all(r['threshold']=='at-or-above' for r in summary))
    result['basis'] = ('exploratory (non-decision window)' if not warmed_window(plan) else
                       'device-service candidate' if all(m['candidate'] for m in result['modes'].values())
                       else 'local-readiness')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',required=True,type=Path)
    parser.add_argument('--exclude',type=Path,help='Additional known acceptance evidence hashes (excluded_sha256 array)')
    args = parser.parse_args()
    excluded = string_list(json.loads(args.exclude.read_bytes())['excluded_sha256'], 'excluded_sha256') if args.exclude else None
    print(json.dumps(screen(json.loads(args.index.read_bytes()),excluded_sha256=excluded),indent=2,allow_nan=False))
