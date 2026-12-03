"""Pinned SQLite exporter: prove submission, prerequisite, grouped Work and first verified use."""

from collections import defaultdict
from bisect import bisect_left
from dataclasses import dataclass, field
import re
from typing import NamedTuple

from cp_p2p_protocol import A, ClockMap, WARM_EXCUSABLE_REJECTIONS, interval, operation_order, profile_poll_errors, require
from late_peer_profile import (
    ACTIVITY_TABLES,
    EventRecordings,
    Missing,
    breakdown,
    calls,
    columns,
    compatible_wait_times,
    check_wait_api_use,
    contained,
    context_device,
    cupti_times,
    known_correlation,
    known_id,
    known_stream,
    time_columns,
    one,
    need,
    wait_activity,
    sync_activities,
)


class ProfileIdentityError(ValueError):
    """A database from a different process/rank is not a partial acquisition."""


class ProfileSlotError(ValueError):
    """The rank and wave are known, but one of its NVTX ranges is unusable."""


class WarmContaminationError(ValueError):
    """Only raised after verifying the complete endpoint and its host timing."""


CLOCKS = ('clock0', 'clock1', 'clock2', 'clock3')
CAL_ROLES = ('clock0', 'cal0', 'clock1', 'clock2', 'held', 'cal1', 'clock3')
BASE_ROLES = {'clock0', 'cal0', 'clock1', 'ready', 'post', 'group_end', 'wait', 'consume',
              'clock2', 'held', 'cal1', 'clock3'}


def call_key(api):
    return (api['tid'], api['corr'], api['start'], api['end'])


def activity_key(pid, k):
    return (pid, k['kind'], k['context'], k['device'], k['stream'], k['corr'], k['start_ns'], k['end_ns'])


@dataclass
class TraceBlock:
    anchors: list  # (trace start, trace end, RAW sample), in clock0..clock3 order
    clock: ClockMap
    target: tuple
    calibration: dict
    activities: set = field(default_factory=set)
    calls: set = field(default_factory=set)
    measured_window: tuple | None = None

    def own_kernel(self, pid, tid, k):
        self.activities.add((*activity_key(pid, k), k['api_start'], k['api_end']))
        self.calls.add((tid, k['corr'], k['api_start'], k['api_end']))


class WaitSubmission(NamedTuple):
    start: int | None
    end: int | None
    context: int | None
    stream: int | None
    submitter: tuple | None
    ownable: bool


def process_waits(conn, pid):
    """Join by process and correlation, including helper threads and missing submitters."""
    table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    cols = columns(conn, table)
    kind = 'syncType' if 'syncType' in cols else 'null'
    syncs = defaultdict(list)
    for corr, ctx, stream, event, a, b, typ in conn.execute(
        f'select correlationId,contextId,streamId,eventId,{time_columns(cols)},{kind} from {table} where globalPid=?', (pid,)
    ):
        syncs[corr if known_correlation(corr) else None].append(
            (known_id(ctx), known_stream(stream), known_id(event), *cupti_times(a, b), typ))
    apis = defaultdict(list)
    for api_table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
        api_cols = columns(conn, api_table)
        if not api_cols:
            continue
        destination = ','.join('r.' + c if c in api_cols else 'null' for c in ('contextId', 'streamId'))
        for tid, corr, a, b, name, ctx, stream in conn.execute(
            f'select r.globalTid,r.correlationId,r.start,r.end,s.value,{destination} from {api_table} r '
            'left join StringIds s on s.id=r.nameId where (r.globalTid & ?)=?',
            (~breakdown.GLOBAL_TID_LOCAL_MASK, pid),
        ):
            apis[corr if known_correlation(corr) else None].append(
                ((tid, corr, a, b), name or '', known_id(ctx), known_stream(stream)))

    blockers = ('StreamWaitValue32', 'StreamWaitValue64', 'StreamBatchMemOp', 'WaitExternalSemaphoresAsync',
                'LaunchHostFunc', 'StreamAddCallback')
    def classify(key, name, api_ctx, api_stream, activity, unique):
        ctx, stream, event, a, b, typ = activity or (None,) * 6
        conflict = ((ctx is not None and api_ctx not in (None, ctx)) or
                    (stream is not None and api_stream not in (None, stream)))
        event_wait = 'StreamWaitEvent' in name
        wait_type = typ in (None, 0, 2) or (typ == 3 and stream is not None and event is not None)
        if not event_wait and not any(op in name for op in blockers):
            if not activity:
                return
            if 'Query' in name or 'Synchronize' in name:
                # Nsight 2024.4.2 uses 2 for EventQuery and 3 for both
                # StreamSynchronize and StreamWaitEvent. Check the operands.
                if 'Event' in name:
                    non_wait = (stream is None and event is not None and
                                (typ in (None, 0, 1) or (typ == 2 and 'EventQuery' in name)))
                elif 'Stream' in name:
                    non_wait = stream is not None and event is None and typ in (None, 0, 3)
                else:
                    non_wait = stream is event is None and typ in (None, 0, 4)
                if non_wait and not conflict:
                    return
            elif not (wait_type or (typ == 3 and event is not None)):
                return
        # Both observations must put the submission outside the scan to exclude it.
        api_a, api_b = cupti_times(*key[2:]) if key else (None, None)
        times = (min((t for t in (api_a, a) if t is not None), default=None),
                 max((t for t in (api_b, b) if t is not None), default=None))
        if conflict:
            yield WaitSubmission(*times, None, None, key, False)
        else:
            yield WaitSubmission(*times, ctx if ctx is not None else api_ctx,
                                 stream if stream is not None else api_stream, key,
                                 bool(event_wait and unique and wait_type and compatible_wait_times(api_a, api_b, a, b)))

    for corr in apis.keys() | syncs.keys():
        submissions, activities = apis[corr], syncs[corr]
        if known_correlation(corr) and len(submissions) == 1:
            for activity in activities or [None]:
                yield from classify(*submissions[0], activity, len(activities) == 1)
        else:
            # A missing/ambiguous submitter cannot explain an orphan observation,
            # nor can that observation establish the destination of an API-only wait.
            for submission in submissions:
                yield from classify(*submission, None, False)
            for activity in activities:
                yield from classify(None, '', None, None, activity, False)


# CUDA Runtime/Driver submission names; other APIs mentioning memcpy (e.g. graph builders)
# do not establish a lower bound on the execution of a correlated transfer.
COPY_SUBMIT = re.compile(r'(?:cuda|cu)Memcpy(?:2D|3D)?(?P<direction>HtoD|DtoH|DtoD|DtoA|AtoD|HtoA|AtoH|AtoA|'
                         r'Peer|ArrayToArray|FromArray|ToArray|FromSymbol|ToSymbol|Batch|Unaligned)?(?:Async)?')

# Directional Driver APIs and CUPTI copyKind values from ENUM_CUDA_MEMCPY_OPER.
COPY_KINDS = {'HtoD': {1, 11}, 'DtoH': {2, 12}, 'HtoA': {3}, 'AtoH': {4}, 'AtoA': {5},
              'ArrayToArray': {5}, 'AtoD': {6}, 'DtoA': {7}, 'DtoD': {8, 13}, 'Peer': {10},
              'FromArray': {4, 5, 6}, 'ToArray': {3, 5, 7}, 'FromSymbol': {2, 8}, 'ToSymbol': {1, 8}}


# ENUM_CUDA_MEMCPY_OPER, in enum order. Pageable/pinned memory is host;
# device-static is device. Managed and unknown memory do not prove a side.
COPY_SIDES = ('', 'HD', 'DH', 'HA', 'AH', 'AA', 'AD', 'DA', 'DD', 'HH', 'DD', 'HD', 'DH', 'DD')


def possible_copy_kinds(act):
    sides = []
    for field in ('srcKind', 'dstKind'):
        memory = act[field]
        if memory is not None and (type(memory) is not int or memory not in range(8)):
            return set()
        sides.append({0: 'H', 1: 'H', 2: 'D', 3: 'A', 5: 'D'}.get(memory))
    return {k for k, pair in enumerate(COPY_SIDES) if k and
            all(side in (None, expected) for side, expected in zip(sides, pair))}


def event_operand(value):
    # Keep malformed values distinct from an explicitly unavailable CUPTI operand.
    return None if type(value) is int and value == 0xffffffff else value


class Profile:
    def __init__(self, conn, settings, device_uuids=None):
        self.conn, self.settings = conn, settings
        self.scopes = defaultdict(dict)
        self.scope_errors = {}
        self.baseline_scopes = {}
        self.baseline_scope_error = None
        self.blocks = {}
        text = 'coalesce(n.text,s.value)' if 'textId' in columns(conn, 'NVTX_EVENTS') else 'n.text'
        join = 'left join StringIds s on s.id=n.textId' if 'textId' in columns(conn, 'NVTX_EVENTS') else ''
        tids = set()
        for a, b, tid, label in conn.execute(
            f"select start,end,globalTid,{text} from NVTX_EVENTS n {join} where {text} like 't05:%'"
        ):
            try:
                fields = label.split(':', 3)
                prefix, rank, slot = fields[:3]
                rank = int(rank)
                slot = slot if slot == 'baseline' else int(slot)
            except ValueError as exc:
                raise ProfileIdentityError('unidentified NVTX rank or wave') from exc
            if prefix != 't05' or rank != settings['rank']:
                raise ProfileIdentityError('foreign NVTX rank')
            if type(tid) is not int or ((tid >> 24) & 0xFFFFFF, tid & 0xFFFFFF) != (
                settings['pid'], settings['tid']
            ):
                raise ProfileIdentityError('wrong profiler process/thread')
            tids.add(tid)
            scopes = self.baseline_scopes if slot == 'baseline' else self.scopes[slot]
            name = fields[3] if len(fields) == 4 else ''
            if name in scopes or type(a) is not int or type(b) is not int or a >= b:
                error = f'duplicate or invalid NVTX scope: {name}'
                if slot == 'baseline':
                    self.baseline_scope_error = error
                else:
                    self.scope_errors.setdefault(slot, error)
            else:
                scopes[name] = dict(start=a, end=b, tid=tid)
        require(tids, 'missing SQLite scope slots')
        if len(tids) != 1:
            raise ProfileIdentityError('ambiguous benchmark TID')
        (self.tid,) = tids
        tid = self.tid
        self.pid = pid = breakdown.derive_global_pid(tid)
        if columns(conn, 'DIAGNOSTIC_EVENT'):
            require(
                not conn.execute(
                    "select 1 from DIAGNOSTIC_EVENT where (lower(text) like '%events were lost%' or "
                    "lower(text) like '%records dropped%') and (globalPid=? or globalPid is null) limit 1",
                    (pid,),
                ).fetchone(),
                'profiler lost activity',
            )
        self.apis = calls(conn, dict(tid=tid, start=0, end=2**63 - 1))
        self.starts = [r['start'] for r in self.apis]
        self.recordings = EventRecordings(conn, pid)
        self.record_conflicts = set()
        self._reconcile_recordings()
        self.tail_targets = self._tail_metadata()
        self.waits = list(process_waits(conn, pid))
        self.wait_targets = defaultdict(set)
        for w in self.waits:
            if w.submitter is not None:
                self.wait_targets[w.submitter].add((w.context, w.stream))
        self.activities = defaultdict(list)
        self.streams = defaultdict(list)
        for kind, table in ACTIVITY_TABLES.items():
            cols = columns(conn, table)
            if not cols:
                continue
            name = 's.value' if kind == 'kernel' else "''"
            join = 'left join StringIds s on s.id=k.shortName' if kind == 'kernel' else ''
            fields = ('copyKind', 'srcDeviceId', 'srcContextId', 'dstDeviceId', 'dstContextId', 'deprecatedSrcId',
                      'srcKind', 'dstKind')
            operands = ''.join(',k.' + f if f in cols else ',null' for f in fields) if kind == 'memcpy' else ''
            for a, b, corr, ctx, dev, stream, kernel, *ends in conn.execute(
                f'select start,end,correlationId,contextId,deviceId,streamId,{name}{operands} '
                f'from {table} k {join} where globalPid=? order by start',
                (pid,),
            ):
                k = dict(
                    start_ns=a,
                    end_ns=b,
                    corr=corr,
                    context=ctx,
                    device=dev,
                    stream=stream,
                    kernel=kernel,
                    kind=kind,
                )
                if ends:
                    k.update(zip(fields, ends))
                if known_correlation(corr):
                    self.activities[corr].append(k)
                self.streams[ctx, dev, stream].append(k)

        # Isolation is evaluated across ranks after their immutable databases have closed.
        # cuDevice is the CUDA ordinal; the catalog row ID need not be that ordinal.
        ordinal = 'cuDevice' if 'cuDevice' in columns(conn, 'TARGET_INFO_GPU') else 'id'
        self.gpus = defaultdict(list)
        for device, uuid in conn.execute(f'select {ordinal},uuid from TARGET_INFO_GPU'):
            if isinstance(uuid, str):
                self.gpus[device].append(uuid.strip().lower().removeprefix('gpu-'))
        self.device_uuids = device_uuids
        self.context_devices = {}
        contexts = {ctx for ctx, _, _ in self.streams}
        for acts in self.streams.values():
            for act in acts:
                contexts.update(act[k] for k in ('srcContextId', 'dstContextId') if act.get(k) is not None)
        for ctx in contexts:
            try:
                self.context_devices[ctx] = context_device(conn, settings['pid'], ctx)
            except Missing:
                pass  # Keep unresolved contexts visible to both active and idle scans.

        self.identity_errors = set()
        apis = self._process_submissions()
        self.copy_apis = {}
        foreign = []
        for acts in self.streams.values():
            for act in acts:
                try:
                    touched = self._activity_endpoints(act, apis)
                except ValueError as exc:
                    self.identity_errors.add(str(exc))
                    continue
                if touched - {settings['rank']}:
                    foreign.append((act, touched))
        self.cross_work = self._cross_device_enclosures(foreign, apis)

    def _process_submissions(self):
        apis = defaultdict(list)
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
            cols = columns(self.conn, table)
            if not cols:
                continue
            operands = ','.join(c if c in cols else 'null' for c in ('contextId', 'deviceId', 'streamId'))
            for corr, name, a, b, result, ctx, dev, st in self.conn.execute(
                f'select correlationId,s.value,start,end,returnValue,{operands} from {table} r '
                'left join StringIds s on s.id=r.nameId where (globalTid & ?)=?',
                (~breakdown.GLOBAL_TID_LOCAL_MASK, self.pid),
            ):
                if known_correlation(corr):
                    apis[corr].append((name or '', a, b, result, ctx, dev, st))
        return apis

    def _activity_device(self, ctx, device):
        require(known_id(ctx) is not None and known_id(device) is not None,
                f'activity context {ctx} does not resolve to reported device {device}')
        return self._resolve_device(ctx, device)

    def _resolve_device(self, ctx, device):
        require(device is None or known_id(device) is not None, f'invalid activity device {device} in TARGET_INFO_GPU')
        if ctx is not None:
            resolved = self.context_devices.get(ctx)
            require(known_id(ctx) is not None and known_id(resolved) is not None and device in (None, resolved),
                    f'activity context {ctx} does not resolve to reported device {device}')
            device = resolved
        if device is not None:
            matches = self.gpus.get(device, ())
            require(known_id(device) is not None and len(matches) == 1 and matches[0] and
                    (self.device_uuids is None or self.device_uuids.get(device) == matches[0]),
                    f'activity device {device} does not resolve in TARGET_INFO_GPU')
        return device

    def _activity_endpoints(self, act, apis):
        touched = {self._activity_device(act['context'], act['device'])}
        if act['kind'] != 'memcpy':
            return touched
        corr = act['corr']
        rows = apis.get(corr, ()) if known_correlation(corr) else ()
        matches = [COPY_SUBMIT.fullmatch(row[0].partition('_')[0]) for row in rows]
        # Even an ambiguous correlation cannot rule out a peer endpoint. Only a
        # unique, compatible successful submission supplies a timing bound.
        peer = any(m and m['direction'] == 'Peer' for m in matches)
        kind = act['copyKind']
        require(kind is None or type(kind) is int and kind > 0, 'unknown copy kind')
        src, old = act['srcDeviceId'], act['deprecatedSrcId']
        require(src is None or old in (None, src), 'conflicting source device IDs')
        src = self._resolve_device(act['srcContextId'], old if src is None else src)
        dst = self._resolve_device(act['dstContextId'], act['dstDeviceId'])
        # An explicit PTOP activity missing a required operand is itself malformed.
        require(kind != 10 or None not in (src, dst), 'unresolved peer copy endpoints')
        memory_kinds = possible_copy_kinds(act)
        api_kinds = (COPY_KINDS.get(matches[0]['direction']) if len(rows) == 1 and matches[0] and rows[0][3] == 0
                     else None)
        # A missing name/kind cannot turn a possible peer into a local copy.
        # A host endpoint or an identified non-peer operation can rule PTOP out.
        possible = memory_kinds if kind is None else memory_kinds & {kind}
        if api_kinds is not None:
            possible = possible & api_kinds
        if peer or 10 in possible or not possible:
            touched.update((src, dst))  # None means the measured pair cannot be excluded.
        else:
            touched.update(d for d in (src, dst) if d is not None)
        if len(rows) == 1 and len(self.activities.get(corr, ())) == 1 and matches[0] and not (peer and None in touched):
            _, a, b, status, ctx, dev, stream = rows[0]
            ctx, dev, stream = map(event_operand, (ctx, dev, stream))
            if (status == 0 and possible and known_stream(act['stream']) is not None and
                    (stream is None or known_stream(stream) is not None) and
                    all(v is None or known_id(v) is not None for v in (ctx, dev)) and
                    type(a) is type(b) is int and 0 < a <= b and type(act['start_ns']) is int and
                    a <= act['start_ns'] and ctx in (None, act['context']) and dev in (None, act['device']) and
                    stream in (None, act['stream'])):
                self.copy_apis[corr] = a
        return touched

    @staticmethod
    def _activity_bounds(act, reason):
        a, b = act['start_ns'], act['end_ns']
        require(type(a) is int and type(b) is int and 0 < a < b, reason)
        return a, b

    def _cross_device_enclosures(self, foreign, apis):
        """Index host evidence while SQLite is open. A launch return does not bound GPU completion."""
        if not foreign:
            return []
        syncs = defaultdict(list)
        table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        cols = columns(self.conn, table)
        operands = ','.join(c if c in cols else 'null' for c in ('deviceId', 'syncType'))
        for corr, ctx, st, eid, dev, typ, a, b in self.conn.execute(
            f'select correlationId,contextId,streamId,eventId,{operands},{time_columns(cols)} '
            f'from {table} where globalPid=?', (self.pid,),
        ):
            syncs[corr].append((ctx, known_stream(st), known_id(eid), dev, typ, *cupti_times(a, b)))
        fences = defaultdict(list)
        for corr, rows in apis.items():
            if len(rows) != 1:
                continue
            name, a, b, result, ctx, dev, st = rows[0]
            op = name.partition('_')[0]
            if op not in ('cudaDeviceSynchronize', 'cuCtxSynchronize', 'cudaStreamSynchronize', 'cuStreamSynchronize'):
                continue
            if result != 0 or not (type(a) is type(b) is int and 0 < a <= b):
                continue
            stream_fence = 'Stream' in op
            joined = syncs.get(corr, [])
            if joined:
                if len(joined) != 1:
                    continue
                c, stream, eid, device, typ, start, end = joined[0]
                if (any(t is not None and (type(t) is not int or t <= 0) for t in (start, end)) or
                        ctx not in (None, c) or st not in (None, stream) or eid is not None or
                        device not in (None, 0, self.context_devices.get(c)) or
                        typ not in (None, 0, 3 if stream_fence else 4) or
                        not compatible_wait_times(a, b, start, end)):
                    continue
                ctx, st = c, stream
            if (known_id(ctx) is not None and ctx in self.context_devices and dev in (None, self.context_devices[ctx])
                    and (known_stream(st) is not None if stream_fence else st is None)):
                fences[ctx, st].append((a, b))

        def enclosure(act):
            ctx, dev, st, corr = (act[k] for k in ('context', 'device', 'stream', 'corr'))
            submits = apis.get(corr, ())
            if len(submits) != 1 or len(self.activities.get(corr, ())) != 1 or not known_correlation(corr):
                return None
            name, a, b, result, c, d, stream = submits[0]
            op = {'kernel': 'LaunchKernel', 'memcpy': 'Memcpy', 'memset': 'Memset'}[act['kind']]
            if (op not in name or result != 0 or c not in (None, ctx) or d not in (None, dev) or
                    stream not in (None, st) or not (type(a) is type(b) is int and 0 < a <= b)):
                return None
            if act['kind'] == 'memcpy' and corr not in self.copy_apis:
                return None
            end = min((end for key in ((ctx, None), (ctx, st)) for start, end in fences.get(key, ())
                       if start >= b), default=None)
            return (a, end) if end is not None else None

        return [(act, touched, enclosure(act)) for act, touched in foreign]

    def _copy_after_window(self, act, clock, window):
        if act['kind'] != 'memcpy' or not known_correlation(act['corr']):
            return False
        a = self.copy_apis.get(act['corr'])
        return (a is not None and a >= clock.anchors[0][0] and
                clock.host(min(a, clock.anchors[-1][1]))[0] > window[1])

    def cross_device_overlap(self, measured, clock, window):
        # Never convert another device's activity stamps with this emitter's GPU residual.
        first, last = clock.anchors[0][0], clock.anchors[-1][1]
        require(not self.identity_errors, '; '.join(sorted(self.identity_errors)))
        for act, touched, enclosure in self.cross_work:
            if None not in touched and touched.isdisjoint(measured):
                continue
            self._activity_bounds(act, 'invalid cross-device activity timestamps')
            if self._copy_after_window(act, clock, window):
                continue
            require(None not in touched or enclosure is not None, 'unresolved peer copy endpoints')
            require(enclosure is not None, 'unresolved cross-device launch or completion fence')
            a, b = enclosure
            # Monotonicity permits a one-sided bound at an outer anchor, never extrapolation.
            if a >= first and clock.host(min(a, last))[0] > window[1]:
                continue
            if b <= last and clock.host(max(b, first))[1] < window[0]:
                continue
            return True
        return False

    def _reconcile_recordings(self):
        by_call = {call_key(a): a for a in self.apis}
        records, activities = defaultdict(list), defaultdict(list)
        api_counts = defaultdict(int)
        wait_apis = {}
        activity_times = defaultdict(list)
        self.record_rows = defaultdict(list)
        index = self.recordings
        self.destroys = defaultdict(list)
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER', 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'):
            cols = columns(self.conn, table)
            if not cols:
                continue
            operands = ','.join(next((n for n in names if n in cols), 'null') for names in
                                [('contextId',), ('eventId',), ('cudaEventSyncId', 'eventSyncId')])
            if table.endswith('_CUDA_EVENT'):
                for corr, dev, stream, a, b, *ids in self.conn.execute(
                    f'select correlationId,deviceId,streamId,{time_columns(cols)},{operands} from {table} where globalPid=?', (self.pid,)
                ):
                    if known_correlation(corr):
                        ctx, eid, inst = map(event_operand, ids)
                        activities[corr].append((ctx, eid, inst))
                        self.record_rows[corr].append((ctx, event_operand(dev), event_operand(stream), eid))
                        activity_times[corr].append(cupti_times(a, b))
                continue
            target = ','.join('r.' + col if col in cols else 'null' for col in ('deviceId', 'streamId'))
            for tid, corr, a, b, name, result, ctx, eid, inst, dev, stream in self.conn.execute(
                f'select globalTid,correlationId,start,end,s.value,returnValue,{operands},{target} from {table} r '
                "left join StringIds s on s.id=r.nameId where (globalTid & ?)=?",
                (~breakdown.GLOBAL_TID_LOCAL_MASK, self.pid),
            ):
                api_counts[corr] += 1
                name = name or ''
                ctx, eid, inst = map(event_operand, (ctx, eid, inst))
                call = by_call.get((tid, corr, a, b))
                if call is not None and any(op in name for op in ('EventRecord', 'StreamWaitEvent', 'StreamSynchronize', 'EventQuery')):
                    call.update(context=ctx, device=event_operand(dev), stream=event_operand(stream))
                if call is not None and (eid is not None or inst is not None):
                    call.update(event=eid, instance=inst)
                if 'EventDestroy' in name and result == 0:
                    for tag, value in (('event', eid), ('instance', inst)):
                        if known_id(value) is not None:
                            self.destroys[tag, value].append((ctx, *cupti_times(a, b)))
                if 'EventRecord' in name and result == 0:
                    records[corr].append(((corr, tid, *cupti_times(a, b)), (ctx, eid, inst), event_operand(stream)))
                elif known_correlation(corr) and any(op in name for op in ('StreamWaitEvent', 'EventQuery', 'EventSynchronize')):
                    wait_apis[corr] = ((ctx, eid, inst), result, cupti_times(a, b))
                    if inst is not None:
                        index.wait_instances[corr].add(inst)

        self._reconcile_waits({c: row for c, row in wait_apis.items() if api_counts[c] == 1})

        for corr, submissions in records.items():
            rows = activities.get(corr, ()) if known_correlation(corr) else ()
            unique = known_correlation(corr) and api_counts[corr] == 1 and len(rows) <= 1
            if known_correlation(corr) and not unique:
                self.record_conflicts.add(corr)
            for observation, operands, api_stream in submissions:
                if unique and rows:
                    observation = (*observation[:2], *cupti_times(*observation[2:], activity_times[corr][0]))
                    ctx, dev, st, eid = self.record_rows[corr][0]
                    self.record_rows[corr][0] = (operands[0] if ctx is None else ctx, dev,
                                                 api_stream if st is None else st,
                                                 operands[1] if eid is None else eid)
                claims = [{v for v in values if v is not None} for values in zip(operands, *rows)]
                if any(len(ids) > 1 or any(known_id(v) is None for v in ids) for ids in claims):
                    self.record_conflicts.add(corr)
                contexts, events, instances = claims
                # Index both interpretations of a contradiction as possible overwrites.
                # Never choose an arbitrary row from an ambiguous correlation as a source.
                for ctx in contexts:
                    for eid in events:
                        entries = index.events[ctx, eid]
                        if observation not in entries:
                            entries.append(observation)
                    for inst in instances:
                        index.producers[ctx, inst].add(observation)
                        index.instance_events[ctx, inst].update(events)
                if unique:
                    index.instances[corr].update(instances)

    def _reconcile_waits(self, apis):
        """Complete the shared activity histories with unique process-local wait operands."""
        index = self.recordings
        table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        cols = columns(self.conn, table)
        instance = next((n for n in ('cudaEventSyncId', 'eventSyncId') if n in cols), 'null')
        rows = defaultdict(list)
        for corr, ctx, eid, inst, a, b in self.conn.execute(
            f'select correlationId,contextId,eventId,{instance},{time_columns(cols)} from {table} where globalPid=?',
            (self.pid,),
        ):
            if known_correlation(corr) and corr in apis:
                if event_operand(inst) is not None and known_id(inst) is None:
                    index.wait_instances[corr].add(inst)
                rows[corr].append((tuple(map(event_operand, (ctx, eid, inst))), cupti_times(a, b)))
        for corr, (api, status, times) in apis.items():
            if len(rows[corr]) > 1:
                continue
            activity, stamps = rows[corr][0] if rows[corr] else ((None,) * 3, (None, None))
            if not rows[corr] and status != 0:
                continue
            starts = [a for a in (times[0], stamps[0]) if a is not None]
            ends = [b for b in (times[1], stamps[1]) if b is not None]
            # Complete partial observations, retaining *both* accounts of a
            # disagreement. These entries constrain a source; they never own it.
            claims = {tuple(x if x is not None else y for x, y in zip(left, right))
                      for left, right in ((api, activity), (activity, api))}
            for ctx, eid, inst in claims:
                if known_id(ctx) is None or known_id(inst) is None:
                    continue
                index.consumptions[ctx, inst].append(min(ends) if ends else max(starts, default=None))
                if known_id(eid) is not None:
                    index.instance_events[ctx, inst].add(eid)
                    if inst > 0 and status == 0 and starts and ends:
                        index.event_consumptions[ctx, eid].append((inst, min(starts), max(ends)))

    def _record_activity(self, rec):
        rows = self.record_rows.get(rec['corr'], ()) if known_correlation(rec['corr']) else ()
        if rows:
            ctx, reported, stream, eid = one(rows, 'ambiguous CUDA event record activity')
            need(known_id(ctx) is not None and known_stream(stream) is not None and
                 all(v is None or known_id(v) is not None for v in (reported, eid)), 'invalid event record operand')
            dev = context_device(self.conn, self.settings['pid'], ctx)
            need(reported in (None, 0, dev), 'CUDA event device contradicts its process/context')
            return ctx, dev, stream, eid

    def _owned_record(self, rec, wait, stream, reason, *, api_use_start=None):
        call = wait['call']
        ctx, dev, event = (wait[k] for k in ('context', 'device', 'event'))
        for api in (rec, call):
            require(all(api.get(k) is None or validator(api[k]) is not None for k, validator in
                        (('context', known_id), ('device', known_id), ('stream', known_stream), ('event', known_id))), reason)
        require(all(known_id(v) is not None for v in self.recordings.wait_instances.get(call['corr'], ())),
                'invalid event recording instance')
        require(all(rec.get(k) in (None, v) for k, v in [('context', ctx), ('device', dev), ('stream', stream)]), reason)
        activity = self._record_activity(rec)
        if activity:
            require(activity[:3] == (ctx, dev, stream) and activity[3] in (None, event), reason + ' or event')
        require(rec['corr'] not in self.record_conflicts, 'conflicting event record identity')
        require(all(api.get('event') in (None, event) for api in (rec, call)),
                'record or wait API event contradicts its activity')
        require(all(api.get('instance') is None or known_id(api['instance']) is not None for api in (rec, call)),
                'invalid event recording instance')
        instances = {api['instance'] for api in (rec, call) if api.get('instance') is not None}
        require(len(instances) <= 1, 'wait identifies a different event recording instance')
        self._event_lifetime(rec, wait, call)
        check_wait_api_use(rec, wait, api_use_start=api_use_start)
        self.recordings.prove_source(rec, wait)

    def _work_chain(self, group, drain, kernels, apis, use):
        # The captured Work.wait is nonblocking. Use the reconciled record-side observations
        # for this chain as well as the c10d and NCCL chains; the shared reader has no API operands.
        ctx, dev, pg = (kernels[0][k] for k in ('context', 'device', 'stream'))
        reason = 'ambiguous completion: no unique grouped Work event'
        rec = one((a for a in apis if contained(a, group) and 'EventRecordWithFlags' in a['name'] and a['result'] == 0), reason)
        require(rec['start'] >= max(k['api_end'] for k in kernels), reason)
        draining = [a for a in apis if contained(a, drain) and a['result'] == 0]
        require(not any('EventRecord' in a['name'] for a in draining), reason)
        call = one((a for a in draining if 'StreamWaitEvent' in a['name']), reason)
        pid = self.settings['pid']
        wait = wait_activity(self.conn, pid, call, 'ambiguous drain wait activity')
        require((wait['context'], wait['device'], wait['stream']) == (ctx, dev, use['stream']),
                'drain does not wait on consuming stream')
        self._owned_record(rec, wait, pg, 'wrong grouped Work record stream', api_use_start=use['api_start'])
        lo, hi = max(rec['start'], max(k['end_ns'] for k in kernels)), use['start_ns']
        successor = None
        for act in self.streams[ctx, dev, pg]:
            corr, start = act['corr'], act['start_ns']
            if known_correlation(corr) and type(start) is int and lo <= start < hi:
                for table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
                    if columns(self.conn, table):
                        submit = self.conn.execute(f'select start,end,globalTid from {table} where correlationId=? '
                                                   'and (globalTid & ?)=? and start>?',
                                                   (corr, ~breakdown.GLOBAL_TID_LOCAL_MASK, self.pid, rec['end'])).fetchone()
                        if submit:
                            hi = start
                            successor = dict(stream=pg, table=ACTIVITY_TABLES[act['kind']], start=start,
                                             end=act['end_ns'], corr=corr, api=list(submit))
                            break
        for api in draining:
            if 'Synchronize' in api['name']:
                for c, d, e, st in sync_activities(self.conn, pid, api):
                    if (c, d) == (ctx, dev) and (('EventSynchronize' in api['name'] and e == wait['event']) or
                            ('StreamSynchronize' in api['name'] and st in (pg, use['stream']) and api['start'] >= call['end']) or
                            'DeviceSynchronize' in api['name'] or 'CtxSynchronize' in api['name']):
                        api['work_sync'] = True
                        hi = min(hi, api['end'])
        require(lo <= hi, 'ambiguous completion: reversed Work bounds')
        return dict(record=dict(call=rec, context=ctx, device=dev, stream=pg, stamp=None), wait=wait,
                    lower=lo, upper=hi, successor=successor, poll=None)

    def _event_lifetime(self, rec, wait, observer, observed=()):
        ctx, eid = wait['context'], wait['event']
        instances = (self.recordings.instances.get(rec['corr'], set()) |
                     self.recordings.wait_instances.get(wait['call']['corr'], set()) | set(observed))
        keys = [('event', eid), *(('instance', v) for v in instances)]
        require(all(c not in (None, ctx) or b is not None and b < rec['start'] or
                    a is not None and a > observer['end']
                    for key in keys for c, a, b in self.destroys.get(key, ())),
                'event destroyed before observation')
        require(all(other not in self.record_conflicts or b is not None and b < rec['start'] or
                    a is not None and a > observer['end'] for other, _, a, b in self.recordings.events[ctx, eid]),
                'conflicting event record identity before observation')

    def _tail_metadata(self):
        def optional(cols, *names):
            return next((n for n in names if n in cols), 'null')

        tail_ids = {a['corr'] for a in self.apis if known_correlation(a['corr']) and
                    ('StreamSynchronize' in a['name'] or 'EventQuery' in a['name'])}
        targets = defaultdict(list)
        table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        cols = columns(self.conn, table)
        dev, inst = optional(cols, 'deviceId'), optional(cols, 'cudaEventSyncId', 'eventSyncId')
        kind = optional(cols, 'syncType')
        for corr, ctx, device, stream, event, iid, a, b, typ in self.conn.execute(
            f'select correlationId,contextId,{dev},streamId,eventId,{inst},{time_columns(cols)},{kind} from {table} where globalPid=?', (self.pid,)
        ):
            if corr in tail_ids:
                targets[corr].append((*map(event_operand, (ctx, device, stream, event, iid)), *cupti_times(a, b), typ))
        return targets

    def _verify_post_gather_tail(self, scopes, raw, clock, ready, use, chain, measure_barrier_exit_ns=None):
        start, end = scopes['consume']['end'], scopes['clock2']['start']
        calls = self.apis[bisect_left(self.starts, start):bisect_left(self.starts, end)]
        tail = []
        for call in calls:
            copy = COPY_SUBMIT.fullmatch(call['name'].partition('_')[0])
            if copy or 'StreamSynchronize' in call['name'] or 'EventQuery' in call['name']:
                require(call['start'] <= call['end'] <= end, 'post-gather CUDA API crosses clock2')
                lo, hi = clock.host(call['start'])
                if not copy and lo <= raw['sync_return_ns']:
                    tail.append(call)
                elif measure_barrier_exit_ns is not None:
                    require(hi >= measure_barrier_exit_ns, 'post-measure CUDA call precedes barrier exit')
        polls = raw['polls']
        require(len(tail) == len(polls) + 2, 'missing or extra post-gather CUDA polls or fences')
        require(all(a['end'] <= b['start'] for a, b in zip(tail, tail[1:])), 'unordered post-gather CUDA calls')
        ctx, dev = use['context'], use['device']
        rec, wait = chain['record']['call'], chain['wait']

        def match(call, op, result, lo, hi, stream, event=None):
            reason = 'contradictory post-gather ' + op
            require(op in call['name'] and call['result'] == result and
                    clock.host(call['start'])[1] >= lo and clock.host(call['end'])[0] <= hi, reason)
            require(all(call.get(key) is None or type(call[key]) is int and call[key] == expected for key, expected in
                        (('context', ctx), ('device', dev), ('stream', stream), ('event', event))), reason + ' target')
            def check_instance(i):
                require(i is None or event is not None and known_id(i) is not None, reason + ' recording instance')
                return i

            observed = {check_instance(call.get('instance'))}
            for c, d, st, eid, iid, a, b, typ in self.tail_targets.get(call['corr'], ()):
                # Nsight Systems 2024.4.2 exports query as 2 and stream synchronization as 3.
                require(typ is None or type(typ) is int and typ in (0, 2 if event is not None else 3),
                        reason + ' synchronization type')
                if a is not None or b is not None:
                    require(all(type(t) is int and t > 0 for t in (a, b)) and
                            compatible_wait_times(*cupti_times(call['start'], call['end']), a, b), reason + ' timestamps')
                require(all(v is None or type(v) is int for v in (c, st, eid, d)) and
                        (c, st, eid) == (ctx, stream, event) and d in (None, 0, dev), reason + ' target')
                observed.add(check_instance(iid))
            if event is not None:
                self._verify_query_recording(rec, wait, call, observed - {None})

        match(tail[0], 'StreamSynchronize', 0, raw['gather_enqueued_ns'], raw['eligible'], ready['stream'])
        for call, (q, done) in zip(tail[1:-1], polls):
            match(call, 'EventQuery', 0 if done else 600, q, raw['sync_entry_ns'], None, wait['event'])
        match(tail[-1], 'StreamSynchronize', 0, raw['sync_entry_ns'], raw['sync_return_ns'], use['stream'])
        return tail

    def _verify_query_recording(self, rec, wait, call, observed):
        ctx, event, corr = wait['context'], wait['event'], rec['corr']
        require(None not in cupti_times(call['start'], call['end']) and rec['end'] <= call['start'],
                'unresolved or unordered Work record and query')
        self._event_lifetime(rec, wait, call, observed)
        recordings = self.recordings
        sources = recordings.instances.get(corr, set()) | ({rec.get('instance')} - {None})
        waits = recordings.wait_instances.get(wait['call']['corr'], set()) | ({wait['call'].get('instance')} - {None})
        instances = sources | waits | observed
        require(all(known_id(v) is not None for v in instances), 'invalid Work query recording instance')
        require(len(instances) <= 1, 'contradictory Work query recording instance')
        if instances:
            inst, = instances
            if inst > 0:
                require(not recordings.producers[ctx, inst] - {(corr, rec['tid'], rec['start'], rec['end'])} and not recordings.instance_events[ctx, inst] - {event},
                        'conflicting producer or event for Work query recording instance')
                require(all(t is not None and t >= rec['start'] for t in recordings.consumptions[ctx, inst]),
                        'Work query recording instance already consumed or of unresolved age')
                require(all(other == inst or not rec['end'] < a <= b < call['start']
                            for other, a, b in recordings.event_consumptions[ctx, event]),
                        'intervening consumption of another Work recording instance')
        exact = bool(observed & sources)
        for other, tid, a, b in recordings.events[ctx, event]:
            if (other, tid, a, b) == (corr, rec['tid'], rec['start'], rec['end']):
                continue
            if (b is not None and b < rec['start']) or (a is not None and a > call['end']):
                continue
            require(exact and not (a is not None and b is not None and rec['end'] <= a <= b <= call['start']),
                    'overwritten or ambiguous Work event recording before query')

    def api(self, scope):
        rows = self.apis[bisect_left(self.starts, scope['start']) : bisect_left(self.starts, scope['end'])]
        require(all(contained(r, scope) for r in rows), 'CUDA API crosses owning NVTX boundary')
        return rows

    def kernels(self, scope):
        result = []
        for api in self.api(scope):
            activities = self.activities.get(api['corr'], ()) if known_correlation(api['corr']) else ()
            if 'LaunchKernel' in api['name']:
                require(activities, 'launch without CUDA activity')
            for k in activities:
                require(
                    k['kind'] == 'kernel'
                    and api['result'] == 0
                    and api['start'] <= k['start_ns'] < k['end_ns'],
                    'unidentified device work in measured scope',
                )
                require(
                    context_device(self.conn, self.settings['pid'], k['context'])
                    == k['device']
                    == self.settings['rank'],
                    'kernel does not match rank context/device',
                )
                require('LaunchKernel' in api['name'], 'kernel without a correlated launch API')
                result.append(dict(k, api_start=api['start'], api_end=api['end']))
        require(result, 'missing kernel correlation')
        return result

    def validate_roles(self, slot, stratum, orientation):
        if slot in self.scope_errors:
            raise ProfileSlotError(self.scope_errors[slot])
        names = self.scopes[slot].keys()
        order = operation_order(self.settings['rank'], stratum, orientation)
        required = BASE_ROLES | {'issue.' + op for op in order}
        if names != required:
            raise ProfileSlotError(f'wrong NVTX roles: missing {sorted(required - names)}, '
                                   f'unexpected {sorted(names - required)}')
        return order

    def _calibrate_block(self, slot, s, raw, target=None):
        pid = self.settings['pid']
        try:
            a, pr = raw['anchors'], raw['probes']
            cal0, held, cal1 = (interval(pr[k], k) for k in ('cal0', 'held', 'cal1'))
            require(all(type(a[k]) is int for k in ('clock0', 'clock1', 'clock2', 'clock3')) and
                    a['clock0'] <= cal0[0] <= cal0[1] <= a['clock1'] < a['clock2'] <= held[0] <= held[1]
                    <= cal1[0] <= cal1[1] <= a['clock3'], 'unordered RAW calibration brackets')
        except (ValueError, KeyError, TypeError) as exc:
            raise ProfileSlotError(str(exc)) from exc
        anchors = [(s[n]['start'], s[n]['end'], a[n]) for n in CLOCKS]
        clock = ClockMap(anchors, self.settings['resolution_ns'])
        markers = []

        def probe(n):
            nonlocal target
            k = one(self.kernels(s[n]), 'ambiguous calibration kernel')
            apis = self.api(s[n])
            sync = one(
                (a for a in apis if 'DeviceSynchronize' in a['name'] and a['result'] == 0),
                'GPU calibration marker lacks proven completion',
            )
            require(
                sync['start'] >= k['api_end'] and sync['end'] >= k['end_ns'], 'unordered GPU calibration sync'
            )
            if target is None:
                target = (k['context'], k['device'])
            require((k['context'], k['device']) == target, 'calibration marker on foreign context/device')
            table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
            device = 'deviceId' if 'deviceId' in columns(self.conn, table) else 'null'
            rows = []
            if known_correlation(sync['corr']):
                rows = self.conn.execute(f'select contextId,{device} from {table} where globalPid=? and correlationId=? '
                                         "and typeof(correlationId)='integer'", (self.pid, sync['corr'])).fetchall()
            api_ctx = sync.get('context')
            if api_ctx is not None:
                require((api_ctx, context_device(self.conn, pid, api_ctx)) == target,
                        'calibration fence on foreign context/device')
            if rows:
                require(all((ctx, context_device(self.conn, pid, ctx)) == target and reported in (None, 0, target[1])
                            for ctx, reported in rows), 'calibration fence on foreign context/device')
            elif api_ctx is None:
                # Same-thread current-device marker immediately followed by its fence:
                # no intervening CUDA call can have switched the current context.
                adjacent = (any(known_correlation(a['corr']) and a['corr'] == k['corr'] and 'cudaLaunchKernel' in a['name'] for a in apis)
                            and not any(k['api_start'] < a['start'] <= sync['start'] and a != sync for a in apis))
                if not adjacent:
                    contexts = set(self.conn.execute('select contextId,deviceId from TARGET_INFO_CUDA_CONTEXT_INFO '
                                                     'where processId=?', (pid,)))
                    require(contexts == {target}, 'ambiguous calibration fence context')
            markers.append((k, sync))
            return dict(gpu_ns=[k['start_ns'], k['end_ns']], raw_ns=raw['probes'][n],
                        fence_ns=[sync['start'], sync['end']])

        calibration = {name: probe(name) for name in ('cal0', 'held', 'cal1')}
        try:
            clock.calibrate([calibration['cal0'], calibration['cal1']], [calibration['held']])
            for n, marker in calibration.items():
                lo, hi = marker['raw_ns']
                start, end = marker['fence_ns']
                require(lo <= clock.host(s[n]['start'])[1] and lo <= clock.host(start)[1]
                        and clock.host(end)[0] <= hi and clock.host(s[n]['end'])[0] <= hi,
                        f'{n} scope or synchronization fence outside RAW probe bracket')
        except ValueError as exc:
            raise ProfileSlotError(str(exc)) from exc
        block = TraceBlock(anchors, clock, target, calibration)
        for marker, sync in markers:
            block.own_kernel(self.pid, self.tid, marker)
            block.calls.add(call_key(sync))
        self.blocks[slot] = block
        return block

    @staticmethod
    def _scope_order(s, roles):
        for left, right in zip(roles, roles[1:]):
            if s[left]['end'] > s[right]['start']:
                raise ProfileSlotError(f'wrong Work scope order: {left} overlaps {right}')

    def baseline_block(self, raw_baseline):
        require(not self.baseline_scope_error, self.baseline_scope_error)
        require(self.baseline_scopes.keys() == set(CAL_ROLES), 'missing or unexpected baseline scopes')
        require(isinstance(raw_baseline, dict), 'missing baseline_calibration')
        self._scope_order(self.baseline_scopes, CAL_ROLES)
        return self._calibrate_block('baseline', self.baseline_scopes, raw_baseline)

    def active_pair_overlap(self, block, measured, window, *, check_local):
        if self.cross_device_overlap(measured, block.clock, window):
            return True
        if not check_local:
            return False  # This endpoint has already rejected its local work on a warmup.
        # The peer can still be measuring after this rank's gather, or can start earlier.
        # Compare the enclosing RAW window with all other work on this calibrated GPU.
        owned = {key[:-2] for key in block.activities}
        clock = block.clock
        first = block.calibration['cal0']['gpu_ns'][0]
        last = block.calibration['cal1']['gpu_ns'][1]
        before, after = clock.gpu(first)[1], clock.gpu(last)[0]
        for (_, dev, _), acts in self.streams.items():
            if dev != self.settings['rank']:
                continue
            for act in acts:
                a, b = self._activity_bounds(act, 'invalid unowned activity timestamps')
                if (b <= first and before < window[0]) or (a >= last and after > window[1]):
                    continue
                if activity_key(self.pid, act) in owned:
                    continue
                if b <= last and clock.gpu(max(first, b))[1] < window[0]:
                    continue
                if a >= first and clock.gpu(min(last, a))[0] > window[1]:
                    continue
                if self._copy_after_window(act, clock, window):
                    continue
                return True
        return False

    def idle_overlap(self, dev, left, right, active_raw_window, measured):
        require(left.target == right.target and left.target[1] == dev, 'idle calibration target changed')
        span = ClockMap(left.anchors + right.anchors, self.settings['resolution_ns'])
        a, b = left.calibration, right.calibration
        span.calibrate([a['cal0'], a['cal1'], b['cal0'], b['cal1']], [a['held'], b['held']])
        lo, hi = a['cal1']['gpu_ns'][1], b['cal0']['gpu_ns'][0]
        require(lo < hi, 'unordered idle GPU calibration')
        active_lo, active_hi = active_raw_window
        require(a['cal1']['raw_ns'][1] <= active_lo <= active_hi <= b['cal0']['raw_ns'][0],
                'idle GPU calibration does not span active measurement')
        if self.cross_device_overlap(measured, span, active_raw_window):
            return True
        for (ctx, device, _), activities in self.streams.items():
            self._activity_device(ctx, device)
            if device != dev:
                continue
            for act in activities:
                # The marker endpoints themselves just touch this open interval. An
                # activity crossing either fence still contributes its in-gap portion.
                a, b = self._activity_bounds(act, 'invalid idle activity timestamps')
                start, end = max(lo, a), min(hi, b)
                if (start < end and span.gpu(start)[0] < active_hi and span.gpu(end)[1] > active_lo and
                        not self._copy_after_window(act, span, active_raw_window)):
                    return True
        return False

    def endpoint(self, slot, raw, stratum=A, orientation=0, *, measure_barrier_exit_ns=None):
        order = self.validate_roles(slot, stratum, orientation)
        s = self.scopes[slot]
        pid = self.settings['pid']
        roles = ('clock0', 'cal0', 'clock1', 'ready', 'post', 'wait', 'consume', 'clock2', 'held', 'cal1', 'clock3')
        self._scope_order(s, roles)
        if not contained(s['group_end'], s['post']):
            raise ProfileSlotError('wrong Work scope order: group end outside post')
        ready = one(self.kernels(s['ready']), 'readiness marker not unique')
        block = self._calibrate_block(slot, s, raw, (ready['context'], ready['device']))
        clock, calibration = block.clock, block.calibration
        a = raw['anchors']
        if 'span_ns' in raw:
            try:
                require(type(measure_barrier_exit_ns) is int, 'missing post-measure barrier exit')
                before, after = interval(raw['span_ns'], 'profile wall span')
                entry, returned, gather = (raw[k] for k in ('batch_entry_ns', 'batch_return_ns', 'gather_enqueued_ns'))
                require(a['clock1'] <= before < entry < returned <= gather <= raw['sync_return_ns'] == after <= a['clock2'],
                        'profile wall span outside RAW clock bounds')
                require(before <= clock.host(s['ready']['start'])[1] and clock.host(s['ready']['end'])[0] <= entry
                        and clock.host(s['post']['start'])[0] <= entry < returned <= clock.host(s['post']['end'])[1]
                        and returned <= clock.host(s['consume']['start'])[1] and clock.host(s['consume']['end'])[0] <= gather,
                        'profile host timings inconsistent with NVTX scopes')
            except (ValueError, KeyError, TypeError) as exc:
                raise ProfileSlotError(str(exc)) from exc

        use = one(self.kernels(s['consume']), 'consumer kernel not unique')
        require(
            isinstance(use['kernel'], str) and ('indexselect' in use['kernel'].lower() or 'index_select' in use['kernel'].lower()),
            'unidentified sentinel gather',
        )
        kernels = self.kernels(s['group_end'])
        post = self.api(s['post'])
        # Nsight shortName and the pinned libnccl identify the actual device function.
        # A grouped send+recv may share one launch or split into two distinct launches.
        require(all((k['kernel'] or '').partition('(')[0] == 'ncclDevKernel_SendRecv' for k in kernels),
                'group-end kernel is not the registered NCCL SendRecv')
        require(len({k['corr'] for k in kernels}) == len(kernels) <= len(order),
                'SendRecv launches exceed or cannot be attributed to the registered operations')
        require(len({(k['start_ns'], k['end_ns']) for k in kernels}) == len(kernels), 'duplicate SendRecv kernel interval')
        ctx, dev, pg = one(
            {(k['context'], k['device'], k['stream']) for k in kernels}, 'ambiguous PG kernel stream'
        )
        require(
            all((k['context'], k['device']) == (ctx, dev) for k in (ready, use))
            and len({pg, ready['stream'], use['stream']}) == 3,
            'wrong ready, PG or consuming stream',
        )
        for stream in (pg, ready['stream'], use['stream']):
            pri = one(
                {
                    v
                    for (v,) in self.conn.execute(
                        'select priority from TARGET_INFO_CUDA_STREAM where processId=? '
                        'and contextId=? and streamId=?',
                        (pid, ctx, stream),
                    )
                },
                'unresolved stream priority',
            )
            require(pri == 0, 'different stream priority')
        group = s['group_end']
        dependencies = []
        owned_waits = set()
        endpoint_streams = {(ctx, st) for st in (pg, ready['stream'], use['stream'])}

        def relevant_wait(api, streams):
            targets = self.wait_targets.get(call_key(api))
            return not targets or any(c in (None, ec) and st in (None, es)
                                      for c, st in targets for ec, es in streams)

        def endpoint_apis(scope):
            return [a for a in self.api(scope) if 'StreamWaitEvent' not in a['name'] or relevant_wait(a, endpoint_streams)]

        prev = s['post']['start']
        for op in order:
            scope = s['issue.' + op]
            require(
                contained(scope, s['post']) and prev <= scope['start'] and scope['end'] <= group['start'],
                'wrong c10d operation order',
            )
            apis = endpoint_apis(scope)
            rec = one((a for a in apis if 'EventRecord' in a['name']), 'missing or ambiguous c10d record')
            wait = one((a for a in apis if 'StreamWaitEvent' in a['name']), 'missing or ambiguous c10d wait')
            require('EventRecordWithFlags' in rec['name'], 'prerequisite is not the pinned c10d stream record')
            require(rec['result'] == wait['result'] == 0 and rec['end'] <= wait['start'],
                    'failed or unordered c10d prerequisite')
            dep = wait_activity(self.conn, pid, wait, 'missing PG prerequisite wait')
            require((dep['context'], dep['device'], dep['stream']) == (ctx, dev, pg), 'PG wait on wrong stream')
            self._owned_record(rec, dep, ready['stream'], 'wrong c10d prerequisite record stream')
            owned_waits.add(call_key(wait))
            dependencies.append([rec, wait, dep])
            prev = scope['end']
        first = min(k['api_start'] for k in kernels)
        last = max(k['api_end'] for k in kernels)
        group_apis = self.api(group)
        chain = self._work_chain(group, s['wait'], kernels, post + endpoint_apis(s['wait']), use)
        owned_waits.add(call_key(chain['wait']['call']))
        plain = [a for a in group_apis if a['name'].split('_')[0] == 'cudaEventRecord']
        prepares = [a for a in plain if a['end'] <= first]
        finish = one((a for a in plain if a['start'] >= last), 'missing or ambiguous NCCL finish record')
        require(prepares and len(plain) == len(prepares) + 1, 'missing or unordered NCCL prepare record')

        # Prepare records identify the internal streams before we classify group waits.
        records = {}
        for rec in plain:
            activity = self._record_activity(rec)
            require(activity is not None, 'missing NCCL record activity')
            rc, rd, stream, eid = activity
            require((rc, rd) == (ctx, dev), 'wrong NCCL record context/device')
            records[call_key(rec)] = stream, eid
        internal_streams = {records[call_key(rec)][0] for rec in prepares}
        require(len(internal_streams) == len(prepares) and all(known_id(st) is not None for st in internal_streams)
                and internal_streams.isdisjoint((pg, ready['stream'], use['stream'])), 'wrong NCCL prepare sequence')
        group_streams = endpoint_streams | {(ctx, st) for st in internal_streams}

        def plain_stream(rec, wait):
            stream, eid = records[call_key(rec)]
            require(rec['result'] == wait['call']['result'] == 0 and rec['end'] <= wait['call']['start']
                    and (eid is None or eid == wait['event']),
                    'wrong NCCL record order, context or event')
            self._owned_record(rec, wait, stream, 'wrong NCCL record target')
            return stream

        waits = [wait_activity(self.conn, pid, a, 'missing group wait activity') for a in group_apis
                 if 'StreamWaitEvent' in a['name'] and relevant_wait(a, group_streams)]
        pg_waits = [w for w in waits if (w['context'], w['stream']) == (ctx, pg)]
        require(len(prepares) == len(pg_waits), 'unexplained PG wait or missing NCCL prepare wait')
        internal = []
        prev = group['start']
        for rec, dep in zip(prepares, pg_waits):
            wait = dep['call']
            plain_stream(rec, dep)
            require(prev <= rec['start'] and wait['end'] <= first, 'wrong NCCL prepare sequence')
            owned_waits.add(call_key(wait))
            internal.append([rec, wait, dep])
            prev = wait['end']
        # On the uncaptured path one finish record on PG advances the internal streams.
        finishes = [w for w in waits if w['context'] == ctx and w['stream'] in internal_streams]
        require(len(finishes) == len(internal_streams) and {w['stream'] for w in finishes} == internal_streams,
                'missing or ambiguous NCCL finish wait')
        # ncclLaunchPrepare and ncclLaunchFinish both record sharedRes->scratchEvent.
        # Even on schemas without a record-side ID, the corresponding wait IDs are visible.
        scratch_events = {dep['event'] for dep in pg_waits + finishes}
        require(len(scratch_events) == 1 and None not in scratch_events, 'wrong NCCL scratch event')
        for dep in finishes:
            require(plain_stream(finish, dep) == pg and dep['call']['end'] <= chain['record']['call']['start'],
                    'wrong NCCL finish stream or Work order')
            owned_waits.add(call_key(dep['call']))

        # cal0 drains the device. From that fence through consumer submission every
        # stream wait capable of delaying this batch needs an identified submitter.
        streams = internal_streams | {pg, ready['stream'], use['stream']}
        rejections = []
        for a, b, context, stream, key, ownable in self.waits:
            if (context is None or context == ctx) and (stream is None or stream in streams):
                if (b is None or b >= calibration['cal0']['fence_ns'][0]) and (a is None or a <= use['api_end']):
                    if not (ownable and key in owned_waits):
                        rejections.append('unexplained wait on measured stream')
                        break
        if ready['end_ns'] > min(k['start_ns'] for k in kernels):
            rejections.append('no ordered local PG prerequisite')
        # The producer and consumer streams are otherwise idle. Refuse foreign work,
        # including an unowned kernel on a helper thread or a second NCCL stream.
        ids = {activity_key(self.pid, k) for k in [ready, *kernels, use]}
        contradictions = sorted(self.identity_errors)
        unrelated = False
        for (activity_ctx, device, _), activities in self.streams.items():
            try:
                self._activity_device(activity_ctx, device)
                if device == dev:
                    for k in activities:
                        if activity_key(self.pid, k) not in ids:
                            a, b = self._activity_bounds(k, 'invalid unowned activity timestamps')
                            unrelated |= a < use['end_ns'] and b > s['ready']['start']
            except ValueError as exc:
                contradictions.append(str(exc))
        if unrelated:
            rejections.append('unrelated activity in measured device interval')
        # No independent local gate: use the full submission/eligibility envelope. Kernel start
        # is an upper witness, never treated as the exact post. The gather read is inside its kernel.
        post_lo = max(clock.gpu(ready['end_ns'])[0], clock.host(s['group_end']['start'])[0])
        host_witness = max(clock.gpu(ready['end_ns'])[1], clock.host(group['end'])[1])
        # All submissions in the batch must be eligible. The first of several
        # kernels is insufficient; a late host return cannot undo device evidence.
        device_witness = max(clock.gpu(k['start_ns'])[1] for k in kernels)
        witnesses = dict(host=host_witness, device=device_witness)
        if 'eligible' in raw:
            require(type(raw['eligible']) is int, 'invalid profile eligibility witness')
            witnesses['eligible'] = raw['eligible']
        tail = None
        tail_error = None
        if 'span_ns' in raw:
            try:
                tail = self._verify_post_gather_tail(s, raw, clock, ready, use, chain, measure_barrier_exit_ns)
                witnesses['submission_fence'] = clock.host(tail[0]['end'])[1]
                block.calls.update(map(call_key, tail))
            except ValueError as exc:
                tail = None
                tail_error = str(exc)
        post_hi = min(witnesses.values())
        gather_start = clock.gpu(use['start_ns'])
        gather_end = clock.gpu(use['end_ns'])
        release = [
            max(
                clock.gpu(max(k['end_ns'] for k in kernels))[0],
                clock.host(chain['record']['call']['start'])[0],
            ),
            gather_end[1],
        ]
        for k in (ready, *kernels, use):
            block.own_kernel(self.pid, self.tid, k)
        block.calls.update(owned_waits, records, (call_key(dep[0]) for dep in dependencies))
        block.calls.add(call_key(chain['record']['call']))
        block.measured_window = (clock.host(s['ready']['start'])[0], release[1])
        if not (release[0] <= gather_start[1] <= release[1] and gather_start[0] <= release[1]):
            contradictions.append('gather start outside release bounds')
        if post_lo > post_hi:
            contradictions.append('contradictory effective-post witnesses')
        if 'span_ns' in raw:
            if raw['batch_entry_ns'] > clock.host(s['issue.' + order[0]]['start'])[1]:
                contradictions.append('batch entry follows first nested issue')
            if raw['batch_return_ns'] < clock.host(group['end'])[0]:
                contradictions.append('batch return precedes group end')
            if raw['sync_return_ns'] < max(gather_end[0], release[0]):
                contradictions.append('consumer sync return precedes gather completion or release')
            contradictions.extend(profile_poll_errors(raw, release, work_upper_ns=gather_start[1]))
            if tail_error is not None:
                contradictions.append(tail_error)
            if tail is not None:
                if witnesses['submission_fence'] < clock.gpu(ready['end_ns'])[0]:
                    contradictions.append('submission fence API returned before readiness marker completion')
                for call, (_, done) in zip(tail[1:-1], raw['polls']):
                    if done and clock.host(call['end'])[1] < release[0]:
                        contradictions.append('successful profile poll API returned before Work completion')
                    if not done and clock.host(call['start'])[0] > gather_start[1]:
                        contradictions.append('negative profile poll API started after dependent gather start')
                if clock.host(tail[-1]['end'])[1] < max(gather_end[0], release[0]):
                    contradictions.append('consumer fence API returned before gather completion or release')
        if contradictions:
            raise ProfileSlotError('; '.join(rejections + contradictions))
        if rejections:
            require(set(rejections) <= WARM_EXCUSABLE_REJECTIONS, '; '.join(rejections))
            raise WarmContaminationError('; '.join(rejections))
        interiors = [[clock.gpu(k['start_ns'])[1], clock.gpu(k['end_ns'])[0]] for k in kernels]
        return dict(
            post=[post_lo, post_hi],
            release=release,
            gather_start_ns=gather_start,
            device=[x for x in interiors if x[0] < x[1]],
            ready=ready,
            kernels=kernels,
            consumer=use,
            dependency=dependencies,
            nccl_internal_dependencies=internal,
            nccl_finish=dict(record=finish, waits=finishes),
            post_upper_witness_ns=witnesses,
            completion=chain,
            host_anchors=clock.anchors,
            raw_resolution_ns=clock.resolution,
            gpu_resolution_allowance_ns=clock.gpu_resolution_ns,
            gpu_residuals=clock.gpu_anchors,
            calibration=calibration,
            held_slack_ns=clock.held_slack,
        )
