"""Read the same-TID launch owners and the PG end-event/consumer-wait chain from Nsight SQLite."""
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import re
import sqlite3
import sys

from target_timing_cases import ROOT
sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))

from analyze_nsys_launches import (ABSENT_COLUMN, ACTIVITY_TABLES, analyze, breakdown, check_api_identity, compatible_launch, compatible_sync,
                                   concrete_id, cuda_operation, known_correlation, plausible_query, sync_interval, unavailable_sync_time)
from context_budget_analysis import CausalPairInvocation, FORWARD_ISSUE
from late_peer_plan import CALIBRATION_PURPOSE, PURPOSE, verify_design, rank_trials, require, seal

ROLES = FORWARD_ISSUE[1:]
LAUNCH_ORDER_ERROR = 'device timestamp precedes correlated launch'


class Missing(Exception):
    """Absent or ambiguous profiler evidence; no mechanism can be selected."""


def need(ok, reason):
    if not ok:
        raise Missing(reason)


def one(rows, reason):
    rows = list(rows)
    need(len(rows) == 1, reason)
    return rows[0]


def contained(row, outer):
    return outer['start'] <= row['start'] <= row['end'] <= outer['end'] and row['tid'] == outer['tid']


def overlaps(row, outer):
    return row['start'] < outer['end'] and outer['start'] < row['end'] and row['tid'] == outer['tid']


def ranges(conn, purpose=PURPOSE):
    cols = columns(conn, 'NVTX_EVENTS')
    text = 'coalesce(n.text,s.value)' if 'textId' in cols else 'n.text'
    join = 'left join StringIds s on n.textId=s.id' if 'textId' in cols else ''
    # The analyzer already reads all profiler ranges; retain only the few independent identity checks here.
    for a,b,tid,label in conn.execute(f'select start,end,globalTid,{text} from NVTX_EVENTS n {join} '
            f'where end>start and ({text} like ? or {text} like ? or {text} like ?) order by start',
            (purpose+'|%', 'dense_native_sample|%', 'cmd_trace|%')):
        name, *fields = label.split('|')
        fields = dict(s.split('=',1) for s in fields)
        # Phases classify launches; only an entered command identifies their issuer.
        if name != 'cmd_trace' or ('phase' not in fields and 'autograd_node' not in fields):
            yield name, dict(start=a,end=b,tid=tid,fields=fields)


def columns(conn, table):
    return {r[1] for r in conn.execute('pragma table_info('+table+')')}


def known_id(v):
    return v if type(v) is int and v >= 0 and v != 0xffffffff else None


def known_stream(v):
    return v if type(v) is int and 0 <= v < 0xffffffff else None


def compatible_wait_times(start, end, a, b):
    return not ((a is not None and end is not None and a > end) or
                (b is not None and start is not None and b < start) or
                (a is not None and b is not None and b < a))


def cupti_times(start, end, fallback=(None, None)):
    # CUPTI exports [0, 0] when timing is unavailable. Never use it to prove order.
    if start == end == 0:
        start = end = None
    return (fallback[0] if start is None else start, fallback[1] if end is None else end)


def time_columns(cols):
    return 'start,end' if {'start', 'end'} <= cols else 'null,null'


def check_api_target(call, ctx, dev, stream, reason):
    need(all(call.get(k) in (None, v) for k, v in [('context', ctx), ('device', dev), ('stream', stream)]), reason)


def calls(conn, inv):
    apis = []
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        cols = columns(conn, table)
        if cols:
            target = ','.join('r.' + c if c in cols else 'null' for c in ('contextId', 'deviceId', 'streamId'))
            apis.extend(dict(table=table,rowid=rowid,start=a,end=b,tid=tid,corr=corr,name=name,result=v,
                             context=ctx,device=dev,stream=stream)
                        for rowid,a,b,tid,corr,name,v,ctx,dev,stream in conn.execute(
                f'select r.rowid,r.start,r.end,r.globalTid,r.correlationId,s.value,r.returnValue,{target} from {table} r '
                'left join StringIds s on r.nameId=s.id where r.globalTid=? and r.end>=? and r.start<? order by r.start',
                (inv['tid'],inv['start'],inv['end'])))
    return sorted(apis,key=lambda x:x['start'])


def context_device(conn, process_id, ctx):
    # Nsight 2024.4.2 leaves both event and synchronization device IDs at zero.
    table = 'TARGET_INFO_CUDA_CONTEXT_INFO'
    need(columns(conn,table), 'missing CUDA context table')
    reason = f'CUDA context {ctx} does not resolve to exactly one device for process {process_id}'
    dev, = one(conn.execute(f'select distinct deviceId from {table} where processId=? and contextId=?',
                            (process_id,ctx)), reason)
    need(dev is not None, reason)
    return dev


def _sync_rows(conn, process_id, call, *, allow_missing_event=False):
    need(known_correlation(call['corr']), 'missing synchronization API correlation')
    global_pid = breakdown.derive_global_pid(call['tid'])
    table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    cols = columns(conn, table)
    device = 'deviceId' if 'deviceId' in cols else '0'
    name = call.get('name')
    if 'syncType' in cols and 'name' not in call:
        # A correlation-only inventory caller has not supplied the operation.
        # Resolve it on this TID before using the exported type as evidence.
        names = {n for t in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER') if columns(conn, t)
                 for n, in conn.execute(f'select s.value from {t} a join StringIds s on s.id=a.nameId '
                                        'where a.globalTid=? and a.correlationId=?', (call['tid'],call['corr']))}
        name = one(names, 'ambiguous synchronization API')
    kind_col = 'syncType' if 'syncType' in cols else 'null'
    event_col = 'eventId' if 'eventId' in cols else 'null'
    stream_col = 'streamId' if 'streamId' in cols else 'null'
    times = ','.join(k if k in cols else 'null' for k in ('start','end'))
    for ctx,reported,event,stream,kind,a,b in conn.execute(
            f'select contextId,{device},{event_col},{stream_col},{kind_col},{times} from {table} where globalPid=? and correlationId=?',
            (global_pid,call['corr'])):
        op = cuda_operation(name)
        if 'syncType' in cols or op in ('StreamWaitEvent', 'EventQuery'):
            need(compatible_sync(op, kind, stream if 'streamId' in cols else ABSENT_COLUMN,
                                 event if 'eventId' in cols else ABSENT_COLUMN, allow_missing_event=allow_missing_event),
                 'contradictory CUDA synchronization type or target')
        resolved = context_device(conn,process_id,ctx)
        need(reported in (None,0,resolved), 'synchronization device contradicts its process/context')
        check_api_target(call, ctx, resolved, stream, 'synchronization API target contradicts activity')
        yield (ctx,resolved,event,stream), dict(start=a, end=b)


def sync_activities(conn, process_id, call, *, allow_missing_event=False):
    for target, _ in _sync_rows(conn, process_id, call, allow_missing_event=allow_missing_event):
        yield target


def wait_activity(conn, process_id, call, reason):
    (ctx,dev,event,stream), times = one(_sync_rows(conn,process_id,call), reason)
    extent = sync_interval(times)
    need(extent or unavailable_sync_time(times), 'malformed synchronization timestamps')
    return dict(call=call,context=ctx,device=dev,event=event,stream=stream,interval=list(extent) if extent else None)


def record_activities(conn, pid, call):
    need(known_correlation(call['corr']), 'missing event record API correlation')
    table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
    if not columns(conn, table):
        return []
    event = 'eventId' if 'eventId' in columns(conn, table) else 'null'
    rows = []
    for ctx, reported, stream, eid in conn.execute(
        f'select contextId,deviceId,streamId,{event} from {table} where globalPid=? and correlationId=?',
        (pid, call['corr']),
    ):
        dev = context_device(conn, (pid >> 24) & 0xffffff, ctx)
        need(reported in (0, dev), 'CUDA event device contradicts its process/context')
        rows.append((ctx, dev, stream, eid))
    return rows


class EventRecordings:
    """Which recording of a reusable CUDA event could have supplied a wait?"""

    def __init__(self, conn, pid, *, dependencies=None):
        if dependencies is None:
            dependencies = ProcessDependencies(conn, pid)
        self.dependencies = dependencies
        self.ambiguous_corrs = dependencies.ambiguous_record_corrs
        self.events = defaultdict(list)
        self.instances = defaultdict(set)
        self.producers = defaultdict(set)
        self.wait_instances = defaultdict(set)
        self.instance_events = defaultdict(set)
        self.consumptions = defaultdict(list)
        self.event_consumptions = defaultdict(list)
        table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
        cols = columns(conn, table)

        def instance_column(cols):
            return next((c for c in ('cudaEventSyncId', 'eventSyncId') if c in cols), 'null')

        def valid(instance):
            return type(instance) is int and instance >= 0 and instance != 0xffffffff

        instance = instance_column(cols)
        for corr, rows in dependencies.record_rows.items():
            producers = [(corr, c['tid'], c['start'], c['end']) for c in dependencies.record_calls.get(corr, ())]
            # An orphan has no host interval that could exclude it from the gap.
            producers = producers or [(corr, None, None, None)]
            for row in rows:
                ctx, eid, inst = row.get('contextId'), row.get('eventId'), row.get(instance)
                if valid(inst):
                    self.instances[corr].add(inst)
                    self.producers[ctx, inst].update(producers)
                    if known_id(eid) is not None:
                        self.instance_events[ctx, inst].add(eid)
                if eid is not None:
                    self.events[ctx, eid].extend(producers)
        sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        instance = instance_column(columns(conn, sync))
        if instance != 'null':
            waits = defaultdict(list)
            for api in dependencies.apis:
                for corr, a, b, name, status in conn.execute(
                    f'select a.correlationId,a.start,a.end,s.value,a.returnValue from {api} a '
                    'left join StringIds s on a.nameId=s.id where (a.globalTid & ?)=?',
                    (~breakdown.GLOBAL_TID_LOCAL_MASK, pid),
                ):
                    if known_correlation(corr) and cuda_operation(name) in ('StreamWaitEvent', 'EventSynchronize', 'EventQuery'):
                        waits[corr].append((status == 0, cupti_times(a, b)))
            cols = columns(conn, sync)
            event = 'eventId' if 'eventId' in cols else 'null'
            for corr, ctx, eid, inst, a, b in conn.execute(
                f'select correlationId,contextId,{event},{instance},{time_columns(cols)} from {sync} where globalPid=?', (pid,)
            ):
                if not valid(inst):
                    continue
                if known_correlation(corr):
                    self.wait_instances[corr].add(inst)
                else:
                    corr = None
                if known_id(eid) is not None:
                    self.instance_events[ctx, inst].add(eid)
                submissions = waits.get(corr, ())
                stamps = [*(times for _, times in submissions), cupti_times(a, b)]
                ends = [end for _, end in stamps if end is not None]
                starts = [lo for lo, _ in stamps if lo is not None]
                if inst > 0 and known_id(eid) is not None and len(submissions) == 1 and submissions[0][0] and starts and ends:
                    self.event_consumptions[ctx, eid].append((inst, min(starts), max(ends)))
                self.consumptions[ctx, inst].append(min(ends) if ends else max(starts, default=None))

    def check_instance(self, rec, wait):
        ctx, call, corr = wait['context'], wait['call'], rec['corr']
        need(corr not in self.ambiguous_corrs, 'overwritten or ambiguous event recording: conflicting record owner')
        need(rec['end'] <= call['start'], 'unordered event record and wait')
        source, consumed = (self.instance(index, key) for index, key in
                            ((self.instances, corr), (self.wait_instances, call['corr'])))
        need(source is None or consumed is None or source == consumed,
             'wait identifies a different event recording instance')
        inst = consumed if consumed is not None else source
        if inst is not None:
            producer = (corr, rec['tid'], rec['start'], rec['end'])
            need(not (self.producers[ctx, inst] - {producer}), 'wait identifies a different event recording instance')
            event = wait.get('event')
            if concrete_id(event):
                need(not (self.instance_events[ctx, inst] - {event}), 'conflicting event IDs for one recording instance')
                for other, a, b in self.event_consumptions[ctx, event]:
                    need(other == inst or not rec['end'] < a <= b < call['start'],
                         'intervening consumption identifies a different event recording instance')
            for limit in self.consumptions[ctx, inst]:
                need(limit is not None and limit >= rec['start'],
                     'wait identifies an event recording already consumed or of unresolved age')
        return consumed is not None and source == consumed

    @staticmethod
    def instance(index, key):
        claims = index.get(key, ()) if known_correlation(key) else ()
        need(len(claims) <= 1, 'contradictory event recording instances for one correlation')
        return next(iter(claims), None)

    def prove_source(self, rec, wait):
        exact = self.check_instance(rec, wait)
        ctx, event, call, corr = wait['context'], wait['event'], wait['call'], rec['corr']
        need(concrete_id(event), 'missing waited event identity')
        for other, tid, a, b in self.events[ctx, event]:
            if (other, tid, a, b) == (corr, rec['tid'], rec['start'], rec['end']):
                continue
            if (b is not None and b < rec['start']) or (a is not None and a > call['end']):
                continue
            # Exact identity can resolve concurrent submissions. A definite intervening
            # overwrite contradicts even an apparent match in a corrupt export.
            need(exact and not (a is not None and b is not None and rec['end'] < a <= b < call['start']),
                 f'overwritten or ambiguous event recording: context {ctx}, event {event}')


def check_record_stream(conn, pid, call, ctx, dev, stream, reason, *, wait=None):
    # The flagged PyTorch record can be anonymous. An explicit contradiction
    # with its scope-owned wait is never evidence for that fallback.
    observed = record_activities(conn, pid, call)
    if observed:
        rc, rd, src, eid = one(observed, reason)
        need((rc, rd, src) == (ctx, dev, stream), reason)
        if wait is not None and eid is not None:
            need(eid == wait['event'], reason + ' or event')
        return eid


RECORD_OPS = ('EventRecord', 'EventRecordWithFlags')
SYNC_KINDS = {'EventSynchronize': 'event', 'StreamSynchronize': 'stream',
              'DeviceSynchronize': 'device', 'CtxSynchronize': 'ctx'}
MEMORY_WAITS = ('StreamWaitValue32', 'StreamWaitValue64', 'StreamBatchMemOp')


def cuda_sync_kind(name):
    return SYNC_KINDS.get(cuda_operation(name))


def api_id(call):
    return call['table'], call['rowid']


def sync_matches_work(api, record, wait):
    """Match the correlated synchronization activity to this Work's producer/consumer."""
    kind = cuda_sync_kind(api.get('name'))
    if not kind or api.get('sync_kind') != kind or not record or not wait:
        return False
    if any(type(api.get(k)) is not int or api[k] != record.get(k) or api[k] != wait.get(k)
           for k in ('context','device')):
        return False
    if kind == 'event':
        event = api.get('event')
        return type(event) is int and 0 <= event < 0xffffffff and event == wait.get('event') == record.get('event', event)
    if kind == 'stream':
        stream = api.get('stream')
        return (type(stream) is int and 0 <= stream < 0xffffffff and stream in (record.get('stream'), wait.get('stream'))
                and api['start'] >= wait['call']['end'])
    return True  # A successful context/device fence covers all streams in this context.


def work_synchronizes(api, row):
    if api.get('work_sync') is not True or type(api.get('result')) is not int or api['result'] != 0:
        return False
    wait, record = (row['completion'].get(k) for k in ('wait', 'record'))
    def owns(scope, activities):
        return scope and all(all(k[key] == scope.get(key) for key in ('stream','device','context')) for k in activities)
    return (api.get('tid') == row['invocation']['tid'] and contained(api, row['drain']) and
            owns(record, row['nccl']) and owns(wait, row['roles']['partial.1']) and
            sync_matches_work(api, record, wait))


def successful_operation(calls, operations, reason):
    call = one((a for a in calls if cuda_operation(a['name']) in operations), reason)
    need(type(call['result']) is int and call['result'] == 0, reason)
    return call


def work_record(calls, group, kernels):
    reason = 'ambiguous completion: no unique grouped Work event'
    need(kernels and all(type(k.get('launch_tid')) is int and k['launch_tid'] == group['tid'] and
         type(k.get('launch_ns')) is int and type(k.get('api_end')) is int and
         group['start'] <= k['launch_ns'] <= k['api_end'] <= group['end'] for k in kernels),
         'NCCL launch outside group end')
    rec = successful_operation((a for a in calls if contained(a, group)), ('EventRecordWithFlags',), reason)
    need(rec['start'] >= max(k['api_end'] for k in kernels), reason)
    return rec


def drain_wait(calls):
    reason = 'ambiguous completion: no unique grouped Work event'
    need(not any(cuda_operation(a['name']) in RECORD_OPS for a in calls), reason)
    return successful_operation(calls, ('StreamWaitEvent',), reason)


def join_operations(calls):
    rec = successful_operation(calls, RECORD_OPS, 'join must contain one event record')
    wait = successful_operation(calls, ('StreamWaitEvent',), 'join must contain one stream wait')
    need(rec['end'] <= wait['start'], 'reversed join')
    return rec, wait


def work_window(rec, kernels, remote):
    # The record has a host issue time but no device timestamp. Its first
    # dependent device use is a causal upper bound, never the wait API return.
    return max(rec['start'], *(k['end_ns'] for k in kernels)), min(k['start_ns'] for k in remote)


def check_wait_api_use(rec, wait, api_use_start=None):
    """A's submission proof ends at the first-use API, not its later device activity."""
    call = wait['call']
    need(None not in (*cupti_times(rec['start'], rec['end']), *cupti_times(call['start'], call['end'])),
         'unresolved scoped event record or wait time')
    a, b = wait['interval'] or (None, None)
    need(compatible_wait_times(*cupti_times(call['start'], call['end']), a, b),
         'contradictory wait API and activity times')
    need((a is None or rec['end'] <= a) and (api_use_start is None or b is None or b <= api_use_start),
         'unordered event record, wait activity and use')


def check_wait_use(wait, remote):
    # Nsight can timestamp the enqueue inside the host API. The record has no
    # device timestamp; only the first dependent use bounds the wait from above.
    extent = wait['interval']
    need(extent is None or isinstance(extent, (list, tuple)) and len(extent) == 2 and
         all(type(t) is int for t in extent) and wait['call']['start'] <= extent[0] < extent[1] <=
         min(k['start_ns'] for k in remote), 'Work wait contradicts first dependent use')


def event_chain(conn, group, drain, kernels, apis, remote, blocking, process_id, recordings, *, dependencies=None, clock_error_ns=0):
    pid = breakdown.derive_global_pid(group['tid'])
    need(columns(conn,'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'), 'missing Work wait activity')
    ctx,dev,stream = one({(k['context'],k['device'],k['stream']) for k in kernels}, 'ambiguous NCCL stream')
    # NCCL can submit plain internal records even after its final kernel launch.
    # Slice A retains the host bracket and correlation under its own field names.
    # Recover the actual issuer from the source API, before applying the same group check.
    launches = []
    for k in kernels:
        if k.get('kind') == 'kernel' and 'api_start' in k and 'activity' not in k:
            api = one((a for a in apis if (a['corr'], a['start'], a['end']) ==
                       (k['corr'], k['api_start'], k['api_end'])), 'ambiguous grouped NCCL launch')
            k = k | dict(launch_tid=api['tid'], launch_ns=api['start'])
        launches.append(k)
    rec = work_record(apis, group, launches)
    call = drain_wait([a for a in apis if contained(a, drain)])
    wait = wait_activity(conn,process_id,call,'ambiguous drain wait activity')
    if dependencies is not None:
        dependencies.require_owner(call)
        dependencies.require_record_owner(rec, allow_absent=not record_activities(conn, pid, rec))
    need(wait['context']==ctx, 'drain wait and grouped Work have different CUDA contexts')
    need(wait['device']==dev, 'drain wait and grouped Work have different CUDA device IDs')
    need(wait['stream'] == one({r['stream'] for r in remote},'ambiguous remote stream') != stream,
         'drain does not wait on consuming stream')
    # Slice A consumes this chain directly. Track B also retains a contradicted
    # chain for diagnosis and validates it immediately after storing it.
    if dependencies is None:
        check_wait_use(wait, remote)
    recorded_event = check_record_stream(conn,pid,rec,ctx,dev,stream,'wrong grouped Work record stream',wait=wait)
    recordings.prove_source(rec, wait)
    record = dict(call=rec,context=ctx,device=dev,stream=stream,stamp=None)
    if recorded_event is not None:
        record['event'] = recorded_event
    lo, hi = work_window(rec, kernels, remote)
    # No device timestamp is bound to the API record. Tighten the interval with
    # the first proven successor on the NCCL stream, retaining its correlation.
    successor = None
    for kind, table in ACTIVITY_TABLES.items():
        if not columns(conn,table):
            continue
        for start,end,corr in conn.execute(f'select start,end,correlationId from {table} where globalPid=? '
                'and contextId=? and deviceId=? and streamId=? and start>=? and start<? order by start',
                (pid,ctx,dev,stream,lo,hi)):
            if not known_correlation(corr) or start >= hi:
                continue
            owner = recordings.dependencies.launch_owner(pid, corr, kind)
            if owner is not None:
                a, b, tid = owner['start'], owner['end'], owner['tid']
                if rec['end'] < a and a <= start < end:
                    hi = start
                    successor = dict(stream=stream,table=table,start=start,end=end,corr=corr,api=[a,b,tid],
                                     api_name=owner['name'], api_result=owner['result'])
    for a in apis:
        if not contained(a,drain) or a['result']!=0 or not cuda_sync_kind(a['name']):
            continue
        # CUDA_EVENT, stream and context syncs have different proof obligations.
        for sync_ctx,sync_dev,ev,s in sync_activities(conn,process_id,a):
            proof = dict(sync_kind=cuda_sync_kind(a['name']), context=sync_ctx, device=sync_dev, event=ev, stream=s)
            if (dependencies is None or api_id(a) in dependencies.targets) and sync_matches_work(a | proof, record, wait):
                hi = min(hi,a['end'])
                exclusive = (dependencies.uncontested(a, proof, kernels, record, wait, clock_error_ns)
                             if dependencies is not None else proof['sync_kind'] == 'event')
                a.update(proof, work_sync=exclusive)
    # With the registered blocking path, Work.wait polls ncclEndEvent_->query after
    # synchronizeStream. Bind both the unsuccessful poll and the first success; a long
    # host range or a lone query is not evidence that the issuing thread actually waited.
    polls = [a for a in apis if contained(a,drain) and a['start']>=wait['call']['end'] and cuda_operation(a['name']) == 'EventQuery']
    poll = None
    if blocking and len(polls)>=2 and all(a['result']==600 for a in polls[:-1]) and polls[-1]['result']==0:
        poll = [polls[0],polls[-1]]  # cudaErrorNotReady, cudaSuccess (driver_types.h)
        lo = max(lo,polls[-2]['start'])
        hi = min(hi,polls[-1]['end'])
    need(lo <= hi, 'ambiguous completion: reversed Work bounds')
    return dict(record=record,wait=wait,poll=poll,successor=successor,lower=lo,upper=hi)


def validate_completion(conn, completion, apis, drain, process_id, recordings, dependencies):
    """v3: structural anonymous records are allowed; explicit observations must agree."""
    wait = completion['wait']
    rec = completion['record']['call']
    def same_recording(call):
        consumed = recordings.instance(recordings.wait_instances, wait['call']['corr'])
        observed = recordings.instance(recordings.wait_instances, call['corr'])
        need(consumed is None or observed is None or consumed == observed,
             'poll or synchronization identifies a different Work recording')
    work_calls = {api_id(wait['call'])}
    for call in apis:
        if not contained(call, drain):
            continue
        if cuda_operation(call['name']) == 'EventQuery' and call['start'] >= wait['call']['end']:
            rows = list(sync_activities(conn, process_id, call))
            need(not rows or (len(rows) == 1 and rows[0][:3] == (wait['context'], wait['device'], wait['event'])),
                 'poll contradicts grouped Work event or context')
            dependencies.require_owner(call, allow_absent=not rows)
            same_recording(call)
            recordings.prove_source(rec, dict(wait, call=call))
        if call.get('sync_kind'):
            activity = wait_activity(conn, process_id, call, 'ambiguous Work synchronization')
            if call['sync_kind'] == 'event':
                same_recording(call)
                recordings.prove_source(rec, activity)
        if call.get('work_sync'):
            if call['end'] == completion['upper']:
                completion['upper_sync_corr'] = call['corr']
            work_calls.add(api_id(call))
    return work_calls


def join_event(conn, row, drain_wait, process_id, recordings=None, *, dependencies=None):
    """wait_stream records on the correction stream and waits on the original stream."""
    pid = breakdown.derive_global_pid(row['join']['tid'])
    apis = row['join_apis']  # extract() has applied same-TID, full-range containment.
    rec, wait = join_operations(apis)
    ctx,dev,event,dst = one(sync_activities(conn,process_id,wait,allow_missing_event=True), 'ambiguous join wait')
    need(concrete_id(event), 'missing waited event identity')
    if dependencies is not None:
        dependencies.require_owner(wait)
        dependencies.require_record_owner(rec, allow_absent=not record_activities(conn, pid, rec))
    activity = dict(call=wait,context=ctx,device=dev,event=event,stream=dst)
    # The pinned forward calls lane0.wait_stream(lane1). The drain wait and
    # partial.1 independently anchor lane 1; the join wait exposes lane 0.
    src = drain_wait['stream']
    need((ctx,dev)==(drain_wait['context'],drain_wait['device']) and src!=dst and
         {k['stream'] for k in row['roles']['correction.1']}=={src} and
         {k['stream'] for k in row['roles']['correction.0']}=={dst}, 'wrong join streams')
    check_record_stream(conn,pid,rec,ctx,dev,src,'wrong join streams',wait=activity if recordings else None)
    if recordings:
        recordings.prove_source(rec, activity)
    return dict(context=ctx,device=dev,event=activity['event'],source=src,destination=dst,record=rec['corr'],wait=wait['corr'])


def check_scoped_operations(calls, scope, scope_name, reason):
    allowed = (*RECORD_OPS, 'StreamWaitEvent') if scope_name == 'join' else (*SYNC_KINDS, *MEMORY_WAITS, 'StreamWaitEvent')
    for a in calls:
        name = a['name'] or ''
        if any(word in name for word in ('Sync', 'Wait', 'Record', 'BatchMemOp')):
            need(contained(a, scope), reason + ': CUDA call crosses scope boundary')
            need(cuda_operation(name) in allowed, reason + ': unexpected ' + scope_name + ' operation')


def infer_missing_streams(conn, strategy, row, work, nested, pid, device, ctx, recordings, apis, dependencies):
    # The pinned drain waits on lane 1; the closing join records on 1 and waits on 0.
    mixed = strategy.lanes[1:3]
    mixed_streams = {k['stream'] for k in work if mixed[0][0] <= k['launch_ns'] < mixed[-1][1]}
    nccl = {k['stream'] for k in row['nccl']}
    anchors = {slot: {s for s, slots in strategy.streams.items() if slot in slots} for slot in (0, 1)}
    def anchor(slot, stream, reason):
        need(type(stream) is int and 0 <= stream < 0xffffffff and stream not in nccl and
             (anchors[slot] == {stream} or not anchors[slot] and stream in mixed_streams) and
             stream not in anchors[1-slot], reason)
        anchors[slot].add(stream)

    for i, scope_name in enumerate(('drain', 'join')):
        slot = mixed[i][3]; scope = row[scope_name]
        if scope is None:
            continue
        reason = f'ambiguous or conflicting {scope_name} stream for slot {slot}'
        need(not any(overlaps(c, scope) for c in nested), reason)
        if scope_name == 'drain':
            need(mixed[i][0] <= scope['start'] < scope['end'] <= mixed[i][1], reason)
        else:
            need(strategy.lanes[-1][1] <= scope['start'], reason)
        scoped = [a for a in apis if overlaps(a, scope)]
        check_scoped_operations(scoped, scope, scope_name, reason)
        def observed_api(*operations):
            matches = [a for a in scoped if cuda_operation(a['name']) in operations]
            need(len(matches) <= 1 and all(a['result'] == 0 for a in matches), reason)
            return matches[0] if matches else None

        # An absent wait or activity adds no anchor. Check every surviving source,
        # including the join's recording stream even if its wait has been lost.
        wait = observed_api('StreamWaitEvent')
        target = None
        if wait:
            targets = (list(sync_activities(conn, pid, wait, allow_missing_event=True))
                       if columns(conn, 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION') else [])
            dependencies.require_owner(wait, allow_missing_event=True, allow_absent=not targets, reason=reason,
                                       require_clock_alignment=False)
            if targets:
                rc, rd, event, stream = one(targets, reason)
                need((rc, rd) == (ctx, device), reason)
                anchor(slot, stream, reason)
                target = dict(call=wait, context=rc, device=rd, event=event, stream=stream)
        if scope_name == 'join':
            rec = observed_api(*RECORD_OPS)
            if rec:
                need(not wait or rec['end'] <= wait['start'], reason)
                observed = record_activities(conn, breakdown.derive_global_pid(rec['tid']), rec)
                dependencies.require_record_owner(rec, allow_absent=not observed, reason=reason)
                recorded_event = None
                if observed:
                    rc, rd, source, recorded_event = one(observed, reason)
                    need((rc, rd) == (ctx, device) and (not target or not concrete_id(target['event']) or
                         not concrete_id(recorded_event) or recorded_event == target['event']),
                         'wrong join streams or event')
                    anchor(1, source, reason)
                if wait and not target and concrete_id(recorded_event):
                    # A lost activity removes the destination evidence, but the
                    # surviving host wait still ends the record's lifetime check.
                    recordings.prove_source(rec, dict(context=rc, event=recorded_event, call=wait))
                if target:
                    if concrete_id(target['event']):
                        recordings.prove_source(rec, target)
                    elif concrete_id(recorded_event):
                        recordings.prove_source(rec, target | {'event': recorded_event})
                    else:
                        recordings.check_instance(rec, target)
    lanes = anchors[0] | anchors[1]
    need(all(len(v) == 1 for v in anchors.values()) and anchors[0].isdisjoint(anchors[1]) and
         all(type(s) is int and 0 <= s < 0xffffffff for s in lanes) and len(nccl) == 1 and all(map(concrete_id, nccl)) and lanes.isdisjoint(nccl) and
         mixed_streams <= lanes, 'conflicting drain or join stream evidence')
    for slot, (stream,) in anchors.items():
        strategy.observe_known_stream(stream, slot)


class ProcessDependencies:
    """Reconcile host calls and device waits once per export, before selecting a lane or time window."""
    def __init__(self, conn, pid):
        self.conn, self.pid = conn, pid
        self.apis = [t for t in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER') if columns(conn, t)]
        self.activities = [t for t in ACTIVITY_TABLES.values() if columns(conn, t)]
        contexts = defaultdict(set)
        if columns(conn, 'TARGET_INFO_CUDA_CONTEXT_INFO'):
            for ctx, dev in conn.execute('select contextId,deviceId from TARGET_INFO_CUDA_CONTEXT_INFO where processId=?',
                                         ((pid >> 24) & 0xffffff,)):
                contexts[ctx].add(dev)
        sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        def physical_rows(table):
            rows = defaultdict(list)
            if columns(conn, table):
                cur = conn.execute(f'select rowid,* from {table} where globalPid=?', (pid,))
                names = [c[0] for c in cur.description]
                for values in cur:
                    r = dict(zip(names, values))
                    rows[r['correlationId']].append(r)
            return rows

        raw = physical_rows(sync)
        self.record_rows = physical_rows('CUPTI_ACTIVITY_KIND_CUDA_EVENT')
        self.launches = {}
        self.record_calls = {}
        self.record_targets = {}
        self.unobserved_records = set()
        self.ambiguous_record_corrs = set()
        self.rows = []
        self.targets = {}
        self.lane_only = set()
        self.owned_targets = {}
        self.owned_lane_only = set()
        self.unobserved = set()

        def target(r):
            devices = contexts[r.get('contextId')]
            if len(devices) == 1:
                dev, = devices
                if concrete_id(dev) and r.get('deviceId', 0) in (0, dev):
                    return dict(context=r['contextId'], device=dev, stream=r.get('streamId'), event=r.get('eventId'))
            return {}

        # Inspect every alias of a correlation before allowing any API to explain
        # its device row. A helper thread can export the same collision as the issuer.
        query = ' union all '.join(
            f"select '{t}',a.rowid,a.start,a.end,a.globalTid,a.correlationId as corr,s.value,a.returnValue "
            f'from {t} a left join StringIds s on s.id=a.nameId where (a.globalTid & ?)=?' for t in self.apis)
        entries = conn.execute(query + ' order by corr', (~breakdown.GLOBAL_TID_LOCAL_MASK, pid) * len(self.apis)) if query else ()
        candidates = {}
        for corr, entries_for_corr in groupby(entries, key=lambda r: r[5]):
            calls = [dict(table=t, rowid=i, start=a, end=b, tid=tid, corr=corr, name=n, result=v)
                     for t,i,a,b,tid,_,n,v in entries_for_corr]
            records = [c for c in calls if cuda_operation(c['name']) in RECORD_OPS]
            if records:
                self.record_calls[corr] = records
            if len(calls) != 1:
                if records or corr in self.record_rows:
                    self.ambiguous_record_corrs.add(corr)
                if corr in raw or any(cuda_operation(a['name']) in (*SYNC_KINDS, *MEMORY_WAITS, 'StreamWaitEvent', 'EventQuery')
                                      for a in calls):
                    self.rows.extend(a | dict(identity_conflict=True, interval=None) for a in calls)
                continue
            call, = calls
            op = cuda_operation(call['name'])
            if known_correlation(corr) and corr not in raw and corr not in self.record_rows and self.valid_call(call):
                self.launches[corr] = call
            if op not in (*SYNC_KINDS, *MEMORY_WAITS, 'EventQuery', 'StreamWaitEvent'):
                continue
            candidates[corr] = call, op
        relevant = candidates.keys() | self.record_calls.keys() | self.record_rows.keys()
        executions = {corr for table in self.activities for corr, in conn.execute(
            f'select distinct correlationId from {table} where globalPid=?', (pid,)) if corr in relevant}
        for corr in self.record_calls.keys() | self.record_rows.keys():
            records = self.record_calls.get(corr, [])
            rows = self.record_rows.get(corr, [])
            if (not known_correlation(corr) or corr in self.ambiguous_record_corrs or corr in executions or
                    corr in raw or len(records) != 1 or not self.valid_call(records[0]) or len(rows) > 1):
                self.ambiguous_record_corrs.add(corr)
            elif not rows:
                self.unobserved_records.add(api_id(records[0]))
            elif physical := target(rows[0]):
                self.record_targets[api_id(records[0])] = physical
            else:
                self.ambiguous_record_corrs.add(corr)
        conflicts = executions | self.record_rows.keys()
        joined = set()
        for corr, (call, op) in candidates.items():
            rows = raw.get(corr, [])
            unique = known_correlation(corr) and corr not in conflicts
            physical = target(rows[0]) if unique and len(rows) == 1 else None
            if physical and self.owns_sync(call, op, rows[0]):
                self.owned_targets[api_id(call)] = physical
            elif physical and op == 'StreamWaitEvent' and self.owns_sync(call, op, rows[0], allow_missing_event=True):
                self.owned_lane_only.add(api_id(call))
            valid = physical and self.explains(call, op, rows[0])
            if valid:
                joined.add(corr)
                self.targets[api_id(call)] = physical
            elif physical and op == 'StreamWaitEvent' and self.explains(call, op, rows[0], allow_missing_event=True):
                # A unique wait with an unknown event may identify a lane, never an event source.
                self.lane_only.add(api_id(call))
            elif unique and not rows and self.valid_call(call, op):
                self.unobserved.add(api_id(call))
            if op != 'EventQuery':
                self.rows.append(call | dict(interval=sync_interval(rows[0]) if valid else None,
                                             **(physical if valid else {})))
        for corr in raw.keys() - joined:
            for r in raw[corr]:
                self.rows.append(dict(table=sync, rowid=r['rowid'], start=r.get('start'), end=r.get('end'),
                                      tid=None, corr=corr, name=None, result=None, sync_type=r.get('syncType'),
                                      interval=sync_interval(r), **target(r)))

    def launch_owner(self, pid, corr, activity):
        call = self.launches.get(corr)
        if pid == self.pid and call and compatible_launch(activity, call['name']):
            return call

    def require_record_owner(self, call, *, allow_absent=False, reason='unproven event record owner'):
        key = api_id(call)
        need(key in self.record_targets or allow_absent and key in self.unobserved_records, reason)

    def require_owner(self, call, *, allow_missing_event=False, allow_absent=False, require_clock_alignment=True,
                      reason='unproven synchronization owner'):
        key = api_id(call)
        targets, lanes = ((self.targets, self.lane_only) if require_clock_alignment else
                          (self.owned_targets, self.owned_lane_only))
        need(key in targets or allow_missing_event and key in lanes or allow_absent and key in self.unobserved, reason)

    @staticmethod
    def valid_call(call, op=None):
        return (type(call['result']) is int and call['result'] in ((0, 600) if op == 'EventQuery' else (0,)) and
                type(call['start']) is int and type(call['end']) is int and call['start'] <= call['end'])

    @staticmethod
    def owns_sync(call, op, row, *, allow_missing_event=False):
        return (ProcessDependencies.valid_call(call, op) and
                compatible_sync(op, row.get('syncType'), row.get('streamId', ABSENT_COLUMN),
                                row.get('eventId', ABSENT_COLUMN), allow_missing_event=allow_missing_event) and
                (unavailable_sync_time(row) or sync_interval(row) is not None))

    @staticmethod
    def explains(call, op, row, *, allow_missing_event=False):
        if not ProcessDependencies.owns_sync(call, op, row, allow_missing_event=allow_missing_event):
            return False
        if op == 'EventQuery':
            return plausible_query(call, row)
        interval = sync_interval(row)
        # An enqueued wait may finish after API return, but cannot execute before submission.
        return interval is None or call['start'] <= interval[0] and (op not in SYNC_KINDS or interval[1] <= call['end'])

    def cleared(self, ctx, dev, stream, before):
        # Only a completed activity submitted after a wait, or a successful
        # covering fence, can discharge an asynchronous submission.
        cleared = -1
        for kind, table in ACTIVITY_TABLES.items():
            if table in self.activities:
                for corr, start in self.conn.execute(f'select correlationId,start from {table} where globalPid=? '
                        'and contextId=? and deviceId=? and streamId=? and start<end and end<=?',
                        (self.pid,ctx,dev,stream,before)):
                    owner = self.launch_owner(self.pid, corr, kind)
                    if owner and owner['start'] <= start:
                        cleared = max(cleared, owner['start'])
        for a in self.rows:
            if (a['result'] == 0 and a['end'] <= before and (a.get('context'),a.get('device')) == (ctx,dev)
                    and a.get('event') in (None,-1,0xffffffff) and
                    (cuda_sync_kind(a['name']) == 'stream' and concrete_id(stream) and a['stream'] == stream or
                     cuda_sync_kind(a['name']) in ('device','ctx') and a['stream'] in (None,0,-1,0xffffffff))):
                cleared = max(cleared, a['start'])
        return cleared

    @staticmethod
    def on_lane(a, ctx, dev, stream):
        if concrete_id(a.get('context')) and concrete_id(a.get('device')):
            if a['context'] != ctx:
                return False
            if a['device'] != dev:
                return True  # Contradicts the measured context binding; no lane exemption.
        local = (cuda_operation(a['name']) in ('StreamWaitEvent', 'StreamSynchronize', *MEMORY_WAITS) or
                 a.get('sync_type') == 2 or a.get('sync_type') == 3 and concrete_id(a.get('event')))
        return not (local and concrete_id(stream) and concrete_id(a.get('stream')) and a['stream'] != stream)

    @staticmethod
    def pending(a, start, end, cleared, *, fence=False, exec_end=None):
        if a['tid'] is not None and cuda_sync_kind(a['name']) and a['start'] >= end:
            return False  # A later synchronous call cannot delay an earlier host submission.
        horizon = end if exec_end is None else max(end, exec_end)
        if a['interval'] is not None:
            lo, hi = a['interval']
            active = hi > cleared and (hi >= start if fence else hi > start)
            if a['tid'] is not None and cuda_operation(a['name']) in ('StreamWaitEvent', *MEMORY_WAITS):
                # An earlier submission stays ahead of the consumer in stream order,
                # even when it starts executing after the correction's host launch.
                return a['start'] < end and active and (not fence or lo < horizon)
            if lo < horizon and active:
                return True
            if a['tid'] is None:
                return False
        if a['tid'] is None:
            return True  # No issuer or timing evidence excludes this row.
        return a['start'] < end and a['end'] > (max(start, cleared) if cuda_sync_kind(a['name']) else cleared)

    def competing(self, inv, work_calls, until, ctx, dev, lane, *, exec_end=None):
        cleared = self.cleared(ctx, dev, lane, inv['start'])
        result = []
        for a in self.rows:
            if (api_id(a) in work_calls and not a.get('identity_conflict')) or not self.pending(
                    a, inv['start'], until, cleared, exec_end=exec_end):
                continue
            sync = cuda_sync_kind(a['name'])
            if sync == 'event' and a['tid'] != inv['tid'] and not a.get('identity_conflict'):
                continue
            # A context/stream identifies the fenced work, not the caller. An
            # ownerless blocking operation can still have stalled this issuer.
            unknown_host = (a['tid'] is None and not (a.get('sync_type') == 2 or
                            a.get('sync_type') == 3 and concrete_id(a.get('event'))) and
                            self.pending(a, inv['start'], until, cleared))
            if unknown_host or (sync and a['tid'] == inv['tid']) or self.on_lane(a, ctx, dev, lane):
                result.append(a)
        return sorted(result, key=lambda a: a['start'] if type(a['start']) is int else -1)

    def uncontested(self, api, proof, kernels, record, wait, error):
        ctx, dev = proof['context'], proof['device']
        event = proof['sync_kind'] == 'event'
        stream = record['stream'] if event else proof['stream'] if proof['sync_kind'] == 'stream' else None
        lo, hi = api['start'] - 2*error, api['end'] + 2*error
        owned = {(ACTIVITY_TABLES[k['activity']], k['activity_id']) for k in kernels}
        for table in self.activities:
            for rowid, rc, rd, rs, corr in self.conn.execute(
                    f'select rowid,contextId,deviceId,streamId,correlationId from {table} '
                    'where globalPid=? and start<=? and end>=?', (self.pid,hi,lo)):
                if (table,rowid) in owned or any(concrete_id(v) and v != expected for v,expected in
                        ((rc,ctx), (rd,dev), (rs,stream)) if expected is not None):
                    continue
                # An event fence covers the source stream only up to the proven recording.
                if event:
                    kind = next(k for k, t in ACTIVITY_TABLES.items() if t == table)
                    owner = self.launch_owner(self.pid, corr, kind)
                    if owner and owner['start'] >= record['call']['end']:
                        continue
                return False
        cleared = {}
        for a in self.rows:
            if (api_id(a) in (api_id(api), api_id(wait['call'])) and not a.get('identity_conflict')) or not self.on_lane(a, ctx, dev, stream):
                continue
            if event and a['tid'] is not None and a['start'] >= record['call']['end']:
                continue
            if not self.pending(a, lo, hi+1, -1, fence=True):
                continue
            lane = a.get('stream') if concrete_id(a.get('stream')) else stream
            if lane not in cleared:
                cleared[lane] = self.cleared(ctx, dev, lane, lo)
            if self.pending(a, lo, hi+1, cleared[lane], fence=True):
                return False
        return True


def extract(conn, sample, trial, rank, inv, marks, commands, settings, clock, orphans, recordings, *, modern=False, dependencies=None, clock_error_ns=0):
    f = inv['fields']
    children = [r for r in marks if r is not inv and contained(r,inv)]
    by = defaultdict(list)
    for r in children:
        by[r['fields']['event']].append(r)
    # Schedule and signalling are integrity claims, not optional profiler observables.
    events = ['post','group_end','drain','join'] + ['lane']*len(ROLES)
    if not modern:
        events.append('clock')
    if trial['condition'] != 'undisturbed':
        events.append('signal')
    if trial['condition'] == 'late-peer' and rank == trial['peer']:
        events += ['await_signal','delay']
    actual = [r['fields']['event'] for r in children if not modern or r['fields']['event'] != 'clock']
    if modern:
        events = [e for e in events if e not in ('drain','join') or by[e]]
    require(sorted(actual) == sorted(events), f"rank {rank} slot {trial['slot']}: wrong condition or missing scopes {actual}")
    post,group,drain,join = (next(iter(by[k]), None) for k in ('post','group_end','drain','join'))
    peer = trial['peer'] if rank == trial['receiver'] else trial['receiver']
    require(post['fields']['peer'] == str(peer) and post['fields']['block'] == str(trial['block']) and contained(group,post)
            and (not drain or drain['fields']['block'] == str(trial['block']) and post['end'] < drain['start'])
            and (not join or (drain or post)['end'] < join['start']), 'wrong peer/round/group end')
    if by['signal']:
        require(by['signal'][0]['end'] <= post['start'], 'signal after post')
    if by['delay']:
        require(by['signal'][0]['end'] <= by['await_signal'][0]['start'] < by['await_signal'][0]['end'] <=
                by['delay'][0]['start'] < by['delay'][0]['end'] <= post['start'], 'delay outside peer gate')
    local_clock = by['clock'][0] if len(by['clock']) == 1 else None
    row = dict(slot=trial['slot'],rank=rank,uid=f['uid'],clock=clock,clock_range=local_clock,post=post,
               group_end=group,drain=drain,join=join,signals={k:by[k] for k in ('signal','delay','await_signal')})
    if modern:
        row['invocation'] = dict(start=inv['start'], end=inv['end'], tid=inv['tid'],
                                 run=f['run'], trial=f['trial'], settings_sha256=f['settings'])
    try:
        need(not orphans, orphans)
        need(sample is not None and sample['global_tid']==inv['tid'] and sample['end_ns']==inv['end'],
             'missing or ambiguous invocation launch sample')
        # profile() has verified the entered forward command enclosing the invocation.
        # A different command entered inside it owns its own API calls. Never drop
        # a competing owner where it could change the Work or join evidence.
        nested = [c for c in commands if overlaps(c,inv) and not contained(inv,c)]
        need(all(contained(c,inv) for c in nested), 'entered command crosses invocation boundary')
        for c in nested:
            for scope in ((group,) if modern else (group,drain,join)):
                need(not overlaps(c,scope), 'foreign command overlaps '+scope['fields']['event'].replace('_','-'))
        # Keep even a nested command's waits in the dependency check below.
        apis = calls(conn,inv)
        row['wait_apis'] = [a for a in apis if drain and contained(a,drain)]
        row['join_apis'] = [a for a in apis if join and contained(a,join)]
        identities = {}
        for a in apis:
            check_api_identity(identities, a)
        strategy = CausalPairInvocation('forward', [r for r in children if r['fields']['event'] in ('post','lane','drain')],
                                        f['uid'], allow_missing_forward_drain=modern)
        kernels, work = [], []
        concurrent_streams = set()
        for a in sample['activities']:
            # analyze() samples API starts process-wide. Its op/UID describe the
            # selected phase (e.g. nccl:coalesced has no UID), not the entered CMD.
            if a['launch_tid'] != inv['tid']:
                if group['start'] <= a['launch_ns'] < group['end']:
                    table = ACTIVITY_TABLES[a['activity']]
                    concurrent_streams.add(conn.execute(f'select deviceId,contextId,streamId from {table} where rowid=?',
                                                        (a['activity_id'],)).fetchone())
                continue
            api = one((k for k in apis if k['corr']==a['correlation_id'] and k['start']==a['launch_ns']), 'missing CUDA API')
            need(contained(api,inv), 'CUDA launch crosses invocation boundary')
            owners = [c for c in nested if overlaps(api,c)]
            need(all(contained(api,c) for c in owners), 'CUDA launch crosses entered command boundary')
            if owners:
                continue
            k = {key:a[key] for key in ('activity','activity_id','stream','launch_tid','correlation_id','launch_ns','start_ns','end_ns')}
            k.update(api_name=api['name'],api_end=api['end'])
            need(compatible_launch(a['activity'], api['name']), 'device activity contradicts launch API')
            need(api['result']==0 and k['start_ns'] < k['end_ns'] and (modern or k['launch_ns'] <= k['start_ns']), 'ambiguous launch/device correlation')
            table = ACTIVITY_TABLES[a['activity']]
            k['device'],k['context'] = conn.execute(f'select deviceId,contextId from {table} where rowid=?',
                                                     (a['activity_id'],)).fetchone()
            if a['activity']=='kernel':
                k['kernel'], = conn.execute('select s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName '
                                            'where k.rowid=?',(a['activity_id'],)).fetchone()
            if contained(api,group):
                need(a['activity']=='kernel','ambiguous group-end device activity')
                need('nccl' in k['kernel'].lower(),'unidentified group-end kernel')
                kernels.append(k)
            else:
                strategy.observe_stream(k)
                work.append(k)
        row['nccl'] = kernels
        need(kernels, 'unobserved group-end NCCL kernel')
        need(concurrent_streams.isdisjoint((k['device'],k['context'],k['stream']) for k in kernels),
             'another thread issued activity on the group-end stream during group-end')
        if modern:
            device = kernels[0]['device']; ctx = kernels[0]['context']
            need(all((k['device'],k['context']) == (device,ctx) for k in kernels+work) and
                 context_device(conn, settings['pid'], ctx) == device, 'ambiguous CUDA context')
            infer_missing_streams(conn, strategy, row, work, nested, settings['pid'], device, ctx, recordings, apis, dependencies)
        roles = {r:[] for r in ROLES}
        for k in work:
            role = strategy.role(k)
            if role in roles:
                roles[role].append(k)
        for items in roles.values():
            items.sort(key=lambda k:k['launch_ns'])
        row['roles'] = roles
        if modern:
            lanes = [{k['stream'] for r in ROLES if r.endswith(str(i)) for k in roles[r]} for i in (0,1)]
            need(all(len(lane)==1 for lane in lanes) and lanes[0] != lanes[1] and
                 all(k['stream'] not in lanes[0]|lanes[1] for k in kernels), 'ambiguous stream assignment')
            row['device_ownership_proven'] = True
            if any(k['start_ns'] < k['launch_ns'] for k in kernels+work):
                # Include setup/finish activities even though they are not retained as lane roles.
                row['calibration_refusal'] = LAUNCH_ORDER_ERROR
                raise Missing(row['calibration_refusal'])
        need(all(roles.values()), 'incomplete role activity')
        if modern:
            need(drain is not None and join is not None, 'missing drain or join scope')
            for scope in (drain,join):
                need(not any(overlaps(c,scope) for c in nested), 'foreign command overlaps '+scope['fields']['event'])
        need(min(r['launch_ns'] for r in roles['partial.0']) >= post['end'] and
             max(r['api_end'] for r in roles['partial.0']) <= drain['start'] and
             min(r['launch_ns'] for r in roles['partial.1']) >= drain['end'] and
             all(max(k['api_end'] for k in roles[a]) <= min(k['launch_ns'] for k in roles[b]) for a,b in zip(ROLES,ROLES[1:]))
             and max(k['api_end'] for k in roles['correction.1']) <= join['start'], 'stall elsewhere: unexpected host issue order')
        streams = {k['stream'] for k in kernels + [x for r in roles.values() for x in r]}
        pid = settings['pid']
        ctx = kernels[0]['context']
        need(columns(conn,'TARGET_INFO_CUDA_STREAM'), 'missing stream priorities')
        priorities = {str(s):one({p for (p,) in conn.execute('select priority from TARGET_INFO_CUDA_STREAM '
            'where processId=? and contextId=? and streamId=?',(pid,ctx,s))},'unknown stream priority') for s in streams}
        row['priorities'] = priorities
        row['completion'] = event_chain(conn,group,drain,kernels,apis,roles['partial.1'],settings['blocking_wait'],pid,recordings,
                                        dependencies=dependencies, clock_error_ns=clock_error_ns)
        check_wait_use(row['completion']['wait'], roles['partial.1'])
        rec = row['completion']['record']
        need(all((k['device'],k['context'])==(rec['device'],rec['context']) for k in kernels+work), 'ambiguous CUDA context')
        if modern:
            work_calls = validate_completion(conn, row['completion'], apis, drain, pid, recordings, dependencies)
        if modern:
            for a in row['wait_apis']:
                if cuda_operation(a['name']) in (*MEMORY_WAITS, 'StreamWaitEvent'):
                    a.update(dependencies.targets.get(api_id(a), {}))
        row['join_event'] = join_event(conn,row,row['completion']['wait'],pid,recordings if modern else None, dependencies=dependencies)
        # Any additional wait on the local lane must be explained before calling correction.0 runnable.
        end = roles['correction.0'][0]['launch_ns']
        if modern:
            exec_end = max(end, *(k['end_ns'] for k in roles['partial.0'] + roles['correction.0']))
            row['other_dependencies'] = dependencies.competing(inv, work_calls, end, ctx, device,
                                                              roles['partial.0'][0]['stream'], exec_end=exec_end)
        else:
            row['other_dependencies'] = [a for a in apis if post['end'] <= a['start'] < end and not contained(a,drain)
                                         and cuda_operation(a['name']) in (*SYNC_KINDS, 'StreamWaitEvent', *MEMORY_WAITS)]
    except (Missing,ValueError,sqlite3.OperationalError) as e:
        row['unresolved'] = str(e)
    return row


def profile(path, plan, rank, native):
    purpose = plan['purpose']
    verify_design(plan, allow_calibration=purpose == CALIBRATION_PURPOSE)
    settings = native['settings']
    trials = {t['slot']:t for t in rank_trials(plan,rank)}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as conn:
        scopes = list(ranges(conn, purpose))
        marks = [r for name,r in scopes if name==purpose]
        calibration = [r for r in marks if r['fields']['event']=='calibration']
        marks = [r for r in marks if r['fields']['event']!='calibration']
        commands = [r for name,r in scopes if name=='cmd_trace']
        invs = [r for r in marks if r['fields']['event']=='invocation']
        require(len(invs)==len(trials) and {int(r['fields']['slot']) for r in invs}==trials.keys(), 'missing/extra trial identity')
        if plan.get('rule'):
            # A missing, malformed or foreign issuer clock cannot invalidate device ownership.
            marks = [r for r in marks if r['fields']['event'] != 'clock' or
                     (type(r['start']) is int and type(r['end']) is int and sum(contained(r,i) for i in invs) == 1)]
        require(all(sum(contained(r,i) for i in invs)==1 for r in marks), 'unowned or overlapping diagnostic scope')
        dependencies = ProcessDependencies(conn, breakdown.derive_global_pid(invs[0]['tid'])) if plan.get('rule') else None
        recordings = EventRecordings(conn, breakdown.derive_global_pid(invs[0]['tid']), dependencies=dependencies)
        output = []
        problem = None
        orphans = []
        try:
            report = analyze(conn,purpose+'|event=invocation', launch_owner=dependencies.launch_owner if dependencies else None)
            samples = {s['start_ns']:s for s in report['steps']}
            if report['orphan_correlations'] and plan.get('rule'):
                lost = set(report['orphan_correlations'])
                for table in dependencies.activities:
                    orphans.extend((dev, ctx, a, b) for corr, dev, ctx, a, b in conn.execute(
                        f'select correlationId,deviceId,contextId,start,end from {table} where globalPid=?',
                        (dependencies.pid,)) if corr in lost)
            elif report['orphan_correlations']:
                # An orphan wholly before the first designated invocation cannot implement its work.
                pid = breakdown.derive_global_pid(invs[0]['tid'])
                cutoff = min(i['start'] for i in invs)
                lost = set(report['orphan_correlations'])
                if any(c in lost for table in ACTIVITY_TABLES.values() if columns(conn,table)
                       for c, in conn.execute(f'select correlationId from {table} where globalPid=? and end>=?',(pid,cutoff))):
                    problem = 'unattributed device activity'
        except (ValueError, sqlite3.OperationalError) as error:
            problem = f'unresolved Nsight correlations: {error}'
            samples = {}
        if columns(conn,'DIAGNOSTIC_EVENT') and conn.execute(
                "select 1 from DIAGNOSTIC_EVENT where (lower(text) like '%events were lost%' or lower(text) like '%records dropped%') "
                "and (globalPid=? or globalPid is null) limit 1",(breakdown.derive_global_pid(invs[0]['tid']),)).fetchone():
            problem = 'profiler reports lost activity'
        for inv in invs:
            f = inv['fields']; t = trials[int(f['slot'])]
            require(f['trial']==seal(t) and f['rank']==str(rank) and f['run']==plan['run'] and
                    f['settings']==seal(settings) and f['sample']==str(t['step']), 'wrong condition, rank, run or settings')
            require(any(name=='dense_native_sample' and r['fields']=={'rank':str(rank),'sample':str(t['step'])}
                        and contained(inv,r) for name,r in scopes), 'wrong native step')
            parents = [c for c in commands if contained(inv,c)]
            owners = [c for c in parents if all(contained(c,p) for p in parents)]
            require(len(owners)==1 and all(owners[0]['fields'].get(k)==v for k,v in
                    dict(cmd_uid=f['uid'],op='forward_step',rank=str(rank),stage=str(t['stage']),iter=str(t['step'])).items()),
                    'wrong or ambiguous native parent')
            if plan.get('rule'):
                clocks = native.get('clock')
                clock = clocks.get(f['slot']) if isinstance(clocks, dict) else None
            else:
                clock = native['clock'][f['slot']]
            row = extract(conn,samples.get(inv['start']),t,rank,inv,marks,commands,settings,clock,
                          problem,recordings,modern=bool(plan.get('rule')), dependencies=dependencies,
                          clock_error_ns=plan['spec']['clock_error_ns'])
            output.append(row)
            if plan.get('rule') and row.get('device_ownership_proven'):
                try:
                    row['calibration'] = clock_evidence(conn, calibration, native, plan, rank, t['step'], inv, row,
                                                        dependencies=dependencies)
                except (Missing, KeyError, ValueError, sqlite3.OperationalError) as exc:
                    row['calibration_refusal'] = str(exc)
                    row.setdefault('unresolved','clock calibration: '+str(exc))
            if orphans and unexcluded_orphan(row, orphans):
                # Revoking device ownership takes precedence over any host or clock issue.
                # If extraction already failed ownership, retain its more specific reason.
                if row.get('device_ownership_proven') or 'unresolved' not in row:
                    row['unresolved'] = 'unattributed device activity'
                for key in ('device_ownership_proven', 'device_calibration', 'calibration'):
                    row.pop(key, None)
        return output


def gpu_clock_marker(conn, scope, process_id, *, marker_name=None, dependencies=None):
    """Prove completion on the marker stream, or in the process's sole CUDA context."""
    apis = [a for a in calls(conn,scope) if contained(a,scope)]
    identities = {}
    for a in apis:
        check_api_identity(identities, a)
    launch = one((a for a in apis if cuda_operation(a['name']) in ('LaunchKernel', 'LaunchKernelEx', 'LaunchKernelExC')), 'missing or ambiguous GPU clock launch')
    sync = one((a for a in apis if cuda_sync_kind(a['name']) in ('device', 'stream')),
               'missing calibration completion')
    pid = breakdown.derive_global_pid(launch['tid'])
    need(process_id == (pid >> 24) & 0xffffff and launch['result'] == sync['result'] == 0 and
         launch['end'] <= sync['start'], 'failed or unordered calibration API')
    device, ctx, stream, a, b, kernel = one(conn.execute(
        'select k.deviceId,k.contextId,k.streamId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k '
        'join StringIds s on k.shortName=s.id where k.globalPid=? and k.correlationId=?',
        (pid, launch['corr'])), 'dropped calibration kernel')
    need(a < b, 'unresolved GPU marker timestamps')
    need(kernel == marker_name if marker_name else kernel in ('spin_kernel','sleep_kernel'),
         'unidentified calibration kernel')
    need(context_device(conn,process_id,ctx) == device, 'foreign calibration device or context')
    table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    cols = columns(conn,table)
    rows = list(sync_activities(conn,process_id,sync)) if cols else []
    if dependencies is None:
        dependencies = ProcessDependencies(conn, pid)
    dependencies.require_owner(sync, allow_absent=not rows, require_clock_alignment=False)
    stream_fence = cuda_sync_kind(sync['name']) == 'stream'
    if stream_fence:
        need(stream not in (None,0xffffffff) and rows == [(ctx,device,0xffffffff,stream)],
             'unproven calibration stream fence')
    elif rows:
        need(len(rows)==1 and rows[0][:2]==(ctx,device) and rows[0][2] in (None,0xffffffff)
             and rows[0][3] in (None,0,0xffffffff), 'contradictory calibration device fence')
    else:
        contexts = set(conn.execute('select distinct contextId,deviceId from TARGET_INFO_CUDA_CONTEXT_INFO '
                                    'where processId=?',(process_id,)))
        need(contexts == {(ctx,device)}, 'ambiguous current calibration context')
    return dict(gpu_ns=[a,b], api_bracket_ns=[launch['start'],sync['end']], kernel=kernel, corr=launch['corr'], launch=launch, fence=sync,
                device=device, context=ctx, stream=stream)


def check_marker_alignment(marker):
    a,b = marker['api_bracket_ns']; x,y = marker['gpu_ns']
    require(a <= x < y <= b, 'calibration GPU clock contradicts causal bracket')


def check_workload_alignment(row):
    if 'calibration_refusal' in row:
        raise Missing(row['calibration_refusal'])
    # The clock can also be evaluated on partial evidence with just Work bounds.
    if 'wait' in row.get('completion', {}):
        check_wait_use(row['completion']['wait'], row['roles']['partial.1'])
    need(all(k['launch_ns'] <= k['start_ns'] for k in [*row['nccl'], *(k for ks in row['roles'].values() for k in ks)]),
         LAUNCH_ORDER_ERROR)


def aligned_gpu_marker(conn, scope, process_id):
    dependencies = ProcessDependencies(conn, breakdown.derive_global_pid(scope['tid']))
    marker = gpu_clock_marker(conn, scope, process_id, dependencies=dependencies)
    dependencies.require_owner(marker['fence'], allow_absent=cuda_sync_kind(marker['fence']['name']) == 'device')
    check_marker_alignment(marker)
    return marker


def device_probes(markers):
    count = sum(k.startswith('held') for k in markers)
    names = [f'{k}{i}' for i in range(count) for k in ('train','held')] + [f'train{count}']
    require(count >= 2 and set(markers) == set(names), 'incomplete device calibration markers')
    return [markers[k] for k in names]


def unexcluded_orphan(row, orphans):
    work = row.get('nccl')
    target = (work[0]['device'], work[0]['context']) if work else (None, None)
    # Only device_error's completed certificate can locate this invocation on the GPU clock.
    first_marker = None
    if 'device_calibration' in row:
        probes = device_probes(row['device_calibration']['markers'])
        first_marker = probes[0]['gpu_ns'][0]
    for dev, ctx, a, b in orphans:
        if any(concrete_id(x) and concrete_id(y) and x != y for x,y in zip((dev, ctx), target)):
            continue
        if first_marker is not None and type(a) is int and type(b) is int and a < b <= first_marker:
            continue
        return True
    return False


def device_error(row, markers, *, pid=None):
    """Recheck the device-only certificate using the intervals it is being applied to."""
    probes = device_probes(markers)
    require(all(type(m['launch'].get('tid')) is int and m['launch']['tid'] > 0 for m in probes),
            'invalid device probe launch TID')
    work = row['nccl'] + [k for ks in row['roles'].values() for k in ks]
    probe_pid = (probes[0]['launch']['tid'] >> 24) & 0xffffff
    issuer = row.get('invocation')
    require((pid is None or probe_pid == pid) and (issuer is None or
            type(issuer.get('tid')) is int and ((issuer['tid'] >> 24) & 0xffffff) == probe_pid) and
            (issuer is not None or all(((k['launch_tid'] >> 24) & 0xffffff) == probe_pid
                                       for k in work if 'launch_tid' in k)),
            'foreign device probe process')
    require(len({(k['device'],k['context']) for k in work + probes}) == 1, 'foreign device calibration context')
    streams = {m['stream'] for m in probes}
    require(len(streams)==1 and streams.isdisjoint(k['stream'] for k in work), 'calibration fences a measured lane')
    widths = []; last = None
    for m in probes:
        x,y = m['gpu_ns']; a,b = m['api_bracket_ns']; launch, fence = m['launch'], m['fence']
        require(m['kernel'] in ('spin_kernel','sleep_kernel') and cuda_sync_kind(fence['name']) == 'stream' and
                cuda_operation(launch['name']) in ('LaunchKernel', 'LaunchKernelEx', 'LaunchKernelExC') and launch['corr'] == m['corr'] and launch['tid'] == fence['tid'] and
                launch['result'] == fence['result'] == 0 and
                a == launch['start'] <= launch['end'] <= fence['start'] <= fence['end'] == b and
                type(x) is int and type(y) is int and x < y and (last is None or last <= x), 'invalid device calibration marker')
        widths.append(y-x); last = y
    require(len({m[k]['corr'] for m in probes for k in ('launch','fence')}) == 2*len(probes) and
            len({m['launch']['tid'] for m in probes}) == 1 and
            all(probes[0]['gpu_ns'][1] <= k['start_ns'] < k['end_ns'] <= probes[-1]['gpu_ns'][0] for k in work),
            'device activity outside owned calibration markers')
    return max(widths) + 1  # Full observed marker extent plus integer export rounding.


def clock_evidence(conn, scopes, native, plan, rank, step, inv, row, *, dependencies=None):
    """Bind RAW observations to their ranges and synchronized markers on this device."""
    if 'slot' in inv.get('fields', {}):
        slot = inv['fields']['slot']
        selected = [r for r in scopes if r['fields'].get('slot') == slot]
        gpu_scopes = [r for r in selected if not r['fields']['name'].startswith('anchor')]
        tids = {r['tid'] for r in gpu_scopes}
        need(len(tids)==1, 'ambiguous calibration thread')
        if dependencies is None:
            dependencies = ProcessDependencies(conn, breakdown.derive_global_pid(inv['tid']))
        markers = {}
        for r in gpu_scopes:
            name = r['fields']['name']
            need((r['fields']['run'],r['fields']['rank']) == (plan['run'],str(rank)) and name not in markers,
                 'foreign or duplicate calibration marker')
            markers[name] = gpu_clock_marker(conn,r,native['settings']['pid'], dependencies=dependencies)
        # Commit this proof before touching RAW. A malformed host clock cannot change GPU intersections.
        row['device_calibration'] = dict(markers=markers, same_device_error_ns=device_error(row,markers,pid=native['settings']['pid']))
        block = calibration_block(native, slot)
        names = [r['fields']['name'] for r in selected]
        count = sum(n.startswith('held') for n in names)
        expected = [f'{k}{i}' for i in range(count) for k in ('anchor','train','held')] + [f'train{count}',f'anchor{count}']
        need(names == expected and set(block) == set(expected) and
             all((r['fields']['run'],r['fields']['rank']) == (plan['run'],str(rank)) and r['tid'] in tids for r in selected) and
             all(a['end']<=b['start'] for a,b in zip(selected,selected[1:])), 'missing or unordered local calibration')
        anchors = [[r['start'],r['end'],block[n]] for r,n in zip(selected,names) if n.startswith('anchor')]
        markers = {n: m | dict(raw_ns=block[n]) for n,m in markers.items()}
        stamps = trial_stamps(inv, row, sampler_tid=next(iter(tids)))
        evidence = dict(anchors=anchors,markers=markers,raw_resolution_ns=native['raw_resolution_ns'],
                        span_ns=[stamps[0],stamps[-1]],endpoint_ns=stamps)
        bounds = measured_bounds(evidence, issuer=row)
        check_workload_alignment(row)
        for m in markers.values():
            dependencies.require_owner(m['fence'], allow_absent=cuda_sync_kind(m['fence']['name']) == 'device',
                                       require_clock_alignment=True)
        return evidence | bounds
    block = calibration_block(native, str(step))
    resolution = native['raw_resolution_ns']
    ranges_by_name = defaultdict(list)
    for r in scopes:
        f = r['fields']
        if f['step'] == str(step):
            need((f['rank'], f['run'], r['tid']) == (str(rank), plan['run'], inv['tid']),
                 'foreign clock calibration')
            ranges_by_name[f['name']].append(r)
    names = ('before', 'train0', 'pre', 'post', 'held', 'train1', 'after')
    need(set(ranges_by_name) == set(block) == set(names), 'missing calibration marker')
    marks = {k: one(ranges_by_name[k], 'duplicate calibration marker') for k in names}
    need(all(marks[x]['end'] <= marks[y]['start'] for x,y in zip(names,names[1:])) and
         marks['pre']['end'] <= inv['start'] < inv['end'] <= marks['post']['start'], 'unordered calibration')
    local = row['clock_range']
    anchors = [[marks[n]['start'], marks[n]['end'], block[n]] for n in ('before','pre','post','after')]
    anchors.insert(2, [local['start'], local['end'], row['clock']])
    markers = {}
    for name in ('train0','held','train1'):
        scope = marks[name]
        marker = aligned_gpu_marker(conn, scope, native['settings']['pid'])
        need((marker['device'], marker['context']) == (row['nccl'][0]['device'], row['nccl'][0]['context']),
             'foreign calibration device or context')
        markers[name] = marker | dict(raw_ns=block[name])
    # Bound every endpoint used by the comparisons, including outliving device work.
    stamps = {inv['start'], inv['end'], *(x for r in [*row['nccl'], *(k for v in row['roles'].values() for k in v)]
                                         for x in (r['start_ns'], r['end_ns']))}
    if 'completion' in row:
        stamps.update(row['completion'][k] for k in ('lower','upper'))
    evidence = dict(anchors=anchors, markers=markers, raw_resolution_ns=resolution, span_ns=[min(stamps),max(stamps)])
    return evidence | measured_bounds(evidence)


def calibration_block(native, slot):
    cal = native.get('calibration')
    need(isinstance(cal, dict) and isinstance(cal.get(slot), dict), 'missing or malformed local calibration')
    need(type(native.get('raw_resolution_ns')) is int, 'missing or invalid raw clock resolution')
    return cal[slot]


def trial_stamps(inv, row, *, sampler_tid=None):
    keys = ('start', 'end', 'tid')
    require(isinstance(inv, dict) and all(type(inv.get(k)) is int for k in keys) and inv['tid'] > 0
            and inv['start'] < inv['end'], 'invalid invocation range or issuing thread')
    post = row.get('post')
    require(isinstance(post, dict) and all(type(post.get(k)) is int for k in keys) and post['tid'] == inv['tid'],
            'invalid issuing-thread post')
    local = row.get('clock_range')
    require(isinstance(local, dict) and all(type(local.get(k)) is int for k in keys) and local['tid'] == inv['tid'] and
            local.get('fields') == {'event': 'clock'} and inv['start'] <= local['start'] < local['end'] <= inv['end'],
            'missing or invalid issuing-thread clock range')
    require(local['end'] <= post['start'], 'issuing-thread clock must precede post')
    require(isinstance(row.get('signals'), dict) and all(isinstance(ranges, list) and all(
            isinstance(s, dict) and all(type(s.get(k)) is int for k in ('start', 'end')) and
            local['end'] <= s['start'] <= s['end'] <= inv['end'] and s.get('tid', inv['tid']) == inv['tid']
            for s in ranges) for ranges in row['signals'].values()), 'invalid signal range or clock order')
    if sampler_tid is not None:
        require(type(sampler_tid) is int and sampler_tid > 0 and sampler_tid != local['tid'] and
                breakdown.derive_global_pid(sampler_tid) == breakdown.derive_global_pid(local['tid']),
                'calibration must have its own issuing thread in trial process')
    stamps = {inv['start'],inv['end']}
    require(row.get('drain') is not None and row.get('join') is not None, 'missing drain or join scope')
    for v in (local,row['post'],row['drain'],row['join'],
              *(s for ranges in row['signals'].values() for s in ranges), *row['wait_apis']):
        stamps.update((v['start'],v['end']))
    for k in [*row['nccl'],*(k for ks in row['roles'].values() for k in ks)]:
        stamps.update(k[name] for name in ('launch_ns','api_end','start_ns','end_ns'))
    if 'completion' in row:
        stamps.update(row['completion'][k] for k in ('lower','upper'))
    return sorted(stamps)


def retained_host_chain(row, *, blocking=False):
    """Check the scoped API evidence that survives serialization of a modern row."""
    check_workload_alignment(row)
    inv, post, group, drain, join = (row[k] for k in ('invocation', 'post', 'group_end', 'drain', 'join'))
    need(contained(post, inv) and contained(group, post) and contained(drain, inv) and contained(join, inv) and
         post['end'] < drain['start'] and drain['end'] < join['start'], 'unordered host scopes')
    completion = row['completion']
    need(isinstance(completion, dict) and all(type(completion.get(key)) is int for key in ('lower', 'upper')) and
         completion['lower'] <= completion['upper'], 'ambiguous completion: invalid or reversed Work bounds')
    record, wait = completion['record'], completion['wait']
    rec = work_record([record['call']], group, row['nccl'])
    lo, hi = completion['lower'], completion['upper']
    lower, upper = work_window(rec, row['nccl'], row['roles']['partial.1'])
    need(lower <= lo and hi <= upper, 'Work bounds outside retained anchors')
    successor = completion.get('successor')
    if successor is not None:
        a, b, tid = successor['api']
        kind = next((k for k, t in ACTIVITY_TABLES.items() if t == successor['table']), None)
        need(compatible_launch(kind, successor.get('api_name')) and type(successor.get('api_result')) is int and
             successor['api_result'] == 0 and known_correlation(successor['corr']) and
             successor['stream'] == record['stream'] and type(tid) is int and
             breakdown.derive_global_pid(tid) == breakdown.derive_global_pid(rec['tid']) and
             all(type(t) is int for t in (a, b, successor['start'], successor['end'])) and
             rec['end'] < a <= b and a <= successor['start'] < successor['end'] and
             lower <= successor['start'] < upper, 'invalid retained Work successor')
        upper = successor['start']
    for key, scope, name in (('wait_apis', drain, 'drain'), ('join_apis', join, 'join')):
        need(all(contained(a, scope) for a in row[key]), 'API outside retained scope')
        check_scoped_operations(row[key], scope, name, 'retained API')
    need(all(a.get('table') in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER') and
             type(a.get('rowid')) is int for a in row['wait_apis']), 'invalid retained drain API identity')
    work_id = api_id(wait['call'])
    call = successful_operation((a for a in row['wait_apis'] if api_id(a) == work_id), ('StreamWaitEvent',),
                                'missing or ambiguous retained Work wait')
    need(len({api_id(a) for a in row['wait_apis']}) == len(row['wait_apis']), 'duplicate retained drain API')
    need(call == wait['call'] and rec['end'] <= call['start'] and concrete_id(wait['event']) and
         all(k not in call or concrete_id(call[k]) and call[k] == wait[k] for k in ('event', 'context', 'device', 'stream')) and
         record.get('event', wait['event']) == wait['event'], 'inconsistent Work record or drain wait')
    jr, jw = join_operations(row['join_apis'])
    target = row['join_event']
    need((jr['corr'], jw['corr']) == (target['record'], target['wait']) and concrete_id(target['event']),
         'join reference differs from scoped API')
    chain = [rec, call, jr, jw]
    need(all(a['table'] in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER') and
             type(a['rowid']) is int and known_correlation(a['corr']) for a in chain) and
         len({api_id(a) for a in chain}) == len({a['corr'] for a in chain}) == len(chain),
         'ambiguous retained CUDA API identity')
    deps = row['other_dependencies']
    need(isinstance(deps, list) and all(isinstance(d, dict) and type(d.get('rowid')) is int and
         d.get('table') in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER',
                            'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION') for d in deps), 'invalid dependency inventory')
    inventory = {api_id(d) for d in deps}
    tight = set()
    for a in row['wait_apis']:
        op = cuda_operation(a['name'])
        if op not in (*SYNC_KINDS, *MEMORY_WAITS, 'StreamWaitEvent') or api_id(a) == work_id:
            continue
        if op in SYNC_KINDS and a['result'] == 0 and sync_matches_work(a, record, wait):
            need(hi <= a['end'], 'Work upper bound follows its synchronization')
            upper = min(upper, a['end'])
            if work_synchronizes(a, row):
                if hi == a['end']:
                    tight.add(a['corr'])
                continue
        if op in (*MEMORY_WAITS, 'StreamWaitEvent') and not ProcessDependencies.on_lane(
                a, record['context'], record['device'], row['roles']['partial.0'][0]['stream']):
            continue
        need(api_id(a) in inventory, 'retained drain dependency missing from inventory')
    if 'upper_sync_corr' in completion:
        need(completion['upper_sync_corr'] in tight, 'Work upper bound has no matching synchronization')
    if completion['poll'] is not None:
        polls = [a for a in row['wait_apis'] if cuda_operation(a['name']) == 'EventQuery' and a['start'] >= call['end']]
        need(blocking is True and len(polls) >= 2 and all(a['result'] == 600 for a in polls[:-1]) and polls[-1]['result'] == 0 and
             all(a['end'] <= b['start'] for a,b in zip(polls, polls[1:])) and
             completion['poll'] == [polls[0], polls[-1]] and lo >= polls[-2]['start'] and hi <= polls[-1]['end'], 'inconsistent Work poll evidence')
        lower = max(lower, polls[-2]['start'])
        upper = min(upper, polls[-1]['end'])
    need((lo, hi) == (lower, upper), 'Work bounds differ from retained anchors')


def checked_mixed_row(row, *, blocking=False):
    """A failed trial-clock proof withholds mixed decisions; keep independent GPU evidence."""
    if 'calibration' not in row:
        return row
    try:
        c, device = row['calibration'], row.get('device_calibration')
        require(isinstance(c, dict) and isinstance(c.get('markers'), dict) and c['markers'] and
                all(isinstance(m, dict) for m in c['markers'].values()) and isinstance(c.get('anchors'), list),
                'missing or malformed mixed certificate')
        require(isinstance(device, dict) and isinstance(device.get('markers'), dict), 'missing device probes')
        probes = {n: {k:v for k,v in m.items() if k != 'raw_ns'} for n,m in c['markers'].items()}
        require(probes == device['markers'] and device_error(row, probes) == device['same_device_error_ns']
                == c['same_device_error_ns'], 'mixed calibration uses different device probes')
        sampler_tid = next(iter(probes.values()))['launch']['tid']
        times = trial_stamps(row['invocation'], row, sampler_tid=sampler_tid)
        require(c.get('endpoint_ns') == times and c['span_ns'] == [times[0],times[-1]],
                'mixed calibration does not cover this trial’s endpoints')
        require(all(c.get(k) == v for k,v in measured_bounds(c, issuer=row).items()), 'changed measured clock bounds')
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        return row | {'unresolved': 'mixed clock calibration: ' + str(exc)}
    if 'unresolved' not in row:
        try:
            retained_host_chain(row, blocking=blocking)
        except (Missing, AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
            return row | {'unresolved': 'retained host chain: ' + str(exc)}
    return row


def raw_clock(evidence, issuer=None):
    """RAW map plus the common translation allowed by the issuer's independent sample."""
    from cp_p2p_protocol import ClockMap
    clock = ClockMap(evidence['anchors'], evidence['raw_resolution_ns'])
    origin_shift = (0, 0)
    if 'endpoint_ns' in evidence and issuer is not None:
        # host() already includes RAW resolution and the drift from every sampler anchor.
        bracket, raw = issuer['clock_range'], issuer.get('clock')
        h_lo, h_hi = clock.host(bracket['start'])[0], clock.host(bracket['end'])[1]
        require(type(raw) is int and h_lo <= raw <= h_hi,
                'sampler RAW map does not contain the issuing-thread clock observation')
        # Every translation in this interval is consistent with the same independent reading.
        origin_shift = (raw - h_hi, raw - h_lo)
    return clock, origin_shift


def measured_bounds(evidence, *, issuer=None):
    """Uniform outer bounds over the trial, including between-anchor drift (all integer ns)."""
    from cp_p2p_protocol import ClockMap, interval
    anchors, m = evidence['anchors'], evidence['markers']
    if 'endpoint_ns' in evidence:
        times = evidence['endpoint_ns']
        require(times and times == sorted(set(times)) and all(type(t) is int for t in times) and
                evidence['span_ns'] == [times[0],times[-1]], 'invalid calibration endpoints')
        for marker in m.values():
            if 'api_bracket_ns' in marker:
                check_marker_alignment(marker)
        clock, origin_shift = raw_clock(evidence, issuer)
        training = [m[k] for k in m if k.startswith('train')]
        held = [m[k] for k in m if k.startswith('held')]
        clock.calibrate(training,held)
        # The launch cannot start the marker before API entry; the marker must finish by its
        # matching fence return. These SQL host-clock constraints do not include Python RAW
        # read or NVTX overhead. Keep them in addition to the independent RAW constraints.
        if any('api_bracket_ns' in marker for marker in training+held):
            require(all('api_bracket_ns' in marker for marker in training+held),'missing marker API bracket')
            def causal(marker):
                x,y = marker['gpu_ns']; a,b = interval(marker['api_bracket_ns'],'GPU API bracket')
                return (x,y,a-x-clock.gpu_resolution_ns,b-y+clock.gpu_resolution_ns)
            clock.gpu_anchors.extend(map(causal,training))
            # Validate against the intersection of the two independent brackets on the
            # same held-out marker. Python-side overhead is not GPU-clock uncertainty
            # when the actual launch/fence pair supplies a tighter causal constraint.
            clock.held_slack = [0,0]
            for marker in held:
                x,y,lo,hi = causal(marker)
                raw_lo,raw_hi = marker['raw_ns']
                lo=max(lo,raw_lo-clock.host(x)[1]-clock.gpu_resolution_ns)
                hi=min(hi,raw_hi-clock.host(y)[0]+clock.gpu_resolution_ns)
                left,right=clock.residual(x),clock.residual(y)
                require(lo<=hi and left[1]>=lo and right[0]<=hi, 'held-out API bracket contradicts GPU residual')
                clock.held_slack=[max(clock.held_slack[0],left[0]-lo),max(clock.held_slack[1],hi-right[1])]
        # The endpoints are discrete: no comparison samples the middle of a sleeping host interval.
        # Intersect the drift cones *at each actual endpoint* before taking their union.
        host = [clock.host(t) for t in times]; residual = [clock.residual(t) for t in times]
        offset = [min(x-t for (x,_),t in zip(host,times)) + origin_shift[0],
                  max(y-t for (_,y),t in zip(host,times)) + origin_shift[1]]
        gpu = clock.gpu_resolution_ns
        res = [min(x for x,_ in residual)-clock.held_slack[0]-gpu,
               max(y for _,y in residual)+clock.held_slack[1]+gpu]
        hg = max(map(abs,res))+clock.resolution
        return dict(host_offset_ns=offset,residual_ns=res,held_slack_ns=clock.held_slack,drift_ppm=clock.ppm,
                    gpu_resolution_ns=gpu,same_device_error_ns=gpu,host_gpu_error_ns=hg,
                    isolation_error_ns=hg+offset[1]-offset[0])
    require(len(anchors)==5 and set(m)=={'train0','held','train1'}, 'missing calibration marker or RAW bracket')
    clock = ClockMap(anchors, evidence['raw_resolution_ns'])
    clock.calibrate([m['train0'],m['train1']], [m['held']])
    a,b = interval(evidence['span_ns'], 'calibrated trial span')
    for t in (a,b):
        clock.gpu(t)  # must interpolate, never extrapolate beyond calibration

    def outer(rows):
        bounds = [(lo-(d:=clock.drift(max(abs(a-y), abs(b-x)))), hi+d) for x,y,lo,hi in rows]
        return max(x for x,_ in bounds), min(y for _,y in bounds)

    host = outer(clock.anchors)
    residual = outer(clock.gpu_anchors)
    require(host[0] <= host[1] and residual[0] <= residual[1], 'inconsistent clock offset envelope')
    gpu = clock.gpu_resolution_ns
    residual = [residual[0]-clock.held_slack[0]-gpu, residual[1]+clock.held_slack[1]+gpu]
    # The RAW sample's own NVTX bracket is an endpoint measurement, not a point estimate.
    bracket = max(y-x for x,y,_ in anchors)
    hg = max(map(abs,residual)) + clock.resolution
    def drift_observations(rows):
        # Signed change of offset in ns; bracket widths stay in the observation.
        return [[lo2-hi, hi2-lo] for (_,_,lo,hi), (_,_,lo2,hi2) in zip(rows, rows[1:])]

    return dict(host_offset_ns=list(host), residual_ns=residual, held_slack_ns=clock.held_slack,
                raw_offset_change_ns=drift_observations(clock.anchors),
                gpu_offset_change_ns=drift_observations(clock.gpu_anchors),
                drift_ppm=clock.ppm, gpu_resolution_ns=gpu, same_device_error_ns=gpu,
                host_gpu_error_ns=max(hg,bracket,gpu), isolation_error_ns=max(hg,bracket)+host[1]-host[0])
