"""Read the same-TID launch owners and the PG end-event/consumer-wait chain from Nsight SQLite."""
from collections import defaultdict
from contextlib import closing
import sqlite3
import sys

from target_timing_cases import ROOT
sys.path.insert(0, str(ROOT / 'megatron-sim-engine'))

from analyze_nsys_launches import ACTIVITY_TABLES, analyze, breakdown
from context_budget_analysis import CausalPairInvocation, FORWARD_ISSUE
from late_peer_plan import PURPOSE, rank_trials, require, seal

ROLES = FORWARD_ISSUE[1:]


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


def ranges(conn):
    cols = columns(conn, 'NVTX_EVENTS')
    text = 'coalesce(n.text,s.value)' if 'textId' in cols else 'n.text'
    join = 'left join StringIds s on n.textId=s.id' if 'textId' in cols else ''
    # The analyzer already reads all profiler ranges; retain only the few independent identity checks here.
    for a,b,tid,label in conn.execute(f'select start,end,globalTid,{text} from NVTX_EVENTS n {join} '
            f'where end>start and ({text} like ? or {text} like ? or {text} like ?) order by start',
            (PURPOSE+'|%', 'dense_native_sample|%', 'cmd_trace|%')):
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


def known_correlation(corr):
    # CUPTI_CORRELATION_ID_UNKNOWN is zero, unlike a valid zero event or context ID.
    return type(corr) is int and corr > 0


def calls(conn, inv):
    apis = []
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        cols = columns(conn, table)
        if cols:
            target = ','.join('r.' + c if c in cols else 'null' for c in ('contextId','deviceId','streamId'))
            apis.extend(dict(start=a,end=b,tid=tid,corr=corr,name=name,result=v,context=known_id(ctx),
                             device=known_id(dev),stream=known_id(st))
                        for a,b,tid,corr,name,v,ctx,dev,st in conn.execute(
                f'select r.start,r.end,r.globalTid,r.correlationId,s.value,r.returnValue,{target} from {table} r '
                'join StringIds s on r.nameId=s.id where r.globalTid=? and r.start>=? and r.start<? order by r.start',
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


def check_api_target(call, ctx, dev, stream, reason):
    need(all(call.get(k) in (None, v) for k, v in [('context', ctx), ('device', dev), ('stream', stream)]), reason)


def sync_activities(conn, process_id, call):
    if not known_correlation(call['corr']):
        return
    global_pid = breakdown.derive_global_pid(call['tid'])
    table = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    cols = columns(conn, table)
    device = 'deviceId' if 'deviceId' in cols else 'null'
    for ctx,reported,event,stream,a,b in conn.execute(
            f'select contextId,{device},eventId,streamId,{time_columns(cols)} from {table} '
            "where globalPid=? and correlationId=? and typeof(correlationId)='integer'", (global_pid,call['corr'])):
        dev = context_device(conn,process_id,ctx)
        need(reported in (None, 0, dev), 'synchronization device contradicts its process/context')
        check_api_target(call, ctx, dev, stream, 'synchronization API target contradicts activity')
        yield ctx,dev,event,stream,cupti_times(a,b)


def compatible_wait_times(start, end, a, b):
    return not ((a is not None and end is not None and a > end) or
                (b is not None and start is not None and b < start) or
                (a is not None and b is not None and b < a))


def wait_activity(conn, process_id, call, reason):
    ctx,dev,event,stream,(a,b) = one(sync_activities(conn,process_id,call), reason)
    need(compatible_wait_times(*cupti_times(call['start'], call['end']), a, b),
         'contradictory wait API and activity times')
    return dict(call=call,context=ctx,device=dev,event=event,stream=stream,activity_ns=[a,b])


def record_activities(conn, pid, call):
    table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
    if not known_correlation(call['corr']) or not columns(conn, table):
        return []
    event = 'eventId' if 'eventId' in columns(conn, table) else 'null'
    rows = []
    for ctx, reported, stream, eid in conn.execute(
        f"select contextId,deviceId,streamId,{event} from {table} where globalPid=? and correlationId=? and typeof(correlationId)='integer'",
        (pid, call['corr']),
    ):
        dev = context_device(conn, (pid >> 24) & 0xffffff, ctx)
        need(reported in (0, dev), 'CUDA event device contradicts its process/context')
        rows.append((ctx, dev, stream, eid))
    return rows


def cupti_times(start, end, fallback=(None, None)):
    # CUPTI exports [0, 0] when timing is unavailable. Never use it to prove order.
    if start == end == 0:
        start = end = None
    return (fallback[0] if start is None else start, fallback[1] if end is None else end)


def time_columns(cols):
    return 'start,end' if {'start', 'end'} <= cols else 'null,null'


class EventRecordings:
    """Which recording of a reusable CUDA event could have supplied a wait?"""

    def __init__(self, conn, pid):
        self.events = defaultdict(list)
        self.instances = defaultdict(set)
        self.producers = defaultdict(set)
        self.wait_instances = defaultdict(set)
        self.instance_events = defaultdict(set)
        self.consumptions = defaultdict(list)
        self.event_consumptions = defaultdict(list)
        table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
        cols = columns(conn, table)
        sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        sync_cols = columns(conn, sync)

        def instance_column(cols):
            return next((c for c in ('cudaEventSyncId', 'eventSyncId') if c in cols), 'null')

        instance = instance_column(cols)
        consumed = instance_column(sync_cols)
        if 'eventId' not in cols and instance == consumed == 'null':
            return
        records, waits = defaultdict(list), defaultdict(list)
        for api in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
            if columns(conn, api):
                for corr, tid, a, b, name, status in conn.execute(
                    f'select a.correlationId,a.globalTid,a.start,a.end,s.value,a.returnValue from {api} a '
                    'join StringIds s on s.id=a.nameId where (a.globalTid & ?)=?',
                    (~breakdown.GLOBAL_TID_LOCAL_MASK, pid),
                ):
                    if not known_correlation(corr):
                        continue
                    if 'EventRecord' in name:
                        records[corr].append((tid, a, b))
                    elif 'Event' in name:
                        observes = any(op in name for op in ('StreamWaitEvent', 'EventSynchronize', 'EventQuery'))
                        waits[corr].append((observes and status == 0, cupti_times(a, b)))
        if cols:
            event = 'eventId' if 'eventId' in cols else 'null'
            for corr, ctx, eid, inst, a, b in conn.execute(
                f'select correlationId,contextId,{event},{instance},{time_columns(cols)} from {table} where globalPid=?', (pid,)
            ):
                if not known_correlation(corr):
                    corr = None  # keep the recording as unattributed overwrite/producer evidence
                if known_id(inst) is not None:
                    if corr is not None:
                        self.instances[corr].add(inst)
                    self.producers[ctx, inst].add(corr)
                    if known_id(eid) is not None:
                        self.instance_events[ctx, inst].add(eid)
                if known_id(eid) is not None:
                    for tid, start, end in records.get(corr, [(None, None, None)]):
                        times = cupti_times(start, end, cupti_times(a, b))
                        self.events[ctx, eid].append((corr, tid, *times))
        if consumed != 'null':
            event = 'eventId' if 'eventId' in sync_cols else 'null'
            for corr, ctx, eid, inst, a, b in conn.execute(
                f'select correlationId,contextId,{event},{consumed},{time_columns(sync_cols)} from {sync} where globalPid=?', (pid,)
            ):
                if known_id(inst) is not None:
                    if known_correlation(corr):
                        self.wait_instances[corr].add(inst)
                    else:
                        corr = None
                    if known_id(eid) is not None:
                        self.instance_events[ctx, inst].add(eid)
                    # The submitter can identify an instance even without a producer activity.
                    submissions = waits.get(corr, ())
                    stamps = [*(times for _, times in submissions), cupti_times(a, b)]
                    ends = [end for _, end in stamps if end is not None]
                    if inst > 0 and known_id(eid) is not None and len(submissions) == 1 and submissions[0][0]:
                        starts = [lo for lo, _ in stamps if lo is not None]
                        if starts and ends:
                            self.event_consumptions[ctx, eid].append((inst, min(starts), max(ends)))
                    # Either end can prove earlier consumption. With neither end,
                    # a known start can still place the observation after the source.
                    limit = min(ends) if ends else max((a for a, _ in stamps if a is not None), default=None)
                    self.consumptions[ctx, inst].append(limit)

    def prove_source(self, rec, wait, *, use_start=None):
        ctx, event, call = wait['context'], wait['event'], wait['call']
        corr = rec['corr']
        need(known_id(event) is not None, 'missing waited event identity')
        need(None not in (*cupti_times(rec['start'], rec['end']), *cupti_times(call['start'], call['end'])),
             'unresolved scoped event record or wait time')
        need(rec['end'] <= call['start'], 'unordered event record and wait')
        a, b = wait['activity_ns']
        need((a is None or rec['end'] <= a) and (use_start is None or b is None or b <= use_start),
             'unordered event record, wait activity and use')
        def instance(index, key):
            claims = index.get(key, ()) if known_correlation(key) else ()
            need(len(claims) <= 1, 'contradictory event recording instances for one correlation')
            return next(iter(claims), None)

        source = instance(self.instances, corr)
        consumed = instance(self.wait_instances, call['corr'])
        need(source is None or consumed is None or source == consumed, 'wait identifies a different event recording instance')
        inst = consumed if consumed is not None else source
        if inst is not None:
            owner = {corr} if known_correlation(corr) else set()
            need(not (self.producers[ctx, inst] - owner), 'wait identifies a different event recording instance')
            need(not (self.instance_events[ctx, inst] - {event}), 'conflicting event IDs for one recording instance')
            for limit in self.consumptions[ctx, inst]:
                need(limit is not None and limit >= rec['start'],
                     'wait identifies an event recording already consumed or of unresolved age')
            for other, a, b in self.event_consumptions[ctx, event]:
                need(other == inst or not rec['end'] < a <= b < call['start'],
                     'intervening consumption identifies a different event recording instance')
        exact = consumed is not None and source == consumed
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
    check_api_target(call, ctx, dev, stream, reason)
    observed = record_activities(conn, pid, call)
    if observed:
        rc, rd, src, eid = one(observed, reason)
        need((rc, rd, src) == (ctx, dev, stream), reason)
        if wait is not None and eid is not None:
            need(eid == wait['event'], reason + ' or event')


def event_chain(conn, group, drain, kernels, apis, remote, blocking, process_id, recordings):
    pid = breakdown.derive_global_pid(group['tid'])
    need(columns(conn,'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'), 'missing Work wait activity')
    ctx,dev,stream = one({(k['context'],k['device'],k['stream']) for k in kernels}, 'ambiguous NCCL stream')
    reason = 'ambiguous completion: no unique grouped Work event'
    # The pinned PyTorch Work uses the flagged record. NCCL's internal plain
    # records can also be inside group_end, even after its last kernel launch.
    rec = one((a for a in apis if contained(a,group) and a['result']==0 and 'EventRecordWithFlags' in a['name']), reason)
    need(rec['start'] >= max(k['api_end'] for k in kernels), reason)
    draining = [a for a in apis if contained(a,drain) and a['result']==0]
    need(not any('EventRecord' in a['name'] for a in draining), reason)
    call = one((a for a in draining if 'StreamWaitEvent' in a['name']), reason)
    wait = wait_activity(conn,process_id,call,'ambiguous drain wait activity')
    need(wait['context']==ctx, 'drain wait and grouped Work have different CUDA contexts')
    need(wait['device']==dev, 'drain wait and grouped Work have different CUDA device IDs')
    need(wait['stream'] == one({r['stream'] for r in remote},'ambiguous remote stream') != stream,
         'drain does not wait on consuming stream')
    check_record_stream(conn,pid,rec,ctx,dev,stream,'wrong grouped Work record stream',wait=wait)
    use_start = min(r['api_start'] if 'api_start' in r else r['launch_ns'] for r in remote)
    recordings.prove_source(rec, wait, use_start=use_start)
    record = dict(call=rec,context=ctx,device=dev,stream=stream,stamp=None)
    lo = max(max(k['end_ns'] for k in kernels),rec['start'])
    # First device use on the waiting stream is a causal upper bound, never the host return of wait().
    hi = min(k['start_ns'] for k in remote)
    # No device timestamp is bound to the API record. Tighten the interval with
    # the first proven successor on the NCCL stream, retaining its correlation.
    successor = None
    for table in ACTIVITY_TABLES.values():
        if not columns(conn,table):
            continue
        for start,end,corr in conn.execute(f'select start,end,correlationId from {table} where globalPid=? '
                'and contextId=? and deviceId=? and streamId=? and start>=? and start<? order by start',
                (pid,ctx,dev,stream,lo,hi)):
            if not known_correlation(corr):
                continue
            for api_table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
                if not columns(conn,api_table):
                    continue
                submit = conn.execute(f"select start,end,globalTid from {api_table} where correlationId=? and typeof(correlationId)='integer' and "
                    '(globalTid & ?)=? and start>?',(corr,~breakdown.GLOBAL_TID_LOCAL_MASK,pid,rec['end'])).fetchone()
                if submit and start < hi:
                    hi = start
                    successor = dict(stream=stream,table=table,start=start,end=end,corr=corr,api=list(submit))
    for a in apis:
        if not contained(a,drain) or a['result']!=0 or 'Synchronize' not in a['name']:
            continue
        # CUDA_EVENT, stream and context syncs have different proof obligations.
        for sync_ctx,sync_dev,ev,s,_ in sync_activities(conn,process_id,a):
            if (sync_ctx,sync_dev)==(record['context'],record['device']) and (
                    ('EventSynchronize' in a['name'] and ev==wait['event'] and ev is not None and ev>=0) or
                    ('StreamSynchronize' in a['name'] and s in (stream,wait['stream']) and
                     a['start']>=wait['call']['end']) or 'DeviceSynchronize' in a['name'] or 'CtxSynchronize' in a['name']):
                a['work_sync'] = True
                hi = min(hi,a['end'])
    # With the registered blocking path, Work.wait polls ncclEndEvent_->query after
    # synchronizeStream. Bind both the unsuccessful poll and the first success; a long
    # host range or a lone query is not evidence that the issuing thread actually waited.
    polls = [a for a in apis if contained(a,drain) and a['start']>=wait['call']['end'] and 'EventQuery' in a['name']]
    poll = None
    if blocking and len(polls)>=2 and all(a['result']==600 for a in polls[:-1]) and polls[-1]['result']==0:
        poll = [polls[0],polls[-1]]  # cudaErrorNotReady, cudaSuccess (driver_types.h)
        lo = max(lo,polls[-2]['start'])
        hi = min(hi,polls[-1]['end'])
    need(lo <= hi, 'ambiguous completion: reversed Work bounds')
    return dict(record=record,wait=wait,poll=poll,successor=successor,lower=lo,upper=hi)


def join_event(conn, row, drain_wait, process_id):
    """wait_stream records on the correction stream and waits on the original stream."""
    pid = breakdown.derive_global_pid(row['join']['tid'])
    apis = row['join_apis']  # extract() has applied same-TID, full-range containment.
    rec = one((a for a in apis if 'EventRecord' in a['name'] and a['result']==0), 'join must contain one event record')
    wait = one((a for a in apis if 'StreamWaitEvent' in a['name'] and a['result']==0), 'join must contain one stream wait')
    need(rec['end']<=wait['start'],'reversed join')
    activity = wait_activity(conn,process_id,wait,'ambiguous join wait')
    ctx,dev,dst = activity['context'],activity['device'],activity['stream']
    # The pinned forward calls lane0.wait_stream(lane1). The drain wait and
    # partial.1 independently anchor lane 1; the join wait exposes lane 0.
    src = drain_wait['stream']
    need((ctx,dev)==(drain_wait['context'],drain_wait['device']) and src!=dst and
         {k['stream'] for k in row['roles']['correction.1']}=={src} and
         {k['stream'] for k in row['roles']['correction.0']}=={dst}, 'wrong join streams')
    check_record_stream(conn,pid,rec,ctx,dev,src,'wrong join streams')
    return dict(context=ctx,device=dev,event=activity['event'],source=src,destination=dst,record=rec['corr'],wait=wait['corr'])


def extract(conn, sample, trial, rank, inv, marks, commands, settings, clock, orphans, recordings):
    f = inv['fields']
    children = [r for r in marks if r is not inv and contained(r,inv)]
    by = defaultdict(list)
    for r in children:
        by[r['fields']['event']].append(r)
    # Schedule and signalling are integrity claims, not optional profiler observables.
    events = ['clock','post','group_end','drain','join'] + ['lane']*len(ROLES)
    if trial['condition'] != 'undisturbed':
        events.append('signal')
    if trial['condition'] == 'late-peer' and rank == trial['peer']:
        events += ['await_signal','delay']
    actual = [r['fields']['event'] for r in children]
    require(sorted(actual) == sorted(events), f"rank {rank} slot {trial['slot']}: wrong condition or missing scopes {actual}")
    post,group,drain,join = (by[k][0] for k in ('post','group_end','drain','join'))
    peer = trial['peer'] if rank == trial['receiver'] else trial['receiver']
    require(post['fields']['peer'] == str(peer) and post['fields']['block'] == drain['fields']['block'] == str(trial['block'])
            and contained(group,post) and post['end'] < drain['start'] < drain['end'] < join['start'], 'wrong peer/round/group end')
    if by['signal']:
        require(by['signal'][0]['end'] <= post['start'], 'signal after post')
    if by['delay']:
        require(by['signal'][0]['end'] <= by['await_signal'][0]['start'] < by['await_signal'][0]['end'] <=
                by['delay'][0]['start'] < by['delay'][0]['end'] <= post['start'], 'delay outside peer gate')
    row = dict(slot=trial['slot'],rank=rank,uid=f['uid'],clock=clock,clock_range=by['clock'][0],post=post,
               group_end=group,drain=drain,join=join,signals={k:by[k] for k in ('signal','delay','await_signal')})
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
            for scope in (group,drain,join):
                need(not overlaps(c,scope), 'foreign command overlaps '+scope['fields']['event'].replace('_','-'))
        # Keep even a nested command's waits in the dependency check below.
        apis = calls(conn,inv)
        row['wait_apis'] = [a for a in apis if contained(a,drain)]
        row['join_apis'] = [a for a in apis if contained(a,join)]
        strategy = CausalPairInvocation('forward', [r for r in children if r['fields']['event'] in ('post','lane','drain')],f['uid'])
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
            need(known_correlation(a['correlation_id']), 'unattributed device activity')
            api = one((k for k in apis if known_correlation(k['corr']) and k['corr']==a['correlation_id']
                       and k['start']==a['launch_ns']), 'missing CUDA API')
            need(contained(api,inv), 'CUDA launch crosses invocation boundary')
            owners = [c for c in nested if overlaps(api,c)]
            need(all(contained(api,c) for c in owners), 'CUDA launch crosses entered command boundary')
            if owners:
                continue
            k = {key:a[key] for key in ('activity','activity_id','stream','launch_tid','correlation_id','launch_ns','start_ns','end_ns')}
            k.update(api_name=api['name'],api_end=api['end'])
            need(api['result']==0 and k['launch_ns'] <= k['start_ns'] < k['end_ns'], 'ambiguous launch/device correlation')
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
        roles = {r:[] for r in ROLES}
        for k in work:
            role = strategy.role(k)
            if role in roles:
                roles[role].append(k)
        need(all(roles.values()), 'incomplete role activity')
        for items in roles.values():
            items.sort(key=lambda k:k['launch_ns'])
        row['roles'] = roles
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
        row['completion'] = event_chain(conn,group,drain,kernels,apis,roles['partial.1'],settings['blocking_wait'],pid,recordings)
        rec = row['completion']['record']
        need(all((k['device'],k['context'])==(rec['device'],rec['context']) for k in kernels+work), 'ambiguous CUDA context')
        row['join_event'] = join_event(conn,row,row['completion']['wait'],pid)
        # Any additional wait on the local lane must be explained before calling correction.0 runnable.
        row['other_dependencies'] = [a for a in apis if post['end'] <= a['start'] < roles['correction.0'][0]['launch_ns']
            and not contained(a,drain) and ('WaitEvent' in a['name'] or 'Synchronize' in a['name'])]
    except (Missing,ValueError,sqlite3.OperationalError) as e:
        row['unresolved'] = str(e)
    return row


def profile(path, plan, rank, native):
    settings = native['settings']
    trials = {t['slot']:t for t in rank_trials(plan,rank)}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as conn:
        scopes = list(ranges(conn))
        marks = [r for name,r in scopes if name==PURPOSE]
        commands = [r for name,r in scopes if name=='cmd_trace']
        invs = [r for r in marks if r['fields']['event']=='invocation']
        require(len(invs)==len(trials) and {int(r['fields']['slot']) for r in invs}==trials.keys(), 'missing/extra trial identity')
        recordings = EventRecordings(conn, breakdown.derive_global_pid(invs[0]['tid']))
        require(all(sum(contained(r,i) for i in invs)==1 for r in marks), 'unowned or overlapping diagnostic scope')
        output = []
        problem = None
        try:
            report = analyze(conn,PURPOSE+'|event=invocation')
            samples = {s['start_ns']:s for s in report['steps']}
            if report['orphan_correlations']:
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
            output.append(extract(conn,samples.get(inv['start']),t,rank,inv,marks,commands,settings,native['clock'][str(t['slot'])],
                                  problem,recordings))
        return output
