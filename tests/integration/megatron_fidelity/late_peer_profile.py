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


def calls(conn, inv):
    apis = []
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if columns(conn,table):
            apis.extend(dict(start=a,end=b,tid=tid,corr=corr,name=name,result=v) for a,b,tid,corr,name,v in conn.execute(
                f'select r.start,r.end,r.globalTid,r.correlationId,s.value,r.returnValue from {table} r '
                'join StringIds s on r.nameId=s.id where r.globalTid=? and r.start>=? and r.start<? order by r.start',
                (inv['tid'],inv['start'],inv['end'])))
    return sorted(apis,key=lambda x:x['start'])


def context_device(conn, process_id, ctx):
    # Synchronization records name their context but the exporter leaves their device ID at zero.
    table = 'TARGET_INFO_CUDA_CONTEXT_INFO'
    need(columns(conn,table), 'missing CUDA context table')
    reason = f'CUDA context {ctx} does not resolve to exactly one device for process {process_id}'
    dev, = one(conn.execute(f'select distinct deviceId from {table} where processId=? and contextId=?',
                            (process_id,ctx)), reason)
    need(dev is not None, reason)
    return dev


def sync_activities(conn, process_id, call):
    global_pid = breakdown.derive_global_pid(call['tid'])
    for ctx,event,stream in conn.execute('select contextId,eventId,streamId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION '
            'where globalPid=? and correlationId=?', (global_pid,call['corr'])):
        yield ctx,context_device(conn,process_id,ctx),event,stream


def wait_activity(conn, process_id, call, reason):
    ctx,dev,event,stream = one(sync_activities(conn,process_id,call), reason)
    return dict(call=call,context=ctx,device=dev,event=event,stream=stream)


def record_activities(conn, pid, call):
    table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
    if not columns(conn, table):
        return []
    event = 'eventId' if 'eventId' in columns(conn, table) else 'null'
    return list(conn.execute(f'select contextId,deviceId,streamId,{event} from {table} '
                             'where globalPid=? and correlationId=?', (pid,call['corr'])))


class EventRecordings:
    """Which recording of a reusable CUDA event could have supplied a wait?"""

    def __init__(self, conn, pid):
        self.events = defaultdict(list)
        self.instances = {}
        self.producers = defaultdict(set)
        self.wait_instances = {}
        table = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT'
        cols = columns(conn, table)

        def instance_column(cols):
            return next((c for c in ('cudaEventSyncId', 'eventSyncId') if c in cols), 'null')

        def valid(instance):
            return type(instance) is int and instance >= 0 and instance != 0xffffffff

        instance = instance_column(cols)
        if 'eventId' not in cols and instance == 'null':
            return
        times = defaultdict(list)
        for api in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
            if columns(conn, api):
                for corr, tid, a, b in conn.execute(
                    f'select a.correlationId,a.globalTid,a.start,a.end from {api} a join StringIds s on s.id=a.nameId '
                    "where (a.globalTid & ?)=? and s.value like '%EventRecord%'", (~breakdown.GLOBAL_TID_LOCAL_MASK, pid)
                ):
                    times[corr].append((tid, a, b))
        event = 'eventId' if 'eventId' in cols else 'null'
        for corr, ctx, eid, inst in conn.execute(
            f'select correlationId,contextId,{event},{instance} from {table} where globalPid=?', (pid,)
        ):
            if valid(inst):
                self.instances[corr] = inst
                self.producers[ctx, inst].add(corr)
            if eid is not None:
                # An orphan has no host interval that could exclude it from the gap.
                for tid, a, b in times.get(corr, [(None, None, None)]):
                    self.events[ctx, eid].append((corr, tid, a, b))
        sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        instance = instance_column(columns(conn, sync))
        if instance != 'null':
            self.wait_instances = {corr: inst for corr, inst in conn.execute(
                f'select correlationId,{instance} from {sync} where globalPid=?', (pid,)
            ) if valid(inst)}

    def prove_source(self, rec, wait):
        ctx, event, call = wait['context'], wait['event'], wait['call']
        corr = rec['corr']
        need(event is not None and event >= 0 and event != 0xffffffff, 'missing waited event identity')
        need(rec['end'] <= call['start'], 'unordered event record and wait')
        source, consumed = self.instances.get(corr), self.wait_instances.get(call['corr'])
        if consumed is not None:
            need(not (self.producers[ctx, consumed] - {corr}) and source in (None, consumed),
                 'wait identifies a different event recording instance')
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
    recordings.prove_source(rec, wait)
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
            for api_table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
                if not columns(conn,api_table):
                    continue
                submit = conn.execute(f'select start,end,globalTid from {api_table} where correlationId=? and '
                    '(globalTid & ?)=? and start>?',(corr,~breakdown.GLOBAL_TID_LOCAL_MASK,pid,rec['end'])).fetchone()
                if submit and start < hi:
                    hi = start
                    successor = dict(stream=stream,table=table,start=start,end=end,corr=corr,api=list(submit))
    for a in apis:
        if not contained(a,drain) or a['result']!=0 or 'Synchronize' not in a['name']:
            continue
        # CUDA_EVENT, stream and context syncs have different proof obligations.
        for sync_ctx,sync_dev,ev,s in sync_activities(conn,process_id,a):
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
            api = one((k for k in apis if k['corr']==a['correlation_id'] and k['start']==a['launch_ns']), 'missing CUDA API')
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
