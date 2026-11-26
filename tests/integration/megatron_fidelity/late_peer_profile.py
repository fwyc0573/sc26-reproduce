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


def event_chain(conn, group, drain, kernels, apis, remote, blocking):
    pid = breakdown.derive_global_pid(group['tid'])
    records, syncs = 'CUPTI_ACTIVITY_KIND_CUDA_EVENT','CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    need(columns(conn,records) and columns(conn,syncs),'missing Work event activity')
    gpu_stamp = 'deviceTimestamp' if 'deviceTimestamp' in columns(conn,records) else 'null'
    stream = one({k['stream'] for k in kernels}, 'ambiguous NCCL stream')
    saved, waited = [], []
    for call in apis:
        if call['result'] != 0:
            continue
        if 'EventRecord' in call['name'] and contained(call,group):
            for ctx,dev,event,stamp in conn.execute(f'select contextId,deviceId,eventId,{gpu_stamp} from {records} '
                    'where globalPid=? and streamId=? and correlationId=?',(pid,stream,call['corr'])):
                saved.append(dict(call=call,context=ctx,device=dev,event=event,stream=stream,stamp=stamp))
        if 'StreamWaitEvent' in call['name'] and contained(call,drain):
            for ctx,dev,event,s in conn.execute(f'select contextId,deviceId,eventId,streamId from {syncs} '
                    'where globalPid=? and correlationId=?',(pid,call['corr'])):
                waited.append(dict(call=call,context=ctx,device=dev,event=event,stream=s))
    record,wait = one(((r,w) for r in saved for w in waited if all(r[k] == w[k] for k in ('context','device','event'))
        and r['call']['start'] >= max(k['api_end'] for k in kernels)), 'ambiguous completion: no unique grouped Work event')
    need(wait['stream'] == one({r['stream'] for r in remote},'ambiguous remote stream') != stream,
         'drain does not wait on consuming stream')
    # CUDA can recycle event IDs. Do not bind a wait to an older recording on another stream/thread.
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if columns(conn,table):
            later = conn.execute(f'select 1 from {records} e join {table} a using(correlationId) '
                'where e.globalPid=? and (a.globalTid & ?) = e.globalPid and e.contextId=? and e.deviceId=? and e.eventId=? '
                'and a.start>? and a.start<? limit 1', (pid,~breakdown.GLOBAL_TID_LOCAL_MASK,record['context'],
                    record['device'],record['event'],record['call']['start'],wait['call']['start'])).fetchone()
            need(not later,'ambiguous completion: Work event re-recorded before drain')
    lo = max(max(k['end_ns'] for k in kernels),record['call']['start'])
    # First device use on the waiting stream is a causal upper bound, never the host return of wait().
    hi = min(k['start_ns'] for k in remote)
    # Older exports have no device event timestamp. A later issue on *this same NCCL
    # stream* gives another causal upper bound. Save its correlation so this improvement is auditable.
    successor = None
    if not record['stamp']:
        for table in ACTIVITY_TABLES.values():
            if not columns(conn,table):
                continue
            for start,end,corr in conn.execute(f'select start,end,correlationId from {table} where globalPid=? '
                    'and contextId=? and deviceId=? and streamId=? and start>=? and start<? order by start',
                    (pid,record['context'],record['device'],stream,lo,hi)):
                for api_table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
                    if not columns(conn,api_table):
                        continue
                    submit = conn.execute(f'select start,end,globalTid from {api_table} where correlationId=? and '
                        '(globalTid & ?)=? and start>?',(corr,~breakdown.GLOBAL_TID_LOCAL_MASK,pid,record['call']['end'])).fetchone()
                    if submit and start < hi:
                        hi = start
                        successor = dict(stream=stream,table=table,start=start,end=end,corr=corr,api=list(submit))
    for a in apis:
        if not contained(a,drain) or a['result']!=0 or 'Synchronize' not in a['name']:
            continue
        # CUDA_EVENT, stream and context syncs have different proof obligations.
        for ctx,dev,ev,s in conn.execute(f'select contextId,deviceId,eventId,streamId from {syncs} '
                'where globalPid=? and correlationId=?',(pid,a['corr'])):
            if (ctx,dev)==(record['context'],record['device']) and (
                    ('EventSynchronize' in a['name'] and ev==record['event']) or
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
    stamp = record['stamp']
    need(lo <= hi, 'ambiguous completion: reversed Work bounds')
    if stamp:
        need(lo <= stamp <= hi,'ambiguous completion: event timestamp outside causal bounds')
        lo = hi = stamp
    return dict(record=record,wait=wait,poll=poll,successor=successor,lower=lo,upper=hi)


def join_event(conn, apis, row):
    """wait_stream records on the correction stream and waits on the original stream."""
    pid = breakdown.derive_global_pid(row['join']['tid'])
    rec = one((a for a in apis if 'EventRecord' in a['name'] and a['result']==0), 'missing join event record')
    wait = one((a for a in apis if 'StreamWaitEvent' in a['name'] and a['result']==0), 'missing join event wait')
    need(rec['end']<=wait['start'],'reversed join')
    ctx,dev,ev,src = one(conn.execute('select contextId,deviceId,eventId,streamId from CUPTI_ACTIVITY_KIND_CUDA_EVENT '
          'where globalPid=? and correlationId=?',(pid,rec['corr'])),'ambiguous join record')
    dst, = one(conn.execute('select streamId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where globalPid=? '
          'and correlationId=? and contextId=? and deviceId=? and eventId=?',(pid,wait['corr'],ctx,dev,ev)), 'ambiguous join wait')
    need(src==row['roles']['correction.1'][0]['stream'] and dst==row['roles']['correction.0'][0]['stream'], 'wrong join streams')
    return dict(context=ctx,device=dev,event=ev,source=src,destination=dst,record=rec['corr'],wait=wait['corr'])


def extract(conn, sample, trial, rank, inv, marks, commands, settings, clock, orphans):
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
        row['completion'] = event_chain(conn,group,drain,kernels,apis,roles['partial.1'],settings['blocking_wait'])
        rec = row['completion']['record']
        need(all((k['device'],k['context'])==(rec['device'],rec['context']) for k in kernels+work), 'ambiguous CUDA context')
        row['join_event'] = join_event(conn,row['join_apis'],row)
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
                                  problem))
        return output
