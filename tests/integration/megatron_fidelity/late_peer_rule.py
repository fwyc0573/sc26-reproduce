"""Receiver-local inequalities only. Native landmarks are never converted into model prices."""
from collections import defaultdict

from late_peer_plan import CONDITIONS
from late_peer_profile import ROLES

RULE = 'grouped-work-order-v1'
UNCERTAIN = 'timestamp uncertainty spans deciding inequality'
NO_OPPORTUNITY = 'no outstanding opportunity'
STALL = 'stall elsewhere'
PARTIAL = 'partial hold'
CONCURRENT = 'real concurrent compute'


def edges(row, role):
    activities = row['roles'][role]
    return (min(k['launch_ns'] for k in activities), max(k['api_end'] for k in activities),
            min(k['start_ns'] for k in activities), max(k['end_ns'] for k in activities))


def conflict(row, err):
    roles = row['roles']
    streams = [{k['stream'] for r in ROLES if r.endswith(str(i)) for k in roles[r]} for i in (0,1)]
    if any(len(s)!=1 for s in streams) or streams[0]==streams[1] or row['nccl'][0]['stream'] in streams[0]|streams[1]:
        return 'ambiguous stream assignment'
    # Compare actual kernels, not envelopes that also contain host gaps.
    for a in roles['partial.0'] + roles['correction.0']:
        for b in roles['partial.1'] + roles['correction.1']:
            margin = min(a['end_ns'],b['end_ns']) - max(a['start_ns'],b['start_ns'])
            if margin > 2*err:
                return CONCURRENT if a['activity']==b['activity']=='kernel' else 'concurrent memory activity'
            if margin >= -2*err:
                return UNCERTAIN
    return None


def controls(early, sham, spec):
    tol, err = spec['control_tolerance_ns'], spec['clock_error_ns']
    def landmarks(row):
        t = row['post']['start']
        points = [row['clock_range']['end'],row['post']['end'],row['drain']['start'],row['drain']['end'],row['join']['end'],
                  *[v for r in ROLES for v in edges(row,r)]]
        return [v-t for v in points]
    def pattern(row):
        return [[(k['activity'],k.get('kernel'),k['api_name'],row['priorities'][str(k['stream'])]) for k in row['roles'][r]] for r in ROLES]
    def order(row):
        return tuple(edges(row,a)[3]+2*err < edges(row,b)[2] for a,b in zip(ROLES,ROLES[1:]))
    if order(early)!=order(sham) or pattern(early)!=pattern(sham) or any(abs(a-b)+4*err >= tol for a,b in zip(landmarks(early),landmarks(sham))):
        return False
    # Release may be an interval. Require control completions in the same early opportunity, and
    # comparable communication-kernel ends; never compare peer and receiver absolute timestamps.
    for row in (early,sham):
        if row['completion']['upper']+2*err >= edges(row,'correction.0')[3]:
            return False
    return abs((early['completion']['lower']-early['post']['start']) -
               (sham['completion']['lower']-sham['post']['start'])) + 4*err < tol


def decision(early, late, sham, peer, settings, spec):
    def refuse(reason, passed=None):
        return dict(selection=None, reason=reason, sham_passed=passed)
    for row in (early,sham,late,peer):
        if 'unresolved' in row:
            return refuse(row['unresolved'])
    passed = controls(early,sham,spec)
    if not passed:
        return refuse('failed sham',False)
    err, tol = spec['clock_error_ns'], spec['control_tolerance_ns']
    before = lambda a,b: a + 2*err < b
    for row in (early,sham,late):
        problem = conflict(row,err)
        if problem:
            return refuse(problem,True)
    p,remote,local,_ = [edges(late,r) for r in ROLES]
    base = early['post']['start']; origin = late['post']['start']
    lo,hi = late['completion']['lower'],late['completion']['upper']
    drain = late['drain']; post = late['post']; comm = late['nccl']
    # This opportunity is fixed by the UNDISTURBED run, independent of the observed late partial.
    opportunity = max(edges(early,r)[3] for r in ROLES) - base
    gate, = peer['signals']['delay']
    if gate['end']-gate['start'] + 2*err < spec['delay_ns']:
        return refuse('imposed peer delay not observed',True)
    if min(spec['delay_ns'],gate['end']-gate['start']) <= opportunity+4*err:
        return refuse(NO_OPPORTUNITY,True)
    if not before(origin+opportunity,lo):
        return refuse(NO_OPPORTUNITY if before(hi,origin+opportunity) else UNCERTAIN,True)
    if post['end'] >= lo-2*err or p[1] >= lo-2*err:
        return refuse(STALL if before(hi,max(post['end'],p[0])) else UNCERTAIN,True)
    # A delayed group initialization/other API is not a queue experiment.
    if post['end']-origin > early['post']['end']-base+tol:
        return refuse(STALL,True)
    ep = edges(early,'partial.0')
    normal = all(abs((p[j]-origin)-(ep[j]-base))+4*err < tol for j in range(4))
    outstanding = before(p[1],lo) and before(post['end'],lo)
    # One actual NCCL kernel must span the missing opportunity. Gaps between two kernels are not a hold.
    spanning = any(before(k['start_ns'],origin+ep[2]-base+tol) and
                   k['end_ns']-k['start_ns'] >= spec['delay_ns']-tol+2*err and
                   before(origin+opportunity,k['end_ns']) for k in comm)
    tail = max(k['end_ns'] for k in comm)
    follows_release = p[2]-tail + 2*err < (ep[2]-ep[0]) + tol
    post_held = outstanding and spanning and follows_release and before(hi,p[2]) and before(origin+opportunity,p[2]) and (
        abs((p[0]-origin)-(ep[0]-base))+4*err < tol)
    # The pinned Work binding takes the blocking path only under a recorded override (or timeout,
    # disallowed by this hook). An arbitrary long NVTX wait or an unrelated sync is insufficient.
    sync = any(a['result']==0 and a.get('work_sync') and before(a['start'],lo) and hi<=a['end']
               for a in late['wait_apis'])
    host_held = (before(drain['start'],lo) and before(hi,drain['end']) and p[1] <= drain['start'] and
                 all(edges(late,r)[0] >= drain['end'] for r in ROLES if r!='partial.0') and
                 ((settings['blocking_wait'] and late['completion']['poll']) or sync))
    if before(p[2],lo) and before(hi,p[3]):
        return refuse(PARTIAL,True)
    if post_held and host_held:
        return dict(selection=None, reason='coexisting post and drain holds',sham_passed=True,
                    constraints=['held from the post','host issue held at the drain'])
    if post_held:
        result = 'held from the post'
    elif host_held:
        result = 'host issue held at the drain'
    elif not normal or not before(p[3],lo):
        return refuse(UNCERTAIN if any(lo-2*err <= x <= hi+2*err for x in (p[2],p[3])) else STALL,True)
    elif not before(drain['end'],lo):
        return refuse(STALL if before(hi,drain['end']) else UNCERTAIN,True)
    elif not before(remote[1],lo):
        return refuse(STALL if before(hi,remote[0]) else UNCERTAIN,True)
    elif before(local[3],lo):
        result = 'ready-stream'
    elif before(local[2],lo) and before(hi,local[3]):
        return refuse(PARTIAL,True)
    elif not before(local[1],lo):
        return refuse(STALL if before(hi,local[0]) else UNCERTAIN,True)
    elif (before(remote[3],local[2]) and local[2]-remote[3]+2*err < tol
          and not late['other_dependencies']):
        result = 'queue-held'
    else:
        return refuse(UNCERTAIN if lo-2*err <= local[3] <= hi+2*err or abs(remote[3]-local[2])<=2*err else STALL,True)
    return dict(selection=result,reason=None,sham_passed=True)


def verdicts(witness):
    plan = witness['plan']; spec = plan['spec']; ranks = witness['ranks']
    rows = {(int(rank),r['slot']):r for rank,d in ranks.items() for r in d['invocations']}
    pairs = defaultdict(dict)
    disturbances = []
    for t in plan['trials']:
        rank,peer,slot = t['receiver'],t['peer'],t['slot']
        rec,issuer = rows[rank,slot],rows[peer,slot]
        pairs[rank,t['mb'],t['inv']][t['condition']] = (rec,issuer)
        if t['condition'] == 'late-peer':
            # Four independent Nsight sessions have different origins. Map each timestamp to a
            # conservative interval on this node's MONOTONIC clock only for the isolation check.
            starts,ends = [],[]
            for r in (rec,issuer):
                origin = r['clock_range']; err = spec['clock_error_ns']
                starts.append(r['clock']-origin['end']+r['signals']['signal'][0]['start']-err)
                if 'unresolved' not in r:
                    end = max(r['completion']['upper'],r['join']['end'],*(edges(r,k)[3] for k in ROLES))
                    ends.append(r['clock']-origin['start']+end+err)
            disturbances.append((min(starts),max(ends) if len(ends)==2 else None,slot))
    dirty = set()
    ordered = sorted(disturbances)
    for i,(_,end,slot) in enumerate(ordered):
        for start,_,next_slot in ordered[i+1:]:
            if end is None or end >= start:
                dirty.update((slot,next_slot))
    result = {}
    for (rank,mb,inv),group in pairs.items():
        early,late,sham = [group[c][0] for c in CONDITIONS]
        trial = decision(early,late,sham,group['late-peer'][1],ranks[str(rank)]['settings'],spec)
        if late['slot'] in dirty and (trial['selection'] or trial.get('constraints')):
            trial = dict(selection=None,reason='previous disturbance not proven drained',sham_passed=trial['sham_passed'])
        result.setdefault(str(rank),[]).append(dict(mb=mb,inv=inv,slots=[early['slot'],late['slot'],sham['slot']],**trial))
    for rank,trials in list(result.items()):
        choices = {(t['selection'],t['reason']) for t in trials}
        selection,reason = choices.pop() if len(choices)==1 else (None,'inconsistent trials')
        result[rank] = dict(selection=selection,reason=reason,trials=trials)
    # Native order is structural evidence only: the independent full-window replay qualifies serial compute.
    # Never publish a shared serial choice from this witness, including when ranks disagree.
    common = {r['selection'] for r in result.values()}
    for row in result.values():
        row['rank_agreement'] = len(common)==1 and None not in common
        row['serial_policy_qualified'] = False
        if len(common)>1 and row['selection'] is not None:
            row.update(observed=row['selection'],selection=None,reason='inconsistent ranks')
    return result
