"""Evaluate receiver ordering and matched-peer RAW causality without deriving model prices."""
from collections import defaultdict
from itertools import combinations, product

from analyze_nsys_launches import compatible_launch, concrete_id, known_correlation
from late_peer_plan import CONDITIONS, PURPOSE, capture_plan_sha256, require, seal, verify_design, verify_witness_binding
from late_peer_profile import ROLES, checked_mixed_row, contained, device_error, raw_clock, work_synchronizes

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


def legacy_v1(plan):
    modern = {'rule', 'registered_policy_eligible', 'attention_environment', 'configuration_sha256', 'structural_receipt'}
    return (isinstance(plan, dict) and plan.get('purpose') == PURPOSE and plan.get('case') == 'dense_te_cp2'
            and isinstance(plan.get('spec'), dict) and modern.isdisjoint(plan) and modern.isdisjoint(plan['spec']))


def verdicts(witness):
    plan = witness['plan']
    if not legacy_v1(plan):
        return interval_verdicts(witness)
    verify_design(plan, allow_calibration=False)
    require(witness.get('reader') in ('native-work-nsys-v1', 'native-work-nsys-v2') and witness.get('rule') == RULE
            and witness.get('witness_sha256') == seal({k:v for k,v in witness.items() if k not in ('verdicts','witness_sha256')}),
            'witness hash or rule changed')
    require(witness.get('plan_sha256') == capture_plan_sha256(plan), 'attached plan differs from capture digest')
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


def overlap_inventory(row, endpoint_error):
    """A pair margin uses both endpoint errors. IDs are local to an activity table."""
    roles = row['roles']
    issuer = row.get('invocation'); seen = set()
    for k in [*row['nccl'], *(k for items in roles.values() for k in items)]:
        if type(k.get('activity_id')) is not int or k.get('activity') not in ('kernel', 'memcpy', 'memset'):
            raise ValueError('invalid physical device activity')
        if not known_correlation(k.get('correlation_id')):
            raise ValueError('missing device activity launch correlation')
        if not compatible_launch(k['activity'], k.get('api_name')):
            raise ValueError('device activity contradicts launch API')
        key = k['activity'], k['activity_id']
        if key in seen:
            raise ValueError('duplicate physical device activity')
        seen.add(key)
        if issuer is not None and (type(k.get('launch_tid')) is not int or k['launch_tid'] != issuer['tid']):
            raise ValueError('device activity launched by a different issuer')
    lanes = [[(role, k) for role in ROLES if role.endswith(str(i)) for k in roles[role]] for i in (0,1)]
    for lane in lanes:
        for _,k in lane:
            if k['activity'] not in ('kernel','memcpy','memset') or k['start_ns'] >= k['end_ns']:
                raise ValueError('invalid typed device activity')
    def one_stream(activities):
        ids = [k.get('stream') for k in activities]
        if not ids or not all(map(concrete_id, ids)) or len(set(ids)) != 1:
            raise ValueError('ambiguous stream assignment')
        return ids[0]

    local, remote = (one_stream(k for _,k in lane) for lane in lanes)
    nccl = one_stream(row['nccl'])
    if len({local, remote, nccl}) != 3:
        raise ValueError('ambiguous stream assignment')
    completion = row.get('completion')
    if not isinstance(completion, dict):
        completion = {}
    join = row.get('join_event')
    for anchor, key, stream in ((completion.get('record'), 'stream', nccl), (completion.get('wait'), 'stream', remote),
                                (join, 'source', remote), (join, 'destination', local)):
        if anchor is not None and (not concrete_id(anchor.get(key)) or anchor[key] != stream or any(
                anchor.get(k) != row['nccl'][0].get(k) for k in ('context', 'device'))):
            raise ValueError('role stream contradicts retained Work or join target')
    result = dict(definite_kernel_intersections=[], definite_memory_intersections=[], ambiguous_pairs=[])
    for r,a in lanes[0]:
        for s,b in lanes[1]:
            margin = min(a['end_ns'],b['end_ns']) - max(a['start_ns'],b['start_ns'])
            error = 2*endpoint_error
            if margin < -error:
                continue
            group = ('ambiguous_pairs' if margin <= error else 'definite_kernel_intersections'
                     if a['activity'] == b['activity'] == 'kernel' else 'definite_memory_intersections')
            result[group].append(dict(pair=[[role,k['activity'],k['activity_id'],k['stream']] for role,k in ((r,a),(s,b))],
                                      margin_ns=margin, error_ns=error))
    for pairs in result.values():
        pairs.sort(key=lambda p:p['pair'])
    return result


def interval_controls(early, sham, tol, e):
    def relation(a, b):
        if a['end_ns'] + 2*e < b['start_ns']:
            return 'before'
        if b['end_ns'] + 2*e < a['start_ns']:
            return 'after'
        if max(a['start_ns'], b['start_ns']) + 2*e < min(a['end_ns'], b['end_ns']):
            return 'overlap'
        return None

    def observables(row):
        origin = row['post']['start']
        points = [row['clock_range']['end'],row['post']['end'],row['drain']['start'],row['drain']['end'],row['join']['end']]
        pattern = []; order = []; activities = {}
        for role in ROLES:
            ks = sorted(row['roles'][role], key=lambda k:(k['launch_ns'],k['activity'],k['activity_id']))
            activities[role] = ks
            pattern.append([(k['activity'],k.get('kernel'),k['api_name'],row['priorities'][str(k['stream'])]) for k in ks])
            points.extend(edges(row,role))
        for left, right in combinations(ROLES, 2):
            for a, b in product(activities[left], activities[right]):
                gap = b['start_ns'] - a['start_ns']
                order.extend((relation(a, b), 'before' if gap > 2*e else 'after' if gap < -2*e else None))
        return pattern,order,[x-origin for x in points], [row['completion'][k]-origin for k in ('lower','upper')]
    a,b = map(observables,(early,sham))
    return (a[:2]==b[:2] and None not in a[1] and all(abs(x-y)+4*e < tol for x,y in zip(a[2],b[2]))
            and max(a[3][1]-b[3][0], b[3][1]-a[3][0])+4*e < tol
            and all(r['completion']['upper']+2*e < edges(r,'correction.0')[3] for r in (early,sham)))


def device_observation(row, budget):
    if not row.get('device_ownership_proven'):
        raise ValueError(row.get('unresolved','missing device ownership'))
    c = row.get('device_calibration')
    if not c or c['same_device_error_ns'] != device_error(row,c['markers']) or c['same_device_error_ns'] > budget:
        raise ValueError('missing or over-budget same-device calibration')
    return overlap_inventory(row, c['same_device_error_ns'])


def raw_intervention(early, late, peer):
    """Bound the gate length, time remaining at receiver post, and baseline opportunity on RAW."""
    gate, = peer['signals']['delay']
    pc, ps = raw_clock(peer['calibration'], peer)
    lc, ls = raw_clock(late['calibration'], late)
    ec, _ = raw_clock(early['calibration'], early)
    a, b = pc.host(gate['start']), pc.host(gate['end'])
    post = lc.host(late['post']['start'])
    base = ec.host(early['post']['start'])
    end = ec.host(max(edges(early, r)[3] for r in ROLES))
    residual = early['calibration']['residual_ns']  # GPU-to-host residual including marker/held-out error.
    # Each same-trace duration cancels its common issuer translation. Across ranks both
    # translations matter. Measuring from actual post entry charges time lost after signalling.
    return ((b[0] - a[1], b[1] - a[0]),
            (b[0] + ps[0] - post[1] - ls[1], b[1] + ps[1] - post[0] - ls[0]),
            (end[0] + residual[0] - base[1], end[1] + residual[1] - base[0]))


def matched_causality(receiver, peer, *, check_signal=True):
    def bounds(row):
        cal = row['calibration']
        clock, shift = raw_clock(cal, row)
        def raw(stamp, error=0):
            lo, hi = clock.host(stamp)
            return lo + shift[0] - error, hi + shift[1] + error
        # The grouped post occurs somewhere within its host scope. Work bounds may
        # come from host or device timestamps; enclose both with the measured error.
        post = raw(row['post']['start'])[0], raw(row['post']['end'])[1]
        return raw, post, [raw(row['completion'][k], cal['host_gpu_error_ns']) for k in ('lower','upper')]
    r, rp, (rl, rh) = bounds(receiver)
    p, pp, (pl, ph) = bounds(peer)
    if check_signal and r(receiver['signals']['signal'][0]['start'])[0] > p(peer['signals']['await_signal'][0]['end'])[1]:
        return 'matched peer gate contradicts signal causality'
    if rh[1] < pp[0]:
        return 'receiver work completed before peer post'
    if pp[1] >= rl[0]:
        return UNCERTAIN
    if ph[1] < rp[0]:
        return 'peer work completed before receiver post'
    if rp[1] >= pl[0]:
        return UNCERTAIN


def nccl_chains(row):
    """Maximal contiguous runs on the identified grouped Work stream; never count an idle gap."""
    record = row['completion'].get('record')
    if not isinstance(record, dict) or not all(k.get('activity') == 'kernel' and 'nccl' in k.get('kernel', '').lower() and
               all(k[key] == record.get(key) for key in ('stream', 'context', 'device')) for k in row['nccl']):
        return
    chain = None
    for k in sorted(row['nccl'], key=lambda k:k['start_ns']):
        start, end = k['start_ns'], k['end_ns']
        if chain and start == chain[1]:
            chain = (chain[0], end)
        else:
            if chain:
                yield chain
            chain = (start, end)
    if chain:
        yield chain


def interval_decision(early, late, sham, peer, early_peer, sham_peer, settings, spec, isolated):
    """Report observations independently from admissibility and independent host/post constraints."""
    budget, tol = spec['clock_error_ns'], spec['control_tolerance_ns']
    rows = dict(zip(CONDITIONS,(early,late,sham)))
    out = dict(activities={}, sham_passed=None, isolated=isolated, serial_policy_qualified=False,
               lane=None, post_hold=None, host_hold=None, reason=None, serial_sum_falsified=False)
    refused = set()
    for name,r in rows.items():
        try:
            out['activities'][name] = device_observation(r,budget)
        except ValueError as exc:
            refused.add(id(r))
            out.setdefault('activity_refusals', {})[name] = str(exc)
    for name, endpoint in zip(CONDITIONS, (early_peer, peer, sham_peer)):
        try:
            device_observation(endpoint, budget)
        except ValueError as exc:
            refused.add(id(endpoint))
            out.setdefault('activity_refusals', {})[name + '/peer'] = str(exc)
    out['serial_sum_falsified'] = any(v['definite_kernel_intersections'] for v in out['activities'].values())
    def stop(reason):
        out['reason'] = reason
        return out
    def clock_problem(rows):
        for r in rows:
            if 'unresolved' in r:
                # A host check using these same role anchors is downstream of ownership.
                if id(r) in refused and r['unresolved'].startswith('retained host chain:'):
                    return 'unresolved activity ownership'
                return r['unresolved'] or 'unresolved trial endpoint'
            completion = r.get('completion')
            if not isinstance(completion, dict) or any(type(completion.get(key)) is not int for key in ('lower', 'upper')):
                return 'ambiguous completion: invalid Work bounds'
            if completion['lower'] > completion['upper']:
                return 'ambiguous completion: reversed Work bounds'
            if not isinstance(r.get('calibration'), dict):
                return 'missing clock calibration'
            error = r['calibration'].get('host_gpu_error_ns')
            if type(error) is not int or not 0 <= error <= budget:
                return 'host/device clock error exceeds budget'

    controls = (early, early_peer, sham, sham_peer)
    problem = clock_problem(controls)
    if problem:
        return stop(problem)
    for r in controls:
        sig = r['signals']
        expected = 0 if r is early or r is early_peer else 1
        if (len(sig.get('signal', [])) != expected or sig.get('await_signal') or sig.get('delay') or
                any(s['end'] > r['post']['start'] for s in sig.get('signal', []))):
            return stop('invalid control signal')
    for receiver, issuer in ((early, early_peer), (sham, sham_peer)):
        # Neither control waits for the signal. Only the delayed peer emits await_signal.
        problem = matched_causality(receiver, issuer, check_signal=False)
        if problem:
            return stop(problem)
    if any(r.get('other_dependencies') != [] for r in controls):
        return stop('competing CUDA wait or synchronization')
    if not out.get('activity_refusals'):
        out['sham_passed'] = all(
            interval_controls(a, b, tol, max(r['calibration']['host_gpu_error_ns'] for r in (a, b)))
            for a, b in ((early, sham), (early_peer, sham_peer)))
    problem = clock_problem((late,peer))
    if problem:
        return stop(problem)
    if out.get('activity_refusals'):
        return stop('unresolved activity ownership')
    e = max(r['calibration']['host_gpu_error_ns'] for r in (*controls,late,peer))
    before = lambda a,b: a+2*e < b
    if not out['sham_passed'] or not isolated:
        return stop('failed sham' if not out['sham_passed'] else 'previous disturbance not proven drained')
    p,remote,local,_ = [edges(late,r) for r in ROLES]
    lo,hi = (late['completion'][k] for k in ('lower','upper'))
    origin,base = late['post']['start'],early['post']['start']
    opportunity = max(edges(early,r)[3] for r in ROLES)-base
    out['work_ns'] = [lo,hi]
    out['opportunity_margin_ns'] = lo-origin-opportunity-4*e
    # Do not decide either side of a censored release at the drain.
    drain = late['drain']; post = late['post']
    # Only the peer sleeps, between observing the receiver signal and entering its own post.
    # Check the retained native order before interpreting that gate as an intervention.
    sig, psig = late['signals'], peer['signals']
    if (len(sig.get('signal', [])) != 1 or sig.get('delay') or sig.get('await_signal') or
            sig['signal'][0]['end'] > post['start'] or
            any(len(psig.get(k, [])) != 1 for k in ('signal', 'await_signal', 'delay'))):
        return stop('invalid peer gate or receiver signal')
    seen, wait, gate = (psig[k][0] for k in ('signal', 'await_signal', 'delay'))
    if not seen['end'] <= wait['start'] <= wait['end'] <= gate['start'] < gate['end'] <= peer['post']['start']:
        return stop('invalid peer gate or receiver signal')
    mismatch = matched_causality(late, peer)
    if mismatch:
        return stop(mismatch)
    if not before(drain['start'],lo):
        return stop(NO_OPPORTUNITY if hi-origin-opportunity+4*e < 0 else UNCERTAIN)
    delay, remaining, baseline = raw_intervention(early, late, peer)
    if delay[1] < spec['delay_ns']:
        return stop('imposed peer delay not observed')
    if min(spec['delay_ns'], remaining[1]) < baseline[0] or hi-origin-opportunity+4*e < 0:
        return stop(NO_OPPORTUNITY)
    if delay[0] < spec['delay_ns'] or min(spec['delay_ns'], remaining[0]) <= baseline[1] or out['opportunity_margin_ns'] <= 0:
        return stop(UNCERTAIN)
    if any(r.get('other_dependencies') != [] for r in (late, peer)):
        return stop('competing CUDA wait or synchronization')
    if not before(max(post['end'],p[1]),lo) or post['end']-origin-(early['post']['end']-base)+4*e >= tol:
        return stop(STALL)
    if out['activities']['late-peer']['definite_kernel_intersections']:
        out['lane'] = 'independent-streams'
    # Work polling/sync must identify this grouped Work. A slow host range alone is not a hold.
    sync = any(work_synchronizes(a, late) and before(a['start'],lo) and (before(hi,a['end']) or
               (hi == a['end'] and 'corr' in a and late['completion'].get('upper_sync_corr') == a['corr']))
               for a in late['wait_apis'])
    if before(drain['end'],lo):
        out['host_hold'] = False
    elif (before(hi,drain['end']) and before(p[1],drain['start']) and
          all(before(drain['end'],edges(late,r)[0]) for r in ROLES if r!='partial.0') and
          ((settings['blocking_wait'] and late['completion']['poll']) or sync)):
        out['host_hold'] = True
    ep = edges(early,'partial.0')
    normal = all(abs((p[j]-origin)-(ep[j]-base))+4*e < tol for j in range(4))
    if normal and before(p[3],lo):
        out['post_hold'] = False
    elif (not late['other_dependencies'] and before(hi,p[2]) and abs((p[0]-origin)-(ep[0]-base))+4*e < tol and
          any(start-origin-(ep[2]-base)+4*e < tol and end-start-2*e >= spec['delay_ns']-tol and
              end-origin-opportunity > 4*e and before(end,p[2]) and p[2]-end-(ep[2]-ep[0])+4*e < tol
              for start, end in nccl_chains(late))):
        out['post_hold'] = True
    if not out['lane'] and out['post_hold'] is False and out['host_hold'] is False and before(remote[1],lo):
        if before(local[3],lo):
            out['lane_observation'] = 'ready-stream'
        elif (before(local[1],lo) and before(remote[3],local[2]) and local[2]-remote[3]+2*e < tol
              and not late['other_dependencies']):
            out['lane_observation'] = 'queue-held'
    return out


def interval_verdicts(witness, *, exclusions=None, allow_calibration=False):
    plan = witness['plan']
    case = verify_design(plan, allow_calibration=allow_calibration)
    verify_witness_binding(case, plan, witness, exclusions=exclusions)
    return _bound_interval_verdicts(witness)


def _bound_interval_verdicts(witness):
    plan = witness['plan']; ranks = witness['ranks']
    spec = plan['spec']; budget = spec['clock_error_ns']
    rows = {(int(rank),r['slot']):checked_mixed_row(r, blocking=data['settings']['blocking_wait'])
            for rank,data in ranks.items() for r in data['invocations']}
    groups = defaultdict(dict); disturbances = {}
    for t in plan['trials']:
        rank, slot = t['receiver'], t['slot']
        a = rows[rank,slot]
        b = rows.setdefault((t['peer'],slot), {'unresolved':'missing control peer endpoint'})
        groups[rank,t['mb'],t['inv']][t['condition']] = (a,b)
        if t['condition'] != 'late-peer':
            continue
        # Unknown endpoints cannot exonerate even a trial in another Nsight session.
        starts, ends = [], []
        for r in (a,b):
            c = r.get('calibration')
            if ('unresolved' in r or len(r.get('signals', {}).get('signal', [])) != 1 or not isinstance(c, dict) or type(c.get('isolation_error_ns')) is not int
                    or c['isolation_error_ns'] > budget):
                break
            off_lo,off_hi = c['host_offset_ns']; e = c['host_gpu_error_ns']
            starts.append(r['signals']['signal'][0]['start']+off_lo-e)
            ends.append(max(r['completion']['upper'],r['join']['end'],*(edges(r,k)[3] for k in ROLES))+off_hi+e)
        disturbances[slot] = (min(starts),max(ends)) if len(ends)==2 else None
    dirty = set()
    for i,(slot,x) in enumerate(disturbances.items()):
        for other,y in list(disturbances.items())[i+1:]:
            if x is None or y is None or not (x[1]<y[0] or y[1]<x[0]):
                dirty.update((slot,other))
    result = defaultdict(list)
    for (rank,mb,inv),g in groups.items():
        early,late,sham = (g[c][0] for c in CONDITIONS)
        d = interval_decision(early,late,sham,g['late-peer'][1],g['undisturbed'][1],g['sham'][1],ranks[str(rank)]['settings'],spec,
                              disturbances[late['slot']] is not None and late['slot'] not in dirty)
        result[str(rank)].append(dict(mb=mb,inv=inv, slots=[early['slot'],late['slot'],sham['slot']],**d))
    endpoints = defaultdict(list)
    for t in plan['trials']:
        receiver_trial = next(v for v in result[str(t['receiver'])] if t['slot'] in v['slots'])
        for role in ('receiver','peer'):
            rank = t[role]; row = rows[rank,t['slot']]
            observation = dict(rank=rank, slot=t['slot'], role=role, condition=t['condition'],
                               same_device_error_ns=(row.get('device_calibration') or {}).get('same_device_error_ns'),
                               receiver_sham_passed=receiver_trial['sham_passed'], isolated=receiver_trial['isolated'])
            try:
                observation.update(device_observation(row,budget))
            except ValueError as exc:
                observation['unclassified'] = str(exc)
            endpoints[str(rank)].append(observation)
    return {rank:dict(trials=trials, endpoints=endpoints[rank], serial_sum_falsified=any(
                o.get('definite_kernel_intersections') for o in endpoints[rank]), serial_policy_qualified=False)
            for rank,trials in result.items()}
