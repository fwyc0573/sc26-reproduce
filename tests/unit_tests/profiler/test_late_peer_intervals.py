"""Ticket 05 CPU contracts: the archived policy, measured clocks, typed witness and bound graph."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import sys

import pytest

H = Path(__file__).resolve().parents[2]/'integration/megatron_fidelity'
sys.path.insert(0,str(H))
sys.path.insert(0,str(H.parents[2]/'megatron-sim-engine'))
from context_budget import ATTENTION_STRATEGIES, AttentionGraph, ForwardLanes
from context_readiness import ReadinessBudget, interval_peer_report, interval_policy, policy
from late_peer_plan import (CALIBRATION_PURPOSE, NCCL_TRANSPORT_ENV, PURPOSE, INTERVAL_RULE, check_attention_path, decision_spec_sha256, design, digest, protocol, rank_trials,
                            seal, verify_design)
from late_peer_profile import measured_bounds
from late_peer_rule import interval_verdicts, overlap_inventory
import report_late_peer as reader
from run_late_peer import verify_worker_environment
from submit_late_peer import structural_recipe
from target_timing_cases import get_case


def plan(*, calibration_only=False):
    return design(json.loads((H/'frozen_cases/late_peer_s4096_pp4_det.json').read_bytes()),'unit', calibration_only=calibration_only)


def settings(p,rank):
    env = p['spec']['environment']
    return dict(nccl_options_blocking=1, transport=dict.fromkeys(NCCL_TRANSPORT_ENV), group=rank_trials(p,rank)[0]['members'], environment=env, pid=100+rank,
                blocking_wait=(env['TORCH_NCCL_BLOCKING_WAIT'] or env['NCCL_BLOCKING_WAIT'] or '0') == '1',
                wait_timeout='kNoTimeout', group_timeout_s=60, nccl_sha256='8'*64, nccl_build=[2,28,9],
                nccl_runtime=[2,28,9], te=p['spec']['te_version'], device='NVIDIA H800', uuid=f'uuid-{rank}',
                spec_sha256=decision_spec_sha256(p['spec']),
                attention_setting=dict(environment='0',torch_deterministic=False,modules=[True]*8),
                dispatch=dict(format='sbhd',backend='1', k=[2,1024,1,32,128], v=[2,1024,1,32,128],
                              deterministic=True,mask='causal',fp8=False,a2a_size=1,dropout=0))


def calibration():
    def marker(t):
        return dict(gpu_ns=[t,t+2],raw_ns=[t-1,t+3])
    return dict(anchors=[[a,a+2,a+1] for a in (1,15,30,230,300)],
                markers={k:marker(t) for k,t in zip(('train0','held','train1'),(9,240,270))},
                raw_resolution_ns=1,span_ns=[20,228])


def test_measured_clock_bounds():
    c=calibration(); bounds=measured_bounds(c)
    assert 0<bounds['same_device_error_ns']<bounds['host_gpu_error_ns']<=bounds['isolation_error_ns']<1000
    for m in c['markers'].values():
        m['raw_ns']=[v+1800 for v in m['raw_ns']]
    assert measured_bounds(c)['host_gpu_error_ns']>1000
    c=calibration(); c['anchors'][2]=[30,2150,31]; c['anchors'][3:]=[[2200,2202,2201],[2300,2302,2301]]
    assert measured_bounds(c)['host_gpu_error_ns']>1000
    c=calibration(); c['anchors'][-1][-1]+=15
    with pytest.raises(ValueError,match='drift'): measured_bounds(c)
    c=calibration(); del c['markers']['held']
    with pytest.raises(ValueError,match='missing calibration'): measured_bounds(c)


def test_clock_markers_must_match_sql_device_and_fence():
    from late_peer_profile import clock_evidence, Missing
    c=calibration(); conn=sqlite3.connect(':memory:'); conn.executescript('''
      create table StringIds(id,value); insert into StringIds values(1,'cudaLaunchKernel'),(2,'cudaDeviceSynchronize'),(3,'spin_kernel');
      create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
      create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,eventId,streamId);
      create table CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,contextId,deviceId,start,end,shortName,streamId);
      create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
      insert into TARGET_INFO_CUDA_CONTEXT_INFO values(22,1,3);''')
    pid=22<<24; tid=pid+22; scopes=[]; block={}
    for i,(name,(a,b)) in enumerate(zip(('before','train0','pre','post','held','train1','after'),
                                         [(1,3),(5,14),(15,17),(230,232),(236,247),(266,277),(300,302)])):
        scopes.append(dict(start=a,end=b,tid=tid,fields=dict(run='run',rank='3',step='5',name=name)))
        if name in c['markers']:
            k=c['markers'][name]; x,y=k['gpu_ns']; block[name]=k['raw_ns']
            conn.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',
                             [(a,a+1,tid,i*2,1),(a+2,b,tid,i*2+1,2)])
            conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,1,3,?,?,3,9)',(pid,i*2,x,y))
            conn.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,1,null,0)',(pid,i*2+1))
        else: block[name]=a+1
    row=dict(clock=31,clock_range=dict(start=30,end=32), nccl=[dict(start_ns=45,end_ns=100,device=3,context=1)],
             roles={},completion=dict(lower=100,upper=128))
    def run():
        return clock_evidence(conn,scopes,dict(settings=dict(pid=22),calibration={'5':block},raw_resolution_ns=1),
                              dict(run='run'),3,5,dict(start=20,end=228,tid=tid),row)
    assert run()['host_gpu_error_ns'] < 1000
    conn.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where start=240')
    with pytest.raises(Missing,match='dropped'): run()


def test_archived_witness_replays_byte_identically():
    path=Path(__file__).parent/'fixtures/seq256_late_peer_v1.json.gz'
    w=json.loads(gzip.decompress(path.read_bytes()))
    decisions=reader.replay(w)
    assert sha256((json.dumps(decisions,indent=2)+'\n').encode()).hexdigest()=='d0a14705bb3e1bca0b1175426f21944e66d5bef7e8030b5db02dfed8eb350369'
    with pytest.raises(ValueError,match='historical'): interval_peer_report(w)
    for value in (w['plan']['run'], w['receipt_sha256'], w['ranks']['0']['raw_sha256']['rank0.sqlite']):
        with pytest.raises(ValueError,match='reused acceptance'): reader.replay(w,exclusions={'excluded':[value]})
    assert reader.replay(w,exclusions={'excluded':['other-run']}) == decisions


def test_fresh_seq256_plan_uses_modern_observer():
    from submit_late_peer import prepare
    p = prepare(H/'frozen_cases/late_peer_trials.json','freshseq256r10')
    assert verify_design(p).name == 'dense_te_cp2' and len(p['trials']) == 24
    assert p['rule'] == INTERVAL_RULE and p['registered_policy_eligible'] is True
    archived = json.loads(gzip.decompress((Path(__file__).parent/'fixtures/seq256_late_peer_v1.json.gz').read_bytes()))
    assert not archived['plan'].get('rule') and archived['plan']['run'] != p['run']
    with pytest.raises(ValueError, match='ineligible'):
        verify_design(archived['plan'] | {'registered_policy_eligible': False})


def test_registered_case_recipe_and_runtime_readback(tmp_path):
    p=plan(); case=verify_design(p); s=settings(p,3); check_attention_path(case,3,s)
    for key,value in [('environment','1'),('modules',[True]*7+[False]),('torch_deterministic',True)]:
        bad=deepcopy(s);bad['attention_setting'][key]=value
        with pytest.raises(ValueError): check_attention_path(case,3,bad)
    env = dict(NVTE_ALLOW_NONDETERMINISTIC_ALGO='0', CUDA_DEVICE_MAX_CONNECTIONS='1')
    verify_worker_environment(p, env)
    for wrong in (dict(NVTE_ALLOW_NONDETERMINISTIC_ALGO='1'), dict(CUDA_DEVICE_MAX_CONNECTIONS='8')):
        with pytest.raises(ValueError, match='inherited'): verify_worker_environment(p, env | wrong)
    default=next((H.parents[2]/'task_memory').glob('task*/target_dense_te_cp2_s4096_pp4_exchanges_submission_*.json'))
    (tmp_path/f'{case.prefix}_exchanges_submission_{case.native_marker}.json').write_bytes(default.read_bytes())
    with pytest.raises(ValueError,match='foreign'): structural_recipe(case,[tmp_path])


def activity(a,b,stream,i,issue=0,kind='kernel', api_ns=1):
    return dict(activity=kind,activity_id=i,correlation_id=i+1,stream=stream,start_ns=a,end_ns=b,launch_ns=issue,api_end=issue+api_ns,
                kernel='attention',api_name={'kernel':'cudaLaunchKernel','memcpy':'cudaMemcpyAsync','memset':'cudaMemsetAsync'}[kind])


def test_pair_inventory_is_complete_and_order_independent():
    a,b,c,d = (activity(x,y,s,i) for i,(x,y,s) in enumerate([(1,9,7),(10,25,13),(15,23,7),(30,32,13)]))
    row=dict(roles={'partial.0':[a,dict(c,activity='memcpy',api_name='cudaMemcpyAsync')],'partial.1':[b],'correction.0':[c],'correction.1':[d]},
             nccl=[activity(1,2,22,4)])
    first=overlap_inventory(row,1);row['roles']['partial.0'].reverse();assert first==overlap_inventory(row,1)
    assert [[v['margin_ns'] for v in first[k]] for k in ('definite_kernel_intersections','definite_memory_intersections','ambiguous_pairs')]==[[8],[8],[-1]]


def certify_fixture(row, probes=None):
    from late_peer_profile import device_error
    work = row['nccl'] + [k for ks in row['roles'].values() for k in ks]
    for k in work:
        k.update(device=row['rank'],context=1)
    if probes is None:
        lo,hi = min(k['start_ns'] for k in work), max(k['end_ns'] for k in work)
        probes = zip(('train0','held0','train1','held1','train2'),(lo-50,lo-40,lo-30,hi+30,hi+50))
    markers={}; tid=row['invocation']['tid']+22
    for i,(name,t) in enumerate(probes):
        corr = 1000*row['slot']+2*i
        markers[name]=dict(device=row['rank'],context=1,stream=70,kernel='spin_kernel',gpu_ns=[t,t+2],corr=corr,
            api_bracket_ns=[t-2,t+4],launch=dict(name='cudaLaunchKernel',result=0,start=t-2,end=t-1,tid=tid,corr=corr),
            fence=dict(name='cudaStreamSynchronize',result=0,start=t,end=t+4,tid=tid,corr=corr+1))
    row.update(device_ownership_proven=True,device_calibration=dict(markers=markers,same_device_error_ns=device_error(row,markers)))


def synthetic_chain(row):
    # Place the retained calls inside the current synthetic scopes, including
    # fixtures that move an entire post to model issuer descheduling.
    def api(name, corr, start):
        return dict(name=name, corr=corr, start=start, end=start+1, result=0, tid=row['invocation']['tid'],
                    table='CUPTI_ACTIVITY_KIND_RUNTIME', rowid=corr+1)
    c = row['completion']; row['group_end'] = dict(row['post'])
    c['record']['call'] = api('cudaEventRecordWithFlags', 71, row['group_end']['end']-2)
    wait = api('cudaStreamWaitEvent', 72, row['drain']['start']+1999)
    c['wait'].update(call=wait, interval=None)
    # Model an observed NCCL-stream successor for the synthetic release window.
    t = c['record']['call']['end'] + 1
    c['successor'] = dict(table='CUPTI_ACTIVITY_KIND_KERNEL', api_name='cudaLaunchKernel', api_result=0, corr=75, stream=22, start=c['upper'],
                          end=c['upper']+1, api=[t, t+1, row['invocation']['tid']])
    row['wait_apis'] = [wait, *(a for a in row['wait_apis'] if a['name'] != 'cudaStreamWaitEvent')]
    start = row['join']['start']
    row['join_apis'] = [api('cudaEventRecord', 73, start+1), api('cudaStreamWaitEvent', 74, start+3)]
    row['join_event'] = dict(context=1, device=row['rank'], source=13, destination=7, event=2, record=73, wait=74)


def calibrate_trial(row, *, spacing=None, raw_offset=0):
    from late_peer_profile import trial_stamps
    if 'call' not in row['completion']['record']:
        synthetic_chain(row)
    times = trial_stamps(row['invocation'], row, sampler_tid=row['invocation']['tid']+22)
    lo, hi = times[0], times[-1]
    groups = []
    for t in (times if spacing is None else [*range(lo, hi, spacing), hi]):
        if not groups or t - groups[-1] > 64:  # Keep neighboring probes disjoint.
            groups.append(t)
    probes = [(f'{kind}{i}', t+shift) for i,t in enumerate(groups) for kind,shift in [('train',-26),('held',-12)]]
    certify_fixture(row, [*probes, (f'train{len(groups)}', hi+20)])
    anchors = [[t-42,t-40,t-41+raw_offset] for t in groups] + [[hi+39,hi+41,hi+40+raw_offset]]
    c = dict(endpoint_ns=times, span_ns=[lo,hi], raw_resolution_ns=1, anchors=anchors,
             markers={n:m | {'raw_ns':[x+raw_offset for x in m['api_bracket_ns']]}
                      for n,m in row['device_calibration']['markers'].items()})
    row['calibration'] = c | measured_bounds(c, issuer=row)


def witness(scenario, *, spacing=None, stage_offset=0, bracket_ns=20, calibration_only=False):
    p=plan(calibration_only=calibration_only); scale=p['spec']['delay_ns']//100
    ranks={}
    for rank in range(8):
        state = settings(p,rank); pid = state['pid']; issuer_tid = (pid << 24) + pid
        files = [f'rank{rank}.{ext}' for ext in ('nsys-rep', 'sqlite', 'json')] + [f'nccl.node.{pid}.log']
        rows=[];ranks[str(rank)]=dict(settings=state,invocations=rows,raw_sha256={name:seal(name) for name in files})
        for t in rank_trials(p,rank):
            slot=t['slot'];late=t['condition']=='late-peer';base=(1 if scenario=='dirty' else slot+1)*500*scale
            gated = late and rank == t['peer']
            early=not late or gated; host=not early and scenario=='host'; time=lambda x:base+x*scale
            role={}; rows.append(r:=dict(slot=slot,rank=rank,roles=role,priorities={'7':0,'13':0,'22':0},nccl=[activity(time(11),time(20 if early else 199),22,9,time(10),api_ns=2500)],
                invocation=dict(start=base,end=time(295),tid=issuer_tid,run=p['run'],trial=seal(t),settings_sha256=seal(state)),
                clock_range=dict(start=time(4),end=time(4)+bracket_ns,tid=issuer_tid,fields={'event':'clock'}),
                post=dict(start=time(10),end=time(12),tid=issuer_tid),drain=dict(start=time(24 if early else 120),end=time(26 if early else 215 if host else 122),tid=issuer_tid),join=dict(start=time(289),end=time(290),tid=issuer_tid),
                completion=dict(lower=time(20 if early else 199),upper=time(22 if early else 201),poll=None),wait_apis=[],other_dependencies=[],
                signals=dict(signal=[] if t['condition']=='undisturbed' else [dict(start=time(6),end=time(7),tid=issuer_tid)],
                             await_signal=[dict(start=time(7),end=time(8),tid=issuer_tid)] if gated else [],
                             delay=[dict(start=time(8),end=time(110),tid=issuer_tid)] if gated else [])))
            def add(k,spans,stream,issue):
                role[k]=[activity(time(a),time(b),stream,i+10*len(role),time(issue+i),api_ns=2500) for i,(a,b) in enumerate(spans)]
            add('partial.0',[(15,19)],7,13);add('partial.1',[(30,35)] if early else [(219 if host else 210,221 if host else 212),(239,240)],13,28 if early else 216 if host else 125)
            add('correction.0',[(38,43)] if early else [(250,255)] if host else [(183,188)] if scenario=='ready' else [(238,244)] if scenario in ('real','dirty','copy') else [(220,225)],7,36 if early else 246 if host else 180)
            add('correction.1',[(48,51)] if early else [(260,270)],13,46 if early else 251)
            if late and scenario=='copy': role['correction.0'][0].update(activity='memcpy', api_name='cudaMemcpyAsync')
            if early and scenario=='control-straddle':r['completion']['upper']=time(25)
            r['nccl'][0]['kernel'] = 'ncclDevKernel_SendRecv'
            r['completion'].update(record=dict(context=1, device=rank, stream=22),
                wait=dict(context=1, device=rank, stream=13, event=1, call={'end':r['drain']['start']+2000}))
            for k in [*r['nccl'], *(k for items in role.values() for k in items)]:
                k['launch_tid'] = issuer_tid
            if gated:
                # The delayed peer issues its ordinary work after sleeping. Signal/clock stay before the gate.
                for obj, fields in [(r['post'], ('start','end')), (r['drain'], ('start','end')),
                                    (r['completion'], ('lower','upper')), (r['completion']['wait']['call'], ('end',))]:
                    for key in fields: obj[key] += 102*scale
                for k in [*r['nccl'], *(k for ks in role.values() for k in ks)]:
                    for key in ('start_ns','end_ns','launch_ns','api_end'): k[key] += 102*scale
            if host:r['wait_apis']=[dict(start=time(125),end=time(210),name='cudaEventSynchronize',tid=issuer_tid,
                table='CUPTI_ACTIVITY_KIND_RUNTIME',rowid=81,corr=80,work_sync=True,sync_kind='event',context=1,device=rank,event=1,stream=0xffffffff,result=0)]
            if late and not early and scenario=='straddle':
                r['nccl'][0]['end_ns'] = time(119)
                r['completion'].update(lower=time(119),upper=time(121))
            offset = stage_offset if rank in (2,3) else 0
            r['clock'] = time(4) + bracket_ns//2 + offset
            calibrate_trial(r, spacing=spacing, raw_offset=offset)
    cards = [f'NVIDIA H800, GPU-uuid-{rank}, 0x232410DE, 570.124.06' for rank in range(8)]
    w=dict(reader=reader.INTERVAL_READER,rule=p['rule'],plan=p,ranks=ranks,cards=cards,excluded=[],
           job="unit-job", profiles_sha256=seal("profiles"), receipt_sha256=seal("receipt"),
           plan_sha256=sha256((json.dumps(p,indent=2)+'\n').encode()).hexdigest())
    w['witness_sha256']=seal(w);w['verdicts']=interval_verdicts(w, allow_calibration=calibration_only)
    return w


@pytest.mark.parametrize('name',['gapped','real','copy','host','ready','straddle','dirty','control-straddle'])
def test_typed_witness_to_scheduler(name):
    w=witness(name);spec=protocol(verify_design(w['plan'])); regime=policy(spec,interval_peer_report(w)); bound=ReadinessBudget({}, {},regime,{},'cpu-contract'); strategy=ATTENTION_STRATEGIES['p2p']
    assert not regime['serial_policy_qualified']
    assert regime['serial_sum_falsified'] == (name in ('dirty','real'))
    if name=='dirty':
        assert all(not t['isolated'] and t['sham_passed'] for r in w['verdicts'].values() for t in r['trials'])
    if name in ('dirty','straddle','control-straddle'):
        assert not regime['controls_admissible']
        with pytest.raises(ValueError,match='unresolved'): bound.bind_strategy(strategy)
        return
    assert regime['controls_admissible']
    assert regime['peer_holds']==dict(partial_start=False,drain_return=name=='host')
    if name=='real':
        assert regime['policy']==ForwardLanes.INDEPENDENT.value
        choices=[None]
    else:
        assert regime['policy'] is None
        with pytest.raises(ValueError,match='unresolved lane'): bound.bind_strategy(strategy)
        if name == 'ready':
            assert regime['ordered_lane_falsified']
            with pytest.raises(ValueError, match='issue order falsified'):
                bound.bind_strategy(strategy, lane_alternative=ForwardLanes.ORDERED)
            choices=[ForwardLanes.INDEPENDENT,ForwardLanes.READY]
        else:
            assert not regime['ordered_lane_falsified']
            choices=[ForwardLanes.INDEPENDENT,ForwardLanes.ORDERED]
    for alternative in choices:
        measured=bound.bind_strategy(strategy,lane_alternative=alternative)
        graph=AttentionGraph('w',{0:SimpleNamespace(cmd_uid='cmd',attention_phase='forward')},lambda *_:1)
        graph.arrivals[0]=0
        def post(g,suffix,uses,exchanges):
            return {0:[]},{0:[g.node('test_release',0,suffix,[uses[0]],50)] if exchanges else []}
        measured.build(graph,'forward',{0:{0:True}},degree=2,post=post);graph.schedule(None,None)
        assert graph.forward_lanes==(alternative or ForwardLanes.INDEPENDENT)
        drains=[n for n in graph.nodes.values() if n['kind']=='drain_return']
        assert bool(drains)==(name=='host')
        if drains:assert drains[0]['required_releases'] and drains[0]['release_ms']>=50


def test_over_budget_mapping_preserves_only_same_device_observation():
    w = witness('real')
    late_slots = {t['slot'] for t in w['plan']['trials'] if t['condition'] == 'late-peer'}
    for data in w['ranks'].values():
        for r in data['invocations']:
            if r['slot'] not in late_slots:
                continue  # Control calibration is independent of this perturbation.
            c = r['calibration']
            c['raw_resolution_ns'] = 2000
            c.update(measured_bounds(c, issuer=r))
    reseal(w); result = interval_verdicts(w)
    assert all(t['serial_sum_falsified'] and not t['isolated'] and t['lane'] is None
               and t['sham_passed'] and t['reason']=='host/device clock error exceeds budget'
               for d in result.values() for t in d['trials'])


def test_reader_rejects_one_discrepant_rank():
    w = witness('real')
    w['ranks']['7']['settings']['attention_setting']['modules'][3] = False
    w['witness_sha256'] = seal({k:v for k,v in w.items() if k not in ('verdicts','witness_sha256')})
    with pytest.raises(ValueError,match='Resolved attention modules'): reader.replay(w)


def test_one_overlapping_rank_falsifies_serial_without_fixing_every_lane():
    w = witness('gapped')
    w['ranks']['0'] = witness('real')['ranks']['0']
    w['witness_sha256'] = seal({k:v for k,v in w.items() if k not in ('verdicts','witness_sha256')})
    w['verdicts'] = interval_verdicts(w)
    regime = policy(protocol(verify_design(w['plan'])), interval_peer_report(w))
    assert regime['serial_sum_falsified'] and regime['controls_admissible'] and regime['policy'] is None
    bound = ReadinessBudget({}, {},regime,{},'cpu-contract')
    with pytest.raises(ValueError, match='serial sum falsified'):
        bound.bind_strategy(ATTENTION_STRATEGIES['p2p'], lane_alternative=ForwardLanes.ORDERED)


def test_control_overlap_does_not_identify_host_held_late_lanes():
    w = witness('host')
    controls = {t['slot'] for t in w['plan']['trials'] if t['condition'] != 'late-peer'}
    for d in w['ranks'].values():
        for r in d['invocations']:
            if r['slot'] in controls:
                r['roles']['partial.1'][0]['end_ns'] = r['roles']['correction.0'][0]['end_ns']
                calibrate_trial(r)
    w['witness_sha256'] = seal({k:v for k,v in w.items() if k not in ('verdicts','witness_sha256')})
    w['verdicts'] = interval_verdicts(w)
    regime = policy(protocol(verify_design(w['plan'])), interval_peer_report(w))
    assert regime['controls_admissible'] and regime['serial_sum_falsified']
    assert regime['policy'] is None and regime['peer_holds'] == dict(partial_start=False,drain_return=True)


def test_frozen_delay_endpoint_calibration():
    delay = plan()['spec']['delay_ns']; assert delay == 25_000_000
    c=dict(anchors=[[x,x+2,x+1] for x in [0,100,delay+100,delay+300]],
        markers={k:dict(gpu_ns=[t,t+2],raw_ns=[t-1,t+3]) for k,t in
                 [('train0',10),('held0',30),('train1',70),('train2',delay+180),('held1',delay+200),('train3',delay+240)]},
        raw_resolution_ns=1,span_ns=[50,delay+50],endpoint_ns=[50,delay+50])
    b=measured_bounds(c)
    assert max(b[k] for k in ('same_device_error_ns','host_gpu_error_ns','isolation_error_ns')) < 1000
    wide=deepcopy(c)
    for m in wide['markers'].values():
        a,b=m['gpu_ns'];m.update(raw_ns=[a-3000,b+3000],api_bracket_ns=[a-2,b+2])
    assert measured_bounds(wide)['host_gpu_error_ns']<1000
    # A held-out marker whose CPU and GPU timestamps disagree cannot support the mapping.
    a,b=wide['markers']['held1']['gpu_ns'];wide['markers']['held1']['api_bracket_ns']=[a+5000,b+5002]
    with pytest.raises(ValueError,match='causal bracket'):measured_bounds(wide)
    # A timestamp in the unsampled middle cannot inherit endpoint precision.
    c['endpoint_ns'].insert(1,delay//2)
    assert measured_bounds(c)['host_gpu_error_ns'] > 1000
    c['endpoint_ns'].pop(1)
    for m in c['markers'].values():
        if m['gpu_ns'][0]>delay: m['raw_ns']=[x+5000 for x in m['raw_ns']]
    assert measured_bounds(c)['host_gpu_error_ns'] > 1000


def test_frozen_controls_admit_stable_clock_and_refuse_drift():
    from late_peer_profile import trial_stamps
    from late_peer_rule import interval_decision
    w=witness('host'); spec=plan()['spec']; t=next(t for t in w['plan']['trials'] if t['condition']=='late-peer')
    slots=next(d['slots'] for d in w['verdicts'][str(t['receiver'])]['trials'] if t['slot'] in d['slots'])
    def row(rank,slot):return next(r for r in w['ranks'][str(rank)]['invocations'] if r['slot']==slot)
    early,late,sham=(row(t['receiver'],slot) for slot in slots); peer=row(t['peer'],t['slot'])
    for r in (early,late,sham,peer):
        times=trial_stamps(r['invocation'],r)
        # Training and held-out probes local to the actual endpoints, not uniform precision over idle gaps.
        markers={};anchors=[]
        for i,x in enumerate(times):
            if anchors and x-50 <= anchors[-1][1]:
                continue  # Nearby endpoints share these probes (e.g. the 20 ns issuer bracket).
            anchors.extend([[x-50,x-48,x-49],[x+48,x+50,x+49]])
            for k,n in [(f'train{2*i}',-30),(f'held{i}',-15),(f'train{2*i+1}',20)]:
                markers[k]=dict(gpu_ns=[x+n,x+n+2],raw_ns=[x+n-1,x+n+3])
        c=dict(anchors=anchors,markers=markers,raw_resolution_ns=1,endpoint_ns=times,span_ns=[times[0],times[-1]])
        r['calibration']=c|measured_bounds(c, issuer=r)
        assert max(r['calibration'][k] for k in ('same_device_error_ns','host_gpu_error_ns','isolation_error_ns'))<spec['clock_error_ns']==1000
    gate,=peer['signals']['delay'];assert gate['end']-gate['start']>=spec['delay_ns']==25_000_000
    def decision():return interval_decision(early,late,sham,peer,row(t['peer'],slots[0]),row(t['peer'],slots[2]),w['ranks'][str(t['receiver'])]['settings'],spec,True)
    assert decision()['reason'] is None and decision()['host_hold'] is True
    # 200 ppm relative GPU drift beginning at the gate; the allowed drift envelope is 500 ppm.
    c=peer['calibration']
    for m in c['markers'].values():
        shift=max(m['gpu_ns'][0]-gate['start'],0)//5000;m['raw_ns']=[v+shift for v in m['raw_ns']]
    c.update(measured_bounds(c, issuer=peer));assert c['host_gpu_error_ns']>1000
    assert decision()['host_hold'] is None and decision()['reason']=='host/device clock error exceeds budget'


def test_both_roles_keep_only_proven_device_overlap():
    w=witness('gapped'); t=next(t for t in w['plan']['trials'] if t['condition']=='late-peer')
    for rank in t['members']:
        row=next(r for r in w['ranks'][str(rank)]['invocations'] if r['slot']==t['slot'])
        if rank==t['peer']:
            start=row['roles']['partial.1'][-1]['start_ns']
            row['roles']['correction.0'][0].update(start_ns=start-100,end_ns=start+300)
            calibrate_trial(row); peer=row
    reseal(w); v=interval_verdicts(w)
    assert v[str(t['peer'])]['serial_sum_falsified'] and not v[str(t['receiver'])]['serial_sum_falsified']
    rec=next(x for x in v[str(t['receiver'])]['trials'] if t['slot'] in x['slots']);assert rec['lane'] is None
    peer.update(unresolved='missing Work',device_ownership_proven=True);del peer['completion']
    reseal(w); v=interval_verdicts(w);o=next(x for x in v[str(t['peer'])]['endpoints'] if x['slot']==t['slot'])
    assert o['role']=='peer' and o['definite_kernel_intersections'] and not o['isolated'] and o['receiver_sham_passed']
    del peer['device_ownership_proven']; reseal(w); assert not interval_verdicts(w)[str(t['peer'])]['serial_sum_falsified']


def test_tight_work_bound_requires_matching_source_and_separate_drain_margin():
    w=witness('host');t=next(t for t in w['plan']['trials'] if t['condition']=='late-peer')
    r=next(r for r in w['ranks'][str(t['receiver'])]['invocations'] if r['slot']==t['slot']);_,sync=r['wait_apis']
    def hold():
        synthetic_chain(r); calibrate_trial(r); reseal(w)
        return next(x for x in interval_verdicts(w)[str(t['receiver'])]['trials'] if t['slot'] in x['slots'])['host_hold']
    sync['corr']=80; r['completion'].update(upper=sync['end'],upper_sync_corr=80);assert hold() is True
    r['completion']['upper_sync_corr']=81;assert hold() is None
    r['completion']['upper_sync_corr']=80;r['drain']['end']=sync['end']+1;assert hold() is None


def test_release_opportunity_uses_both_endpoints():
    from late_peer_rule import UNCERTAIN, NO_OPPORTUNITY, matched_causality, interval_decision
    group = decision_group(witness('host')); early, r, sham, peer, *_, spec = group
    # Place the control opportunity near the end of the gate. A receiver completion
    # at that boundary can then have been caused by the peer's post.
    duration = spec['delay_ns'] - 100
    for row in (early, sham):
        row['roles']['correction.1'][0]['end_ns'] = row['post']['start'] + duration
        calibrate_trial(row)
    gate_end = peer['signals']['delay'][0]['end']; peer['post'].update(start=gate_end, end=gate_end+5)
    r['drain']['start'] = r['post']['end']+500; boundary = r['post']['start']+duration
    for lo,hi,offset,reason in [(-500,-300,-2000,NO_OPPORTUNITY),(20,100,-145,UNCERTAIN),(300,500,0,None)]:
        peer['clock'] = peer['clock_range']['start']+10+offset; synthetic_chain(peer); calibrate_trial(peer, raw_offset=offset)
        r['completion'].update(lower=boundary+lo, upper=boundary+hi); synthetic_chain(r); calibrate_trial(r)
        assert matched_causality(r,peer) is None
        assert interval_decision(*group, isolated=True)['reason'] == reason


@pytest.mark.parametrize('fault',['matched','wrong poll','wrong context','wrong instance','wrong join','overwrite','anonymous','poll device','join device'])
def test_modern_event_source_contradictions(tmp_path,fault):
    from test_late_peer_native import schedule,recording
    from late_peer_profile import profile
    p=design(schedule()['spec'] | {'rule':INTERVAL_RULE}, 'fixture');db=tmp_path/'events.sqlite';native=recording(db,p,0,'poll')
    with sqlite3.connect(db) as c:
        if fault!='anonymous':
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION select 0,?,?,4294967295,(globalTid & ~16777215),correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where nameId=6',
                      (2 if fault=='wrong context' else 1,98765 if fault=='wrong poll' else 1))
            c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(100,2,0)')
            c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT select 0,1,?,13,(a.globalTid & ~16777215),a.correlationId,null from CUPTI_ACTIVITY_KIND_RUNTIME a join NVTX_EVENTS n on n.start<=a.start and a.end<=n.end and a.globalTid=n.globalTid where a.nameId=7 and n.text like ?',
                      (98765 if fault=='wrong join' else 2,'native-late-peer-order|event=join%'))
            if fault=='poll device':
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set deviceId=3 where streamId=4294967295')
            if fault=='join device':
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set deviceId=3 where eventId=2')
            if fault=='wrong instance':
                c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column eventSyncId')
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventSyncId=1000+2*(correlationId/100)+case when streamId=4294967295 then 1 else 0 end where eventId=1')
            if fault=='overwrite':
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select a.end+1,a.end+2,a.globalTid+1,90000+a.correlationId,1,0 from CUPTI_ACTIVITY_KIND_RUNTIME a join CUPTI_ACTIVITY_KIND_CUDA_EVENT e using(correlationId) where e.eventId=2')
                c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT select 0,1,2,13,globalPid,90000+correlationId,null from CUPTI_ACTIVITY_KIND_CUDA_EVENT where eventId=2')
    # Test the same decoder before the independent clock-evidence stage.
    from unittest.mock import patch
    with patch('late_peer_profile.clock_evidence',return_value={}):rows=profile(db,p,0,native)
    errors={r['unresolved'] for r in rows if 'unresolved' in r}
    if fault in ('matched','anonymous'):assert not errors and any(r['completion']['poll'] for r in rows)
    else:assert errors and all(any(x in e for x in ('poll contradicts','different Work recording','wrong join streams or event','overwritten','synchronization device contradicts')) for e in errors)


def test_sql_decoder_keeps_device_evidence_and_tight_sync_source(tmp_path):
    from test_late_peer_native import schedule,recording
    from late_peer_profile import profile
    from late_peer_rule import device_observation, work_synchronizes
    from unittest.mock import patch
    for scenario in ('duplicate Work record','host'):
        p=design(schedule()['spec'] | {'rule':INTERVAL_RULE}, 'fixture');db=tmp_path/(scenario+'.sqlite');native=recording(db,p,0,scenario)
        with sqlite3.connect(db) as c:
            c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where correlationId in (select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where (globalTid & 16777215)=101)')
        def calibrated(*args, **kwargs):
            certify_fixture(args[-1]);return dict(same_device_error_ns=3)
        with patch('late_peer_profile.clock_evidence',side_effect=calibrated):
            rows=profile(db,p,0,native)
        if scenario=='host':
            syncs=[(r,a) for r in rows for a in r['wait_apis'] if a.get('work_sync')];assert syncs
            for row, api in syncs:
                assert work_synchronizes(api, row) and api['sync_kind'] == 'event'
                assert api['event'] == row['completion']['wait']['event']
                assert not work_synchronizes(api | {'name':'cudaGetLastError'}, row)
            assert all(r['completion']['upper_sync_corr']==a['corr'] and r['completion']['upper']==a['end'] for r,a in syncs)
        else:
            missing=[r for r in rows if 'completion' not in r];assert missing
            assert all('no unique grouped Work' in r['unresolved'] and r['device_ownership_proven'] and
                       'definite_kernel_intersections' in device_observation(r,1000) for r in missing)


@pytest.mark.parametrize('rank',[0,7])
def test_h800_exporter_adapter(rank):
    """Optional immutable transport artifact; no writes, including to the exporter database."""
    from contextlib import closing
    from late_peer_profile import gpu_clock_marker,record_activities,sync_activities,Missing
    folder=Path('/data/ycfeng/tmp/t05-p2p-h800-1128a/capture');db=folder/f'rank{rank}.sqlite'
    if not db.is_file():pytest.skip('mirrored H800 transport capture unavailable')
    process=json.loads((folder/f'profile-{rank}.json').read_bytes())['settings']['pid']
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
        a,b,tid=c.execute('select start,end,globalTid from NVTX_EVENTS where text like ? order by start limit 1',(f't05:{rank}:%:cal0',)).fetchone()
        scope=dict(start=a,end=b,tid=tid);pid=tid&~0xffffff
        count=c.execute("select count(*),count(s.correlationId) from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds n on n.id=a.nameId left join CUPTI_ACTIVITY_KIND_SYNCHRONIZATION s on s.globalPid=(a.globalTid & ~16777215) and s.correlationId=a.correlationId where n.value like 'cudaDeviceSynchronize%' and a.returnValue=0").fetchone()
        assert count==(1081,0)
        assert gpu_clock_marker(c,scope,process,marker_name='vectorized_elementwise_kernel')['device']==rank
        with pytest.raises(Missing,match='unidentified'):gpu_clock_marker(c,scope,process)
        records=c.execute("select a.correlationId,n.value from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds n on n.id=a.nameId where n.value like 'cudaEventRecord%' and a.returnValue=0").fetchall()
        assert len(records)==549+631
        found=0
        for corr,name in records:
            rows=record_activities(c,pid,dict(corr=corr))
            if 'WithFlags' in name:assert not rows
            else:
                assert len(rows)==1 and rows[0][1]==rank and c.execute('select deviceId from CUPTI_ACTIVITY_KIND_CUDA_EVENT where correlationId=? and globalPid=?',(corr,pid)).fetchone()==(0,)
                found+=1
        assert found==549
        waits=c.execute('select a.globalTid,a.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME a '
            'join CUPTI_ACTIVITY_KIND_SYNCHRONIZATION s on s.globalPid=(a.globalTid & ~16777215) and s.correlationId=a.correlationId '
            'where s.deviceId=0').fetchall()
        assert waits and all(all(device==rank for _,device,_,_ in sync_activities(c,process,dict(tid=t,corr=corr))) for t,corr in waits)
        assert c.execute("select count(*) from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds n on n.id=a.nameId join CUPTI_ACTIVITY_KIND_SYNCHRONIZATION s on s.globalPid=(a.globalTid & ~16777215) and s.correlationId=a.correlationId where n.value like 'cudaStreamSynchronize%' and s.syncType=3 and s.streamId!=4294967295 and s.eventId=4294967295").fetchone()==(1116,)


@pytest.mark.parametrize('fault',['stream','failed','wrong stream','wrong context','absent device','ambiguous','missing marker','wrong fence device','bad record','ambiguous record','missing context'])
def test_exporter_fence_and_record_negatives(fault):
    from late_peer_profile import gpu_clock_marker,record_activities,Missing
    c=sqlite3.connect(':memory:');pid=17<<24;tid=pid+17
    c.executescript('''create table StringIds(id,value);insert into StringIds values(1,'cudaLaunchKernel'),(2,'cudaStreamSynchronize_v3020'),(3,'spin_kernel');
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        create table CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,contextId,deviceId,streamId,start,end,shortName);
        create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,streamId,eventId,syncType);
        create table CUPTI_ACTIVITY_KIND_CUDA_EVENT(globalPid,correlationId,contextId,streamId,deviceId,eventId);
        create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);insert into TARGET_INFO_CUDA_CONTEXT_INFO values(17,1,7);''')
    c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',[(1,2,tid,100,1),(3,10,tid,101,2)])
    c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,100,1,7,42,4,7,3)',(pid,));c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,101,1,42,4294967295,3)',(pid,))
    c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(?,102,1,42,0,12)',(pid,))
    if fault=='failed':c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=1 where nameId=2')
    if fault=='wrong stream':c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=44')
    if fault=='wrong context':c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=2')
    if fault=='wrong fence device':c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column deviceId default 3')
    if fault=='missing marker':c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL')
    if fault in ('absent device','ambiguous'):
        c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION');c.execute("update StringIds set value='cudaDeviceSynchronize_v3020' where id=2")
        if fault=='ambiguous':c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(17,2,7)')
    if fault in ('bad record','ambiguous record','missing context'):
        if fault=='missing context':c.execute('delete from TARGET_INFO_CUDA_CONTEXT_INFO')
        elif fault=='ambiguous record':c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(17,1,3)')
        else:c.execute('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set deviceId=3')
        with pytest.raises(Missing):record_activities(c,pid,dict(corr=102))
        return
    def read():return gpu_clock_marker(c,dict(start=0,end=12,tid=tid),17)
    if fault in ('stream','absent device'):assert read()['device']==7 and record_activities(c,pid,dict(corr=102))==[(1,7,42,12)]
    else:
        with pytest.raises(Missing):read()


def test_public_sensitivity_binds_measured_environment_and_held_out(tmp_path,monkeypatch):
    import context_readiness as cr
    from test_context_readiness import local_parent
    w=witness('host');case=verify_design(w['plan']);spec=protocol(case);qsha='a'*64
    w.update(profiles_sha256=seal('inventory'), receipt_sha256=seal('receipt'))
    w['topology']='fixture eight SXM cards';w['cards']=[]
    for r,d in w['ranks'].items():
        w['cards'].append(f'NVIDIA H800, GPU-uuid-{r}, 0x232410DE, 570.124.06')
        s=d['settings'];s.update(torch='2.11.0+cu130',torch_commit='b'*40,cuda='13.0',te='2.20.2',capability=[9,0],
                                 uuid=f'uuid-{r}',device='NVIDIA H800',high_priority=False,cpu=dict(omp='8',mkl='8',torch=8,affinity_count=64))
        for v in d['invocations']:v['invocation']['settings_sha256']=seal(s)
    instrument=dict(path=str(H/'report_late_peer.py'),sha256=digest(H/'report_late_peer.py'))
    from late_peer_plan import capture_plan_sha256
    from submit_late_peer import prepare
    w['plan']['source_sha256'] = prepare(H/'frozen_cases/late_peer_s4096_pp4_det.json','R10ReaderPins')['source_sha256']
    w['plan_sha256'] = capture_plan_sha256(w['plan'])
    w['reader_source_sha256']={'report_late_peer.py':instrument['sha256']}
    w['witness_sha256']=seal({k:v for k,v in w.items() if k not in ('witness_sha256','verdicts')});w['verdicts']=interval_verdicts(w)
    measured=cr.witness_environment(w,'0'); assert (measured['host_placement'],measured['threads'])==('affinity-count:64','8')
    identity = dict(sources=cr.implementation(case)); roots = dict(qualification=qsha)
    assert len(identity['sources']) == 16 and 'report_late_peer.py' not in identity['sources']
    native=dict(torch=measured['torch'],ranks=list(range(8)))
    monkeypatch.setattr(cr,'released',lambda *args:(identity,{},native,roots))
    monkeypatch.setattr(cr,'transport_trials',lambda *a:{})
    monkeypatch.setattr(cr,'rank_binding',lambda *a:dict(context_steps=['qualified']*15))
    monkeypatch.setattr(cr,'strict_content',lambda *a:None)
    def save(name,obj):
        p=tmp_path/name;p.write_text(json.dumps(obj));return dict(path=str(p),sha256=digest(p))
    transport_code = dict(path=str(H/'cp_p2p_protocol.py'), sha256=digest(H/'cp_p2p_protocol.py'))
    def header(run,purpose):return dict(run=run,purpose=purpose,
        instrument=instrument if purpose=='non-acceptance-peer-control' else transport_code,environment=measured,
        domain='H800_SXM',pilot_steps=None,identity=identity,input_sha256=roots,repetition=0)
    inputs=dict(strict=[],local=[],transport=save('transport',header('transport','directed-link-calibration')|dict(basis='',accounting='',trials=[])))
    wrapper=header(w['plan']['run'],'non-acceptance-peer-control')|interval_peer_report(w)
    for key,val in [('nccl_options_blocking','0'),('nccl_sha256','9'*64),('nccl_build','2.29.0'),('nccl_runtime','2.27.1'),
                    ('nccl_transport',measured['nccl_transport'].replace('NCCL_P2P_DISABLE=None','NCCL_P2P_DISABLE=1')),
                    ('blocking_wait','blocking'),('torch','other'),('torch_commit','other'),('stream_priorities','-1,0,0'),('threads','1'),('host_placement','affinity-count:1')]:
        inputs['policy']=save('policy',wrapper|dict(environment=measured|{key:val}))
        with pytest.raises(ValueError,match='differs from measured peer witness'):cr.evaluate(case,inputs,qsha,'H800_SXM',set())
    inputs['policy']=save('policy',wrapper)
    for rank in range(8):
        s=save(f'strict{rank}',dict(source_sha256={'qualified':qsha}));inputs['strict'].append(s)
        steps=[]
        for i in range(5,15):
            base=i*10**12; parents=[local_parent(ph,spec.invocations,rank,mb,base+(1+j*case.microbatches+mb)*10**9)
                for j,ph in enumerate(spec.rounds) for mb in range(case.microbatches)]
            steps.append(dict(ordinal=i,inventory='qualified',preload_ns=[base,base+5],validation_ns=[base+5,base+10],parents=parents))
        ledger=header(f'local-{rank}','qualified-wait-free-replay')|dict(rank=rank,strict_sha256=s['sha256'],clock=cr.CLOCK,
            endpoints={ph:cr.schema(ph,spec.invocations) for ph in spec.rounds},action_endpoints=['effective_post','device_eligibility_before_wait','consumer_first_use','join'],
            mode='wait-free/pre-restored-or-excluded',recording='separate-native-operands',validation='before-step',clock_error_ns=0,resolution_ns=1,steps=steps)
        inputs['local'].append(save(f'local{rank}',ledger))
    with pytest.raises(ValueError,match='unresolved lane arbitration'):cr.evaluate(case,inputs,qsha,'H800_SXM',set())
    lane=ForwardLanes.INDEPENDENT.value
    paths={k:[v['path'] for v in r] if isinstance(r,list) else r['path'] for k,r in inputs.items()}
    # Shared qualification bytes and reader sources are allowed even if used by acceptance.
    shared = {qsha, instrument['sha256']}
    output=tmp_path/'sensitivity';cr.freeze(case,paths,output,qualification=qsha,lane_alternative=lane,forbidden=shared)
    result=json.loads(output.read_bytes()); assert result['transferable'] is False and len(result['held_comparisons'])==8*5*4*2
    assert result['lane_regime']['peer_holds']['drain_return'] is True and result['lane_regime']['policy'] is None
    with pytest.raises(ValueError,match='same explicit lane'):cr.read(case,result,qsha,set(),'H800_SXM')
    budget=cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
    # Read from a relocated checkout while retaining the capture-time absolute source manifest.
    from shutil import copyfile, rmtree
    original = tmp_path/'original-checkout'
    captured = original/'tests/integration/megatron_fidelity/report_late_peer.py'
    captured.parent.mkdir(parents=True); copyfile(instrument['path'], captured)
    moved = tmp_path/'checkout/tests/integration/megatron_fidelity'; moved.mkdir(parents=True)
    moved_reader = moved/'report_late_peer.py'; copyfile(instrument['path'], moved_reader)
    def refusal():
        with pytest.raises(ValueError, match='unbound measuring instrument'): cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
        with pytest.raises(ValueError, match='unbound measuring instrument'):
            cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane,forbidden=shared)
    def update_policy():
        w['plan_sha256'] = capture_plan_sha256(w['plan']); reseal(w)
        result['inputs']['policy'] = save('policy',wrapper)
    with monkeypatch.context() as m:
        pins = w['plan']['source_sha256']
        pins[str(captured)] = pins.pop(instrument['path']); instrument['path'] = str(captured); update_policy()
        m.setattr(cr,'__file__',str(captured.with_name('context_readiness.py')))
        original_budget = tmp_path/'original-budget'
        cr.freeze(case,paths,original_budget,qualification=qsha,lane_alternative=lane,forbidden=shared)
        result=json.loads(original_budget.read_bytes())
        cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
        rmtree(original); assert not captured.exists()
        m.setattr(cr,'__file__',str(moved/'context_readiness.py'))
        cr.freeze(case,paths,tmp_path/'moved-budget',qualification=qsha,lane_alternative=lane,forbidden=shared)
        cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
        moved_reader.write_bytes(moved_reader.read_bytes()+b'\n'); refusal(); copyfile(H/'report_late_peer.py',moved_reader)
        pins = w['plan']['source_sha256']; sha = pins.pop(instrument['path']); update_policy(); refusal()
        pins[str(tmp_path/'report_late_peer.py')] = sha; update_policy(); refusal()
        pins[instrument['path']] = sha; update_policy(); refusal()
        del pins[str(tmp_path/'report_late_peer.py')]; update_policy()
    # A second internally consistent capture cannot reuse prices for a different NCCL regime.
    for key,value in [('nccl_options_blocking',0),('transport',dict.fromkeys(NCCL_TRANSPORT_ENV) | {'NCCL_COMM_BLOCKING':'0'}),
                      ('nccl_sha256','a'*64),('nccl_build',[2,29,0]),('nccl_runtime',[2,27,1]),
                      ('transport',dict.fromkeys(NCCL_TRANSPORT_ENV) | {'NCCL_P2P_DISABLE':'1'})]:
        old=w['ranks']['0']['settings'][key]
        for change in (value,old):
            for data in w['ranks'].values():
                data['settings'][key]=change
                for row in data['invocations']: row['invocation']['settings_sha256']=seal(data['settings'])
            update_policy()
            if change != old:
                with pytest.raises(ValueError,match='differs from measured peer witness'):
                    cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane)
                with pytest.raises(ValueError,match='differs from measured peer witness'):
                    cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
    for banned in ('local-0', 'transport', w['job'], w['witness_sha256'], w['plan_sha256'], w['profiles_sha256'], w['receipt_sha256'],
                   w['ranks']['0']['raw_sha256']['rank0.sqlite']):
        with pytest.raises(ValueError, match='acceptance'):
            cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane,forbidden={banned})
        assert not (tmp_path/'refused').exists()
        with pytest.raises(ValueError, match='acceptance'):
            cr.read(case,result,qsha,{banned},'H800_SXM',lane_alternative=lane)
    for malformed in (w['plan_sha256'], b'bytes', {'excluded':[w['plan_sha256']]}, '', [' '], {9}):
        with pytest.raises(ValueError,match='invalid forbidden'):
            cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane,forbidden=malformed)
        with pytest.raises(ValueError,match='invalid forbidden'):
            cr.read(case,result,qsha,malformed,'H800_SXM',lane_alternative=lane)
    with pytest.raises(ValueError,match='acceptance'):
        cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane,forbidden=[w['plan_sha256']])
    with pytest.raises(ValueError,match='acceptance'):
        cr.read(case,result,qsha,[w['plan_sha256']],'H800_SXM',lane_alternative=lane)
    budget.bind_strategy(ATTENTION_STRATEGIES['p2p'],lane_alternative=lane)
    with pytest.raises(ValueError,match='same explicit lane'):
        budget.bind_strategy(ATTENTION_STRATEGIES['p2p'],lane_alternative=ForwardLanes.ORDERED.value)

    # Reprice the same budget under each Torch fallback with an undefined PG option.
    # Each transition rejects stale prices, then admits independently matched headers.
    key = 'TORCH_NCCL_USE_COMM_NONBLOCKING'
    environments = set()
    for mode in (None, '0', '1'):
        for data in w['ranks'].values():
            state = data['settings']; state['nccl_options_blocking'] = -2147483648
            state['transport'] = state['transport'] | {key:mode}
            for row in data['invocations']: row['invocation']['settings_sha256'] = seal(state)
        update_policy()
        env = cr.witness_environment(w,'0')
        assert f'{key}={mode}' in env['nccl_transport'].split(';') and env['nccl_options_blocking'] == '-2147483648'
        environments.add(env['nccl_transport'])
        with pytest.raises(ValueError,match='differs from measured peer witness'):
            cr.freeze(case,paths,tmp_path/'refused',qualification=qsha,lane_alternative=lane,forbidden=shared)
        with pytest.raises(ValueError,match='differs from measured peer witness'):
            cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane)
        wrapper['environment'] = env; save('policy',wrapper)
        for path in map(Path, [paths['transport'], *paths['local']]):
            report = json.loads(path.read_bytes()); report['environment'] = env; save(path.name,report)
        priced = tmp_path/f'fallback-{mode}'
        cr.freeze(case,paths,priced,qualification=qsha,lane_alternative=lane,forbidden=shared)
        result = json.loads(priced.read_bytes())
        assert cr.read(case,result,qsha,shared,'H800_SXM',lane_alternative=lane).lane_regime['controls_admissible']
    assert len(environments) == 3


@pytest.mark.parametrize('queued_tail', [0, 1, 2], ids=['no-tail','first-poll','second-poll'])
def test_local_clock_producer_drives_sql_reader_at_frozen_scale(queued_tail, monkeypatch):
    from contextlib import contextmanager, nullcontext
    from threading import Event, get_native_id, Lock, local
    from late_peer_native import local_calibration
    from late_peer_profile import clock_evidence, Missing
    db=sqlite3.connect(':memory:',check_same_thread=False);pid=42<<24;issuer=pid+get_native_id();state=[100,0];lock=Lock()
    db.executescript('''create table StringIds(id,value);insert into StringIds values(1,'cudaLaunchKernel'),(2,'cudaStreamSynchronize_v3020'),(3,'spin_kernel');
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        create table CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,contextId,deviceId,streamId,start,end,shortName);
        create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,streamId,eventId,syncType);
        create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);insert into TARGET_INFO_CUDA_CONTEXT_INFO values(42,1,7);''')
    scopes=[]
    def tick():
        with lock:state[0]+=1;return state[0]
    def api(a,b,name):
        state[1]+=1;corr=state[1];db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',(a,b,pid+get_native_id(),corr,name));return corr
    from threading import RLock
    marker = RLock()
    @contextmanager
    def scope(label):
        with marker if 'event=calibration|' in label or label.endswith('|event=clock') else nullcontext():
            a=tick();yield;scopes.append(dict(start=a,end=tick(),tid=pid+get_native_id(),fields=dict(x.split('=',1) for x in label.split('|')[1:])))
    def launch(_):
        a=tick();corr=api(a,tick(),1);db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,1,7,77,?,?,3)',(pid,corr,tick(),tick()))
    class Stream:
        def __init__(self,device):assert device==7
        def synchronize(self):
            corr=api(tick(),tick(),2);db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,1,77,4294967295,3)',(pid,corr))
    p=dict(run='frozen-size',purpose=PURPOSE);cuda=SimpleNamespace(current_device=lambda:7,device=lambda d:nullcontext(),Stream=Stream,
        stream=lambda s:nullcontext(),nvtx=SimpleNamespace(range=scope),_sleep=launch)
    native=dict(settings=dict(pid=42)); slot=16
    monkeypatch.setattr('late_peer_native.calibration_stream',lambda cuda,d:nullcontext(Stream(d)))
    monkeypatch.setattr('late_peer_native.raw_ns',tick)
    if not queued_tail:
        with local_calibration(p,7,slot,cuda,native):
            a=tick()
            with marker, lock:state[0]+=25_000_000
            b=tick()
        end = b-5
        clock = a+1; clock_range=dict(start=a,end=a+2,tid=issuer,fields={'event':'clock'})
    else:
        # Run the forward hook. Only after it returns can the modeled correction complete.
        from late_peer_native import observed
        stack = local(); queried, complete = Event(), Event(); model_lane = Stream(7)
        polls = []
        def push(label):
            stack.range = scope(label); stack.range.__enter__()
        def pop(): stack.range.__exit__(None,None,None)
        cuda.nvtx.range_push, cuda.nvtx.range_pop = push, pop
        class Done:
            def record(self,stream): assert stream is model_lane and get_native_id() == issuer & 0xffffff
            def query(self):
                assert get_native_id() != issuer & 0xffffff
                polls.append(get_native_id())
                if len(polls) < queued_tail:
                    return False
                queried.set()
                assert complete.wait(5)  # Advance model time only between completed sampler markers.
                return True
        cuda.Event = Done
        monkeypatch.setattr(Stream,'wait_stream',lambda self,other:None,raising=False)
        class Forward:
            @staticmethod
            def forward():
                with marker, lock:state[0]+=25_000_000
                model_lane.wait_stream(Stream(7))
        dist=SimpleNamespace(ProcessGroup=SimpleNamespace(_end_coalescing=lambda:None),Work=SimpleNamespace(wait=lambda:None))
        te=SimpleNamespace(flash_attn_p2p_communicate=lambda *args:None)
        trial=dict(step=0,mb=0,inv=0,slot=slot)
        p.update(rule='modern',steps=1,spec={'signal_timeout_ns':30_000_000_000})
        for name, fn in [('verify_design',lambda p, **kwargs:SimpleNamespace(microbatches=1)),
                         ('protocol',lambda case:SimpleNamespace(invocations=1)), ('rank_trials',lambda *args:[trial]),
                         ('pinned_attention',lambda te:Forward), ('regime',lambda *args:dict(pid=42))]:
            monkeypatch.setattr('late_peer_native.'+name,fn)
        monkeypatch.setattr('late_peer_plan.check_attention_path',lambda *args:None)
        monkeypatch.setattr('late_peer_plan.decision_spec_sha256',lambda spec:'fixture')
        capture=SimpleNamespace(timing_mode='nvtx',cp_operands=None,current=dict(ordinal=0,forward_count=1),
                                active_command=SimpleNamespace(name_cmd='forward_step',cmd_uid='cmd'))
        native['clock'] = {}
        with observed(p,7,capture,SimpleNamespace(cuda=cuda,distributed=dist),None,native,te,{'attention_setting':{}}):
            te.flash_attn_p2p_communicate(*([None]*7))  # establish warmed regime
            Forward.forward()
            assert queried.wait(2)
            with lock:
                state[0] += 410_000
                end = state[0]
            complete.set()
        invocation, = [v for v in scopes if v['fields']['event']=='invocation']
        a,b = invocation['start'], invocation['end']; assert end > b+400_000
        clock_range, = [v for v in scopes if v['fields']['event']=='clock']
        clock = native['clock'][str(slot)]
        scopes = [v for v in scopes if v['fields']['event']=='calibration']
    inv=dict(start=a,end=b,tid=issuer,fields=dict(slot=str(slot)))
    k=dict(activity='kernel', api_name='cudaLaunchKernel', activity_id=99, correlation_id=100, launch_tid=issuer, launch_ns=b-12,api_end=b-10,start_ns=b-8,end_ns=end,device=7,context=1,stream=21)
    row=dict(clock=clock,clock_range=clock_range,post=dict(start=b-22,end=b-20,tid=issuer),drain=dict(start=b-7,end=b-6),
        join=dict(start=b-2,end=b-1),signals={'delay':[dict(start=clock_range['end'],end=b-23)]},wait_apis=[],nccl=[k],roles={},
        completion=dict(lower=b-5,upper=b-4))
    if queued_tail:
        row['roles'] = {r:[] for r in ('partial.0','partial.1','correction.0','correction.1')}
        for i in (0,1):
            row['roles'][f'correction.{i}'] = [dict(k, stream=7+i, start_ns=end-80+i*20, activity='kernel',activity_id=100+i)]
    def read():return clock_evidence(db,scopes,native,p,7,6,inv,row)
    result=read(); assert result['span_ns']==[a,max(b,end)] and max(result[k] for k in ('same_device_error_ns','host_gpu_error_ns','isolation_error_ns'))<1000
    if queued_tail:
        pair, = overlap_inventory(row,result['same_device_error_ns'])['definite_kernel_intersections']
        assert pair['margin_ns'] == 60 > pair['error_ns']
    del row['completion']; assert read()['same_device_error_ns']==result['same_device_error_ns']
    k['stream']=77
    with pytest.raises(ValueError,match='fences a measured lane'):read()


@pytest.mark.parametrize('body_fails', [False, True])
def test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes(monkeypatch, body_fails):
    import ctypes
    from contextlib import nullcontext
    from late_peer_native import _loaded_cudart, calibration_stream

    extension = '/fixture/torch/_C.so'
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(_C=SimpleNamespace(__file__=extension)))
    read_text = Path.read_text
    def mapped_runtimes(path, *args, **kwargs):
        if str(path) == '/proc/self/maps':
            return ('1000-2000 r-xp 0 00:01 1 /fixture/torch/libcudart.so.13\n'
                    '3000-4000 r-xp 0 00:01 2 /fixture/other/libcudart.so.12\n')
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', mapped_runtimes)

    calls = []
    def create(out, flags):
        assert flags == 1
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 99
        calls.append('create')
        return 0
    def destroy(ptr):
        assert ptr.value == 99
        calls.append('destroy')
        return 0
    lib = SimpleNamespace(cudaStreamCreateWithFlags=create, cudaStreamDestroy=destroy)
    def load(path):
        assert path == extension
        calls.append('resolve')
        return lib
    monkeypatch.setattr(ctypes, 'CDLL', load)
    def external(ptr, device):
        assert (ptr, device) == (99, 7)
        calls.append('external')
        return ptr
    cuda = SimpleNamespace(device=lambda _: nullcontext(), ExternalStream=external)
    _loaded_cudart.cache_clear()
    try:
        expected = pytest.raises(RuntimeError, match='body failed') if body_fails else nullcontext()
        with expected:
            with calibration_stream(cuda, 7) as stream:
                assert stream == 99
                assert create.argtypes == [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
                assert destroy.argtypes == [ctypes.c_void_p]
                calls.append('body')
                if body_fails:
                    raise RuntimeError('body failed')
        assert calls == ['resolve', 'create', 'external', 'body', 'destroy']
    finally:
        _loaded_cudart.cache_clear()


def test_exclusive_calibration_survives_pytorch_pool_wrap(monkeypatch):
    import ctypes
    from contextlib import nullcontext
    from itertools import cycle
    from late_peer_native import local_calibration
    log=[]; active=[]
    class Stream:
        def __init__(self,handle): self.handle=handle
        def synchronize(self): log.append(('sync',self.handle))
    pool=cycle(Stream(i) for i in range(32)); model=next(pool)
    for _ in range(31): next(pool)
    def create(out,flags):
        assert flags==1
        ctypes.cast(out,ctypes.POINTER(ctypes.c_void_p))[0]=99
        active.append(99);return 0
    def destroy(ptr):
        assert ptr.value==active.pop()==99; log.append(('destroy',99)); return 0
    monkeypatch.setattr('late_peer_native._loaded_cudart',lambda:SimpleNamespace(cudaStreamCreateWithFlags=create,cudaStreamDestroy=destroy))
    cuda=SimpleNamespace(current_device=lambda:7, device=lambda _:nullcontext(),Stream=lambda **_:next(pool),
        ExternalStream=lambda ptr,device:Stream(ptr),stream=lambda _:nullcontext(),nvtx=SimpleNamespace(range=lambda _:nullcontext()),_sleep=lambda _:None)
    with local_calibration(dict(run='wrap',purpose=PURPOSE),7,16,cuda,{}):
        assert active==[99] and log and next(pool) is model
        log.append(('body',model.handle))
    assert log[-1]==('destroy',99) and not active and {h for kind,h in log if kind=='sync'}=={99}


def test_cpu_measurement_uses_effective_runtime_and_affinity(monkeypatch):
    from late_peer_native import cpu_settings
    monkeypatch.setenv('OMP_NUM_THREADS','8');monkeypatch.setenv('MKL_NUM_THREADS','4')
    monkeypatch.setattr('os.sched_getaffinity',lambda pid: {2,3,4,5})
    assert cpu_settings(SimpleNamespace(get_num_threads=lambda:2))==dict(omp='8',mkl='4',torch=2,affinity_count=4)


def sql_calibration_recording(db, p):
    from test_late_peer_native import recording
    purpose = p['purpose']
    native = recording(db,p,0,'overlap'); native.update(calibration={},raw_resolution_ns=1)
    with sqlite3.connect(db) as c:
        old_settings = seal(native['settings'])
        native['settings'] = settings(p, 0)
        c.execute("update NVTX_EVENTS set text=replace(text,?,?) where text like '%|event=invocation|%'",
                  (old_settings, seal(native['settings'])))
        c.execute("insert into StringIds values(8,'spin_kernel'),(9,'cudaStreamSynchronize_v3020')")
        c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where correlationId in (select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where (globalTid & 16777215)=101)')
        invs=list(c.execute('select start,end,globalTid,text from NVTX_EVENTS where text like ?', (purpose+'|event=invocation%',)))
        corr=41000
        for a,b,tid,label in invs:
            slot=label.split('slot=')[1].split('|')[0]; block=native['calibration'][slot]={}; worker=tid+22; pid=tid & ~0xffffff
            probes=[('anchor0',a-200),('train0',a-160),('held0',a-130),('anchor1',b+15),('train1',b+50),
                    ('held1',b+100),('train2',b+150),('anchor2',b+200)]
            for key,t in probes:
                c.execute('insert into NVTX_EVENTS values(?,?,?,?)',(t-10,t+10,worker,f'{purpose}|event=calibration|run={p["run"]}|rank=0|slot={slot}|name={key}'))
                if key.startswith('anchor'): block[key]=t; continue
                block[key]=[t-7,t+7]; corr+=1
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,0,0)',(t-6,t-4,worker,corr))
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,8,0,1)',(t,t+2,70,pid,corr));corr+=1
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,9,0)',(t-2,t+5,worker,corr))
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,4294967295,70,?,?)',(pid,corr))
    return native


@pytest.mark.parametrize('fault', ['RAW drift', 10, -10, 30001, -30001])
def test_mixed_clock_failure_preserves_sql_intersection_through_witness_replay(tmp_path, fault):
    from late_peer_profile import checked_mixed_row, profile
    from late_peer_rule import device_observation
    w = witness('gapped'); p = w['plan']; db = tmp_path/'drift.sqlite'
    native = sql_calibration_recording(db, p)
    good = profile(db, p, 0, native)
    assert all(checked_mixed_row(r) is r and 'calibration' in r for r in good)
    if fault == 'RAW drift':
        for block in native['calibration'].values():
            origin = block['anchor0']
            def drift(v): return v + (v-origin)//500
            block.update({k: list(map(drift, v)) if isinstance(v, list) else drift(v) for k, v in block.items()})
    else:
        with sqlite3.connect(db) as c:
            for table in ('KERNEL','MEMCPY','MEMSET'):
                name = 'CUPTI_ACTIVITY_KIND_'+table
                if c.execute('select 1 from sqlite_master where name=?',(name,)).fetchone():
                    c.execute(f'update {name} set start=start+?,end=end+?', (fault, fault))
    shifted = profile(db, p, 0, native)
    reason = 'RAW anchors contradict declared drift' if fault == 'RAW drift' else 'GPU clock contradicts causal bracket'
    assert len(shifted) == 12 and all(r['device_calibration']['same_device_error_ns'] == 3 and
            'calibration' not in r and reason in r['calibration_refusal'] for r in shifted)
    if fault == 'RAW drift':
        assert [r['device_calibration'] for r in shifted] == [r['device_calibration'] for r in good]
    expected = [(16, 20_000, 6), (18, 20_000, 6)]
    assert [(r['slot'], v['margin_ns'], v['error_ns']) for r in shifted
            for v in device_observation(r, 1000)['definite_kernel_intersections']] == expected
    w['ranks']['0']['invocations'] = shifted
    reseal(w); w['verdicts'] = interval_verdicts(w); result = reader.replay(w)['0']
    assert result['serial_sum_falsified'] and [(e['slot'], v['margin_ns'], v['error_ns']) for e in result['endpoints']
            for v in e['definite_kernel_intersections']] == expected
    for slot, _, _ in expected:
        assert not next(e for e in result['endpoints'] if e['slot'] == slot)['isolated']
        assert next(t for t in result['trials'] if slot in t['slots'])['host_hold'] is None
    row = next(r for r in shifted if r['slot'] == 16)
    uncovered=deepcopy(row); uncovered['nccl'][0]['end_ns']=row['device_calibration']['markers']['train2']['gpu_ns'][1]+1
    with pytest.raises(ValueError,match='outside owned calibration'):device_observation(uncovered,1000)
    row['device_calibration']['same_device_error_ns']=2; reseal(w)
    with pytest.raises(ValueError,match='changed same-device calibration'): reader.replay(w)
    row['device_calibration']['same_device_error_ns']=3
    marker=row['device_calibration']['markers']['train0']; marker['stream']=row['nccl'][0]['stream']; reseal(w)
    with pytest.raises(ValueError,match='fences a measured lane'):reader.replay(w)
    with sqlite3.connect(db) as c:c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=3 where shortName=8')
    wrong = next(r for r in profile(db, p, 0, native) if r['slot'] == 16)
    assert 'device_calibration' not in wrong
    with pytest.raises(ValueError,match='same-device calibration'):device_observation(wrong,1000)


def test_workload_before_launch_refuses_mixed_calibration_in_sql_and_saved_witness(tmp_path):
    from late_peer_profile import checked_mixed_row, profile, trial_stamps
    w = witness('gapped'); p = w['plan']; db = tmp_path/'workload.sqlite'
    native = sql_calibration_recording(db, p)
    rows = profile(db, p, 0, native); row = next(r for r in rows if r['slot'] == 16)
    assert 'calibration' in row and checked_mixed_row(row) is row
    k, = row['roles']['partial.0']
    with sqlite3.connect(db) as c:
        assert c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=? where rowid=?',
                         (k['launch_ns']-1, k['activity_id'])).rowcount == 1
    changed = profile(db, p, 0, native)
    bad = next(r for r in changed if r['slot'] == 16)
    reason = 'device timestamp precedes correlated launch'
    assert bad['device_calibration'] == row['device_calibration'] and 'calibration' not in bad
    assert bad['calibration_refusal'] == reason and all('calibration' in r for r in changed if r is not bad)

    # Even a resealed mixed certificate covering the changed endpoints cannot authenticate this launch.
    k['start_ns'] = k['launch_ns']-1
    cal = row['calibration']; cal['endpoint_ns'] = trial_stamps(row['invocation'], row)
    cal.update(measured_bounds(cal, issuer=row))
    assert checked_mixed_row(row)['unresolved'] == 'retained host chain: ' + reason
    invocations = w['ranks']['0']['invocations']
    invocations[invocations.index(next(r for r in invocations if r['slot'] == 16))] = row
    reseal(w); w['verdicts'] = interval_verdicts(w)
    out = reader.replay(w)['0']; trial = next(t for t in out['trials'] if 16 in t['slots'])
    assert reason in trial['reason'] and trial['host_hold'] is None and trial['serial_sum_falsified']


@pytest.mark.parametrize('foreign',['device','slot','missing interior endpoint','changed invocation bound'])
def test_replay_binds_mixed_calibration_to_device_probes_and_exact_trial(foreign):
    w=witness('real'); trial=next(t for t in w['plan']['trials'] if t['condition']=='late-peer')
    rank,slot=trial['receiver'],trial['slot']
    def row(r,s):return next(v for v in w['ranks'][str(r)]['invocations'] if v['slot']==s)
    r=row(rank,slot); c=r['calibration']
    if foreign=='device':r['calibration']=row(trial['peer'],slot)['calibration']
    elif foreign=='slot':r['calibration']=next(v['calibration'] for v in w['ranks'][str(rank)]['invocations'] if v['slot']!=slot)
    elif foreign=='missing interior endpoint':
        c['endpoint_ns'].remove(r['drain']['start']); c.update(measured_bounds(c, issuer=r))
    else:r['invocation']['end']+=1
    assert r['calibration']['same_device_error_ns']==r['device_calibration']['same_device_error_ns']==3
    w['witness_sha256']=seal({k:v for k,v in w.items() if k not in ('witness_sha256','verdicts')})
    with pytest.raises(ValueError,match='stored verdict differs'):reader.replay(w)
    w['verdicts']=interval_verdicts(w);result=reader.replay(w)[str(rank)]
    decision=next(t for t in result['trials'] if slot in t['slots'])
    assert 'mixed clock calibration' in decision['reason'] and not decision['isolated'] and decision['host_hold'] is None
    assert decision['activities']['late-peer']['definite_kernel_intersections'] and decision['serial_sum_falsified']


def test_tiny_foreign_clock_cannot_admit_frozen_host_hold():
    from late_peer_profile import trial_stamps
    w=witness('host'); assert all(t['host_hold'] for d in w['verdicts'].values() for t in d['trials'])
    assert w['plan']['spec']['delay_ns']==25_000_000
    # Give one peer actual overlapping device work, independent of the receiver's blocking hold.
    late=next(t for t in w['plan']['trials'] if t['condition']=='late-peer')
    peer=next(r for r in w['ranks'][str(late['peer'])]['invocations'] if r['slot']==late['slot'])
    x=peer['roles']['partial.1'][0]['start_ns']; peer['roles']['correction.0'][0].update(start_ns=x,end_ns=x+100)
    tiny=dict(endpoint_ns=[10075,10210],span_ns=[10075,10210],raw_resolution_ns=1,
              anchors=[[t,t+2,t+1] for t in (10000,10080,10160,10280)],markers={})
    for i,(name,t) in enumerate(zip(('train0','held0','train1','held1','train2'),(10010,10050,10090,10180,10245))):
        tiny['markers'][name]=dict(device=0,context=1,stream=70,kernel='spin_kernel',gpu_ns=[t,t+2],corr=2*i,
            api_bracket_ns=[t-2,t+4],raw_ns=[t-3,t+6],launch=dict(start=t-2,end=t-1,corr=2*i,name='cudaLaunchKernel',tid=22,result=0),
            fence=dict(start=t,end=t+4,corr=2*i+1,name='cudaStreamSynchronize',tid=22,result=0))
    tiny.update(measured_bounds(tiny)); assert tiny['same_device_error_ns']==3 and tiny['isolation_error_ns']<1000
    rows=[r for d in w['ranks'].values() for r in d['invocations']]
    for r in rows:
        certify_fixture(r);r['calibration']=tiny
        assert min(trial_stamps(r['invocation'],r))>tiny['span_ns'][1]
    assert (min(r['post']['start'] for r in rows),max(r['post']['end'] for r in rows))==(127500000,6003000000)
    w['witness_sha256']=seal({k:v for k,v in w.items() if k not in ('witness_sha256','verdicts')});w['verdicts']=interval_verdicts(w)
    out=interval_policy(protocol(verify_design(w['plan'])),interval_peer_report(w))
    assert not out['controls_admissible'] and out['peer_holds']['drain_return'] is None and out['serial_sum_falsified']
    assert all(not t['isolated'] and t['host_hold'] is None for d in w['verdicts'].values() for t in d['trials'])


def reseal(w):
    w['witness_sha256'] = seal({k:v for k,v in w.items() if k not in ('witness_sha256','verdicts')})


def test_foreign_sampler_blocks_refused_at_extraction_and_replay(tmp_path):
    from late_peer_profile import checked_mixed_row, profile
    from late_peer_rule import device_observation
    w = witness('gapped'); p = w['plan']; db = tmp_path/'swap.sqlite'
    native = sql_calibration_recording(db, p)
    # Give the two baseline slots a known intersection before collecting either version.
    with sqlite3.connect(db) as conn:
        for r in profile(db,p,0,native):
            if r['slot'] in (0,1):
                remote, = r['roles']['partial.1']; local, = r['roles']['correction.0']
                conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where rowid=?',
                             (local['end_ns'],remote['activity_id']))
    before = {r['slot']:r for r in profile(db,p,0,native)}
    blocks = native['calibration']
    blocks['0'], blocks['1'] = blocks['1'], blocks['0']
    after = {r['slot']:r for r in profile(db,p,0,native)}
    for slot in (0,1):
        r, swapped = before[slot], after[slot]
        assert checked_mixed_row(r) is r and 'calibration' not in swapped
        assert 'issuing-thread clock observation' in swapped['calibration_refusal']
        assert (r['clock'],r['clock_range']) == (swapped['clock'],swapped['clock_range'])
        assert r['device_calibration'] == swapped['device_calibration']
        # Replay a complete certificate as the former extractor would have emitted it.
        c = deepcopy(r['calibration']); block = blocks[str(slot)]
        for i, anchor in enumerate(c['anchors']): anchor[2] = block[f'anchor{i}']
        for name, marker in c['markers'].items(): marker['raw_ns'] = block[name]
        c.update(measured_bounds(c))
        refused = checked_mixed_row(r | {'calibration':c})
        assert 'issuing-thread clock observation' in refused['unresolved']
        assert device_observation(refused,1000) == device_observation(r,1000)

    w['ranks']['0']['invocations'] = list(after.values()); reseal(w); w['verdicts'] = interval_verdicts(w)
    endpoints = reader.replay(w)['0']['endpoints']
    intersections = {slot:v for slot,r in before.items() if (v:=device_observation(r,1000)['definite_kernel_intersections'])}
    assert {0,1} <= intersections.keys()
    assert {e['slot']:v for e in endpoints if (v:=e['definite_kernel_intersections'])} == intersections


def test_missing_or_malformed_issuer_clock_keeps_sql_device_evidence(tmp_path):
    from late_peer_profile import checked_mixed_row, profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'missing.sqlite'; native = sql_calibration_recording(db,p)
    row = next(r for r in profile(db,p,0,native) if device_observation(r,1000)['definite_kernel_intersections'])
    expected = device_observation(row,1000); slot = row['slot']; bracket = row['clock_range']
    from cp_p2p_protocol import ClockMap
    c = row['calibration']; clock = ClockMap(c['anchors'], c['raw_resolution_ns'])
    lo, hi = clock.host(bracket['start'])[0], clock.host(bracket['end'])[1]
    for raw in (lo-1, lo, hi, hi+1):
        candidate = row | {'clock':raw}
        if lo <= raw <= hi:
            assert 'changed measured clock bounds' in checked_mixed_row(candidate)['unresolved']
            candidate['calibration'] = c | measured_bounds(c, issuer=candidate)
            assert checked_mixed_row(candidate) is candidate
        else:
            assert 'issuing-thread clock observation' in checked_mixed_row(candidate)['unresolved']
    def check_extraction():
        r = next(r for r in profile(db,p,0,native) if r['slot']==slot)
        assert 'unresolved' in r and 'calibration' not in r and device_observation(r,1000)==expected
    raw = native['clock'].pop(str(slot)); check_extraction()
    native['clock'][str(slot)] = raw
    with sqlite3.connect(db) as c:
        c.execute('delete from NVTX_EVENTS where start=? and end=? and globalTid=?',
                  (bracket['start'],bracket['end'],bracket['tid']))
    check_extraction()
    for key,value in [('clock',None),('clock',str(raw)),('clock_range',None),
                      ('clock_range',dict(bracket,start=bracket['end'])), ('clock_range',dict(bracket,tid=0))]:
        bad = dict(row)
        if value is None: del bad[key]
        else: bad[key] = value
        checked = checked_mixed_row(bad)
        assert 'mixed clock calibration' in checked['unresolved'] and device_observation(checked,1000)==expected


def test_public_policy_rejects_cross_stage_sampler_translation():
    w = witness('host', stage_offset=-500_000_000); spec = protocol(verify_design(w['plan']))
    def outcome():
        out = interval_policy(spec, {'witness':w})
        return (sum(t['isolated'] for d in w['verdicts'].values() for t in d['trials']),
                out['controls_admissible'], out['peer_holds']['drain_return'])
    assert outcome() == (8,False,None)
    for rank in ('2','3'):
        for r in w['ranks'][rank]['invocations']:
            c = r['calibration']
            for anchor in c['anchors']: anchor[2] += 500_000_000
            for m in c['markers'].values(): m['raw_ns'] = [x+500_000_000 for x in m['raw_ns']]
            c.update(measured_bounds(c))
    c = next(r['calibration'] for r in w['ranks']['2']['invocations'] if r['slot']==20)
    assert (c['same_device_error_ns'], c['host_gpu_error_ns'], c['isolation_error_ns']) == (3,11,17)
    reseal(w); w['verdicts'] = interval_verdicts(w)
    assert outcome() == (0,False,None)
    # Updating the independent issuer readings restores agreement on the isolated positive control.
    for rank in ('2','3'):
        for r in w['ranks'][rank]['invocations']:
            r['clock'] += 500_000_000
            r['calibration'].update(measured_bounds(r['calibration'], issuer=r))
    reseal(w); w['verdicts'] = interval_verdicts(w)
    assert outcome() == (16,True,True)


def test_public_policy_cannot_relax_registered_clock_ceiling():
    w = witness('host', spacing=5_000_000); p = w['plan']; spec = protocol(verify_design(p))
    c = next(r['calibration'] for r in w['ranks']['2']['invocations'] if r['slot']==20)
    assert (c['same_device_error_ns'], c['host_gpu_error_ns']) == (3,1260)
    assert 3764 < c['isolation_error_ns'] < 15_000
    assert not any(t['isolated'] for d in w['verdicts'].values() for t in d['trials'])
    out = interval_policy(spec, {'witness':w})
    assert not out['controls_admissible'] and out['peer_holds']['drain_return'] is None
    alternative = design(p['spec'] | {'clock_error_ns':15_000}, p['marker'])
    assert alternative['registered_policy_eligible'] is False
    assert alternative['run'] != p['run'] and alternative['trials'] == p['trials']
    w['plan'] = alternative; reseal(w)
    with pytest.raises(ValueError, match='frozen registered parameters'): interval_policy(spec, {'witness':w})
    # Changing a payload label cannot grant the rule permission to use the larger ceiling.
    alternative['registered_policy_eligible'] = True; reseal(w)
    with pytest.raises(ValueError, match='frozen registered parameters'): interval_verdicts(w)
    with pytest.raises(ValueError, match='frozen registered parameters'): reader.replay(w)


@pytest.mark.parametrize('change', [dict(delay_ns=24_000_000), dict(control_tolerance_ns=1_600_000),
    dict(signal_timeout_ns=29_000_000_000), dict(invocations=[0,2,4,6]), dict(microbatch=1),
    dict(conditions=['undisturbed','sham','late-peer'])])
def test_changed_registered_decision_parameters_are_exploratory(change):
    p = plan(); other = design(p['spec'] | change, p['marker'])
    assert other['registered_policy_eligible'] is False
    with pytest.raises(ValueError, match='frozen registered parameters'): verify_design(other)


@pytest.mark.parametrize('stage_offset, isolated, admit', [(-54_000_050, 14, False), (0, 16, True)])
def test_issuer_uncertainty_is_invariant_to_compatible_sampler_shift(stage_offset, isolated, admit):
    w = witness('host', stage_offset=stage_offset, bracket_ns=400)
    spec = protocol(verify_design(w['plan']))

    def check_policy():
        trials = [t for d in w['verdicts'].values() for t in d['trials']]
        assert len(trials) == 16 and sum(t['isolated'] for t in trials) == isolated
        if not admit:
            assert {t['slots'][1] for t in trials if not t['isolated']} == {19, 20}
        out = interval_policy(spec, {'witness':w})
        assert out['controls_admissible'] is admit and out['peer_holds']['drain_return'] is (True if admit else None)

    check_policy()
    for rank in ('2', '3'):
        for r in w['ranks'][rank]['invocations']:
            c = r['calibration']
            assert 400 <= c['isolation_error_ns'] <= 1000
            for a in c['anchors']:
                a[2] += 100
            for m in c['markers'].values():
                m['raw_ns'] = [x+100 for x in m['raw_ns']]
            bounds = measured_bounds(c, issuer=r)
            assert all(c[k] == v for k, v in bounds.items())  # Includes host_offset_ns and isolation_error_ns.
            c.update(bounds)
    reseal(w); w['verdicts'] = interval_verdicts(w)
    check_policy()


def test_sql_wide_issuer_bracket_withholds_isolation_under_compatible_shift(tmp_path):
    from late_peer_profile import profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'wide.sqlite'; native = sql_calibration_recording(db, p)
    def extract_slot():
        return next(r for r in profile(db, p, 0, native) if r['slot'] == 16)
    r = extract_slot(); c = r['calibration']
    assert r['clock_range']['end'] - r['clock_range']['start'] == 20_000
    assert c['isolation_error_ns'] >= 20_000 > p['spec']['clock_error_ns']
    block = native['calibration']['16']
    native['calibration']['16'] = {k: [x+2000 for x in v] if isinstance(v, list) else v+2000 for k,v in block.items()}
    shifted = extract_slot()
    for key in ('host_offset_ns','isolation_error_ns','host_gpu_error_ns','residual_ns','same_device_error_ns'):
        assert shifted['calibration'][key] == c[key]
    observed = device_observation(shifted, 1000)
    assert observed == device_observation(r, 1000)
    assert [x['margin_ns'] for x in observed['definite_kernel_intersections']] == [20_000]


def test_registered_witness_binds_measured_wait_mode_delay_and_exclusions():
    w = witness('host'); canonical = w['plan']; spec = canonical['spec']; marker = canonical['marker']
    wire = protocol(verify_design(canonical))
    assert interval_policy(wire, {'witness':w})['peer_holds']['drain_return'] is True

    def refuses(p, reason):
        w['plan'] = p; reseal(w)
        for consumer in (interval_verdicts, reader.replay, lambda w: interval_policy(wire, {'witness':w})):
            with pytest.raises(ValueError, match=reason):
                consumer(w)

    blocking = design(spec | {'environment':spec['environment'] | {'TORCH_NCCL_BLOCKING_WAIT':'1'}}, marker)
    for rank, data in w['ranks'].items():
        data['settings'] = settings(blocking, int(rank))
        for r in data['invocations']:
            if len(r['wait_apis']) > 1:
                start = r['wait_apis'][1]['start']; end = r['completion']['upper']
                r['wait_apis'] = [dict(name='cudaEventQuery',start=start,end=start+200,result=600),
                                  dict(name='cudaEventQuery',start=end-200,end=end,result=0)]
                r['completion']['poll'] = r['wait_apis']
                calibrate_trial(r)
    refuses(blocking, 'frozen registered parameters')
    refuses(canonical, 'changed wait or connection setting')
    alternative = design(spec | {'delay_ns':24_000_000}, marker)
    for rank, data in w['ranks'].items():
        data['settings'] = settings(alternative, int(rank))
    refuses(canonical, 'rank decision spec differs from plan')
    for rank, data in w['ranks'].items():
        data['settings'] = settings(canonical, int(rank))
    raw = w['ranks']['0']['raw_sha256']['rank0.sqlite']
    denied = design(spec | {'excluded_sha256':[raw]}, marker)
    assert denied['run'] == canonical['run']
    refuses(denied, 'omits plan exclusions')
    w['excluded'] = [raw]
    refuses(denied, 'reused acceptance or duplicate raw profile')


def test_issuer_identity_and_clock_order_preserve_only_sql_device_evidence(tmp_path):
    from late_peer_profile import checked_mixed_row, profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'issuer.sqlite'; native = sql_calibration_recording(db, p)
    def extract_slot():
        return next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    row = extract_slot(); expected = device_observation(row,1000)
    assert [v['margin_ns'] for v in expected['definite_kernel_intersections']] == [20_000]
    bracket, post = row['clock_range'], row['post']
    sampler = row['device_calibration']['markers']['train0']['launch']['tid']
    candidates = []
    for tid in (None, 'bad-tid', sampler):
        candidate = row | {'clock_range':dict(bracket), 'post':dict(post)}
        for scope in ('clock_range', 'post'):
            if tid is None: del candidate[scope]['tid']
            else: candidate[scope]['tid'] = tid
        candidates.append(candidate)
    candidates.append(row | {'clock_range':bracket | {'fields':{'event':'drain'}}})
    candidates.append(row | {'signals':{'signal':[dict(start=bracket['start'], end=bracket['end'])]}})
    # Even mutually consistent issuer labels must identify a different thread in the same process.
    for tid in (sampler, sampler + (1 << 24)):
        candidate = row | {k:row[k] | {'tid':tid} for k in ('invocation','clock_range','post')}
        candidate['signals'] = {k:[s | {'tid':tid} for s in v] for k,v in row['signals'].items()}
        candidates.append(candidate)
    for candidate in candidates:
        refused = checked_mixed_row(candidate)
        assert 'mixed clock calibration' in refused['unresolved']
        if candidate['invocation']['tid'] >> 24 != sampler >> 24:
            with pytest.raises(ValueError, match='foreign device probe process'): device_observation(refused,1000)
        elif candidate['invocation']['tid'] != row['invocation']['tid']:
            with pytest.raises(ValueError, match='different issuer'): device_observation(refused,1000)
        else:
            assert device_observation(refused,1000) == expected
    start = post['end']+1; shift = bracket['start']-start
    with sqlite3.connect(db) as conn:
        assert conn.execute('update NVTX_EVENTS set start=?,end=? where start=? and end=? and globalTid=? and text=?',
                            (start,bracket['end']-shift,bracket['start'],bracket['end'],bracket['tid'],
                             'native-late-peer-order|event=clock')).rowcount == 1
    block = native['calibration']['16']
    native['calibration']['16'] = {k:[x+shift for x in v] if isinstance(v,list) else v+shift for k,v in block.items()}
    bad = extract_slot()
    assert 'clock must precede post' in bad['calibration_refusal'] and 'calibration' not in bad
    assert device_observation(bad,1000) == expected


def test_spec_and_exclusions_validate_before_normalization(tmp_path):
    from late_peer_plan import check_exclusions, matches_registration
    from submit_late_peer import prepare
    p = plan(); spec = p['spec']; marker = p['marker']; path = tmp_path/'inputs.json'
    for change, reason in [({'clock_error_unit':'us'}, 'unknown trial inputs'), ({'excluded_runs':marker}, 'invalid excluded_runs'),
                           ({'excluded_sha256':'digest'}, 'invalid excluded_sha256'), ({'excluded_runs':[' id']}, 'invalid excluded_runs')]:
        bad = spec | change
        assert not matches_registration(bad)
        path.write_text(json.dumps(bad))
        for check in (lambda: prepare(path, marker), lambda: design(bad, marker), lambda: verify_design(p | {'spec':bad})):
            with pytest.raises(ValueError, match=reason): check()
    with pytest.raises(ValueError, match='plan is marked ineligible for registered policy'):
        verify_design(p | {'registered_policy_eligible':False})
    for extra in ('id', {'excluded_runs':'id'}, {'excluded_sha256':[True]}, {'excluded':['']}):
        with pytest.raises(ValueError, match='invalid exclu'): check_exclusions(p, (), extra_exclusions=extra)
    extended = design(spec | {'excluded_runs':['old-run'], 'excluded_sha256':['old-digest']}, marker)
    assert verify_design(extended).name == p['case'] and extended['run'] == p['run']


def test_malformed_mixed_certificate_preserves_public_device_conclusion(tmp_path):
    from late_peer_profile import profile
    w = witness('gapped'); p = w['plan']; db = tmp_path/'malformed.sqlite'; native = sql_calibration_recording(db, p)
    original = next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    native['calibration']['16'] = None
    rows = profile(db,p,0,native); bad = next(r for r in rows if r['slot'] == 16)
    assert len(rows) == 12 and 'missing or malformed local calibration' in bad['calibration_refusal']
    assert 'calibration' not in bad and bad['device_calibration'] == original['device_calibration']
    data = w['ranks']['0']['invocations']; i = next(i for i,r in enumerate(data) if r['slot'] == 16)
    baseline = next(r for r in data if r['slot'] == 0)
    def check():
        reseal(w); w['verdicts'] = interval_verdicts(w)
        observed = next(e for e in reader.replay(w)['0']['endpoints'] if e['slot'] == 16)
        assert [v['margin_ns'] for v in observed['definite_kernel_intersections']] == [20_000]
        out = interval_policy(protocol(verify_design(p)), {'witness':w})
        assert out['serial_sum_falsified'] and not out['controls_admissible']
        assert out['peer_holds'] == {'partial_start':None, 'drain_return':None}
    for row in (bad, original | {'calibration':original['calibration'] | {'markers':None}}, original | {'calibration':None}):
        data[i] = row
        check()
        assert 'clock calibration' in w['verdicts']['0']['trials'][0]['reason']
    data[i] = original
    baseline['calibration'] = {}; check()
    assert 'mixed clock calibration' in w['verdicts']['0']['trials'][0]['reason']
    for device in (None, [], {'markers':None}, {'markers':{}}):
        data[i] = original | {'device_calibration':device}; reseal(w)
        with pytest.raises(ValueError, match='device calibration'): reader.replay(w)


def test_exploratory_plan_only_cannot_dispatch(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock
    import submit_late_peer as submit
    path = tmp_path/'exploratory.json'
    path.write_text(json.dumps(plan()['spec'] | {'clock_error_ns':15_000}))
    args = ['submit_late_peer.py', '--spec', str(path), '--marker', 'R6UnitLocal']
    client, execute = Mock(), Mock()
    monkeypatch.setattr(submit, 'execute', execute)
    for name, module in {'brainpp.rjob.struct':SimpleNamespace(Task=object),
                         'steptron.exp.base_exp':SimpleNamespace(ResourceConfig=object),
                         'steptron.utils.stepmind':SimpleNamespace(RJob=object,get_rjob_client=client,spawn_tasks=object),
                         'steptron.utils.stepmind_control':SimpleNamespace(RJobWorkers=object)}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, 'argv', args + ['--plan-only'])
    assert submit.main() == 0 and json.loads(capsys.readouterr().out)['registered_policy_eligible'] is False
    for flags in ([], ['--dry-run']):
        monkeypatch.setattr(sys, 'argv', args + flags)
        with pytest.raises(ValueError, match='frozen registered parameters'): submit.main()
    marker = 'a'*64
    path.write_text(json.dumps(plan()['spec'] | {'excluded_sha256':[marker]}))
    for flags in ([], ['--dry-run']):
        monkeypatch.setattr(sys, 'argv', [*args[:-1], marker, *flags])
        with pytest.raises(ValueError, match='reused acceptance run identity'): submit.main()
    client.assert_not_called(); execute.assert_not_called()


def receiver_group(w):
    t = next(t for t in w['plan']['trials'] if t['condition'] == 'late-peer')
    data = w['ranks'][str(t['receiver'])]
    slots = next(d['slots'] for d in w['verdicts'][str(t['receiver'])]['trials'] if t['slot'] in d['slots'])
    early, late, sham = (next(r for r in data['invocations'] if r['slot'] == s) for s in slots)
    peer = next(r for r in w['ranks'][str(t['peer'])]['invocations'] if r['slot'] == t['slot'])
    return early, late, sham, peer, data['settings'], w['plan']['spec']


def decision_group(w):
    early, late, sham, peer, state, spec = receiver_group(w)
    peers = {r['slot']:r for r in w['ranks'][str(peer['rank'])]['invocations']}
    return early, late, sham, peer, peers[early['slot']], peers[sham['slot']], state, spec


def deschedule_before_post(row, shift):
    for obj, keys in [(row[k], ('start','end')) for k in ('post','drain','join')] + [
            (row['invocation'], ('end',)), (row['completion'], ('lower','upper'))] + [(api,('start','end')) for api in row['wait_apis']]:
        for key in keys: obj[key] += shift
    for k in row['nccl'] + [k for activities in row['roles'].values() for k in activities]:
        for key in ('launch_ns','api_end','start_ns','end_ns'): k[key] += shift
    synthetic_chain(row); calibrate_trial(row)


def test_gate_must_cover_receiver_opportunity_on_raw():
    from late_peer_rule import interval_decision, raw_intervention, NO_OPPORTUNITY
    from late_peer_profile import checked_mixed_row
    group = decision_group(witness('host')); early, late, _, peer, *_, spec = group
    def decide(): return interval_decision(*group, isolated=True)
    assert decide()['host_hold'] is True
    gate, = peer['signals']['delay']; gate['end'] = gate['start'] + spec['delay_ns'] + 100
    calibrate_trial(peer); c = peer['calibration']
    def contract(t): return t - 650 * min(max(0, t-gate['start']), gate['end']-gate['start']) // (gate['end']-gate['start'])
    for a in c['anchors']: a[2] = contract(a[2])
    for m in c['markers'].values(): m['raw_ns'] = list(map(contract, m['raw_ns']))
    c.update(measured_bounds(c, issuer=peer))
    assert checked_mixed_row(peer) is peer and c['isolation_error_ns'] <= spec['clock_error_ns']
    assert raw_intervention(early, late, peer)[0][1] < spec['delay_ns']
    assert decide()['reason'] == 'imposed peer delay not observed' and decide()['host_hold'] is None

    # Delay the peer between gate exit and its post so its Work still completes
    # after the receiver posts in both cases. The gate itself stays unchanged.
    deschedule_before_post(peer,5_000_000)
    for shift in (20_000_000, 8_750_000):
        deschedule_before_post(late,shift)
        assert checked_mixed_row(late) is late
        _, remaining, baseline = raw_intervention(early, late, peer)
        assert remaining[1] < baseline[0] and (remaining[1] < 0) == (shift == 8_750_000)
        result = decide()
        assert result['sham_passed'] and result['reason'] == NO_OPPORTUNITY
        assert result['post_hold'] is result['host_hold'] is None


def test_sham_activity_relation_and_start_order():
    from late_peer_rule import interval_decision
    group = decision_group(witness('real')); early, _, sham, *_ = group
    start = early['roles']['correction.0'][0]['start_ns']
    for row, displacement in ((early, 100_000), (sham, 110_000)):
        local = row['roles']['correction.0'][0]['start_ns']
        row['roles']['partial.1'][0].update(start_ns=local+displacement, end_ns=local+2_000_000)
        calibrate_trial(row)
    def decide(): return interval_decision(*group, isolated=True)
    assert decide()['sham_passed'] is True
    remote = sham['roles']['partial.1'][0]; remote['start_ns'] -= 200_000; calibrate_trial(sham)
    assert decide()['sham_passed'] is False  # Both overlap; only the start order changed.
    early['roles']['partial.1'][0]['start_ns'] = start+1_300_000; calibrate_trial(early)
    result = decide()  # Definite separation in baseline, overlap in sham, within the landmark tolerance.
    assert result['sham_passed'] is False and result['lane'] is None and result['serial_sum_falsified']


def test_post_hold_requires_contiguous_nccl_work_and_no_other_wait():
    from late_peer_rule import interval_decision
    group = decision_group(witness('gapped')); late = group[1]; scale = group[-1]['delay_ns']//100
    def at(x): return late['post']['start'] + (x-10)*scale
    late['roles']['partial.0'][0].update(start_ns=at(202), end_ns=at(206))
    kernel, = late['nccl']; tail = dict(kernel, activity_id=91, start_ns=at(115), launch_ns=at(11), api_end=at(11)+2500)
    kernel['end_ns'] = tail['start_ns']; late['nccl'].append(tail)
    def hold():
        calibrate_trial(late)
        return interval_decision(*group, isolated=True)['post_hold']
    assert hold() is True
    late['other_dependencies'] = [dict(name='cudaStreamWaitEvent', stream=7, start=at(12)+1, end=at(13)-1)]
    assert hold() is None
    late['other_dependencies'] = []; tail['start_ns'] = at(197)
    assert hold() is None


def test_blocking_sync_needs_the_cuda_api_and_its_work_target():
    from late_peer_rule import interval_decision
    group = decision_group(witness('host')); late = group[1]; wait, api = late['wait_apis']
    def hold(change):
        late['wait_apis'] = [wait, api | change]
        return interval_decision(*group, isolated=True)['host_hold']
    for change in ({'name':'cudaGetLastError'}, {'sync_kind':'stream'}, {'event':2}, {'tid':api['tid']+1},
                   {'context':2}, {'device':api['device']+1}, {'result':1}, {'end':late['drain']['end']+1}):
        assert hold(change) is None
    stream = dict(name='cuStreamSynchronize_v2', sync_kind='stream', stream=13)
    assert hold(stream) is True and hold(stream | {'stream':7}) is None
    for name, kind in [('cudaDeviceSynchronize_v3020','device'), ('cuCtxSynchronize','ctx')]:
        assert hold(dict(name=name, sync_kind=kind)) is True
    assert hold({}) is True


def test_capture_identity_and_complete_raw_inventory_on_both_readers():
    from late_peer_plan import capture_plan_sha256
    w = witness('host'); p = w['plan']; r = w['ranks']['0']; inv = r['invocations'][0]['invocation']
    assert reader.replay(w) == interval_verdicts(w)
    def refuses(reason, exclusions=None):
        reseal(w)
        for read in (reader.replay, interval_verdicts):
            with pytest.raises(ValueError, match=reason): read(w, exclusions=exclusions)
    w['plan'] = design(p['spec'], 'renamed'); refuses('invocation differs')
    w['plan_sha256'] = capture_plan_sha256(w['plan']); refuses('invocation differs')
    w['plan'] = p; refuses('capture digest'); w['plan_sha256'] = capture_plan_sha256(p)
    for key in ('run','trial','settings_sha256'):
        old = inv.pop(key); refuses('invocation differs'); inv[key] = 'foreign'; refuses('invocation differs'); inv[key] = old
    raw = r['raw_sha256']; forbidden = {'excluded_sha256':[raw['rank0.sqlite']]}
    refuses('reused acceptance', forbidden)
    saved = raw.pop('rank0.sqlite'); refuses('raw profile inventory', forbidden); raw['rank0.sqlite'] = saved
    raw['extra'] = seal('extra'); refuses('raw profile inventory'); del raw['extra']
    raw['nccl.node.101.log'] = raw.pop('nccl.node.100.log'); refuses('raw profile inventory')


@pytest.mark.parametrize('missing,mixed', [('correction.0',False), ('correction.1',False), ('partial.0',False), ('correction.1',True)])
def test_incomplete_sql_roles_keep_owned_pair_but_foreign_probes_do_not(tmp_path, missing, mixed):
    from late_peer_profile import profile
    w = witness('gapped'); p = w['plan']; db = tmp_path/'incomplete.sqlite'; native = sql_calibration_recording(db, p)
    original = next(r for r in profile(db, p, 0, native) if r['slot'] == 16)
    remote, = original['roles']['partial.1']; local, = original['roles']['partial.0']
    with sqlite3.connect(db) as c:
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where rowid=?', (remote['start_ns']+10_000, local['activity_id']))
        if mixed:
            c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=?',
                      (remote['api_end']+10,remote['api_end']+25,original['roles']['correction.0'][0]['correlation_id']))
            c.commit()
            assert 'unresolved' not in next(r for r in profile(db,p,0,native) if r['slot']==16)
        c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?', (original['roles'][missing][0]['activity_id'],))
    row = next(r for r in profile(db, p, 0, native) if r['slot'] == 16)
    assert row['unresolved'] == 'incomplete role activity' and row['device_ownership_proven']
    rows = w['ranks']['0']['invocations']; rows[rows.index(next(r for r in rows if r['slot'] == 16))] = row
    reseal(w); w['verdicts'] = interval_verdicts(w); rank = reader.replay(w)['0']
    pairs = next(e for e in rank['endpoints'] if e['slot'] == 16)['definite_kernel_intersections']
    expected = ('correction.0', 'partial.1') if missing == 'partial.0' else ('partial.0', 'partial.1')
    pair, = [v for v in pairs if tuple(x[0] for x in v['pair']) == expected]
    assert (pair['margin_ns'],pair['error_ns']) == (20_000 if missing == 'partial.0' else 10_000, 6)
    trial = next(t for t in rank['trials'] if 16 in t['slots'])
    assert rank['serial_sum_falsified'] and not rank['serial_policy_qualified'] and trial['lane'] is trial['host_hold'] is None
    for m in row['device_calibration']['markers'].values():
        for k in ('launch','fence'): m[k]['tid'] += 1 << 24
    reseal(w); rank = interval_verdicts(w)['0']
    assert not rank['serial_sum_falsified'] and 'foreign device probe process' in next(e for e in rank['endpoints'] if e['slot'] == 16)['unclassified']
    with pytest.raises(ValueError, match='foreign device probe process'): reader.replay(w)


@pytest.mark.parametrize('missing,scope', [('correction.1','drain'), ('partial.0','join')])
def test_unanchored_lane_requires_unique_independent_wait(tmp_path, missing, scope):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'unanchored.sqlite'; native = sql_calibration_recording(db, p)
    def read(): return next(r for r in profile(db, p, 0, native) if r['slot'] == 16)
    original = read(); corr = (original['completion']['wait']['call']['corr'] if scope == 'drain'
                               else original['join_event']['wait'])
    with sqlite3.connect(db) as c:
        c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?', (original['roles'][missing][0]['activity_id'],))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION select * from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?', (corr,))
    for stream in (None, 22, 7 if scope == 'drain' else 13, 99):
        if stream is not None:
            with sqlite3.connect(db) as c:
                c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=? and rowid not in '
                          '(select min(rowid) from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?)', (corr,corr))
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=? where correlationId=?', (stream,corr))
        refused = read()
        assert f'conflicting {scope} stream' in refused['unresolved'] and not refused.get('device_ownership_proven')


def test_clean_replay_matches_native_handle_inventory_and_wait_placement(monkeypatch, tmp_path):
    from contextlib import contextmanager
    import context_operand_runtime as wire
    case = get_case('dense_te_cp2_s4096_pp4_det').operand_window(2)
    samples = [dict(context_exchanges=[{}, {}]*n, context_writer={'batch_handle_counts': {'1': n}}) for n in (2, 3)]
    reference = dict(logical_rank=0,case=case.name,steps=samples)
    monkeypatch.setattr(wire,'admit',lambda *args: ({}, {}))
    monkeypatch.setattr(wire,'load_module',lambda *args: None)
    from context_budget_protocol import validate_replay_mode
    with pytest.raises(ValueError, match='separate replay purposes'):
        validate_replay_mode(case, 'nvtx', 1, False, operand_pilot=True, screen_plan=tmp_path/'screen')
    monkeypatch.setattr('context_budget_protocol.validate_replay_mode',lambda *args, **kwargs: None)
    def replay(purpose=None, replay_case=case):
        cap = SimpleNamespace(timing_mode='nvtx',warmup_steps=1)
        args = (dict(screen_plan=tmp_path/'screen',screen_capture=cap) if purpose is None else
                dict(attention=purpose,attention_capture=cap))
        return wire.ContextOperands.replay(replay_case,tmp_path,{},{},'sha',0,
                                           dict(reference, case=replay_case.name),timed=True,**args)
    clean = replay()
    assert clean.native_batch and clean.clean_screen and not clean.elapsed
    from attention_elapsed_plan import rules
    for sample in samples:
        for row in sample['context_exchanges']: row['layout'] = rules()['layout']
    for purpose in ('marker-free','installed'):
        with pytest.raises(ValueError, match='missing case-bound attention observer evidence'):
            replay(purpose)
        control = replay(purpose, get_case('dense_te_cp2').operand_window(2))
        assert control.native_batch and control.elapsed and not control.clean_screen
    samples[-1]['context_writer']['batch_handle_counts'] = {'2': 3}
    with pytest.raises(ValueError,match='one Work per batch'): replay()

    log = []
    @contextmanager
    def io():
        log.append('enter'); yield; log.append('exit')
    def work(name): return SimpleNamespace(wait=lambda: log.append(name))
    stream = SimpleNamespace(wait_event=log.append, record_event=lambda: 'copy-ready')
    monkeypatch.setattr(wire.torch.cuda, 'current_stream', lambda _: stream)
    dst = SimpleNamespace(is_cuda=True, device='cuda', copy_=lambda _: log.append('copy'))
    block = SimpleNamespace(record_stream=lambda _: None)
    consumer, = wire.ordered_copy(dst,block,[work('consumer'),work('surplus')],io,'preload',
                                   dict(destination_rank=0),native_batch=True)
    consumer.wait()
    assert log == ['enter','preload','copy','surplus','exit','consumer','copy-ready']


@pytest.mark.parametrize('failure', ['child', 'export', 'diagnostics unavailable'])
def test_failed_worker_keeps_bounded_diagnostics_and_reraises(tmp_path, monkeypatch, failure):
    import subprocess
    import run_late_peer as worker
    p = plan(); cloud = tmp_path/'cloud'; receipt = tmp_path/'receipt'; planfile = tmp_path/'plan'
    local_report = tmp_path/'local-success'; staging = tmp_path/'staging'; staging.mkdir()
    p.update(cloud_directory=str(cloud),receipt_path=str(receipt),local_report=str(local_report),source_sha256={},
             plan_path=str(planfile),gpu=8)
    planfile.write_text(json.dumps(p)); receipt.write_text(json.dumps(dict(matrix_sha256=digest(planfile),excluded_nodes=[])))
    monkeypatch.setattr(worker.timing,'CLOUD',tmp_path); monkeypatch.setattr(sys,'argv',['worker','--plan',str(planfile)])
    monkeypatch.setenv('TMPDIR',str(staging)); monkeypatch.setenv('KUBEBRAIN_NODE_NAME','test-node')
    for key, value in (p['spec']['environment'] | p['attention_environment']).items():
        if value is None: monkeypatch.delenv(key,raising=False)
        else: monkeypatch.setenv(key,value)
    monkeypatch.setattr(worker.subprocess,'check_output',lambda *args,**kwargs:'H800\n'*8)
    error = subprocess.CalledProcessError(3, failure)
    real_run = subprocess.run
    def run(cmd, **kwargs):
        nonlocal error
        if cmd[:2] == ['nsys','export']:
            # Exercise the OS stderr redirection and preserve the actual failing child's exception.
            emit = f"import sys; sys.stderr.write('x'*{worker.DIAGNOSTIC_BYTES}+'unique export stderr 93cb\\n'); sys.exit(3)"
            try:
                return real_run([sys.executable,'-c',emit], **kwargs)
            except subprocess.CalledProcessError as exc:
                error = exc
                raise
        log = kwargs['stdout']; root = Path(log.name).parent
        log.write('x'*worker.DIAGNOSTIC_BYTES+'fatal\n')
        (root/'nccl.worker.999.log').write_text('NCCL failure details')
        (root/'samples').mkdir(); (root/'samples/rank0.json').write_text('{"partial":')
        (root/'rank0.nsys-rep').write_bytes(b'partial rep')
        if failure != 'export': raise error
    monkeypatch.setattr(worker.subprocess, 'run', run)
    if failure == 'diagnostics unavailable':
        def unavailable(*args): raise OSError('unavailable')
        monkeypatch.setattr(worker,'preserve_failure_diagnostics',unavailable)
    with pytest.raises(subprocess.CalledProcessError) as raised: worker.main()
    assert raised.value is error and not list(staging.iterdir())
    assert not (cloud/'profiles.json').exists() and not local_report.exists()
    if failure != 'diagnostics unavailable':
        diag = cloud/'failed_diagnostics'; record = json.loads((diag/'failure.json').read_text())
        assert record['failed'] is record['partial'] is True and record['run'] == p['run']
        assert record['exception']['returncode'] == 3 and record['exception']['type'] == 'CalledProcessError'
        if failure == 'export':
            tail = (diag/'rank0.export.log').read_bytes()
            assert len(tail) == worker.DIAGNOSTIC_BYTES and tail.endswith(b'unique export stderr 93cb\n')
        saved = (diag/'native.log').read_bytes()
        assert len(saved) == worker.DIAGNOSTIC_BYTES and saved.endswith(b'fatal\n')
        assert (diag/'nccl.worker.999.log').read_text() == 'NCCL failure details'
        assert (diag/'samples/rank0.json').read_text() == '{"partial":' and not (diag/'rank0.nsys-rep').exists()


def test_matched_raw_causality_preserves_independent_endpoints():
    from late_peer_rule import UNCERTAIN
    w = witness('real'); early, late, sham, peer, *_ = receiver_group(w)
    assert w['verdicts']['0']['trials'][0]['lane'] == 'independent-streams'
    endpoints = w['verdicts']['0']['endpoints']
    saved = {id(r):deepcopy(r) for r in (late,peer)}
    for fault,reason in [('receiver finished','receiver work completed before peer post'),
                         ('signal','matched peer gate contradicts signal causality'),
                         ('peer finished','peer work completed before receiver post'),
                         ('peer post straddles',UNCERTAIN), ('receiver post straddles',UNCERTAIN)]:
        for r in (late,peer): r.clear(); r.update(deepcopy(saved[id(r)]))
        if fault in ('receiver finished','signal','peer post straddles'):
            # Change only the peer's measured RAW origin. Its own event order and gate duration stay valid.
            shift = {'receiver finished':30_000_000, 'signal':-5_000_000,
                     'peer post straddles':late['completion']['lower'] - peer['post']['end']}[fault]
            peer['clock'] += shift; calibrate_trial(peer, raw_offset=shift)
        else:
            # The receiver signalled on time but was descheduled before entering its post.
            until = peer['completion']['upper']+500 if fault == 'peer finished' else peer['completion']['lower']
            shift = until-late['post']['start']
            deschedule_before_post(late,shift)
        reseal(w); w['verdicts'] = interval_verdicts(w); rank = reader.replay(w)['0']; trial = rank['trials'][0]
        assert trial['sham_passed'] and trial['isolated'] and trial['reason'] == reason
        assert trial['post_hold'] is trial['host_hold'] is trial.get('lane_observation') is trial['lane'] is None
        assert trial['serial_sum_falsified'] and trial['activities']['late-peer']['definite_kernel_intersections']
        assert rank['endpoints'] == endpoints

    # Original R9 host-hold counterexample: same gate length, 30 ms later on RAW.
    w = witness('host'); _, _, _, peer, *_ = receiver_group(w)
    assert w['verdicts']['0']['trials'][0]['host_hold'] is True
    peer['clock'] += 30_000_000; calibrate_trial(peer,raw_offset=30_000_000)
    reseal(w); w['verdicts'] = interval_verdicts(w); trial = reader.replay(w)['0']['trials'][0]
    assert trial['reason'] == 'receiver work completed before peer post' and trial['host_hold'] is None


def test_modern_acquisition_identity_required_and_excluded():
    w = witness('host'); policy_spec = protocol(verify_design(w['plan']))
    for key in ('job','plan_sha256','profiles_sha256','receipt_sha256','witness_sha256'):
        old = w[key]; ban = {'excluded':[old]}
        for fn in (reader.replay, interval_verdicts):
            with pytest.raises(ValueError, match='reused acceptance'): fn(w, exclusions=ban)
        with pytest.raises(ValueError, match='reused acceptance'):
            interval_policy(policy_spec, {'witness':w}, forbidden=[old])
        for bad in (None, '', ' '+old, old+' ', *([] if key=='job' else ['g'*64, 'a'*63])):
            if bad is None: w.pop(key, None)
            else: w[key] = bad
            if key != 'witness_sha256': reseal(w)
            for fn in (reader.replay, interval_verdicts):
                with pytest.raises(ValueError, match='invalid acquisition|witness hash'): fn(w, exclusions=ban)
            with pytest.raises(ValueError, match='invalid acquisition|witness hash'):
                interval_policy(policy_spec, {'witness':w}, forbidden=[old])
        w[key] = old; reseal(w)
    banned = w['witness_sha256']; w['witness_sha256'] = 'f'*64
    for read in (reader.replay, interval_verdicts):
        with pytest.raises(ValueError,match='witness hash'): read(w, exclusions={'excluded':[banned]})
    with pytest.raises(ValueError,match='witness hash'):
        interval_policy(policy_spec, {'witness':w}, forbidden=[banned])
    reseal(w)
    assert reader.replay(w) == w['verdicts']


def test_calibration_only_extraction_and_policy_boundary(tmp_path):
    from late_peer_profile import profile
    from extract_regime_screen import extract_rank
    p = plan(calibration_only=True); case = verify_design(p, allow_calibration=True)
    assert p['purpose'] == CALIBRATION_PURPOSE and p['registered_policy_eligible'] is False
    assert p['run'] != plan()['run'] and p['trials'] == plan()['trials']
    for wrong in (p | {'registered_policy_eligible':True}, p | {'run':plan()['run']},
                  p | {'spec':p['spec'] | {'delay_ns':50_000_000}}):
        with pytest.raises(ValueError): verify_design(wrong, allow_calibration=True)
    db = tmp_path/'calibration.sqlite'; n = sql_calibration_recording(db,p); rows = profile(db,p,0,n)
    assert len(rows)==12 and all('calibration' in r and 'unresolved' not in r for r in rows)
    with sqlite3.connect(db) as c, pytest.raises(ValueError,match='not a clean capture'):
        extract_rank(c,case,0,'dense_native_sample',[5],{},'native')
    w = witness('real', calibration_only=True); w['ranks']['0']['invocations'] = rows; reseal(w)
    w['verdicts'] = interval_verdicts(w, allow_calibration=True)
    assert reader.replay(w, allow_calibration=True)['0']['serial_sum_falsified']
    import subprocess
    saved = tmp_path/'witness.json'; saved.write_text(json.dumps(w))
    assert json.loads(subprocess.check_output([sys.executable, reader.__file__, '--recompute', str(saved)])) == w['verdicts']
    for fn in (lambda:verify_design(p),lambda:interval_verdicts(w),lambda:reader.replay(w),
               lambda:interval_peer_report(w),lambda:interval_policy(protocol(case),{'witness':w})):
        with pytest.raises(ValueError,match='calibration-only|decision capture'): fn()


def test_external_matching_spec_pins_canonical_bytes(tmp_path, monkeypatch):
    import late_peer_plan as lp
    import submit_late_peer as submit
    case = plan()['case']; source = lp.registration_spec_path(case)
    # Place the canonical registration in a second checkout; never modify the real frozen file.
    checkout = tmp_path/'checkout'; canonical = checkout/'frozen_cases'/source.name
    canonical.parent.mkdir(parents=True); canonical.write_bytes(source.read_bytes())
    external = tmp_path/'external.json'; external.write_bytes(source.read_bytes())
    monkeypatch.setattr(lp,'__file__',str(checkout/'late_peer_plan.py'))
    p = submit.prepare(external,'R10ExternalUnit'); pins = p['source_sha256']
    assert verify_design(p).name == case and pins[str(canonical)] == pins[str(external)] == digest(source)
    canonical.write_bytes(canonical.read_bytes()+b'\n')
    checks = submit.timing.verify_hashes({str(k):pins[str(k)] for k in (external,canonical)})
    assert checks == {str(external):True,str(canonical):False}


@pytest.mark.parametrize('control', ['undisturbed','sham'])
def test_control_peer_causality_and_completeness(control):
    from late_peer_rule import UNCERTAIN
    w = witness('real'); e, _, s, *_ = receiver_group(w); r = e if control == 'undisturbed' else s
    rows = w['ranks']['1']['invocations']; peer = next(o for o in rows if o['slot'] == r['slot'])
    original = deepcopy(peer); activities = w['verdicts']['0']['trials'][0]['activities']
    for fault,reason in [('forward','receiver work completed before peer post'),
            ('reverse','peer work completed before receiver post'), ('straddle',UNCERTAIN),
            ('dependency','competing CUDA wait'), ('clock','missing issuer clock'),
            ('unresolved','unresolved trial endpoint'), ('row','missing control peer')]:
        if fault == 'row': rows.remove(peer)
        elif fault == 'unresolved': peer['unresolved'] = ''
        elif fault == 'clock': del peer['calibration']; peer['unresolved'] = reason
        elif fault == 'dependency': peer['other_dependencies'] = [dict(name='cudaStreamWaitEvent', table='CUPTI_ACTIVITY_KIND_RUNTIME', rowid=95)]
        else:
            shift = (30_000_000 if fault == 'forward' else -30_000_000 if fault == 'reverse' else
                     r['completion']['lower'] - peer['post']['end'])
            peer['clock'] += shift; calibrate_trial(peer, raw_offset=shift)
        reseal(w); w['verdicts'] = interval_verdicts(w); out = reader.replay(w); trial = out['0']['trials'][0]
        assert reason in trial['reason'] and trial['sham_passed'] is not True and trial['isolated']
        assert trial['host_hold'] is trial['post_hold'] is trial['lane'] is None
        assert trial['activities'] == activities and trial['serial_sum_falsified']
        endpoint, = [o for o in out['1']['endpoints'] if o['slot'] == r['slot']]
        assert endpoint['role'] == 'peer' and ('unclassified' in endpoint) == (fault == 'row')
        priced = interval_policy(protocol(verify_design(w['plan'])), {'witness':w})
        assert not priced['controls_admissible'] and priced['serial_sum_falsified']
        if fault == 'row': rows.append(peer)
        peer.clear(); peer.update(deepcopy(original))


@pytest.mark.parametrize('endpoint', ['receiver','peer'])
def test_sham_must_preserve_post_timing_at_both_endpoints(endpoint):
    w = witness('host'); spec = protocol(verify_design(w['plan']))
    before = reader.replay(w)['0']['trials'][0]
    assert before['sham_passed'] and before['host_hold'] and interval_policy(spec, {'witness': w})['controls_admissible']
    early, _, sham, _, early_peer, sham_peer, _, config = decision_group(w)
    a,b = (early,sham) if endpoint=='receiver' else (early_peer,sham_peer)
    shift = 1_750_000
    b['signals']['signal'][0]['end'] += shift
    deschedule_before_post(b, shift)
    assert b['post']['start'] - b['clock_range']['end'] - (a['post']['start'] - a['clock_range']['end']) == shift
    assert shift > config['control_tolerance_ns']
    reseal(w); w['verdicts'] = interval_verdicts(w); trial = reader.replay(w)['0']['trials'][0]
    assert trial['sham_passed'] is False and trial['reason'] == 'failed sham'
    assert trial['lane'] is trial['host_hold'] is trial['post_hold'] is None and trial['activities'] == before['activities']
    priced = interval_policy(spec, {'witness':w})
    assert priced['controls_admissible'] is False and all(v is None for v in priced['peer_holds'].values())


@pytest.mark.parametrize('key,value', [('rule','grouped-work-order-v1'), ('reader','native-work-nsys-v2')])
def test_declared_reader_and_rule_must_match_the_plan(key, value):
    w = witness('host'); old = w['witness_sha256']
    assert interval_verdicts(w) == reader.replay(w) and w['verdicts']['0']['trials'][0]['host_hold']
    w[key] = value; reseal(w); assert old != w['witness_sha256']
    for read in (interval_verdicts,reader.replay):
        with pytest.raises(ValueError, match='witness hash or rule changed'): read(w, exclusions={'excluded':[old]})


@pytest.mark.parametrize('scope', ['drain','join'])
def test_lost_wait_corroboration_preserves_only_independent_stream_evidence(tmp_path, scope):
    from late_peer_profile import profile
    w = witness('gapped'); p = w['plan']; db = tmp_path/'lost.sqlite'; native = sql_calibration_recording(db,p)
    def replay():
        rows = profile(db,p,0,native); row = next(r for r in rows if r['slot']==16)
        w['ranks']['0']['invocations'] = rows; reseal(w); w['verdicts'] = interval_verdicts(w)
        return row, reader.replay(w)['0']['trials'][0]
    base, before = replay()
    assert base['device_ownership_proven'] and 'unresolved' not in base
    observed = before['activities']['late-peer']; pair, = observed['definite_kernel_intersections']
    assert (pair['margin_ns'], pair['error_ns']) == (20_000,6)
    corr = base['completion']['wait']['call']['corr'] if scope=='drain' else base['join_event']['wait']
    for fault in ('opposite stream', 'missing activity', 'missing label and activity', 'missing API',
                  'missing activity and anchor', 'conflicting surviving join record'):
        if fault == 'conflicting surviving join record' and scope == 'drain': continue
        # Each mutation starts from the same complete recording.
        original = db.read_bytes()
        with sqlite3.connect(db) as c:
            if fault == 'opposite stream':
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=? where correlationId=?',
                          (7 if scope=='drain' else 13,corr))
            else:
                c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?', (corr,))
                if fault == 'missing label and activity':
                    c.execute('delete from NVTX_EVENTS where start=? and text like ?', (base[scope]['start'],f'%|event={scope}%'))
                elif fault == 'missing API':
                    c.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?', (corr,))
                elif fault == 'missing activity and anchor':
                    role = 'correction.1' if scope=='drain' else 'partial.0'
                    c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?', (base['roles'][role][0]['activity_id'],))
                elif fault == 'conflicting surviving join record':
                    pid = base['join']['tid'] & ~0xffffff
                    c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,2,7,?,?,null)',
                              (pid,base['join_event']['record']))
        row,trial = replay(); assert row['unresolved'] and trial['post_hold'] is trial['host_hold'] is trial['lane'] is None
        if fault in ('opposite stream', 'missing activity and anchor', 'conflicting surviving join record'):
            assert 'roles' not in row and not row.get('device_ownership_proven') and 'late-peer' not in trial['activities']
        else:
            assert row['device_ownership_proven'] and row['roles'] == base['roles']
            assert row['device_calibration'] == base['device_calibration'] and trial['activities']['late-peer'] == observed
        db.write_bytes(original)


@pytest.mark.parametrize('endpoint', [0,1,2,3,4,5])
def test_bilateral_sham_requires_owned_device_lanes(endpoint):
    w = witness('host'); group = decision_group(w); state = protocol(verify_design(w['plan']))
    base = w['verdicts']['0']['trials'][0]; assert base['host_hold'] and base['sham_passed']
    row = group[endpoint]; row['roles']['correction.1'][0]['stream'] = row['roles']['correction.0'][0]['stream']
    reseal(w); w['verdicts'] = interval_verdicts(w); out = reader.replay(w)['0']['trials'][0]
    assert out['sham_passed'] is out['host_hold'] is out['post_hold'] is None
    assert out['reason'] == 'unresolved activity ownership'
    assert all(base['activities'][k] == v for k,v in out['activities'].items())
    assert len(out['activities']) == (2 if endpoint < 3 else 3)
    assert not interval_policy(state, {'witness':w})['controls_admissible']


def test_legacy_dispatch_requires_bound_historical_plan():
    from late_peer_rule import verdicts
    archive = json.loads(gzip.decompress((Path(__file__).parent/'fixtures/seq256_late_peer_v1.json.gz').read_bytes()))
    assert verdicts(archive) == reader.replay(archive)
    for key in ('rule','registered_policy_eligible','attention_environment','configuration_sha256','structural_receipt'):
        archive['plan'][key] = None; reseal(archive)
        for check in (verdicts, reader.replay):
            with pytest.raises(ValueError): check(archive)
        del archive['plan'][key]
    archive['plan']['recipe'] = 'changed'; reseal(archive)
    for check in (verdicts, reader.replay):
        with pytest.raises(ValueError, match='capture digest'): check(archive)
    for only in (True, False):
        w = witness('host', calibration_only=only); del w['plan']['rule']
        w.update(rule='grouped-work-order-v1', reader='native-work-nsys-v2'); reseal(w)
        for check in (verdicts, lambda v: reader.replay(v, allow_calibration=only)):
            with pytest.raises(ValueError): check(w)


def test_scope_boundaries_and_missing_join_identity(tmp_path):
    from late_peer_profile import profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'scopes'; n = sql_calibration_recording(db,p)
    def read(): return next(r for r in profile(db,p,0,n) if r['slot'] == 16)
    ref = read(); original = db.read_bytes(); jc = ref['join_event']['wait']; dc = ref['completion']['wait']['call']['corr']
    pairs = device_observation(ref,1000)['definite_kernel_intersections']; assert pairs
    for value in (None,0xffffffff,'deleted'):
        with sqlite3.connect(db) as c:
            if value == 'deleted': c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?',(jc,))
            else: c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventId=? where correlationId=?',(value,jc))
        row = read(); assert 'unresolved' in row and 'join_event' not in row
        assert device_observation(row,1000)['definite_kernel_intersections'] == pairs
        db.write_bytes(original)
    for scope,corr,wrong in [('drain',dc,7),('join',jc,13)]:
        for crossing in (False, True):
            with sqlite3.connect(db) as c:
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=? where correlationId=?',(wrong,corr))
                if crossing:
                    c.execute('update NVTX_EVENTS set end=(select end-1 from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?) '
                              'where start=? and text like ?', (corr,ref[scope]['start'], '%|event='+scope+'%'))
            row = read(); assert not row.get('device_ownership_proven') and scope in row['unresolved']
            db.write_bytes(original)
    with sqlite3.connect(db) as c:
        c.execute("insert into StringIds values(882,'cuGraphEventRecordNodeSetEvent')")
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=882 where correlationId=?',(dc,))
    row = read(); assert not row.get('device_ownership_proven') and 'unexpected drain operation' in row['unresolved']
    db.write_bytes(original)
    for name, ok in [('cuEventRecordWithFlags_v2_ptsz_v3', True), ('cuGraphEventRecordNodeSetEvent', False)]:
        with sqlite3.connect(db) as c:
            c.execute('insert into StringIds values(881,?)',(name,))
            c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=881 where correlationId=?',(ref['join_event']['record'],))
        row = read(); assert ('join_event' in row) == ok
        db.write_bytes(original)


@pytest.mark.parametrize('endpoint', range(6))
def test_role_streams_match_concrete_work_and_join_anchors(endpoint):
    w = witness('host'); state = protocol(verify_design(w['plan'])); row = decision_group(w)[endpoint]
    base = reader.replay(w)['0']['trials'][0]; assert base['sham_passed'] and base['host_hold']
    assert interval_policy(state, {'witness':w})['controls_admissible']
    original = deepcopy(row)
    for fault in ('sentinel', 'swap', 'unknown NCCL', 'join source', 'join destination', 'Work record'):
        if fault in ('sentinel', 'swap'):
            for items in row['roles'].values():
                for k in items:
                    k['stream'] = {13:0xffffffff, 7:7}[k['stream']] if fault == 'sentinel' else {13:7, 7:13}[k['stream']]
            row['priorities'][str(0xffffffff)] = 0
        elif fault == 'unknown NCCL': row['nccl'][0]['stream'] = None
        elif fault == 'Work record': row['completion']['record']['stream'] = 13
        else: row['join_event'][fault.split()[1]] = 22
        reseal(w); w['verdicts'] = interval_verdicts(w); out = reader.replay(w)['0']['trials'][0]
        assert out['sham_passed'] is out['host_hold'] is out['post_hold'] is None
        assert out['reason'] == 'unresolved activity ownership' and len(out['activity_refusals']) == 1
        assert len(out['activities']) == (2 if endpoint < 3 else 3)
        assert all(base['activities'][name] == obs for name,obs in out['activities'].items())
        assert not interval_policy(state, {'witness':w})['controls_admissible']
        row.clear(); row.update(deepcopy(original))


def test_modern_replay_authenticates_scoped_work_and_join_calls(tmp_path, monkeypatch):
    from test_late_peer_native import calibrated_post_control
    w, _, _, _, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16); original = deepcopy(row)
    control = decide(); assert control['sham_passed'] and control['post_hold']
    for fault in ('work record', 'drain wait', 'join record', 'all three', 'failed record', 'failed drain',
                  'failed join', 'early Work record', 'reversed join', 'unmatched drain', 'unmatched join'):
        row.clear(); row.update(deepcopy(original)); c = row['completion']
        rec, wait = c['record']['call'], c['wait']['call']; jr, jw = row['join_apis']
        scoped, = (a for a in row['wait_apis'] if a['corr'] == wait['corr'])
        graph = 'cuGraphEventRecordNodeSetEvent'
        if fault in ('all three', 'work record'): rec['name'] = graph
        if fault in ('all three', 'drain wait'): scoped['name'] = wait['name'] = graph
        if fault in ('all three', 'join record'): jr['name'] = graph
        if fault == 'failed record': rec['result'] = 1
        if fault == 'failed drain': scoped['result'] = wait['result'] = 1
        if fault == 'failed join': jw['result'] = 1
        if fault == 'early Work record': rec['start'] = row['group_end']['start']
        if fault == 'reversed join': jr['end'] = jw['end']
        if fault == 'unmatched drain': c['wait']['call'] = wait | {'rowid':-1}
        if fault == 'unmatched join': row['join_event']['record'] = jw['corr']
        out = decide(); assert 'retained host chain' in out['reason'], fault
        assert out['host_hold'] is out['post_hold'] is out['lane'] is None
        assert out['activities'] == control['activities']


@pytest.mark.parametrize('kind', [2, 3])
def test_join_wait_target_and_recording_instance_are_independent(tmp_path, kind):
    from late_peer_profile import profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'join'; native = sql_calibration_recording(db,p)
    def read(): return next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    ref = read(); jc = ref['join_event']['wait']; rc = ref['join_event']['record']; pid = ref['join']['tid'] & ~0xffffff
    with sqlite3.connect(db) as c:
        c.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT add column eventSyncId')
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column eventSyncId')
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column syncType')
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,2,13,?,?,null,100000)', (pid,rc))
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventSyncId=100000,syncType=? where correlationId=?',(kind,jc))
    base = read(); assert base['device_ownership_proven'] and base['join_event'] == ref['join_event']
    pairs = device_observation(base,1000)['definite_kernel_intersections']; assert pairs[0]['margin_ns'] == 20000
    original = db.read_bytes()
    for column in ('eventId','streamId'):
        for value in (None,0xffffffff):
            for mismatch in (False,True):
                with sqlite3.connect(db) as c:
                    c.execute(f'update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set {column}=?,eventSyncId=? where correlationId=?',
                              (value,100000+int(mismatch),jc))
                row = read(); assert 'unresolved' in row and 'join_event' not in row
                if column == 'eventId' and not mismatch:
                    assert row['unresolved'] == 'missing waited event identity'
                    assert device_observation(row,1000)['definite_kernel_intersections'] == pairs
                else:
                    assert not row.get('device_ownership_proven')
                    if column == 'eventId': assert 'recording instance' in row['unresolved']
                db.write_bytes(original)


@pytest.mark.parametrize('position', range(6), ids=['early','late','sham','peer','early_peer','sham_peer'])
def test_replay_requires_distinct_physical_rows_from_each_issuer(position):
    w = witness('real'); group = decision_group(w)[:6]; row = group[position]
    def endpoints(verdicts):
        return [next(o for o in verdicts[str(r['rank'])]['endpoints'] if o['slot'] == r['slot']) for r in group]
    def pairs(o): return {k:v for k,v in o.items() if k.endswith(('intersections','pairs'))}
    control = endpoints(reader.replay(w)); assert all('unclassified' not in o for o in control)
    k = row['roles']['partial.1'][-1]; original = dict(k)
    for change in ({'activity_id': row['roles']['correction.0'][0]['activity_id']},
                   {'activity_id': row['nccl'][0]['activity_id']}, {'activity_id': True},
                   {'launch_tid': row['invocation']['tid']+1}, {'launch_tid': None}):
        k.update(change); reseal(w); w['verdicts'] = interval_verdicts(w); result = reader.replay(w)
        affected = result['0']['trials'][0]
        assert len(affected['activity_refusals']) == 1
        assert affected['sham_passed'] is affected['lane'] is affected['post_hold'] is affected['host_hold'] is None
        for i, o in enumerate(endpoints(result)):
            if i == position: assert o['unclassified'] and not pairs(o)
            else: assert 'unclassified' not in o and pairs(o) == pairs(control[i])
        k.update(original)


@pytest.mark.parametrize('edge', ['start', 'end'])
def test_group_end_owns_nccl_launch_but_not_its_execution(tmp_path, monkeypatch, edge):
    from test_late_peer_native import calibrated_post_control
    from late_peer_profile import profile
    _, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16); group = row['group_end']; kernel, = row['nccl']
    assert group['start'] <= kernel['launch_ns'] <= kernel['api_end'] <= group['end'] < kernel['end_ns']
    baseline = decide(); assert baseline['post_hold']
    old = group[edge]; group[edge] = kernel['launch_ns']+1 if edge == 'start' else kernel['api_end']-1
    out = decide(); assert 'NCCL launch outside group' in out['reason'] and out['post_hold'] is None
    assert out['activities'] == baseline['activities']
    with sqlite3.connect(db) as conn:
        assert conn.execute(f'update NVTX_EVENTS set {edge}=? where {edge}=? and text like ?',
                            (group[edge],old,'%|event=group_end%')).rowcount == 1
    raw = next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    assert not raw['nccl'] and 'unobserved group-end NCCL' in raw['unresolved']


def test_reversed_work_bounds_preserve_device_observations(tmp_path, monkeypatch):
    from test_late_peer_native import calibrated_post_control
    from late_peer_rule import interval_decision
    w, _, _, _, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16); c = row['completion']
    base = decide(); assert base['post_hold'] and c['lower'] < c['upper']
    c['lower'], c['upper'] = c['upper'], c['lower']
    for out in (decide(), interval_decision(*decision_group(w), isolated=True)):
        assert 'reversed Work bounds' in out['reason'] and out['lane'] is out['post_hold'] is out['host_hold'] is None
        assert out['activities'] == base['activities'] and out['serial_sum_falsified'] == base['serial_sum_falsified']
    c['lower'], c['upper'] = c['upper'], c['lower']; assert decide() == base


@pytest.mark.parametrize('missing', [None, 0xffffffff, 'absent row'])
def test_join_record_handle_survives_missing_wait_handle(tmp_path, missing):
    from late_peer_profile import profile
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'recording'; native = sql_calibration_recording(db,p)
    def read(): return next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    ref = read(); rec, wait = ref['join_apis']; tid = rec['tid']; pid = tid & ~0xffffff
    expected = device_observation(ref,1000); assert expected['definite_kernel_intersections']
    with sqlite3.connect(db) as c:
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column syncType')
        if missing == 'absent row':
            c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?',(wait['corr'],))
        else:
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=3,eventId=? where correlationId=?',(missing,wait['corr']))
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,2,13,?,?,null)',(pid,rec['corr']))
    for a in (None, rec['start']-3, wait['end']+1, rec['end']+1):
        with sqlite3.connect(db) as c:
            for table in ('RUNTIME','CUDA_EVENT'): c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=997700')
            if a is not None:
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,997700,1,0)',(a,a+1,tid+1))
                c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,2,80,?,997700,null)',(pid,))
        row = read(); assert 'join_event' not in row
        if a == rec['end']+1:
            assert not row.get('device_ownership_proven') and 'overwritten' in row['unresolved']
        else:
            assert row['unresolved'] == ('ambiguous join wait' if missing == 'absent row' else 'missing waited event identity')
            assert device_observation(row,1000) == expected


def test_retained_async_wait_needs_lane_evidence_or_inventory():
    from late_peer_profile import Missing, retained_host_chain
    w = witness('host'); row = decision_group(w)[1]
    work, sync = row['wait_apis']; assert sync['work_sync']
    extra = dict(work, rowid=500, corr=500, start=work['end']+1, end=work['end']+2)
    row['wait_apis'].append(extra)
    with pytest.raises(Missing, match='missing from inventory'): retained_host_chain(row)
    row['other_dependencies'] = [extra]; retained_host_chain(row)
    row['other_dependencies'] = []; extra['stream'] = 81; retained_host_chain(row)
    for stream in (7, 81):
        extra.update(stream=stream, context=1, device=4)
        with pytest.raises(Missing, match='missing from inventory'): retained_host_chain(row)
    extra.update(stream=7, context=2, device=1); retained_host_chain(row)
    extra['device'] = None
    with pytest.raises(Missing, match='missing from inventory'): retained_host_chain(row)


def test_retained_work_bounds_respect_device_and_poll_anchors():
    from late_peer_profile import Missing, retained_host_chain
    w = witness('real'); row = decision_group(w)[1]; c = row['completion']; lo, hi = c['lower'], c['upper']
    base = reader.replay(w)['0']['trials'][0]; assert base['serial_sum_falsified'] and base['lane']
    c.update(lower=hi,upper=lo); reseal(w); w['verdicts'] = interval_verdicts(w)
    result = reader.replay(w)['0']['trials'][0]
    assert result['activities'] == base['activities'] and result['serial_sum_falsified'] and result['lane'] is None
    for lower, upper in [(lo-1,hi), (lo,row['roles']['partial.1'][0]['start_ns']+1), (False,hi)]:
        c.update(lower=lower,upper=upper)
        with pytest.raises(Missing, match='Work bounds'): retained_host_chain(row)
    row = decision_group(witness('host'))[1]; c = row['completion']; _, sync = row['wait_apis']
    c['upper'] = sync['end']+1
    with pytest.raises(Missing, match='follows its synchronization'): retained_host_chain(row)
    lo = c['lower']; hi = sync['end']; c['upper'] = hi; c['successor'] = None
    polls = [dict(sync, name='cudaEventQuery', rowid=91+i, corr=91+i, start=t, end=t+1, result=result)
             for i,(t,result) in enumerate(((lo,600),(hi-1,0)))]
    row['wait_apis'][1:] = polls; c['poll'] = polls; retained_host_chain(row, blocking=True)
    with pytest.raises(Missing, match='Work poll evidence'): retained_host_chain(row, blocking=False)
    for lower, upper in ((lo,hi+1),(lo,hi)):
        c.update(lower=lower, upper=upper)
        if upper == hi: polls[0].update(start=lo+1,end=lo+2)
        with pytest.raises(Missing, match='Work poll evidence'): retained_host_chain(row, blocking=True)


def test_only_retained_anchors_can_narrow_work_bounds(tmp_path, monkeypatch):
    from test_late_peer_native import calibrated_post_control
    from late_peer_profile import profile
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16)
    positive = decide(); assert positive['post_hold']
    successor = row['completion']['successor']
    assert successor['start'] == row['completion']['upper']
    with sqlite3.connect(db) as c:
        assert c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=1 where correlationId=?',
                         (successor['corr'],)).rowcount == 1
    failed = next(r for r in profile(db,p,0,native) if r['slot'] == 16)
    assert failed['completion']['successor'] is None and failed['completion']['upper'] == row['roles']['partial.1'][0]['start_ns']
    with sqlite3.connect(db) as c:
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=0 where correlationId=?',(successor['corr'],))
        assert c.execute('delete from '+successor['table']+' where correlationId=?',(successor['corr'],)).rowcount == 1
    w['ranks']['0']['invocations'] = rows = profile(db,p,0,native)
    row = next(r for r in rows if r['slot'] == 16); c = row['completion']
    assert c['successor'] is None and decide()['post_hold'] is None
    lo, hi = c['lower'], c['upper']; assert lo < hi
    for lower, upper in ((lo,lo), (hi,hi)):
        c.update(lower=lower, upper=upper); out = decide()
        assert 'Work bounds differ from retained anchors' in out['reason'] and out['post_hold'] is None
        assert out['activities'] == positive['activities']


def test_exact_work_wait_reconciles_all_exported_targets(tmp_path, monkeypatch):
    from test_late_peer_native import calibrated_post_control
    _, _, _, _, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16); c = row['completion']; wait = c['wait']
    base = decide(); assert 'event' not in c['record'] and base['post_hold']
    for k in ('context', 'device', 'stream', 'event'):
        assert wait['call'][k] == wait[k]
        wait['call'][k] += 1
        out = decide(); assert 'inconsistent Work record or drain wait' in out['reason']
        assert out['post_hold'] is out['host_hold'] is None and out['activities'] == base['activities']
        wait['call'][k] -= 1


def test_modern_reader_requires_transitive_sources_and_loaded_helpers(tmp_path, monkeypatch):
    from submit_late_peer import prepare
    source = prepare(H/'frozen_cases/late_peer_s4096_pp4_det.json', 'ReaderPins', calibration_only=True)['source_sha256']
    external = {'fidelity_nsys_breakdown': 'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
                'src.core.context_attention': 'megatron-sim-engine/src/core/context_attention.py',
                'src': 'megatron-sim-engine/src/__init__.py', 'src.core': 'megatron-sim-engine/src/core/__init__.py'}
    current = reader.reader_sources(source, modern=True)
    for key in ('report_late_peer.py', 'context_budget_protocol.py', 'submit_late_peer.py',
                'context_budget_diagnostic.py', 'target_dense_residuals.py', 'target_timing_cases.py',
                'target_dense_timing_matrix.py', *external.values()):
        path = (H.parents[2] if '/' in key else H)/key
        assert current[key] == source[str(path)] == digest(path)
        bad = source.copy(); del bad[str(path)]
        for pins in (bad, bad | {str(path): '0'*64}):
            with pytest.raises(ValueError, match='changed reader source: unsupported source manifest'):
                reader.reader_sources(pins, modern=True)
    for name, key in external.items():
        with monkeypatch.context() as patch:
            patch.setattr(sys.modules[name], '__file__', str(tmp_path/key))
            with pytest.raises(ValueError, match='changed reader source: unsupported source manifest'):
                reader.reader_sources(source, modern=True)


def test_modern_reader_rejects_changed_helper_in_relocated_checkout(tmp_path):
    import os
    import shutil
    import subprocess
    from target_dense_timing_matrix import task_module_sources
    root = H.parents[2]; local = tmp_path/H.relative_to(root); local.mkdir(parents=True)
    helpers = [root/'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
               root/'megatron-sim-engine/src/core/context_attention.py']
    pins = {}
    for src in sorted(task_module_sources([Path(reader.__file__)])) + helpers + [
            root/'megatron-sim-engine/src/__init__.py', root/'megatron-sim-engine/src/core/__init__.py']:
        dest = tmp_path/src.relative_to(root); dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest); pins[str(dest)] = digest(src)
    manifest = tmp_path/'pins.json'; manifest.write_text(json.dumps(pins))
    code = ("import json, sys; from pathlib import Path; import report_late_peer as r; "
            "assert 'cp_p2p_protocol' not in sys.modules; "
            "print(json.dumps(r.reader_sources(json.loads(Path(sys.argv[1]).read_text()), modern=True)))")
    alternative = tmp_path/'alternative'; alternative.mkdir()
    def read():
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(alternative),str(local),os.environ['PYTHONPATH'])))
        return subprocess.run([sys.executable, '-B', '-c', code, str(manifest)], cwd=tmp_path, env=env,
                              capture_output=True, text=True)
    expected = {(str(path.relative_to(local)) if path.is_relative_to(local) else str(path.relative_to(tmp_path))): checksum
                for filename, checksum in pins.items() for path in [Path(filename)]}
    clean = read(); assert clean.returncode == 0, clean.stderr
    checked = json.loads(clean.stdout)
    assert checked == expected and checked['report_late_peer.py'] == pins[str(local/'report_late_peer.py')]
    for src in (H/'context_budget_protocol.py', *helpers):
        dest = tmp_path/src.relative_to(root)
        dest.write_bytes(src.read_bytes() + b'\n# changed after capture\n')
        changed = read(); assert changed.returncode != 0 and 'changed reader source: unsupported source manifest' in changed.stderr
        shutil.copyfile(src, dest)
    # An earlier lazy import origin is already wrong even if it currently holds identical bytes.
    shadow = alternative/'cp_p2p_protocol.py'; shutil.copyfile(local/shadow.name, shadow)
    changed = read(); assert changed.returncode != 0 and 'unsupported source manifest: cp_p2p_protocol' in changed.stderr
    shadow.unlink()
    # The module can still be imported from the original checkout. Its frozen local file is required.
    (local/'context_budget_protocol.py').unlink()
    changed = read(); assert changed.returncode != 0 and 'unsupported source manifest' in changed.stderr
    assert 'context_budget_protocol.py' in changed.stderr
    del pins[str(local/'context_budget_protocol.py')]; manifest.write_text(json.dumps(pins))
    changed = read(); assert changed.returncode != 0 and 'unsupported source manifest' in changed.stderr


def test_orphans_use_each_invocations_proven_device_bracket(tmp_path):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'orphans.sqlite'; native = sql_calibration_recording(db, p)
    def read(): return {r['slot']: r for r in profile(db, p, 0, native)}
    good = read(); slot = 16; marks = good[slot]['device_calibration']['markers']
    lo, hi = marks['train0']['gpu_ns'][0], marks['train2']['gpu_ns'][1]
    pid = good[slot]['invocation']['tid'] & ~0xffffff
    original = db.read_bytes()
    for a,b,dev,ctx,bracketed,refuse in [
        (lo-1, lo, 0, 1, True, False), (hi, hi+1, 0, 1, True, True),
        (lo-1, lo+1, 0, 1, True, True), (hi-1, hi+1, 0, 1, True, True),
        (lo, hi, 1, 1, True, False), (lo, hi, 0, 2, True, False),
        (hi, hi+1, 0, 1, False, True), (lo-1, lo, 0, 1, False, True), (lo, hi, 1, 1, False, False),
    ]:
        db.write_bytes(original)
        with sqlite3.connect(db) as c:
            c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,null,4,?,?)', (a,b,pid,dev,ctx))
            if not bracketed:
                c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?',
                          (marks['train0']['fence']['corr'],))
        changed = read(); row = changed[slot]
        for k, r in changed.items():
            if k == slot:
                continue
            first = good[k]['device_calibration']['markers']['train0']['gpu_ns'][0]
            if (dev, ctx) == (0, 1) and b > first:
                assert r['unresolved'] == 'unattributed device activity'
                assert 'device_calibration' not in r
            else:
                assert r == good[k]
        if refuse:
            assert row['unresolved'] == 'unattributed device activity'
            assert {'device_ownership_proven', 'device_calibration', 'calibration'}.isdisjoint(row)
        elif bracketed:
            assert row == good[slot]
        else:
            assert row['device_ownership_proven'] and 'device_calibration' not in row
            assert 'calibration stream fence' in row['unresolved']


@pytest.mark.parametrize('consumer', ['marker', 'drain', 'join'])
def test_sync_target_requires_one_process_owner(tmp_path, consumer):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'owners.sqlite'; native = sql_calibration_recording(db, p)
    def read(): return {r['slot']: r for r in profile(db, p, 0, native)}
    good = read(); row = good[16]
    call = {'marker': row['device_calibration']['markers']['train0']['fence'],
            'drain': row['completion']['wait']['call'], 'join': row['join_apis'][-1]}[consumer]
    corr = call['corr']; pid = call['tid'] & ~0xffffff
    if consumer != 'marker':
        role = 'correction.1' if consumer == 'drain' else 'partial.0'
        with sqlite3.connect(db) as c:
            c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?', (row['roles'][role][0]['activity_id'],))
        assert read()[16]['device_calibration'] == row['device_calibration']
    original = db.read_bytes()
    for collision in ('host', 'event', 'activity', 'second sync'):
        db.write_bytes(original)
        with sqlite3.connect(db) as c:
            if collision == 'host':
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0)',
                          (call['start'],call['end'],call['tid']+11,corr))
            elif collision == 'event':
                c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,7,81,?,?,null)', (pid,corr))
            elif collision == 'activity':
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,?,4,0,1)',
                          (call['end'],call['end']+1,pid,corr))
            else:
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION select * from '
                          'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?', (corr,))
        changed = read(); assert 'device_calibration' not in changed[16] and 'calibration' not in changed[16]
        if consumer != 'marker': assert not changed[16].get('device_ownership_proven')
        assert changed[18]['device_calibration'] == good[18]['device_calibration']


def test_empty_sync_table_preserves_lanes_and_only_uncontested_device_fence(tmp_path):
    from late_peer_profile import Missing, gpu_clock_marker, profile
    p = plan(); db = tmp_path/'fallback.sqlite'; native = sql_calibration_recording(db, p)
    good = profile(db, p, 0, native)[0]; marker = good['device_calibration']['markers']['train0']
    call = marker['fence']; corr = call['corr']; tid = call['tid']; pid = tid & ~0xffffff
    scope = dict(start=marker['launch']['start'], end=call['end'], tid=tid)
    with sqlite3.connect(db) as c:
        c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION')
        c.execute("insert into StringIds values(99,'cudaDeviceSynchronize')")
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=99 where correlationId=?', (corr,))
        def read(): return gpu_clock_marker(c, scope, native['settings']['pid'])
        assert read()['gpu_ns'] == marker['gpu_ns']
        for statement, args in [
            ('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(1,2,?,?,1,0)', (tid+1,corr)),
            ('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,7,81,?,?,null)', (pid,corr)),
            ('insert into CUPTI_ACTIVITY_KIND_KERNEL values(1,2,81,?,?,4,0,1)', (pid,corr)),
        ]:
            c.execute('savepoint collision'); c.execute(statement,args)
            with pytest.raises(Missing, match='synchronization owner'): read()
            c.execute('rollback to collision'); c.execute('release collision')
    empty = profile(db, p, 0, native)[0]
    assert empty['device_ownership_proven'] and empty['roles'] == good['roles'] and 'completion' not in empty


def test_async_wait_execution_and_pending_cut_boundaries():
    from late_peer_profile import ProcessDependencies as Deps
    call = dict(name='cudaStreamWaitEvent', result=0, tid=1, start=100, end=110)
    def explains(a, b):
        return Deps.explains(call, 'StreamWaitEvent', dict(syncType=2, streamId=7, eventId=8, start=a, end=b))
    assert explains(100, 101) and explains(111, 120) and explains(None, None)
    assert not any(explains(a,b) for a,b in [(99, 101), (90, 99), (111, None)])
    def pending(a, b, end, **kw): return Deps.pending(call | {'interval': (a,b)}, 80, end, -1, **kw)
    assert pending(100, 115, 101) and pending(111, 115, 111)
    assert not pending(111, 115, 111, fence=True) and pending(111, 115, 111, fence=True, exec_end=112)
    assert not pending(99, 115, 100)  # A retained interval cannot precede its own submission into this cut.


def test_resealed_device_witness_needs_known_launch_correlations():
    w = witness('real'); row = next(r for r in w['ranks']['0']['invocations'] if r['slot'] == 16)
    valid = reader.replay(w)['0']; endpoint = next(e for e in valid['endpoints'] if e['slot'] == 16)
    assert endpoint['definite_kernel_intersections']
    for activity in [row['roles']['partial.1'][0], row['nccl'][0]]:
        corr = activity.pop('correlation_id')
        for change in ({}, {'correlation_id': None}, {'correlation_id': True}, {'correlation_id': -1}, {'correlation_id': 0}):
            activity.update(change); reseal(w)
            with pytest.raises(ValueError, match='stored verdict differs'): reader.replay(w)
        activity['correlation_id'] = corr
    reseal(w); assert reader.replay(w)['0'] == valid


@pytest.mark.parametrize('calibration,run', [(True, 'cc26b659885e5b75801a487f89239900'),
                                            (False, 'b7dadc113f2b5f92b2e6350b530e7768')])
def test_registered_run_freezes_complete_reader_manifest(calibration, run, tmp_path, monkeypatch):
    import submit_late_peer as submit
    from late_peer_plan import READER_HELPERS
    roots = submit.receipt_roots(submit.timing.TASK)
    # Isolate output paths without changing the historical recipe or exclusion inputs.
    with monkeypatch.context() as output:
        output.setattr(submit.timing, 'TASK', tmp_path)
        output.setattr(submit, 'receipt_roots', lambda _: roots)
        p = submit.prepare(H/'frozen_cases/late_peer_s4096_pp4_det.json', '20261202cal01', calibration_only=calibration)
    case = verify_design(p, allow_calibration=calibration); modules = p['reader_modules']
    expected_modules = {path.stem: str(path) for path in submit.timing.task_module_sources([Path(reader.__file__)])
                        if path.parent == H}
    expected_modules.update({name: str(H.parents[2]/path) for name, path in READER_HELPERS.items()})
    assert modules == expected_modules
    expected = {(str(path.relative_to(H)) if path.is_relative_to(H) else str(path.relative_to(H.parents[2]))):
                p['source_sha256'][filename] for filename in expected_modules.values() for path in [Path(filename)]}
    assert p['run'] == run and reader.validate_receipt(case,p,p) == expected
    assert all(p['source_sha256'][path] == digest(path) for path in modules.values())
    for bad in ({k:v for k,v in modules.items() if k != 'cp_p2p_protocol'},
                modules | {'cp_p2p_protocol': modules['context_budget_protocol']}):
        changed = p | {'reader_modules':bad}
        with pytest.raises(ValueError, match='reader module manifest'): reader.validate_receipt(case,p,changed)
        with pytest.raises(ValueError, match='unsupported source manifest'): reader.validate_receipt(case,changed,changed)


def test_inspect_profiles_checks_loaded_reader_after_verdicts(tmp_path, monkeypatch):
    from submit_late_peer import prepare
    w = witness('gapped'); p = prepare(H/'frozen_cases/late_peer_s4096_pp4_det.json', w['plan']['marker'])
    pp = tmp_path/'plan.json'; rp = tmp_path/'receipt.json'; ip = tmp_path/'inventory.json'
    p.update(cloud_directory=str(tmp_path), receipt_path=str(rp), local_report=str(ip)); (tmp_path/'samples').mkdir()
    pp.write_text(json.dumps(p,indent=2)+'\n'); (tmp_path/'native.log').write_text('native run')
    info = dict(plan_sha256=digest(pp), cards=w['cards'], run=p['run'], ranks={}, command=[], nsys='fixture', node='cpu',
                topology='node', native_log_sha256=digest(tmp_path/'native.log'))
    for rank, data in w['ranks'].items():
        stem = f'rank{rank}'; state = data['settings']; child = tmp_path/'samples'/(stem+'.json')
        trace = child.with_suffix('.txt'); trace.write_text(stem)
        child.write_text(json.dumps(dict(case=p['case'], rank=int(rank), arguments=p['arguments'],
            late_peer=dict(settings=state, run=p['run']), source_sha256={str(H/'late_peer_plan.py'):digest(H/'late_peer_plan.py')},
            trace_sha256=digest(trace), attention_setting=state['attention_setting'], execution_completed=True, timing_mode='nvtx')))
        files = [tmp_path/(stem+ext) for ext in ('.nsys-rep','.sqlite')] + [tmp_path/f"nccl.node.{state['pid']}.log"]
        for path in files: path.write_text(path.name)
        info['ranks'][rank] = {path.name:digest(path) for path in (child, *files)}
    ip.write_text(json.dumps(info)); rp.write_text(json.dumps(p | dict(name='fixture', freeze_released=True, owner_exit_code=0,
        source_hashes_unchanged=True, source_release_evidence={'live_phase':'Succeeded'}, matrix_sha256=digest(pp), profiles_sha256=digest(ip))))
    monkeypatch.setattr(reader, 'profile', lambda sql,p,rank,n: w['ranks'][str(rank)]['invocations'])
    clean = reader.inspect_profiles(pp); assert reader.replay(clean) == clean['verdicts']
    def changed_after_verdicts(*args, **kwargs):
        result = interval_verdicts(*args, **kwargs)
        monkeypatch.setattr(sys.modules['cp_p2p_protocol'], '__file__', str(tmp_path/'cp_p2p_protocol.py'))
        return result
    monkeypatch.setattr(reader, 'interval_verdicts', changed_after_verdicts)
    with pytest.raises(ValueError, match='unsupported source manifest: cp_p2p_protocol'): reader.inspect_profiles(pp)


def replay_calibration_rows(w, rows):
    w['ranks']['0']['invocations'] = rows
    reseal(w)
    w['verdicts'] = interval_verdicts(w, allow_calibration=True)
    return reader.replay(w, allow_calibration=True)['0']


def test_only_positive_slot_requires_attributable_launches(tmp_path):
    from late_peer_profile import profile
    w = witness('gapped', calibration_only=True); p = w['plan']; db = tmp_path/'single.sqlite'
    n = sql_calibration_recording(db, p)
    rows = {r['slot']: r for r in profile(db, p, 0, n)}
    other = rows[18]['roles']; remote = rows[16]['roles']['partial.1'][0]; tid = remote['launch_tid']
    edge = rows[16]['device_calibration']['markers']['train2']['gpu_ns'][1]
    with sqlite3.connect(db) as c:
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where rowid=?',
                  (other['correction.0'][0]['start_ns']-1, other['partial.1'][0]['activity_id']))
        c.execute("insert into StringIds values(99,'cudaGetDevice')")
    base = db.read_bytes()
    for mode in ('clean', 'after-known', 'after-orphan', 'known-nonlaunch'):
        db.write_bytes(base)
        with sqlite3.connect(db) as c:
            if mode.startswith('after'):
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,887731,4,0,1)',
                          (edge+1000, edge+2000, tid & ~0xffffff))
                if mode == 'after-known':
                    c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,887731,0,0)',
                              (remote['api_end']+50, remote['api_end']+60, tid))
            elif mode == 'known-nonlaunch':
                c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=99 where correlationId=?', (remote['correlation_id'],))
        rows = profile(db, p, 0, n); rank = replay_calibration_rows(w, rows)
        pairs = [(e['slot'], k['margin_ns']) for e in rank['endpoints'] for k in e.get('definite_kernel_intersections', [])]
        assert pairs == ([(16, 20_000)] if mode == 'clean' else [])
        assert rank['serial_sum_falsified'] is (mode == 'clean')
        if mode == 'known-nonlaunch':
            assert next(r for r in rows if r['slot'] == 16)['unresolved'] == 'device activity contradicts launch API'


def test_compatible_launch_and_resealed_nonlaunch():
    from analyze_nsys_launches import compatible_launch
    for kind, names in {
        'kernel': ('cudaLaunchKernel', 'cuLaunchKernelEx_ptsz', 'cudaLaunchKernelExC_v11000', 'cuLaunchGridAsync'),
        'memcpy': ('cudaMemcpyAsync', 'cuMemcpyHtoDAsync_v2', 'cudaMemcpyFromSymbol', 'cuMemcpy3DBatchAsync'),
        'memset': ('cudaMemsetAsync', 'cuMemsetD2D16Async', 'cudaMemset3DAsync'),
    }.items():
        for api in names:
            assert {k for k in ('kernel','memcpy','memset') if compatible_launch(k, api)} == {kind}
        assert all(compatible_launch(kind, api) for api in ('cuGraphLaunch', 'cudaGraphLaunch_ptsz'))
        assert not any(compatible_launch(kind, api) for api in (None, 'launch', 'cudaGetDevice', 'cudaMemcpyGarbage'))
    w = witness('real'); row = next(r for r in w['ranks']['0']['invocations'] if r['slot'] == 16)
    row['roles']['partial.1'][0]['api_name'] = 'cudaGetDevice'; reseal(w)
    with pytest.raises(ValueError, match='stored verdict differs'): reader.replay(w)
    w['verdicts'] = interval_verdicts(w)
    e = next(e for e in reader.replay(w)['0']['endpoints'] if e['slot'] == 16)
    assert e['unclassified'] == 'device activity contradicts launch API' and not e.get('definite_kernel_intersections')


def test_queued_consumer_wait_survives_later_correction_issue(tmp_path, monkeypatch):
    from late_peer_profile import profile
    from test_late_peer_native import calibrated_post_control
    w, p, db, n, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 16); tid = row['post']['tid']; pid = tid & ~0xffffff
    correction = row['roles']['correction.0'][0]; cut = correction['launch_ns']
    at, first = row['post']['end']-1000, row['roles']['partial.0'][0]['start_ns']
    with sqlite3.connect(db) as c:
        for k in ('syncType','start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+k)
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,998801,0,0)', (at-500,at-400,tid+3))
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,998801,4,0,1)', (at-350,first-100,pid))
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,998802,1,0)', (at-300,at-200,tid+3))
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,77,81,?,998802,null)', (pid,))
    base = db.read_bytes(); future = correction['end_ns']
    for submit, extent in [(at,None), (at,(cut-100,first-50)), (at,(cut+100,first-50)), (future,(future+100,future+200))]:
        db.write_bytes(base)
        with sqlite3.connect(db) as c:
            c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,998803,2,0)', (submit,submit+50,tid+4))
            if extent:
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,77,7,?,998803,2,?,?)', (pid,*extent))
        w['ranks']['0']['invocations'] = rows = profile(db, p, 0, n)
        deps = next(r['other_dependencies'] for r in rows if r['slot'] == 16)
        assert [d['corr'] for d in deps] == ([998803] if submit < cut else [])
        assert decide()['post_hold'] is (None if submit < cut else True)


def test_timed_wait_ownership_survives_device_clock_translation(tmp_path):
    from late_peer_profile import profile
    w = witness('gapped', calibration_only=True); p = w['plan']; db = tmp_path/'timed.sqlite'
    n = sql_calibration_recording(db, p); orig = db.read_bytes()
    for timed, offset in ((True,0), (True,-30_001), (True,-51), (False,-30_001), (True,30_001)):
        db.write_bytes(orig)
        with sqlite3.connect(db) as c:
            for col in ('start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+col)
            if timed:
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION as s set (start,end)=(select a.start+50+?,a.end+50+? '
                          'from CUPTI_ACTIVITY_KIND_RUNTIME a where a.correlationId=s.correlationId and a.nameId=2)',
                          (offset, offset))
            c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=start+?,end=end+?', (offset,offset))
        rows = profile(db, p, 0, n); rank = replay_calibration_rows(w, rows)
        assert sum('device_calibration' in r for r in rows) == 12
        assert sum('calibration' in r for r in rows) == (12 if offset == 0 else 0)
        assert rank['serial_sum_falsified'] and [(e['slot'], k['margin_ns'], k['error_ns']) for e in rank['endpoints']
                for k in e['definite_kernel_intersections']] == [(16,20_000,6), (18,20_000,6)]


def test_timed_marker_fence_alignment_required_only_for_mixed_calibration(tmp_path):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'fence.sqlite'; n = sql_calibration_recording(db, p)
    good = profile(db, p, 0, n)[0]; fence = good['device_calibration']['markers']['train0']['fence']
    with sqlite3.connect(db) as c:
        for col in ('start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+col)
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=? where correlationId=?',
                  (fence['start']-1, fence['end'], fence['corr']))
    bad = profile(db, p, 0, n)[0]
    assert bad['device_calibration'] == good['device_calibration']
    assert 'calibration' not in bad and 'unproven synchronization owner' in bad['calibration_refusal']


def test_join_record_anchor_requires_unique_host_and_physical_owner(tmp_path):
    from late_peer_profile import profile, EventRecordings, Missing
    from late_peer_rule import device_observation
    p = plan(); db = tmp_path/'record-owner.sqlite'; n = sql_calibration_recording(db, p)
    def read(): return next(r for r in profile(db, p, 0, n) if r['slot'] == 16)
    ref = read(); rec, wait = ref['join_apis']; pid = rec['tid'] & ~0xffffff; corr = rec['corr']
    event = ref['join_event']['event']; wait_target = dict(context=1, event=event, call=wait)
    with sqlite3.connect(db) as c:
        for role in ('partial.0', 'correction.1'):
            c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?', (ref['roles'][role][0]['activity_id'],))
        c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?', (ref['completion']['wait']['call']['corr'],))
        for table in ('CUDA_EVENT','SYNCHRONIZATION'):
            c.execute(f'alter table CUPTI_ACTIVITY_KIND_{table} add column eventSyncId')
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventSyncId=10955 where correlationId=?',(wait['corr'],))
    assert not read().get('device_ownership_proven')
    with sqlite3.connect(db) as c:
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,?,13,?,?,null,10955)', (event,pid,corr))
        c.execute("insert into StringIds values(99,'cudaGetDevice')")
    assert [k['margin_ns'] for k in device_observation(read(),1000)['definite_kernel_intersections']] == [20_000]
    orig = db.read_bytes()
    for collision in ('other host', 'other record', 'identical host row', 'physical sync', 'execution', 'second record row'):
        db.write_bytes(orig)
        with sqlite3.connect(db) as c:
            if collision in ('other host', 'other record', 'identical host row'):
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)', (rec['start'],rec['end'],
                          rec['tid'] + int(collision != 'identical host row'), corr, 99 if collision == 'other host' else 1))
            elif collision == 'physical sync':
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,88,7,?,?,null)', (pid,corr))
            elif collision == 'execution':
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(1,2,81,?,?,4,0,1)', (pid,corr))
            else:
                c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT select * from CUPTI_ACTIVITY_KIND_CUDA_EVENT '
                          'where correlationId=?', (corr,))
            with pytest.raises(Missing, match='ambiguous event recording'):
                EventRecordings(c, pid).prove_source(rec, wait_target)
        assert not read().get('device_ownership_proven')


def test_reader_and_replay_refuse_same_path_stale_code(tmp_path):
    import os
    import shutil
    import subprocess
    from late_peer_plan import reader_module_paths
    root = H.parents[2]; local = tmp_path/H.relative_to(root)
    pins = {}
    for filename in reader_module_paths(Path(reader.__file__), set()).values():
        src = Path(filename); dest = tmp_path/src.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dest)
        pins[str(dest)] = digest(src)
    (tmp_path/'pins.json').write_text(json.dumps(pins))
    (tmp_path/'witness.json').write_text(json.dumps(witness('real')))
    (tmp_path/'task_memory').symlink_to(root/'task_memory', target_is_directory=True)
    shutil.copytree(H/'frozen_cases', local/'frozen_cases')
    code = '''
import importlib, json, sys
from pathlib import Path
mode, local = sys.argv[1], Path(sys.argv[2])
path = local/('late_peer_profile.py' if mode == 'pre-method' else 'late_peer_rule.py')
source = path.read_bytes()
if mode.startswith('pre-') or mode == 'post-import':
    before, after = {
        'pre-function': (b'return overlap_inventory(row,', b'return overlap_inventory({},'),
        'pre-method': (b'return a[\\'start\\'] < end and active', b'return False and active'),
    }.get(mode, (b'no outstanding opportunity', b'previous opportunity'))
    assert before in source
    path.write_bytes(source.replace(before, after, 1))
    import late_peer_rule
    assert 'report_late_peer' not in sys.modules
    if mode.startswith('pre-'): path.write_bytes(source)
import report_late_peer as r
if mode == 'post-import': path.write_bytes(source)
if mode == 'reload':
    import late_peer_rule
    importlib.reload(late_peer_rule)
    assert r.interval_verdicts is not late_peer_rule.interval_verdicts
pins, witness = (json.loads(Path(n+'.json').read_bytes()) for n in ('pins','witness'))
manifest = {(str(path.relative_to(local)) if path.is_relative_to(local) else str(path.relative_to(local.parents[2]))): checksum
            for filename, checksum in pins.items() for path in [Path(filename)]}
for action, expected in ((lambda: r.reader_sources(pins, modern=True), manifest), (lambda: r.replay(witness), witness['verdicts'])):
    try: result = action()
    except ValueError as e:
        assert mode != 'clean' and 'changed reader source' in str(e), (mode, e)
        if mode == 'reload': assert 'stale binding' in str(e), e
    else: assert mode == 'clean' and result == expected, mode
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(local), str(tmp_path/'megatron-sim-engine'), os.environ['PYTHONPATH'])))
    for mode in ('clean', 'post-import', 'pre-function', 'pre-method', 'pre-constant', 'reload'):
        proc = subprocess.run([sys.executable, '-B', '-c', code, mode, str(local)], cwd=tmp_path, env=env,
                              text=True, capture_output=True)
        assert proc.returncode == 0, (mode, proc.stderr)


def test_foreign_api_cannot_own_a_trailing_kernel(tmp_path):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'launch.sqlite'; n = sql_calibration_recording(db, p)
    def read(): return next(r for r in profile(db, p, 0, n) if r['slot'] == 16)
    row = read(); use = row['roles']['partial.1'][0]; tid = use['launch_tid']; pid = tid & ~0xffffff
    end = row['device_calibration']['markers']['train2']['gpu_ns'][1]
    with sqlite3.connect(db) as c:
        c.execute("insert into StringIds values(98,'cudaGetDevice'),(99,'cudaStreamSynchronize')")
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,887731,4,0,1)',(end+10,end+20,pid))
    for name, issuer, stamp, owns in [(98,tid+1,use['api_end'],False), (99,tid,row['invocation']['end']+1,False),
                                      (0,tid+1,use['api_end'],True)]:
        with sqlite3.connect(db) as c:
            c.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=887731')
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,887731,?,0)',(stamp,stamp+1,issuer,name))
        result = read(); assert ('device_calibration' in result) is owns
        assert ('calibration' in result) is owns


def test_only_compatible_launches_tighten_or_clear(tmp_path, monkeypatch):
    from late_peer_profile import ProcessDependencies, profile
    from test_late_peer_native import calibrated_post_control
    w,p,db,n,rows,decide = calibrated_post_control(tmp_path, monkeypatch)
    r = next(r for r in rows if r['slot'] == 16); successor = r['completion']['successor']
    assert successor['api_name'] == 'cudaLaunchKernel' and decide()['post_hold']
    successor['api_name'] = 'cudaGetDevice'
    assert 'invalid retained Work successor' in decide()['reason']
    with sqlite3.connect(db) as c:
        c.execute("insert into StringIds values(99,'cudaGetDevice')")
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=99 where correlationId=?', (successor['corr'],))
        pid = r['invocation']['tid'] & ~0xffffff
        for name, clears in ((99,False),(0,True)):
            c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=? where correlationId=?', (name,successor['corr']))
            cleared = ProcessDependencies(c,pid).cleared(1,0,successor['stream'],successor['end'])
            assert (cleared == successor['api'][0]) is clears
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=99 where correlationId=?', (successor['corr'],))
    w['ranks']['0']['invocations'] = rows = profile(db,p,0,n)
    r = next(r for r in rows if r['slot'] == 16)
    assert r['completion']['successor'] is None and r['completion']['upper'] == r['roles']['partial.1'][0]['start_ns']
    assert decide()['post_hold'] is None


def test_work_wait_extent_ends_before_first_use(tmp_path, monkeypatch):
    from late_peer_profile import profile
    from test_late_peer_native import calibrated_post_control
    w,p,db,n,rows,decide = calibrated_post_control(tmp_path, monkeypatch)
    r = next(r for r in rows if r['slot'] == 16); call = r['completion']['wait']['call']
    first = r['roles']['partial.1'][0]['start_ns']; issuer = r['invocation']['tid']
    with sqlite3.connect(db) as c:
        for col in ('syncType','start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+col)
    for a,b,valid in ((call['start']+1,call['end']-1,True), (first-10,first,True),
                      (first-1,first+1,False), (first+1000,first+1010,False)):
        with sqlite3.connect(db) as c:
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=2,start=?,end=? where correlationId=?',
                      (a,b,call['corr']))
        w['ranks']['0']['invocations'] = rows = profile(db,p,0,n)
        row = next(r for r in rows if r['slot'] == 16); wait = row['completion']['wait']
        assert wait['interval'] == [a,b] and wait['call']['tid'] == issuer
        assert row['device_calibration'] == r['device_calibration'] and ('calibration' in row) is valid
        assert decide()['post_hold'] is (True if valid else None)
        if valid:
            wait['interval'] = [first, first+1]
            assert 'Work wait contradicts first dependent use' in decide()['reason']


def test_unavailable_wait_time_retains_only_valid_ownership(tmp_path):
    from late_peer_profile import profile
    p = plan(); db = tmp_path/'zero.sqlite'; n = sql_calibration_recording(db,p)
    with sqlite3.connect(db) as c:
        for col in ('start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+col)
    def read(a,b):
        with sqlite3.connect(db) as c:
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=? where correlationId in '
                      '(select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where nameId=2)',(a,b))
        return profile(db,p,0,n)
    untimed = read(None,None); assert len(untimed) == 12 and all('device_calibration' in r for r in untimed)
    assert read(0,0) == untimed
    for bad in ((2,1), (None,0), (3,3)):
        assert all('device_calibration' not in r for r in read(*bad))


def test_foreign_fence_owner_and_host_cutoff(tmp_path, monkeypatch):
    from late_peer_profile import profile
    from test_late_peer_native import calibrated_post_control
    w,p,db,n,rows,decide = calibrated_post_control(tmp_path, monkeypatch)
    r = next(r for r in rows if r['slot'] == 16); tid = r['invocation']['tid']; pid = tid & ~0xffffff
    early, late = r['post']['end']+500, r['join']['end']+1000
    with sqlite3.connect(db) as c:
        for col in ('syncType','start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+col)
        c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(100,3,0)')
    base = db.read_bytes()
    for stamp,owner,conflict in ((early,tid,True),(early,None,True),(early,tid+1,False),(late,tid,False)):
        db.write_bytes(base)
        with sqlite3.connect(db) as c:
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,3,4294967295,4294967295,?,910008,4,?,?)',
                      (pid,stamp+1,stamp+99))
            if owner: c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,910008,10,0)',(stamp,stamp+100,owner))
        w['ranks']['0']['invocations'] = rows = profile(db,p,0,n)
        r = next(r for r in rows if r['slot'] == 16)
        assert [d['corr'] for d in r['other_dependencies']] == ([910008] if conflict else [])
        assert decide()['post_hold'] is (None if conflict else True)


def test_reader_rejects_changed_initialized_bindings(monkeypatch):
    import cp_p2p_protocol as clock
    import late_peer_rule as rule
    from src.core.context_attention import PeerHolds
    from late_peer_plan import reader_module_paths
    w = witness('real'); modules = reader_module_paths(Path(reader.__file__), set())
    pins = {path: digest(path) for path in modules.values()}
    expected = {(str(path.relative_to(H)) if path.is_relative_to(H) else str(path.relative_to(H.parents[2]))): checksum
                for filename, checksum in pins.items() for path in [Path(filename)]}
    assert reader.reader_sources(pins, modern=True) == expected
    cell = PeerHolds.__repr__.__closure__[PeerHolds.__repr__.__code__.co_freevars.index('user_function')]
    for obj, attr, bad in [(rule.matched_causality,'__kwdefaults__',{'check_signal':False}),
                           (PeerHolds.__init__,'__defaults__',(True,True)), (cell,'cell_contents',lambda _: ''),
                           (rule,'PURPOSE','other'), (reader,'device_error',clock.ClockMap.drift),
                           (clock.ClockMap,'drift',lambda *_: 100)]:
        with monkeypatch.context() as m:
            m.setattr(obj, attr, bad)
            for action in (lambda: reader.reader_sources(pins,modern=True), lambda: reader.replay(w)):
                with pytest.raises(ValueError, match='changed reader source'): action()
    assert reader.replay(w) == w['verdicts']


def test_slice_a_caller_preserves_api_start_and_device_start_contracts():
    import cp_p2p_profile as caller
    import late_peer_profile as shared
    from test_cp_p2p_benchmark import trace_endpoint
    assert Path(caller.__file__).resolve() == H/'cp_p2p_profile.py'
    assert caller.EventRecordings is shared.EventRecordings
    with sqlite3.connect(':memory:') as db:
        endpoint = trace_endpoint(db)
    record, wait = endpoint['completion']['record']['call'], endpoint['completion']['wait']
    # This interval ends after A's first-use API (405), before its device use (5100).
    wait = dict(wait, interval=[389, 406])
    with pytest.raises(shared.Missing, match='unordered event record, wait activity and use'):
        shared.check_wait_api_use(record, wait, api_use_start=405)
    shared.check_wait_use(wait, [dict(start_ns=5100)])


def test_reader_import_from_pseudo_files():
    import subprocess
    code = '''import sys, types
for name, origin in [('capture','capture.sqlite'),('eval','<string>'),('flag','-c')]:
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__file__ = origin
import report_late_peer as r
assert r._load_digests()['report_late_peer'][1] == r.digest(r.__file__)
assert not {'__main__','capture','eval','flag'} & r._load_digests().keys()
'''
    for args, data in [(['-'],code), (['-c',code],None)]:
        subprocess.run([sys.executable,'-B',*args],cwd=H,input=data,text=True,check=True)
