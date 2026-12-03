"""Four independent Nsight origins, real export table shapes, no CUDA device or model prices."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0,str(H))
sys.path.insert(0,str(H.parents[2]/'megatron-sim-engine'))
import late_peer_native as native
from late_peer_plan import PURPOSE, capture_plan_sha256, design, digest, rank_trials, seal, verify_design
from late_peer_profile import profile
from late_peer_rule import RULE, verdicts
import report_late_peer as reader

UNIT = 10000


def schedule():
    spec = json.loads((H/'frozen_cases/late_peer_trials.json').read_bytes())
    spec.update(delay_ns=100*UNIT,clock_error_ns=100,control_tolerance_ns=5*UNIT)
    return design(spec,'fixture')


def write(path, obj):
    path.write_text(json.dumps(obj))


def settings(plan,rank):
    return dict(environment=plan['spec']['environment'],blocking_wait=False,wait_timeout='kNoTimeout',group_timeout_s=60,
                high_priority=False,nccl_options_blocking=0,nccl_sha256='8'*64,nccl_build=[2,28,9],nccl_runtime=[2,28,9],
                te=plan['spec']['te_version'],device='H800',uuid=f'uuid-{rank}',pid=100+rank,
                group=rank_trials(plan,rank)[0]['members'])


def recording(path,plan,rank,scenario):
    conn = sqlite3.connect(path)
    conn.executescript('''create table NVTX_EVENTS(start,end,globalTid,text);
        create table StringIds(id integer primary key,value);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,globalPid,correlationId,shortName,deviceId,contextId);
        create table CUPTI_ACTIVITY_KIND_CUDA_EVENT(deviceId,contextId,eventId,streamId,globalPid,correlationId,deviceTimestamp);
        create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(deviceId,contextId,eventId,streamId,globalPid,correlationId);
        create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
        create table TARGET_INFO_CUDA_STREAM(processId,contextId,streamId,priority);''')
    names = ['cudaLaunchKernel','cudaEventRecord','cudaStreamWaitEvent','ncclDevKernel_SendRecv','attention', 'cudaEventSynchronize','cudaEventQuery','cudaEventRecordWithFlags']
    conn.executemany('insert into StringIds values(?,?)',enumerate(names))
    state = settings(plan,rank)
    if scenario=='poll':state.update(blocking_wait=True,environment=dict(state['environment'],TORCH_NCCL_BLOCKING_WAIT='1'))
    # The export populates kernel and context devices; synchronization rows stay at zero on every rank.
    conn.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(?,?,?)',(state['pid'],1,rank))
    conn.executemany('insert into TARGET_INFO_CUDA_STREAM values(?,?,?,?)',[(state['pid'],1,s,0) for s in (7,13,22)])
    clock = {}; pid=state['pid']<<24; tid=pid+state['pid']
    for t in rank_trials(plan,rank):
        slot=t['slot']; condition=t['condition']; peer=rank!=t['receiver']; altered=condition=='late-peer' and not peer
        variant = scenario if altered else 'early'
        if variant=='mixed ranks': variant='ready' if rank==0 else 'queue'
        if variant=='overlapping post and drain holds':variant='both'
        if variant=='inconsistent': variant='post' if t['inv']>5 else 'queue'
        if variant in ('failed sham','sham order','duplicate Work record','bad condition','bad peer','overlap disturbances'): variant='queue'
        base=(slot+1)*500*UNIT + rank*123456789
        shared=(slot+1)*500*UNIT
        if scenario in ('overlap disturbances','overlapping post and drain holds') and condition=='late-peer': shared=500*UNIT
        clock[str(slot)] = shared+UNIT*2
        time=lambda x:base+round(x*UNIT)
        def scope(a,b,prefix,**fields):
            text='|'.join([prefix,*(f'{k}={v}' for k,v in fields.items())]);conn.execute('insert into NVTX_EVENTS values(?,?,?,?)',(time(a),time(b),tid,text))
        def mark(a,b,event,**fields):scope(a,b,plan['purpose'],event=event,**fields)
        seq=iter(range(slot*100+1,(slot+1)*100)); uid=f'cmd-{slot}'
        def api(a,b,name,thread=tid):
            ident=next(seq);conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,?)',(time(a),time(b),thread,ident,names.index(name),0));return ident
        def kernel(a,b,start,end,stream,kind='attention',thread=tid):
            corr=api(a,b,'cudaLaunchKernel',thread);conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,?,?,?)',
                (time(start),time(end),stream,pid,corr,names.index(kind),rank,1))
        scope(-4,450,'dense_native_sample',rank=rank,sample=t['step'])
        scope(-3,449,'cmd_trace',rank=rank,op='forward_step',state='steady',stage=t['stage'],batch=t['mb'],iter=t['step'],cmd_uid=uid)
        mark(0,420,'invocation',run=plan['run'],rank=rank,trial=seal(t),slot=slot,settings=seal(state),uid=uid,sample=t['step'])
        mark(1,3,'clock'); delta=0
        if condition!='undisturbed':mark(4,5,'signal')
        if condition=='late-peer' and peer:
            mark(5.1,6,'await_signal');mark(6.1,106.1,'delay');delta=100
        if scenario=='bad condition' and altered:mark(6,7,'delay')
        # All following host/device timestamps are relative to this rank's own post.
        base+=delta*UNIT
        other=t['receiver'] if peer else t['peer']
        mark(10,22,'post',peer=rank if scenario=='bad peer' else other,block=0)
        mark(12,20,'group_end'); late=variant not in ('early','no opportunity'); rel=122 if late else 21
        kernel(13,14,16,rel-2,22,'ncclDevKernel_SendRecv'); api(16,17,'cudaEventRecordWithFlags')
        p0=(27,31); wait_end=38; shift=0
        if variant in ('post','uncertain','both'):p0=(124,125)
        if variant=='partial':p0=(27,124)
        if variant in ('host','late host','both','poll'):wait_end=125;shift=90
        if variant=='stall post':
            conn.execute('update NVTX_EVENTS set end=? where start=? and text like ?',(time(123),time(10),PURPOSE+'|event=post|%'));shift=120
        if scenario=='failed sham' and condition=='sham':p0=(34,37)
        remote=(128,132) if late else (42,45)
        if shift:remote=(42+shift,45+shift)
        c0=(135,138) if late else (49,52)
        if variant=='ready':c0=(49,52)
        if variant=='overlap':c0=(130,136)
        if shift:c0=(49+shift,52+shift)
        if variant=='correction straddles':c0=(48,124)
        p0shift=shift if variant=='stall post' else 0
        mark(8,33+p0shift,'lane',sweep=0,slot=0);kernel(25+p0shift,26+p0shift,p0[0]+p0shift,p0[1]+p0shift,7)
        mark(33.2+p0shift,46+shift,'lane',sweep=1,slot=1);mark(34+p0shift,wait_end+p0shift,'drain',block=0)
        wait=api(35+p0shift,36+p0shift,'cudaStreamWaitEvent');conn.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,?,?,?,?)',(0,1,1,13,pid,wait))
        if variant=='poll':
            busy=api(37,38,'cudaEventQuery');conn.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=600 where correlationId=?',(busy,));api(123,124,'cudaEventQuery')
        if variant in ('host','both'):
            sync=api(37,124,'cudaEventSynchronize');conn.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,?,?,?,?)',(0,1,1,13,pid,sync))
        if scenario=='duplicate Work record' and altered:api(18,19,'cudaEventRecordWithFlags')
        kernel(40+shift,41+shift,*remote,13)
        mark(46.1+shift,53+shift,'lane',sweep=1,slot=0);kernel(47+shift,48+shift,*c0,7)
        mark(53.1+shift,61+shift,'lane',sweep=2,slot=1); c1=max(c0[1]+3,remote[1]+3,56+shift);kernel(54+shift,55+shift,c1,c1+3,13)
        mark(63+shift,70+shift,'join');api(63.5+shift,64+shift,'cudaEventRecordWithFlags');jw=api(65+shift,66+shift,'cudaStreamWaitEvent')
        conn.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,?,?,?,?)',(0,1,2,7,pid,jw))
        # NCCL also records an internal event after launch. It has an activity
        # row; neither flagged PyTorch record does. The wait IDs repeat across trials.
        internal=api(14.5,15,'cudaEventRecord')
        conn.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(?,?,?,?,?,?,?)',(rank,1,3,22,pid,internal,None))
        if plan.get('rule'):
            # Ordinary model work between diagnostic slots clears this closing join.
            kernel(425-delta,426-delta,427-delta,428-delta,7)
        if variant not in ('uncertain','legacy queue','poll'):
            # Work release precedes this next device use on the same NCCL stream.
            kernel(20.1,20.2,rel,rel+1,22,'ncclDevKernel_SendRecv',thread=tid+1)
    if scenario=='legacy queue':conn.execute('alter table CUPTI_ACTIVITY_KIND_CUDA_EVENT drop column deviceTimestamp')
    conn.commit();conn.close();return dict(run=plan['run'],settings=state,clock=clock)


def run_profiles(tmp_path,scenario):
    plan=schedule();ranks={}
    for rank in range(verify_design(plan).world):
        path=tmp_path/f'rank{rank}.sqlite'; n=recording(path,plan,rank,scenario)
        ranks[str(rank)]=dict(settings=n['settings'],invocations=profile(path,plan,rank,n))
    witness = dict(plan=plan, ranks=ranks, reader=reader.READER, rule=RULE, plan_sha256=capture_plan_sha256(plan))
    witness['witness_sha256'] = seal(witness)
    return verdicts(witness)


@pytest.mark.parametrize('scenario,selection,reason',[
    ('queue','queue-held',None),('legacy queue','queue-held',None),('ready','ready-stream',None),('post','held from the post',None),
    ('host','host issue held at the drain',None),('poll','host issue held at the drain',None),
    ('both',None,'coexisting post and drain holds'),('mixed ranks',None,'inconsistent ranks'),('stall post',None,'stall elsewhere'),('late host',None,'stall elsewhere'),
    ('partial',None,'partial hold'),('correction straddles',None,'partial hold'),('overlap',None,'real concurrent compute'),
    ('no opportunity',None,'no outstanding opportunity'),('failed sham',None,'failed sham'),
    ('inconsistent',None,'inconsistent trials'),('uncertain',None,'timestamp uncertainty spans deciding inequality'),
    ('duplicate Work record',None,'ambiguous completion: no unique grouped Work event'),
    ('overlap disturbances',None,'previous disturbance not proven drained'),
    ('overlapping post and drain holds',None,'previous disturbance not proven drained')])
def test_four_profiles(tmp_path,scenario,selection,reason):
    result=run_profiles(tmp_path,scenario)
    assert [(v['selection'],v['reason']) for v in result.values()]==[(selection,reason)]*4
    assert all(len(v['trials'])==2 for v in result.values())
    if reason=='previous disturbance not proven drained':
        assert not any(t.get('constraints') for v in result.values() for t in v['trials'])


@pytest.mark.parametrize('scope,api,change,reason',[
    ('group_end','cudaEventRecordWithFlags','early','ambiguous completion: no unique grouped Work event'),
    ('group_end','cudaEventRecordWithFlags','other TID','ambiguous completion: no unique grouped Work event'),
    ('drain','cudaStreamWaitEvent','duplicate','ambiguous completion: no unique grouped Work event'),
    ('drain','cudaStreamWaitEvent','wrong device','drain wait and grouped Work have different CUDA device IDs'),
    ('drain','cudaStreamWaitEvent','missing context table','missing CUDA context table'),
    ('drain','cudaStreamWaitEvent','ambiguous device','CUDA context 1 does not resolve to exactly one device for process 100'),
    ('drain','cudaStreamWaitEvent','wrong destination','drain does not wait on consuming stream'),
    ('join','cudaEventRecordWithFlags','duplicate','join must contain one event record'),
    ('join','cudaEventRecordWithFlags','wrong source','wrong join streams'),
    ('join','cudaStreamWaitEvent','outside','join must contain one stream wait'),
    ('join','cudaStreamWaitEvent','early','reversed join'),
    ('join','cudaStreamWaitEvent','wrong destination','wrong join streams'),
    ('join','cudaStreamWaitEvent','unmapped context','CUDA context 2 does not resolve to exactly one device for process 100'),
])
def test_pair_requires_containment_and_stream_evidence(tmp_path,scope,api,change,reason):
    path = tmp_path/'rank0.sqlite'
    plan = schedule(); native = recording(path,plan,0,'queue')
    with sqlite3.connect(path) as conn:
        start,end,tid = conn.execute('select start,end,globalTid from NVTX_EVENTS where text like ? order by start limit 1',
                                     (PURPOSE+'|event='+scope+'%',)).fetchone()
        corr, = conn.execute('select r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId '
                             'where s.value=? and r.globalTid=? and r.start>=? and r.end<=?', (api,tid,start,end)).fetchone()
        if change=='duplicate':  # Must refuse even if the second API has no activity row.
            conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select start,end,globalTid,999999,nameId,returnValue '
                         'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?', (corr,))
        elif change=='other TID':
            conn.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=? where correlationId=?', (tid+1,corr))
        elif change in ('early','outside'):
            when = start if change=='early' else end
            conn.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=?', (when,when+1,corr))
        elif change=='wrong source':
            conn.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,99,7,?,?,null)', (tid&~0xffffff,corr))
        elif change=='wrong device':
            conn.execute('update TARGET_INFO_CUDA_CONTEXT_INFO set deviceId=1')
        elif change=='missing context table':
            conn.execute('drop table TARGET_INFO_CUDA_CONTEXT_INFO')
        elif change=='ambiguous device':
            conn.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO select processId,contextId,deviceId+1 '
                         'from TARGET_INFO_CUDA_CONTEXT_INFO')
        elif change=='unmapped context':
            conn.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=2 where correlationId=?', (corr,))
            # Another process's mapping is not evidence for this wait.
            conn.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(?,2,0)', (native['settings']['pid']+1,))
        else:
            conn.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=22 where correlationId=?', (corr,))
    assert profile(path,plan,0,native)[0]['unresolved']==reason


def test_coalesced_phase_uses_entered_command(tmp_path):
    path = tmp_path/'rank0.sqlite'
    plan = schedule(); n = recording(path,plan,0,'queue')
    with sqlite3.connect(path) as conn:
        # The analyzer synthesizes a UID-less comm phase for a native coalesced range.
        conn.execute("insert into NVTX_EVENTS select start,end,globalTid,'nccl:coalesced, op_id = 1' "
                     "from NVTX_EVENTS where text=?", (PURPOSE+'|event=group_end',))
    rows = profile(path,plan,0,n)
    assert any(row['nccl'][0]['end_ns']>row['group_end']['end'] for row in rows)
    for row in rows:
        assert 'unresolved' not in row
        kernel, = row['nccl']
        assert kernel['kernel']=='ncclDevKernel_SendRecv' and kernel['stream']==row['completion']['record']['stream']


@pytest.mark.parametrize('other_thread,in_group,context,refusal',[
    (True,False,1,None), (False,False,1,None),
    (False,True,1,'foreign command overlaps group-end'), (True,True,2,None),
    (True,True,1,'another thread issued activity on the group-end stream during group-end'),
])
def test_foreign_launch(tmp_path,other_thread,in_group,context,refusal):
    path = tmp_path/'rank0.sqlite'
    plan = schedule(); n = recording(path,plan,0,'queue')
    with sqlite3.connect(path) as conn:
        start,tid = conn.execute("select start,globalTid from NVTX_EVENTS where text like ? order by start limit 1",
                                 (PURPOSE+'|event=invocation|%',)).fetchone()
        when = start+(15 if in_group else 28)*UNIT
        other = tid+1 if other_thread else tid
        conn.execute('insert into NVTX_EVENTS values(?,?,?,?)',(when-1,when+3,other,
            'cmd_trace|rank=0|op=backward_step|state=steady|stage=0|batch=0|iter=5|cmd_uid=foreign'))
        corr = 1000000
        conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,0,0)',(when,when+1,other,corr))
        conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,?,0,?)',
                     (when+2,when+3,22 if in_group else 7,100<<24,corr,3 if in_group else 4,context))
    first = profile(path,plan,0,n)[0]
    if refusal:
        assert first['unresolved']==refusal
    else:
        assert 'unresolved' not in first
        assert [k['correlation_id'] for k in first['roles']['partial.0']]==[3]
        assert [k['correlation_id'] for k in first['nccl']]==[1]


@pytest.mark.parametrize('scenario,error',[('bad peer','wrong peer'),('bad condition','wrong condition')])
def test_falsified_scope(tmp_path,scenario,error):
    with pytest.raises(ValueError,match=error):run_profiles(tmp_path,scenario)


def inventory(root):
    plan=schedule();case=verify_design(plan); pp=root/'plan.json';rp=root/'receipt.json';ip=root/'profiles.json';sd=root/'samples';sd.mkdir()
    paths=[Path(m.__file__) for m in [reader,sys.modules['late_peer_rule'],sys.modules['late_peer_profile'],sys.modules['late_peer_plan'],
                                     sys.modules['context_budget_analysis'],sys.modules['analyze_nsys_launches']]]
    plan.update(receipt_path=str(rp),local_report=str(ip),cloud_directory=str(root),source_sha256={str(p):digest(p) for p in paths})
    pp.write_text(json.dumps(plan, indent=2) + '\n')
    info=dict(command=['nsys','profile'],node='fixture',topology='same node',nsys='fixture',cards=[],ranks={},run=plan['run'],plan_sha256=digest(pp))
    for rank in range(case.world):
        stem=f'rank{rank}';sql=root/(stem+'.sqlite');rep=root/(stem+'.nsys-rep');r=sd/(stem+'.json')
        n=recording(sql,plan,rank,'queue');rep.write_bytes(stem.encode());info['cards'].append(f'H800, GPU-uuid-{rank}, driver')
        write(r,dict(rank=rank,case=case.name,execution_completed=True,timing_mode='nvtx',arguments=plan['arguments'],late_peer=n,source_sha256=plan['source_sha256']))
        log=root/f'nccl.fixture.{100+rank}.log';log.write_text(f'fixture rank {rank}')
        info['ranks'][str(rank)]={p.name:digest(p) for p in (r,sql,rep,log)}
    write(ip,info);write(rp,dict(name='native-job',freeze_released=True,owner_exit_code=0,source_hashes_unchanged=True,
        source_release_evidence={'live_phase':'Succeeded'},run=plan['run'],purpose=PURPOSE,marker=plan['marker'],matrix_sha256=digest(pp),profiles_sha256=digest(ip)))
    return pp


def test_sealed_witness(tmp_path):
    path=inventory(tmp_path); w=reader.inspect_profiles(path);assert all(v['selection']=='queue-held' for v in reader.replay(json.loads(json.dumps(w))).values())
    assert w['reader_source_sha256']['late_peer_profile.py']==digest(H/'late_peer_profile.py')
    w['verdicts']['0']['selection']='ready-stream'
    with pytest.raises(ValueError,match='stored verdict'):reader.replay(w)
    with pytest.raises(ValueError,match='reused acceptance'):reader.inspect_profiles(path,exclusions=dict(excluded_runs=[w['plan']['run']],excluded_sha256=[]))
    with pytest.raises(ValueError,match='reused acceptance'):reader.inspect_profiles(path,exclusions=dict(excluded_runs=[],excluded_sha256=[digest(tmp_path/'rank2.sqlite')]))


def test_reader_revision_preserves_frozen_inputs(tmp_path):
    source = reader.load(inventory(tmp_path))['source_sha256']
    current = reader.reader_sources(source)
    for name,checksum in reader.V1_READER.items():
        source[str(H/name)] = checksum
    assert reader.reader_sources(source)==current
    for name in (*reader.V1_READER, 'late_peer_rule.py'):
        changed = dict(source)
        changed[str(H/name)] = current[name] if name in reader.V1_READER else 'f'*64
        with pytest.raises(ValueError,match='changed reader source'):
            reader.reader_sources(changed)


@pytest.mark.parametrize('change,error',[('remove','missing rank'),('raw','changed raw profile'),('setting','settings')])
def test_reject_tampering(tmp_path,change,error):
    pp=inventory(tmp_path); path=tmp_path/'rank1.sqlite'
    if change=='remove':path.unlink()
    if change=='raw':
        with path.open('ab') as f:f.write(b'x')
    if change=='setting':
        # Re-sealing the rank report is not enough: every raw invocation also binds the regime.
        p=tmp_path/'samples/rank1.json';r=reader.load(p);r['late_peer']['settings']['group_timeout_s']+=1;write(p,r)
        ip=tmp_path/'profiles.json';i=reader.load(ip);i['ranks']['1'][p.name]=digest(p);write(ip,i)
        rp=tmp_path/'receipt.json';r=reader.load(rp);r['profiles_sha256']=digest(ip);write(rp,r)
    with pytest.raises(ValueError,match=error):reader.inspect_profiles(pp)


def test_hook_only_delays_the_selected_peer(monkeypatch):
    plan=schedule();case=verify_design(plan);wire=native.protocol(case)
    slept=[]; posts=[]; waits=[]; selected=[]
    for rank in range(case.world):
        flags=bytearray(len(plan['trials'])); members=wire.members(rank); partner,=set(members)-{rank}
        # The receiver already issued its one-way signal. Neither side's clock is read by the other.
        for t in rank_trials(plan,rank):
            if t['peer']==rank:flags[t['slot']]=1
        class Work:
            def wait(self):waits.append(self)
        class Group:
            def _end_coalescing(self):return Work()
        group=Group(); dist=SimpleNamespace(ProcessGroup=Group,Work=Work,get_process_group_ranks=lambda g:members)
        def batch(ops):
            w=group._end_coalescing();posts.append(w);return [w]
        dist.batch_isend_irecv=batch
        def exchange(position,send,dst,recv,src,g,batched):
            return dist.batch_isend_irecv([SimpleNamespace(group=g,peer=x) for x in (src,dst)])
        te=SimpleNamespace(flash_attn_p2p_communicate=exchange)
        class Stream:
            def wait_stream(self,other):pass
        lanes=[Stream(),Stream()];labels=[]
        @contextmanager
        def region(label):
            labels.append(label)
            try:yield
            finally:labels.pop()
        cuda=SimpleNamespace(stream=lambda which:nullcontext(),Stream=Stream,nvtx=SimpleNamespace(range=region))
        tensor=SimpleNamespace(numel=lambda:wire.elements,dtype='torch.bfloat16')
        class Attention:
            @staticmethod
            def forward():
                flash_attn_streams=lanes
                for i in range(3):
                    if i<2:
                        with cuda.stream(flash_attn_streams[i]):
                            if not i:works=te.flash_attn_p2p_communicate(members.index(rank),tensor,partner,tensor,partner,group,True)
                            else:works[0].wait()
                    if i:
                        with cuda.stream(flash_attn_streams[i-1]):pass
                lanes[0].wait_stream(lanes[1]);return works[0]
        capture=SimpleNamespace(current=None,cp_operands=None,timing_mode='nvtx',active_command=SimpleNamespace(name_cmd='forward_step',cmd_uid='cmd-fixture'))
        monkeypatch.setattr(native,'pinned_attention',lambda t:Attention)
        monkeypatch.setattr(native,'regime',lambda *args:settings(plan,rank))
        real_signal=native.signal_post
        def signal(trial,issuer,flags,spec,region):
            selected.append((issuer,trial['slot']))
            return real_signal(trial,issuer,flags,spec,region,sleep=lambda delay:slept.append((issuer,trial['slot'],delay)))
        evidence=dict(clock={})
        with monkeypatch.context() as m:
            m.setattr(native,'signal_post',signal)
            with native.observed(plan,rank,capture,SimpleNamespace(cuda=cuda,distributed=dist),flags,evidence,te):
                for step in range(plan['steps']):
                    for mb in range(case.microbatches):
                        capture.current=dict(ordinal=step,forward_count=mb+1)
                        for _ in range(wire.invocations):assert Attention.forward() is posts[-1] is waits[-1]
                assert not labels
        assert dist.batch_isend_irecv is batch and te.flash_attn_p2p_communicate is exchange
        assert set(evidence['clock'])=={str(t['slot']) for t in rank_trials(plan,rank)}
    assert len(posts)==len(waits)==case.world*plan['steps']*case.microbatches*wire.invocations
    assert set(selected)=={(rank,t['slot']) for t in plan['trials'] for rank in t['members']}
    assert sorted(slept)==sorted((t['peer'],t['slot'],plan['spec']['delay_ns']/1e9) for t in plan['trials'] if t['condition']=='late-peer')


def test_missing_plan_input():
    spec=schedule()['spec'];del spec['delay_ns']
    with pytest.raises(ValueError,match='missing trial inputs.*delay_ns'):design(spec,'fixture')


@pytest.mark.parametrize('missing', ['both unmixed anchors', 'join only', 'join', 'drain'])
def test_independent_device_overlap_survives_missing_host_evidence(tmp_path, missing):
    from test_late_peer_intervals import plan, sql_calibration_recording, witness, reseal, interval_verdicts
    p=plan(); db=tmp_path/'partial.sqlite'; n=sql_calibration_recording(db,p)
    before=profile(db,p,0,n); row=next(r for r in before if r['slot']==16); pid=row['invocation']['tid'] & ~0xffffff
    with sqlite3.connect(db) as c:
        if missing in ('both unmixed anchors','join only'):
            for corr,event,stream in ((row['completion']['record']['call']['corr'], row['completion']['wait']['event'],22),
                                      (row['join_event']['record'],row['join_event']['event'],13)):
                c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,?,?,?,?,null)',(event,stream,pid,corr))
            for role in ('partial.0','correction.1'):
                c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where rowid=?',(row['roles'][role][0]['activity_id'],))
        if missing != 'both unmixed anchors':
            scope = 'drain' if missing == 'join only' else missing
            assert c.execute('delete from NVTX_EVENTS where text like ? and start=?',
                             (f'%|event={scope}%',row[scope]['start'])).rowcount == 1
    after=profile(db,p,0,n); r=next(r for r in after if r['slot']==16)
    assert [r for r in before if r['slot']!=16] == [r for r in after if r['slot']!=16]
    assert r['device_ownership_proven'] and r['device_calibration']==row['device_calibration'] and r['unresolved']
    if missing in ('join','drain'):
        assert r[missing] is None and not r['join_apis' if missing=='join' else 'wait_apis']
    w=witness('gapped'); w['ranks']['0']['invocations']=after; reseal(w); w['verdicts']=interval_verdicts(w)
    rank=reader.replay(w)['0']; t=rank['trials'][0]; assert t['post_hold'] is t['host_hold'] is t['lane'] is None
    pair,=t['activities']['late-peer']['definite_kernel_intersections']
    assert rank['serial_sum_falsified'] and (pair['margin_ns'],pair['error_ns']) == (20_000,6)


def test_startup_exit17_preserves_original_failure(tmp_path, monkeypatch):
    import subprocess
    import run_late_peer as worker
    from test_late_peer_intervals import plan
    p=plan(); cloud=tmp_path/'claimed'; receipt=tmp_path/'receipt'; path=tmp_path/'plan'; inventory=tmp_path/'inventory'
    p.update(cloud_directory=str(cloud),receipt_path=str(receipt),local_report=str(inventory),source_sha256={})
    write(path,p); write(receipt,dict(matrix_sha256=digest(path),excluded_nodes=[]))
    monkeypatch.setattr(sys,'argv',['worker','--plan',str(path)]); monkeypatch.setattr(worker.timing,'CLOUD',tmp_path)
    monkeypatch.setenv('KUBEBRAIN_NODE_NAME','fixture')
    for k,v in (p['attention_environment']|p['spec']['environment']).items():
        if v is None: monkeypatch.delenv(k,raising=False)
        else: monkeypatch.setenv(k,v)
    error=subprocess.CalledProcessError(17,['nsys','--version'])
    def output(cmd, **kwargs):
        if cmd == error.cmd: raise error
        return 'H800\n'*8
    monkeypatch.setattr(subprocess,'check_output',output)
    with pytest.raises(subprocess.CalledProcessError) as raised: worker.main()
    assert raised.value is error and not inventory.exists() and not (cloud/'profiles.json').exists()
    failure=json.loads((cloud/'failed_diagnostics/failure.json').read_bytes())
    assert failure['exception']['returncode']==17 and failure['run']==p['run'] and failure['files']=={}


def calibrated_post_control(tmp_path, monkeypatch):
    from test_late_peer_intervals import witness, settings as modern_settings, calibrate_trial, synthetic_chain, reseal, interval_verdicts
    monkeypatch.setattr(sys.modules[__name__], 'UNIT', 250_000)
    w=witness('gapped'); p=w['plan']; db=tmp_path/'waits.sqlite'; native=recording(db,p,0,'post')
    old=seal(native['settings']); native.update(settings=modern_settings(p,0),calibration={},raw_resolution_ns=1)
    with sqlite3.connect(db) as c:
        c.execute("update NVTX_EVENTS set text=replace(text,?,?) where text like '%|event=invocation|%'",(old,seal(native['settings'])))
        c.execute("update NVTX_EVENTS set start=(start+end)/2-2,end=(start+end)/2+2 where text like '%|event=clock'")
        c.execute("insert into StringIds values(8,'spin_kernel'),(9,'cudaStreamSynchronize_v3020'),(10,'cuCtxSynchronize'),(11,'cudaDeviceSynchronize')")
        c.execute('create table CUPTI_ACTIVITY_KIND_DRIVER as select * from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
        c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(100,2,1)')
    rows=profile(db,p,0,native); corr=80000
    with sqlite3.connect(db) as c:
        for row in rows:
            slot=row['slot']; tid=row['invocation']['tid']; pid=tid & ~0xffffff
            calibrate_trial(row); cal=row['calibration']; block=native['calibration'][str(slot)]={}
            def scope(name,a,b):
                c.execute('insert into NVTX_EVENTS values(?,?,?,?)',(a,b,tid+22,
                          f'{PURPOSE}|event=calibration|run={p["run"]}|rank=0|slot={slot}|name={name}'))
            for i,(a,b,raw) in enumerate(cal['anchors']):
                key=f'anchor{i}'; scope(key,a,b); block[key]=raw
            for key,m in cal['markers'].items():
                a,b=m['api_bracket_ns']; scope(key,a-1,b+1); block[key]=m['raw_ns']; corr+=1
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,0,0)',(a,a+1,tid+22,corr))
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,70,?,?,8,0,1)',(*m['gpu_ns'],pid,corr)); corr+=1
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,9,0)',(m['fence']['start'],b,tid+22,corr))
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,4294967295,70,?,?)',(pid,corr))
    rows=profile(db,p,0,native)
    w['ranks']['0']['invocations']=rows
    # Match the control peer to this SQL fixture's wider (10..22 unit) post.
    for trial in p['trials']:
        if trial['receiver'] == 0 and trial['condition'] != 'late-peer':
            peer = next(r for r in w['ranks'][str(trial['peer'])]['invocations'] if r['slot']==trial['slot'])
            unit = p['spec']['delay_ns']//100
            peer['nccl'][0]['end_ns'] += 3*unit
            for key in ('lower','upper'): peer['completion'][key] += 3*unit
            peer['drain']['start'] += 2*unit; peer['drain']['end'] += 2*unit
            synthetic_chain(peer)  # The peer drain and Work successor moved with the synthetic post control.
            calibrate_trial(peer)
    def decide():
        reseal(w); w['verdicts']=interval_verdicts(w); return reader.replay(w)['0']['trials'][0]
    return w, p, db, native, rows, decide


def test_competing_waits_on_receiver_lane_across_process(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot']==16); tid=row['post']['tid']; pid=tid & ~0xffffff
    assert decide()['post_hold'] is True
    partial=row['roles']['partial.0'][0]; post=row['post']; a=post['end']-1000
    with sqlite3.connect(db) as c:
        # Alternate producer finishes 100 ns before the partial. Its event is independent of Work.
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,910001,0,0)',(a-500,a-400,tid+3))
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,910001,4,0,1)',(a-350,partial['start_ns']-100,pid))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,910002,1,0)',(a-300,a-200,tid+3))
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,77,81,?,910002,null)',(pid,))
    later = partial['launch_ns']-2300
    entry = row['invocation']['start']
    for name,th,at,ctx,stream,conflict in [(2,tid,a,1,7,True), (2,tid+4,later,1,7,True),
            (10,tid+4,later,1,-1,True), (11,tid+4,later,1,-1,True), (2,tid+4,later,1,13,False),
            (9,tid+4,later,1,70,False), (2,tid,a,2,7,False), (2,tid+4,later,None,None,True),
            (2,tid+4,entry-200,1,7,True), (2,tid+4,entry-200,1,13,False),
            (2,tid+4,entry-200,None,None,True), (2,tid+4,entry-50,1,7,True), (5,tid+4,later,1,7,False), (9,tid,later,1,13,True),
            (9,tid,later,2,70,True), (9,tid+4,later,2,70,False)]:
        table='CUPTI_ACTIVITY_KIND_DRIVER' if name==10 else 'CUPTI_ACTIVITY_KIND_RUNTIME'
        with sqlite3.connect(db) as c:
            for api in ('DRIVER','RUNTIME'): c.execute(f'delete from CUPTI_ACTIVITY_KIND_{api} where correlationId=910003')
            c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=910003')
            c.execute(f'insert into {table} values(?,?,?,910003,?,0)',(at,at+100,th,name))
            if ctx is not None: c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,?,77,?,?,910003)',(ctx,stream,pid))
        traced=profile(db,p,0,native); bad=next(r for r in traced if r['slot']==16)
        assert [v['corr'] for v in bad['other_dependencies']] == ([910003] if conflict else [])
        w['ranks']['0']['invocations']=traced; verdict=decide()
        assert verdict['isolated'] and verdict['sham_passed']
        if conflict:
            assert verdict['post_hold'] is verdict['host_hold'] is verdict.get('lane_observation') is None
            assert verdict['reason']=='competing CUDA wait or synchronization'
        else: assert verdict['post_hold'] is True

    # Move the independent producer and its wait before invocation entry. Only a
    # subsequent completion on lane 0 or a successful covering fence clears it.
    with sqlite3.connect(db) as c:
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=910001',(entry-900,entry-800))
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=? where correlationId=910001',(entry-600,))
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=910002',(entry-500,entry-400))
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=?,nameId=2 where correlationId=910003',(entry-200,entry-100))
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=1,streamId=7 where correlationId=910003')
    for kind, stream, result, clears in [('kernel',13,0,False),('kernel',7,0,True),('fence',13,0,False),
                                         ('fence',7,1,False),('fence',7,0,True),('context',0,0,True)]:
        with sqlite3.connect(db) as c:
            for table in ('RUNTIME','KERNEL','SYNCHRONIZATION'):
                c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=910004')
            api = {'kernel':0, 'fence':9, 'context':11}[kind]
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,910004,?,?)',(entry-80,entry-70,tid+5,api,result))
            if kind == 'kernel':
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,910004,4,0,1)',(entry-50,entry-30,stream,pid))
            else:
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,4294967295,?,?,910004)',(stream,pid))
        traced=profile(db,p,0,native); affected=next(r for r in traced if r['slot']==16)
        deps = affected['other_dependencies']
        if result != 0:
            # The failed clearing fence also leaves its untimed physical row unexplained.
            assert [(d['corr'],d['table']) for d in deps] == [(910004,'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'),
                                                          (910003,'CUPTI_ACTIVITY_KIND_RUNTIME')]
        else:
            assert [d['corr'] for d in deps] == ([] if clears else [910003])
        w['ranks']['0']['invocations']=traced
        assert decide()['post_hold'] is (True if clears else None)


def test_regime_captures_nccl_communicator_override_and_default(tmp_path, monkeypatch):
    from datetime import timedelta
    from test_late_peer_intervals import plan, settings as modern_settings
    from late_peer_plan import verify_design, verify_rank_settings
    p = plan(); case = verify_design(p); spec = p['spec']; lib = tmp_path/'libnccl.so.synthetic'; lib.write_bytes(b'fixture NCCL')
    class Backend:
        options=SimpleNamespace(is_high_priority_stream=False,config=SimpleNamespace(blocking=-2147483648),
                                _timeout=timedelta(seconds=60))
        def get_build_nccl_version(self): return (2,28,9)
        def get_runtime_nccl_version(self): return (2,28,9)
    b = Backend(); group = SimpleNamespace(_get_backend=lambda *_:b)
    props = SimpleNamespace(name='NVIDIA H800',uuid='fixture',major=9,minor=0)
    torch = SimpleNamespace(device=lambda kind:kind, distributed=SimpleNamespace(ProcessGroupNCCL=Backend,
        get_process_group_ranks=lambda g:[0,1]), cuda=SimpleNamespace(current_device=lambda:0,
        get_device_properties=lambda i:props), __version__='fixture',version=SimpleNamespace(cuda='13.0',git_version='fixture'),
        get_num_threads=lambda:1)
    read_text = Path.read_text
    monkeypatch.setattr(Path,'read_text',lambda path,*a,**kw: 'mock '+str(lib) if path == Path('/proc/self/maps')
                        else read_text(path,*a,**kw))
    monkeypatch.setattr(native,'version',lambda _:spec['te_version'])
    for key,val in spec['environment'].items():
        if val is None: monkeypatch.delenv(key,raising=False)
        else: monkeypatch.setenv(key,val)
    for option in (-2147483648,0,1):
        b.options.config.blocking=option
        for override in (None,'0','1'):
            if override is None: monkeypatch.delenv('NCCL_COMM_BLOCKING',raising=False)
            else: monkeypatch.setenv('NCCL_COMM_BLOCKING',override)
            header=native.regime(torch,group,spec)
            assert (header['nccl_options_blocking'],header['transport']['NCCL_COMM_BLOCKING']) == (option,override)
    b.options.config.blocking = -2147483648
    monkeypatch.delenv('NCCL_COMM_BLOCKING', raising=False)
    key = 'TORCH_NCCL_USE_COMM_NONBLOCKING'
    cards = ['GPU-fixture']*case.world; identities = set()
    for value in (None, '0', '1'):
        if value is None: monkeypatch.delenv(key, raising=False)
        else: monkeypatch.setenv(key, value)
        header = native.regime(torch,group,spec)
        assert header['transport'][key] == value and header['nccl_options_blocking'] == -2147483648
        state = modern_settings(p,0) | header
        uuid, identity = verify_rank_settings(case,p,0,state,cards,modern=True)
        assert uuid == 'fixture'; identities.add(identity)
    assert len(identities) == 3
    for invalid in ({key:'unpriced'}, {}):
        transport = state['transport'].copy(); del transport[key]; transport.update(invalid)
        with pytest.raises(ValueError,match='transport|communicator blocking'):
            verify_rank_settings(case,p,0,state | {'transport':transport},cards,modern=True)
    monkeypatch.setenv(key,'unpriced')
    with pytest.raises(ValueError,match='communicator blocking'): native.regime(torch,group,spec)
    monkeypatch.delenv(key)
    monkeypatch.setenv('NCCL_COMM_BLOCKING','unpriced')
    with pytest.raises(ValueError,match='communicator blocking'): native.regime(torch,group,spec)


def test_drain_exempts_only_the_grouped_work_calls(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    baseline = decide()
    assert baseline['sham_passed'] and baseline['post_hold']
    control = next(r for r in rows if r['slot'] == 0)
    drain = control['drain']; tid = drain['tid']; pid = tid & ~0xffffff
    wait = control['completion']['wait']; duration = 250_000
    inside = drain['end'] - duration - 100
    assert control['completion']['upper'] < drain['start'] <= wait['call']['end'] < inside
    for start, stream, grouped in ((inside, 81, False), (drain['end']+100, 81, False),
                                   (inside, wait['stream'], True)):
        with sqlite3.connect(db) as c:
            for table in ('RUNTIME', 'KERNEL', 'SYNCHRONIZATION'):
                c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId in (916001,916002)')
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,916001,9,0)', (start,start+duration,tid))
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,4294967295,?,?,916001)', (stream,pid))
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,916002,0,0)',
                      (control['post']['end']+1,control['post']['end']+10,tid+2))
            c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,916002,4,0,1)',
                      (start-1000,start+duration-5,pid))
        traced = profile(db,p,0,native); row = next(r for r in traced if r['slot']==0)
        assert 'unresolved' not in row
        assert [a['corr'] for a in row['wait_apis'] if a.get('work_sync')] == ([916001] if grouped else [])
        assert [a['corr'] for a in row['other_dependencies']] == ([] if grouped else [916001])
        w['ranks']['0']['invocations'] = traced; result = decide()
        assert result['activities'] == baseline['activities']
        if grouped:
            assert result['sham_passed'] and result['post_hold']
        else:
            assert result['reason'] == 'competing CUDA wait or synchronization'
            assert result['sham_passed'] is result['host_hold'] is result['post_hold'] is result['lane'] is None


def test_work_fence_bound_and_exemption_have_different_evidence(tmp_path, monkeypatch):
    _, plan, db, native, rows, _ = calibrated_post_control(tmp_path, monkeypatch)
    base = next(r for r in rows if r['slot'] == 0); wait = base['completion']['wait']; tid = base['drain']['tid']; pid = tid & ~0xffffff
    # Leave the calibration stream idle throughout the clean fence's uncertainty window.
    at = base['drain']['end']-260000; duration = 250000; error = plan['spec']['clock_error_ns']
    with sqlite3.connect(db) as c:
        # Without the independent NCCL successor, this fence is the tightest completion bound.
        c.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=?',(base['completion']['successor']['corr'],))
        c.execute("insert into StringIds values(800,'cuStreamWaitValue64_ptsz_v2')")
    original = db.read_bytes()
    for name,lane,noise,outside in [(9,13,None,False),(10,0xffffffff,None,False),(11,0xffffffff,None,False),
            (9,13,'kernel',False),(11,81,'kernel',False),(9,13,'kernel',True),(11,81,'kernel',True),
            (9,13,'wait',False),(11,81,'wait',False),(9,81,'kernel',False),(9,13,'cleared',False),
            (11,70,'calibration',False),(9,None,'kernel',False),(5,22,None,False),
            (5,22,'kernel',False),(5,22,'post-record',False)]:
        t = base['drain']['end']+100 if outside else at
        if noise == 'calibration': t = base['drain']['end']-duration-100
        with sqlite3.connect(db) as c:
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,915001,?,0)', (t,t+duration,tid,name))
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,?,?,?,915001)',
                      (wait['event'] if name == 5 else 0xffffffff,wait['stream'] if name == 9 else 0xffffffff,pid))
            if noise in ('kernel','cleared','post-record'):
                issue = base['group_end']['start']-1000 if name == 5 and noise == 'kernel' else at-5000
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,915002,0,0)',(issue,issue+100,tid+2))
                # A 1 ns gap can still overlap on the calibrated clock. Beyond twice the error it cannot.
                end = t-(2*error+1 if noise=='cleared' else 1)
                c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,915002,4,0,1)',(end-50,end,lane,pid))
            if noise == 'wait':
                c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,915002,800,0)',(t-500,t-300,tid+2))
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,77,?,?,915002)',(lane,pid))
        row = next(r for r in profile(db,plan,0,native) if r['slot']==0); assert 'unresolved' not in row
        exempt = not outside and (noise in (None,'cleared','post-record') or name == 9 and lane == 81)
        assert any(a.get('work_sync') for a in row['wait_apis']) == exempt, (name,lane,noise,outside)
        assert (915001 in [d['corr'] for d in row['other_dependencies']]) != exempt
        if not outside and noise != 'post-record': assert row['completion']['upper'] == t+duration
        db.write_bytes(original)


def test_process_waits_without_host_provenance(tmp_path, monkeypatch):
    _, p, db, native, rows, _ = calibrated_post_control(tmp_path, monkeypatch)
    base = next(r for r in rows if r['slot'] == 0); tid=base['drain']['tid']; pid=tid & ~0xffffff
    at=base['drain']['end']-1000; first=base['invocation']['start']; last=base['roles']['correction.0'][0]['launch_ns']
    exec_end = max(k['end_ns'] for k in base['roles']['partial.0'] + base['roles']['correction.0'])
    with sqlite3.connect(db) as c:
        for col in ('syncType','start','end'): c.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col} integer')
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=case when streamId=70 then 3 else 2 end')
    original = db.read_bytes()
    for stamp,lane,joined,conflict in [(at,7,True,True),(at,7,False,True),(at,13,False,False),
                                       (first-200,7,False,False),(last+1,7,False,True),(exec_end,7,False,False),(None,None,False,True)]:
        with sqlite3.connect(db) as c:
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,88,?,?,919001,2,?,?)',
                      (lane,pid,stamp,stamp+100 if stamp is not None else None))
            if joined: c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,919001,2,0)',(at,at+100,tid+2))
        row = next(r for r in profile(db,p,0,native) if r['slot']==0)
        assert [d['corr'] for d in row['other_dependencies']] == ([919001] if conflict else [])
        db.write_bytes(original)
    for name in ('cuStreamWaitValue32_v2','cuStreamWaitValue64','cuStreamBatchMemOp_ptsz'):
        with sqlite3.connect(db) as c:
            c.execute('insert into StringIds values(801,?)',(name,))
            c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,919001,801,0)',(at,at+100,tid))
        row = next(r for r in profile(db,p,0,native) if r['slot']==0)
        dep, = row['other_dependencies']; assert dep['corr'] == 919001 and dep['table'].endswith('DRIVER')
        db.write_bytes(original)


def test_work_call_identity_is_one_exported_api_row(tmp_path, monkeypatch):
    _, p, db, native, rows, _ = calibrated_post_control(tmp_path, monkeypatch)
    base = next(r for r in rows if r['slot']==0); a = base['completion']['wait']['call']
    assert a['table'].endswith('RUNTIME') and type(a['rowid']) is int and base['other_dependencies'] == []
    with sqlite3.connect(db) as c:
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,?,9,0)',(a['start'],a['end']-10,a['tid'],a['corr']))
    row = next(r for r in profile(db,p,0,native) if r['slot']==0)
    assert 'Conflicting CUDA API rows' in row['unresolved'] and 'completion' not in row


def test_exported_sync_type_and_complete_cuda_api_name():
    from late_peer_profile import Missing, wait_activity
    pid = 22 << 24; c = sqlite3.connect(':memory:')
    c.executescript('create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);'
                    'insert into TARGET_INFO_CUDA_CONTEXT_INFO values(22,1,0);'
                    'create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,eventId,streamId,syncType);')
    absent = 0xffffffff
    for name,kind,event,stream,valid in [('cuStreamWaitEvent_v2_ptsz',2,88,7,True),('cudaStreamWaitEvent',None,88,7,True),
            ('cudaStreamWaitEvent',3,88,7,True),
            ('cudaStreamWaitEvent',3,absent,7,False),('cudaStreamWaitEvent',3,88,absent,False),('cudaStreamWaitEvent',4,88,7,False),
            ('cuStreamSynchronize_ptds_v2',3,absent,7,True),('cudaStreamSynchronize',3,88,7,False),
            ('cudaStreamSynchronize',2,absent,7,False),('cudaEventQuery',1,88,absent,True),('cudaEventQuery',2,88,absent,True),
            ('cudaEventQuery',2,88,7,False),('cudaEventQuery',3,88,absent,False),
            ('cuEventSynchronize',1,88,absent,True),('cudaEventSynchronize',4,88,absent,False),
            ('cudaDeviceSynchronize',4,absent,absent,True),('cuCtxSynchronize_v2',4,absent,absent,True),
            ('cuCtxSynchronize',3,absent,absent,False),('cuGraphEventRecordNodeSetEvent',1,88,7,False)]:
        c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION')
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,7,1,?,?,?)',(pid,event,stream,kind))
        def read(): return wait_activity(c,22,dict(name=name,tid=pid+1,corr=7),'missing')
        if valid: assert read()['stream'] == stream
        else:
            with pytest.raises(Missing,match='type or target'): read()


def test_process_conflict_cannot_discharge_a_query_correlation(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    control = next(r for r in rows if r['slot']==0); tid = control['drain']['tid']; at = control['drain']['end']+20
    with sqlite3.connect(db) as c:
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column syncType')
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,76,4294967295,?,999807,2)',(tid & ~0xffffff,))
    original = db.read_bytes()
    for thread in (tid, tid+43):
        for mode in ('query', 'orphan', 'collision'):
            with sqlite3.connect(db) as c:
                if mode != 'orphan':
                    c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,999807,6,0)',(at,at+10,thread))
                if mode == 'collision':
                    c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,999807,5,0)',(at,at+30,thread))
            traced = profile(db,p,0,native); row = next(r for r in traced if r['slot']==0)
            w['ranks']['0']['invocations'] = traced; out = decide()
            if mode == 'query':
                assert not row.get('unresolved') and row['other_dependencies'] == []
                assert out['sham_passed'] and out['post_hold']
            else:
                assert out['sham_passed'] is out['post_hold'] is None
                if thread == tid and mode == 'collision': assert 'Conflicting CUDA API' in row['unresolved']
                else:
                    deps = row['other_dependencies']; assert {a['corr'] for a in deps} == {999807}
                    assert any(a['table'].endswith('SYNCHRONIZATION') for a in deps)
                    if mode == 'collision':
                        assert {a['table'] for a in deps if a.get('identity_conflict')} == {
                            'CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'}
            db.write_bytes(original)


def test_timed_wait_and_kernel_share_fence_uncertainty_boundary(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    base = next(r for r in rows if r['slot']==0); tid = base['drain']['tid']; pid = tid & ~0xffffff
    stream = base['completion']['wait']['stream']; start = base['drain']['end']-260000; end = start+250000
    with sqlite3.connect(db) as c:
        for col in ('start','end','syncType'): c.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column {col}')
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,915001,9,0)',(start,end,tid))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,4294967295,?,?,915001,?,?,3)',(stream,pid,start+100,end-100))
    original = db.read_bytes()
    for offset in (-1,0,1):
        stop = start-2*p['spec']['clock_error_ns']+offset
        for kind in ('wait', 'kernel'):
            with sqlite3.connect(db) as c:
                c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,915002,?,0)',(stop-1000,stop-995,tid+7,2 if kind=='wait' else 0))
                if kind == 'wait':
                    c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,50,?,?,915002,?,?,2)',(stream,pid,stop-50,stop))
                else:
                    c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,915002,4,0,1)',(stop-50,stop,stream,pid))
            traced = profile(db,p,0,native); row = next(r for r in traced if r['slot']==0)
            fence, = (a for a in row['wait_apis'] if a['corr']==915001)
            assert row['completion']['upper'] == base['completion']['upper'] and fence['work_sync'] is (offset < 0)
            assert [a['corr'] for a in row['other_dependencies']] == ([] if offset < 0 else [915001])
            w['ranks']['0']['invocations'] = traced; out = decide()
            assert out['post_hold'] is out['sham_passed'] is (True if offset < 0 else None)
            db.write_bytes(original)


def test_replay_reconciles_drain_wait_with_process_inventory(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    control = decide(); assert control['sham_passed'] and control['post_hold']
    drain = next(r['drain'] for r in rows if r['slot'] == 0); tid = drain['tid']; a = drain['end']-260000
    with sqlite3.connect(db) as c:
        c.execute("insert into StringIds values(880,'cuStreamWaitValue32_v2')")
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,915001,880,0)',(a,a+100,tid))
    for target in (None, (1,7), (1,81), (2,7)):
        with sqlite3.connect(db) as c:
            c.execute('delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=915001')
            if target:
                c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,?,null,?,?,915001)',(*target,tid & ~0xffffff))
        w['ranks']['0']['invocations'] = traced = profile(db,p,0,native); row = next(r for r in traced if r['slot']==0)
        assert any(a['corr'] == 915001 for a in row['wait_apis'])
        if target in ((1,81), (2,7)):
            assert row['other_dependencies'] == [] and decide()['post_hold']
            continue
        dep, = row['other_dependencies']; assert dep['corr'] == 915001
        assert decide()['reason'] == 'competing CUDA wait or synchronization'
        for inventory in ([], [dep | {'rowid':-1}], [None], [{}]):
            row['other_dependencies'] = inventory; out = decide()
            assert 'retained host chain' in out['reason'] and out['activities'] == control['activities']
            assert out['sham_passed'] is out['post_hold'] is out['host_hold'] is None


def test_query_discharge_requires_a_unique_plausible_host_interval(tmp_path, monkeypatch):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot']==0); tid = row['drain']['tid']; a = row['drain']['end']+20
    with sqlite3.connect(db) as c:
        for column in ('syncType','start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+column)
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,76,4294967295,?,999807,2,?,?)',(tid & ~0xffffff,a,a+5))
    for stamp, result, alias in ((a+5,0,None),(a-10,600,None),(row['invocation']['end']+100,0,None),
                                 (a,1,None),(a,0,(a+1,tid+43)),(a,0,(a,tid+44))):
        with sqlite3.connect(db) as c:
            for table in ('RUNTIME','DRIVER'): c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=999807')
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,999807,6,?)',(stamp,stamp+10,tid+43,result))
            if alias: c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,999807,5,0)',(alias[0],alias[0]+20,alias[1]))
        w['ranks']['0']['invocations'] = traced = profile(db,p,0,native); deps = next(r['other_dependencies'] for r in traced if r['slot']==0)
        if alias is None and result in (0,600) and stamp <= a+5:
            assert deps == [] and decide()['post_hold']
        else:
            assert any(d['corr']==999807 and d['table'].endswith('SYNCHRONIZATION') for d in deps)
            assert decide()['reason'] == 'competing CUDA wait or synchronization'
    # An asynchronous wait can still be pending after its submitting API returns.
    with sqlite3.connect(db) as c:
        c.execute('delete from CUPTI_ACTIVITY_KIND_DRIVER where correlationId=999807')
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=2,start=?,end=? where correlationId=999807',(a-10,a-1))
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=7 where correlationId=999807')
    traced = profile(db,p,0,native); dep, = next(r['other_dependencies'] for r in traced if r['slot']==0)
    assert dep['table'].endswith('RUNTIME') and dep['interval'] == (a,a+5) and dep['end'] < a


@pytest.mark.parametrize('case', ['null', 'zero', 'untyped fence', 'record collision', 'execution collision',
                                  'late fence', 'failed fence', 'late failed fence', 'event sync', 'event query'])
def test_raw_sync_owner_requires_identity_shape_and_evidence(tmp_path, monkeypatch, case):
    w, p, db, native, rows, decide = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot']==0); tid = row['drain']['tid']+43; pid = tid & ~0xffffff
    at = row['drain']['end']+20; corr = {'null':None, 'zero':0}.get(case, 999807)
    fence = 'fence' in case and case != 'untyped fence' or case == 'event sync'
    issue = row['invocation']['end']+100 if 'late' in case else at
    kind, stream, event = (None, 7, 0xffffffff) if case == 'untyped fence' else (1 if fence else 2, 0xffffffff, 76)
    with sqlite3.connect(db) as c:
        for k in ('syncType', 'start', 'end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+k)
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,?,?,?,?,?,?,?)',
                  (event,stream,pid,corr,kind,at,at+5))
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,?,?,?)',
                  (issue,issue+10,tid,corr,5 if fence else 6,int('failed' in case)))
        if case == 'record collision':
            c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(0,1,76,13,?,?,null)',(pid,corr))
        if case == 'execution collision':
            c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,81,?,?,4,0,1)',(at+1,at+3,pid,corr))
    w['ranks']['0']['invocations'] = rows = profile(db,p,0,native); out = decide()
    deps = next(r['other_dependencies'] for r in rows if r['slot']==0)
    if case in ('event sync', 'event query'):
        assert deps == [] and out['sham_passed'] and out['post_hold']
    else:
        assert any(d['table'].endswith('SYNCHRONIZATION') and d['corr'] == corr for d in deps)
        assert out['sham_passed'] is out['post_hold'] is None


def test_issuer_fence_cannot_tighten_work_using_a_different_time(tmp_path, monkeypatch):
    _, p, db, native, rows, _ = calibrated_post_control(tmp_path, monkeypatch)
    row = next(r for r in rows if r['slot'] == 0); successor = row['completion']['successor']
    at = row['drain']['end']-260000; tid = row['drain']['tid']; end = at+250000
    future = max(r['invocation']['end'] for r in rows)+1
    with sqlite3.connect(db) as c:
        c.execute('delete from '+successor['table']+' where correlationId=?',(successor['corr'],))
        for k in ('start','end'): c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column '+k)
        c.execute('insert into CUPTI_ACTIVITY_KIND_DRIVER values(?,?,?,915001,5,0)',(at,end,tid))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(0,1,1,4294967295,?,915001,?,?)',
                  (tid & ~0xffffff, future, future+1))
    for plausible in (False, True):
        if plausible:
            with sqlite3.connect(db) as c:
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=? where correlationId=915001',
                          (at+1,end-1))
        row = next(r for r in profile(db,p,0,native) if r['slot'] == 0)
        assert row['completion']['upper'] == (end if plausible else row['roles']['partial.1'][0]['start_ns'])
        assert bool(row['wait_apis'][-1].get('work_sync')) is plausible
        assert [d['corr'] for d in row['other_dependencies']] == ([] if plausible else [915001])
