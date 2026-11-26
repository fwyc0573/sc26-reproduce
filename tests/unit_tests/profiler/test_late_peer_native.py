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
from late_peer_plan import PURPOSE, design, digest, rank_trials, seal, verify_design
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
        def mark(a,b,event,**fields):scope(a,b,PURPOSE,event=event,**fields)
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
    return verdicts(dict(plan=plan,ranks=ranks))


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
    plan.update(receipt_path=str(rp),local_report=str(ip),cloud_directory=str(root),source_sha256={str(p):digest(p) for p in paths});write(pp,plan)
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
