"""Same-clock SQL parent ownership and worst-case 95% cell tests."""
import json
from pathlib import Path
import sqlite3
import sys

import pytest

H=Path(__file__).resolve().parents[2]/'integration/megatron_fidelity'
sys.path.insert(0,str(H))
from regime_acquisition import ref as file_ref, make_receipt, target_files
from context_operands import protocol, seal
from regime_acquisition import OBSERVER, TRANSPORT, CP_PARTS, cp_label, general_label
from target_timing_cases import ALLOCATION_POLICY
from probe_target_model_constructors import expected_control
from extract_regime_screen import CASE, FORMAT, clipped, digest, extract_rank, get_case, screen, training_arguments


# Expand the public trace timeline to fit all of the qualified exchanges per parent.
SCALE = 32
PAYLOAD = protocol(get_case(CASE)).elements * 2


def toy_inventory(rank=0, step=5):
    owners = {general_label(rank,step,'reduction',i): f'{phase}_step{i}'
              for i, phase in enumerate(['forward']*4 + ['backward']*4 + ['optimizer'])}
    cp = {cp_label(rank,step,phase,mb,inv,turn,part):(phase,mb) for phase in ('forward','backward')
          for mb in range(4) for inv in range(8) for turn in range(1+(phase=='backward')) for part in CP_PARTS}
    return {step: dict(cp=cp, payloads={k:PAYLOAD for k in cp if k.endswith('|part=restore')}, calls={'forward':32,'backward':64}, owners=owners)}


def fixture_db(path):
    # These are disposable synthetic exports; publishing durable SQLite transactions is not under test.
    conn = sqlite3.connect(path)
    conn.execute('pragma synchronous=off')
    conn.execute('pragma journal_mode=memory')
    return conn


def trace(path,rank,mode,weak=False,step=5, *, qualified=False):
    conn=fixture_db(path);conn.executescript('''
      create table NVTX_EVENTS(start,end,globalTid,text);
      create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId default 1,returnValue default 0);
      create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,globalPid,correlationId);
      create table CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,globalPid,correlationId,bytes);''')
    tid=((rank+1)<<24)+1;corr=0
    def nv(a,b,text):conn.execute('insert into NVTX_EVENTS values(?,?,?,?)',(a,b,tid,text))
    def launch(api,a,b,kind='KERNEL', *, payload=16):
        nonlocal corr
        corr+=1
        conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',(api,api+1,tid,corr,4 if kind=='MEMCPY' else 1))
        if kind == 'MEMCPY':
            conn.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,?,?)',(a,b,2,tid&~0xffffff,corr,payload))
        else:
            conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?)',(a,b,2,tid&~0xffffff,corr))
    nv(0,40000,f'dense_native_sample|rank={rank}|sample={step}')
    for i,op in enumerate(['forward_step']*4+['backward_step']*4+['optimizer_step']):
        a=100+i*3000;b=a+1000
        label=f'cmd_trace|rank={rank}|stage={rank//2}|iter={step}|op={op}|cmd_uid={op}{i}|state=steady|batch={i}'
        nv(a,b,label);nv(a,b,label+'|phase=compute')
        launch(a-5,a,b)  # Foreign, already queued when the parent is entered.
        launch(a,a,b-50 if i==8 and mode=='replay' else a+520)
        if i<8 or mode=='native':launch(a+5,a+500,b+60)  # same-parent overhang, intersects the first kernel
        if i==8 and weak:conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=end-20 where correlationId=?',(corr,))
        nv(a+20,a+32,'nccl:coalesced');launch(a+22,b-50,b)
        launch(a+14,b-50,b,'MEMCPY')
        if mode=='replay':
            nv(a+200,a+300,general_label(rank,step,'reduction',i));launch(a+226,b-50,b)
        if qualified and i < 8:
            phase = 'forward' if i < 4 else 'backward'
            for j in range(8 if i<4 else 16):
                inv, turn = divmod(j,1+(i>=4)); at = a+350+12*j
                index = 8*i+j if i<4 else 32+16*(i-4)+j
                nv(at, at+1, f'{OBSERVER}|rank={rank}|step={step}|index={index}')
                if mode == 'replay':
                    for part, (lo, hi) in zip(CP_PARTS, ((2,3), (4,7), (9,10))):
                        nv(at+lo, at+hi, cp_label(rank,step,phase,i%4,inv,turn,part))
                    launch(at+5,at+6,at+7,'MEMCPY',payload=PAYLOAD)
                else:
                    nv(at+2,at+5,f'{TRANSPORT}|rank={rank}|step={step}|index={index}')
                    nv(at+3,at+5,'nccl:coalesced'); launch(at+3,at+4,at+5)
    conn.executescript("""create table StringIds(id,value);
        insert into StringIds values(0,'attention'),(1,'cudaLaunchKernel'),(2,'cudaDeviceSynchronize'),(3,'spin_kernel'),(4,'cudaMemcpyAsync'),(5,'ncclDevKernel_SendRecv');
        alter table CUPTI_ACTIVITY_KIND_KERNEL add column shortName default 0;""")
    if qualified and mode == 'native':
        conn.execute("update CUPTI_ACTIVITY_KIND_KERNEL set shortName=5 where correlationId in (select a.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME a join NVTX_EVENTS n on n.start<=a.start and a.end<=n.end and a.globalTid=n.globalTid where n.text like ?)",(TRANSPORT+'|%',))
    conn.commit();conn.close()


def test_same_rank_launch_ownership_and_clipping(tmp_path):
    p=tmp_path/'r.sqlite';trace(p,0,'replay',qualified=True);conn=fixture_db(p)
    def read():
        return extract_rank(conn,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'replay',inventory=toy_inventory())
    rows=read();assert len(rows)==9
    row=rows[-1]; assert row['numerator_ns']==850 and row['denominator_ns']==900
    assert row['inventory']=={'compute/kernel':1,'compute/memcpy':1,'comm/kernel':1,'replay_io/kernel':1}
    assert rows[0]['numerator_ns']==rows[0]['denominator_ns']==852
    conn.execute("delete from NVTX_EVENTS where text like '%op=optimizer_step%|phase=compute'")
    with pytest.raises(ValueError,match='entered CMD compute phase'):read()
    conn.execute("insert into NVTX_EVENTS values(1,2,1,'native-late-peer-order|event=clock')")
    with pytest.raises(ValueError,match='not a clean capture'):read()


def emit_clean_capture(path, case, plan_ref, child, mode, replay, runtime, cpu):
    """Run the production train_step wrapper; model CUDA, NVTX and its exporter on CPU."""
    import os
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace as NS, ModuleType
    from unittest.mock import patch
    from regime_acquisition import installed
    rank=child['rank']; pid=(rank+1)<<24; tid=pid+1
    times={'before':1,'train0':10,'pre':20,'during':30,'post':30000,'held':30500,'train1':31500,'after':32000}
    times = {k:t*SCALE for k,t in times.items()}
    members=[dict(rank=i,pid=i+1,uuid=f'00000000-0000-0000-0000-{i+(8 if replay else 0):012x}', cuda_device=i if mode == 'native' else 0, pci_bus_id=f'0000:{0x4c+i:02x}:00.0', process_token=f'{i+(8 if replay else 0):032x}') for i in range(8)]
    def gather(dest,member):
        assert mode=='native' and member==members[rank]
        dest[:]=members
    dist=NS(get_backend=lambda:'nccl' if mode=='native' else 'fake',get_rank=lambda:rank,get_world_size=lambda:8,all_gather_object=gather)
    modules={key:ModuleType(key) for key in ('megatron','megatron.training','megatron.training.training')}
    training=modules['megatron.training.training']
    spec = protocol(case)
    class Pair:
        @staticmethod
        def forward():
            ctx = NS(); i = 0
            qkv_format = 'bshd'; k_shape = v_shape = [spec.batch,2,spec.sequence//2,spec.heads,spec.channels]
            attn_mask_type = 'causal'; cp_size_a2a = 1; fp8 = False; dropout_p = 0.; deterministic = True
            use_fused_attention = use_flash_attn_4 = False; use_flash_attn_3 = runtime.get('use_flash3', False)
            te.flash_attn_p2p_communicate()
            return NS(**locals())
        @staticmethod
        def backward(ctx):
            for i in range(2): te.flash_attn_p2p_communicate()
    te = NS(flash_attn_p2p_communicate=lambda:None)
    def train_step():
        inputs = [Pair.forward() for _ in range(case.microbatches * spec.invocations)]
        for ctx in inputs: Pair.backward(ctx)
        return rank
    training.train_step = train_step
    modules['megatron'].training=modules['megatron.training'];modules['megatron.training'].training=training
    modules['megatron.training'].get_args=lambda:NS(num_layers=32,hidden_size=4096,ffn_hidden_size=16384,num_attention_heads=32)
    current=[];corr=1000
    device = rank if mode == 'native' else 0
    with fixture_db(path) as conn:
        conn.executescript("""
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column deviceId default 0;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column contextId default 1;
          update StringIds set value='cudaStreamSynchronize_v3020' where id=2;
          create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,eventId,streamId,syncType);
          create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
          update NVTX_EVENTS set start=40,end=29020 where text like 'dense_native_sample|%';""")
        for table in ('NVTX_EVENTS','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'):
            conn.execute(f'update {table} set start=start*?, end=end*?',(SCALE,SCALE))
        observer_times = []; transport_times = []
        if mode == 'replay':
            step = next(s for s in child['samples'] if s['measured'])
            ordinal = step['ordinal']; owners = step['restore_owners'] = {}
            # The toy trace's reduction I/O is replaced by the qualified exchange
            # inventory, including its actual CUDA calls (not just its NVTX labels).
            toy_calls = list(conn.execute("select a.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME a join NVTX_EVENTS n "
                "on n.globalTid=a.globalTid and n.start<=a.start and a.start<n.end where n.text like 'scaling_replay_io|%'"))
            for table in ('RUNTIME', 'KERNEL'):
                conn.executemany(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=?', toy_calls)
            conn.execute("delete from NVTX_EVENTS where text like 'scaling_replay_io|%'")
            def cut(a,b,label): conn.execute('insert into NVTX_EVENTS values(?,?,?,?)',(a,b,tid,label))
        for idx, phase in enumerate(['forward']*4+['backward']*4):
            parent = (100 + idx*3000)*SCALE; cursor = parent + 200*SCALE
            for inv in range(spec.invocations):
                for turn in range(len(spec.rounds[phase])):
                    observer_times.append((cursor, cursor+4)); cursor += 5
                    transport_times.append((cursor, cursor+4))
                    for part in CP_PARTS:
                        width = 80*SCALE if (inv,turn,part)==(0,0,'restore') else 4
                        if mode == 'replay':
                            cut(cursor, cursor+width, cp_label(rank,ordinal,phase,idx%4,inv,turn,part))
                            if part == 'restore':
                                corr += 1
                                conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,4,0)',
                                             (cursor+1,cursor+2,tid,corr))
                                conn.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,2,?,?,?)',
                                             (cursor+2,cursor+3,pid,corr,PAYLOAD))
                        cursor += width + 1
            if mode == 'replay':
                label = general_label(rank,ordinal,'pipeline',idx)
                cut(parent-12*SCALE,parent-10*SCALE,label); owners[label] = None

        conn.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(?,1,?)', (rank+1,device))
        conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=?',(device,))
        conn.execute('create table TARGET_INFO_GPU(id,name,computeMajor,computeMinor,uuid,busLocation)')
        conn.execute('insert into TARGET_INFO_GPU values(?,?,?,?,?,?)',((device+2)%8,runtime['device'],*runtime['capability'],members[rank]['uuid'],members[rank]['pci_bus_id']))
        @contextmanager
        def scope(label):
            if label.startswith('regime-clock-v1|'):
                name=label.split('name=')[1]; t=times[name]; marker=name in ('train0','held','train1')
                a,b=(t-4,t+6) if marker else (t,t+2)
                current.extend([t-2,t+4] if marker else [t+1])
            elif label.startswith(TRANSPORT+'|'):
                index=int(label.split('index=')[1]); a,b=transport_times[index]; ident=50000+index
                conn.execute("insert into NVTX_EVENTS values(?,?,?,'nccl:coalesced')",(a+1,b,tid))
                conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0)',(a+2,a+3,tid,ident))
                conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,37,?,?,5,?,1)',(b,b+2,pid,ident,device))
            elif label.startswith(OBSERVER+'|'):
                a,b = observer_times[int(label.split('index=')[1])]
            else:
                assert label.startswith('regime-acquisition-v1|binding=');a,b=35*SCALE,29022*SCALE
            conn.execute('insert into NVTX_EVENTS values(?,?,?,?)',(a,b,tid,label))
            yield
            assert not current
        def sleep(cycles):
            nonlocal corr
            assert cycles==1;t=current[0]-4;corr+=1
            conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0)',(t-3,t-2,tid,corr))
            conn.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,17,?,?,3,?,1)',(t,t+2,pid,corr,device))
        def fence():
            nonlocal corr
            t=current[0]-4;corr+=1
            conn.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,2,0)',(t-1,t+5,tid,corr))
            conn.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,1,4294967295,17,3)',(pid,corr))
        cuda=NS(nvtx=NS(range=scope),_sleep=sleep,stream=lambda stream:nullcontext(),
            device_count=lambda:8 if mode=='native' else 1,current_device=lambda:rank if mode=='native' else 0,
            get_device_properties=lambda device:NS(pci_domain_id=0,pci_bus_id=runtime.get('cuda_bus',0x4c+rank),pci_device_id=0,uuid=members[rank]['uuid'],name=runtime['device'],major=runtime['capability'][0],minor=runtime['capability'][1]))
        capture=NS(samples=[],timing_mode='nvtx',warmup_steps=child['warmup_steps'])
        torch=NS(get_num_threads=lambda:cpu['torch'],set_num_threads=lambda n:None,distributed=dist,cuda=cuda,__version__=runtime['torch'],version=NS(cuda=runtime['cuda'],git_version=runtime['torch_commit']))
        cards = [f"GPU-{m['uuid']}, {runtime['device']}, {runtime['pci']}, 0000{m['pci_bus_id'].upper()}, {runtime['driver']}" for m in members]
        policy = ALLOCATION_POLICY['runtime']
        packages = policy['libraries'] | {'transformer-engine':runtime['te']} | runtime.get('library_changes',{})
        with patch.dict(sys.modules,modules),patch('regime_acquisition.os.getpid',return_value=rank+1), \
                patch('regime_acquisition.uuid4',return_value=NS(hex=members[rank]['process_token'])), \
                patch('regime_acquisition.threading.get_native_id',return_value=1), \
                patch.dict(os.environ,CUDA_DEVICE_MAX_CONNECTIONS='1',NVTE_ALLOW_NONDETERMINISTIC_ALGO='0',
                           OMP_NUM_THREADS=cpu['omp'], MKL_NUM_THREADS=cpu['mkl']), \
                patch('late_peer_native.raw_ns',lambda:current.pop(0)), \
                patch('late_peer_native.calibration_stream',return_value=nullcontext(NS(synchronize=fence))), \
                patch('os.sched_getaffinity',return_value=set(range(cpu['affinity_count']))), \
                patch('regime_acquisition.platform.python_version',return_value=policy['python']), \
                patch('regime_acquisition.sys.executable',policy['interpreter']), \
                patch('regime_acquisition.subprocess.check_output',return_value='\n'.join(cards)), \
                patch('regime_acquisition.version',side_effect=packages.__getitem__), \
                patch('regime_acquisition.dispatch_sites',return_value=(te,Pair)), \
                installed(plan_ref['path'],case,rank,capture,torch,child,replay=replay):
            for sample in child['samples']:
                assert training.train_step()==rank
                capture.samples.append(sample)


def receipts(tmp_path, pilot_steps=6, replay_runtime=None, *, all_runtime=None, replay_cpu=None, alternate_source=False, warmup=None, history_steps=None, workers=None):
    case=get_case(CASE).operand_window(pilot_steps); warmup=(1 if pilot_steps == 2 else 5) if warmup is None else warmup
    idx=dict(format=FORMAT,case=CASE,pilot_steps=pilot_steps,warmup_steps=warmup,steps=[warmup]); files={}
    h800=dict(device='NVIDIA H800',capability=[9,0],torch='2.11.0+cu130',cuda='13.0',torch_commit='70d99e998b4955e0049d13a98d77ae1b14db1f45',te='2.20.2',
              pci='0x232410DE',driver='570.124.06')
    def write(name,data):
        p=tmp_path/name;p.write_text(json.dumps(data));return file_ref(p)
    setting=dict(environment='0',modules=[True]*8,torch_deterministic=False)
    schedule=[dict(iteration=i,forward_count=4,backward_count=4,optimizer_count=1) for i in range(case.steps)]
    spec = protocol(case); shape = [spec.batch,2,spec.sequence//2,spec.heads,spec.channels]
    layout = dict(format='bshd',k=shape,v=shape,mask='causal',a2a_size=1,fp8=False,dropout=0.,deterministic=True,backend='flash2')
    audits = []; rows = []
    for r in range(8):
        records = {step:[dict(endpoint=ep,layout=layout,raw_sha256='a'*64) for phase in spec.rounds
                   for mb in range(case.microbatches) for ep in spec.expected(r,step,phase,mb)]
                   for step in history_steps or [warmup]}
        samples = [dict(s,context_exchanges=records.get(i,[]),collective_count=0) for i,s in enumerate(schedule)]
        a = write(f'audit{r}.json',dict(case=CASE,logical_rank=r,physical_rank=r,execution_completed=True,steps=samples,attention_setting=setting))
        audits.append(a)
        rows.append(dict(rank=r,report=a['path'],report_sha256=a['sha256'],attention_setting=setting,
                         steps=[dict(ordinal=i,context_sha256=seal(s['context_exchanges'])) for i,s in enumerate(samples)]))
    cfg=digest(case.configuration)
    cpu=dict(omp='1',mkl='1',torch=1,affinity_count=1)
    recorded, relocated = (tmp_path / k for k in ('released-checkout','native-checkout'))
    for orig, copy in zip(target_files(recorded), target_files(relocated)):
        orig.parent.mkdir(parents=True,exist_ok=True); copy.parent.mkdir(parents=True,exist_ok=True)
        orig.write_text('# '+orig.name); copy.write_bytes(orig.read_bytes())
    if alternate_source: (relocated/'megatron/training/training.py').write_text('alternate')
    def sources(root): return {str(p):digest(p) for p in target_files(root)}
    business=write('operands.json',dict(case=CASE,configuration_sha256=cfg,qualified_native_operands=True,
        pilot_steps=pilot_steps,attention_setting=setting,total_rank_steps=8*case.steps,
        execution_completed=True,torch=h800['torch'],context_source_sha256=sources(recorded),
        commands=[dict(case=CASE,command=['capture_target_native.py','--target-source',str(recorded)],training_arguments=training_arguments(case,None))], ranks=rows))
    q=write('qualification.json',dict(case=CASE,passed=True,execution_completed=True,native_business_sha256=business['sha256'],
        pilot_steps=pilot_steps,ranks=8,steps=case.steps,total_rank_steps=8*case.steps,attention_settings=[setting]*8,
        context_manifest=dict(case=CASE,pilot_steps=pilot_steps,native_business_sha256=business['sha256'],ranks=[
            dict(rank=m['rank'],audit_sha256=m['report_sha256'],steps=[s['context_sha256'] for s in m['steps']]) for m in rows])))
    release=dict(case=CASE,pilot_steps=pilot_steps,freeze_released=True,owner_exit_code=0,terminal=dict(phase='Succeeded'))
    native=write('record-release.json',dict(release,marker=case.native_marker,name='record-job',configuration_sha256=cfg,
            source_release_evidence=dict(name='record-job'), receipt_path=str(tmp_path/'record-release.json'),
            local_report=business['path'], verified_path=str(tmp_path/'verified.json')))
    verified=write('verified.json',dict(passed=True,pilot_steps=pilot_steps,business_sha256=business['sha256'],release_evidence=dict(name='record-job')))
    owner=write('cpu-release.json',dict(release,gpu=0,marker=case.operand_marker,name='cpu-job',qualification_sha256=q['sha256'],
        native_business_sha256=business['sha256'],native_submission=native['path'],native_business=business['path'],
        source_sha256={r['path']:r['sha256'] for r in (native,business,verified)}))
    idx['plan']=write('predeclared.json',dict(purpose='non-acceptance-regime-screen',case=CASE,steps=[warmup],native_run='native',rank_cpu=[cpu]*8,
        pilot_steps=pilot_steps,warmup_steps=warmup,configuration_sha256=cfg,rank_audit_sha256=[a['sha256'] for a in audits],
        native_release=native,native_verified=verified,qualification_release=owner,
        replay_runs=[f'replay{r}' for r in range(8)],excluded_sha256=[],excluded_runs=[],native_operands=business,qualification=q))
    for mode in ('native','replay'):
        runtime=h800 | (all_runtime or {}) | (replay_runtime or {} if mode=='replay' else {})
        refs=idx[mode]=[]
        for rank in range(8):
            worker = (workers/('native' if mode=='native' else f'replay{rank}')) if workers else tmp_path
            worker.mkdir(parents=True, exist_ok=True)
            p=worker/f'{mode}{rank}.sqlite';trace(p,rank,mode,step=warmup)
            # Start with sufficient kernel overlap to clear 95% after endpoint uncertainty.
            with fixture_db(p) as conn:
                conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=end+80 where (end-100) % 3000=520')
                conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=start-60 where (start-100) % 3000=500')
            if mode=='replay':
                with fixture_db(p) as conn:
                    conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=25180 where start=24100 and end=25050')
                    conn.execute("delete from NVTX_EVENTS where start>24000 and text like 'scaling_replay_io|%'")
                    conn.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=(select max(correlationId) from CUPTI_ACTIVITY_KIND_KERNEL)')
            child=dict(case=CASE,rank=rank,pilot_steps=pilot_steps,warmup_steps=warmup,torch=runtime['torch'],timing_mode='nvtx',execution_completed=True,arguments=training_arguments(case,None),
                resolved_configuration=expected_control(case),attention_setting=setting,
                samples=[dict(s,ordinal=i,measured=i>=warmup) for i,s in enumerate(schedule)])
            if mode=='replay':child.update(passed=True,recorded_steps=case.steps,qualification_sha256=q['sha256'],
                pipeline_receives=case.steps*case.pipeline_receives_per_step(rank),source_sha256={audits[rank]['path']:audits[rank]['sha256']})
            if mode=='native':child.update(target_source=str(relocated),source_sha256=sources(relocated))
            replay=(q['sha256'],business['sha256'],audits[rank]['sha256']) if mode=='replay' else None
            emit_clean_capture(p,case,idx['plan'],child,mode,replay,runtime, cpu | ((replay_cpu or {}) if mode=='replay' else {}))
            child_path=worker/f'{mode}{rank}.child.json'; child_path.write_text(json.dumps(child))
            if workers:
                from shutil import copyfile
                dest=tmp_path/'shared'/child['regime_screen']['binding']['run']/f'{mode}-rank{rank}'; dest.mkdir(parents=True)
                rep=p.with_suffix('.nsys-rep'); rep.write_bytes(b'modelled raw report '+p.name.encode())
                copyfile(rep,dest/'profile.nsys-rep'); copyfile(p,dest/'profile.sqlite'); copyfile(child_path,dest/'child.json')
                p=dest/'profile.sqlite'; child_path=dest/'child.json'
            path=p.with_suffix('.json'); refs.append(make_receipt(child_path,p,path));r=json.loads(path.read_bytes())
            files[mode,rank]=(path,r,refs[-1])
    return idx,files


def test_threshold_for_every_mode_rank_and_phase(tmp_path):
    index,files=receipts(tmp_path)
    report=screen(index, excluded_sha256=['different-profile']); assert report['basis']=='device-service candidate'
    assert all(len(m['cells'])==24 for m in report['modes'].values())
    # The same eight processes can also be exported into one native SQLite.
    import shutil
    shared=tmp_path/'native-shared.sqlite';shutil.copyfile(files['native',0][1]['sqlite'],shared)
    with fixture_db(shared) as c:
        tables=[name for name, in c.execute("select name from sqlite_master where type='table' and name!='StringIds'")]
        for rank in range(1,8):
            c.execute('attach database ? as other',(files['native',rank][1]['sqlite'],))
            for table in tables:c.execute(f'insert into {table} select * from other.{table}')
            c.commit();c.execute('detach database other')
    index['native']=[make_receipt(Path(files['native',rank][1]['producer']['path']),shared,tmp_path/f'shared{rank}.json') for rank in range(8)]
    assert screen(index)['modes']['native']['cells']==report['modes']['native']['cells']
    for malformed in ({}, {'sha256':' '+index['plan']['sha256']}, {'sha256':index['plan']['sha256']+' '}):
        with pytest.raises(ValueError,match='invalid acquisition plan digest'): screen(index | {'plan':malformed})
    for banned in (digest(shared),index['plan']['sha256']):
        with pytest.raises(ValueError,match='reused acceptance evidence'): screen(index,excluded_sha256=[banned])
    assert screen(index,excluded_sha256=[json.loads(Path(index['plan']['path']).read_bytes())['native_operands']['sha256']])['basis'] == 'device-service candidate'
    with pytest.raises(ValueError, match='invalid excluded_sha256'):
        screen(index, excluded_sha256=digest(shared))
    from regime_acquisition import declaration, load
    plan = load(index['plan']); case = get_case(CASE).operand_window(plan['pilot_steps'])
    path = tmp_path/'excluded-plan.json'
    for field in ('native_run','replay_runs'):
        for bad in (None, '', ' run', 'run '):
            changed = dict(plan)
            if bad is None: del changed[field]
            else: changed[field] = bad if field == 'native_run' else [bad,*changed[field][1:]]
            path.write_text(json.dumps(changed))
            with pytest.raises(ValueError,match='run|replay_runs'): screen(index | {'plan':file_ref(path)})
    for key, value, reason in [('excluded_runs',plan['native_run'],'invalid excluded_runs'),
            ('excluded_runs',[plan['native_run']],'wrong clean acquisition'),
            ('excluded_sha256',digest(shared),'invalid excluded_sha256'),
            ('excluded_sha256',[None],'invalid excluded_sha256')]:
        path.write_text(json.dumps(plan | {key:value}))
        with pytest.raises(ValueError, match=reason): declaration(file_ref(path), case)
    path.write_text(json.dumps(plan | {'excluded_runs':['other-run'], 'excluded_sha256':['other-profile']}))
    assert declaration(file_ref(path), case)['native_run'] == plan['native_run']
    # A restarted native job can reuse every PID and device. Its gathered token vector must still match.
    native_ref=index['native'][1]; r=load(native_ref); child=load(r['producer'])
    child['regime_screen']['binding']['members'][3]['process_token']='e'*32
    new=tmp_path/'restart.child.json';new.write_text(json.dumps(child));r['producer']=file_ref(new)
    changed=tmp_path/'restart.json';changed.write_text(json.dumps(r));index['native'][1]=file_ref(changed)
    with pytest.raises(ValueError,match='mixed native membership'):screen(index)
    index['native'][1]=native_ref
    path,r,ref=files['replay',7]
    def end(value):
        with fixture_db(r['sqlite']) as conn:
            conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=(select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)', (value*SCALE,24100*SCALE))
        r['sqlite_sha256']=digest(r['sqlite'])
        p=Path(r['calibration']['path']);c=json.loads(p.read_bytes());c['sqlite_sha256']=r['sqlite_sha256'];p.write_text(json.dumps(c));r['calibration']['sha256']=digest(p)
    end(25050)
    def update():
        path.write_text(json.dumps(r));ref['sha256']=digest(path)
        return screen(index)
    def flags(report):
        return [(k,c['rank'],c['phase'],c['threshold']) for k,m in report['modes'].items() for c in m['cells'] if c['threshold']!='at-or-above']
    out=update();assert flags(out)==[('replay',7,'optimizer','straddles')] and out['basis']=='local-readiness'
    end(24900);assert flags(update())==[('replay',7,'optimizer','below')]
    with fixture_db(r['sqlite']) as conn:
        conn.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=4 where start=?',(24100*SCALE,))
    end(24900)
    with pytest.raises(ValueError,match='device/context differ'): update()
    r['case']=CASE.removesuffix('_det')
    with pytest.raises(ValueError,match='foreign screen receipt'): update()


def test_cuts_shrink_and_expand_on_both_coordinates():
    from extract_regime_screen import cells, OPS
    exact=clipped([0,1000], [[0,950]], [], 0,0)
    assert all(c['threshold']=='at-or-above' for c in cells([dict(rank=0,phase=v,**exact) for v in OPS.values()],[0]))
    r=clipped([100,200],[[70,152],[154,180],[170,215]],[[140,160]],1,2)
    assert (r['numerator_ns'],r['denominator_ns'])==(80,80)
    assert 0<r['ratio_bounds'][0]<1==r['ratio_bounds'][1]


def test_pp_transfer_and_communication_kernel_identity(tmp_path):
    path=tmp_path/'native.sqlite';trace(path,0,'native');tid=(1<<24)+1
    with fixture_db(path) as c:
        def read():return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'native')
        expected=read();assert len(expected)==9
        c.execute("insert into StringIds values(87,'ncclDevKernel_SendRecv')")
        label='cmd_trace|op=_communicate|state=warmup|rank=0|stage=0|batch=None|iter=5|cmd_uid=cmd-123456abcdef|phase=comm'
        c.execute('insert into NVTX_EVENTS values(1300,1700,?,?)',(tid,label))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(1310,1312,?,9999,1,0)',(tid,))
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(1330,1400,22,?,9999,87)',(1<<24,))
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set shortName=87 where correlationId in (select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start%3000=122)')
        assert read()==expected
        c.execute('update NVTX_EVENTS set start=1000 where text=?',(label,))
        with pytest.raises(ValueError,match='crosses'):read()
        c.execute('update NVTX_EVENTS set start=1300 where text=?',(label,));c.execute('insert into NVTX_EVENTS values(1800,1810,?,?)',(tid,label))
        with pytest.raises(ValueError,match='Conflicting'):read()
        c.execute('delete from NVTX_EVENTS where start=1800');c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set shortName=87')
        with pytest.raises(ValueError,match='NCCL kernel'):read()


def test_autograd_restore_cut_requires_unique_parent(tmp_path):
    path=tmp_path/'worker.sqlite';trace(path,0,'replay',qualified=True);tid=(1<<24)+1; a=12100
    with fixture_db(path) as c:
        def read():return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'replay',inventory=toy_inventory())
        expected=read();parent=c.execute("select text from NVTX_EVENTS where start=? and text not like '%phase%'",(a,)).fetchone()[0]
        c.execute('update NVTX_EVENTS set globalTid=? where start=? and text like ?', (tid+1,a+200,'scaling_replay_io|%'))
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=? where start=?',(tid+1,a+226))
        for text in (parent+'|autograd_node=TEBackward',parent+'|phase=compute|autograd_node=TEBackward'):
            c.execute('insert into NVTX_EVENTS values(?,?,?,?)',(a+190,a+310,tid+1,text))
        assert read()==expected
        c.execute("update NVTX_EVENTS set text=replace(text,'backward_step4','foreign') where globalTid=?",(tid+1,))
        with pytest.raises(ValueError,match='autograd provenance'):read()


@pytest.mark.parametrize('fault',['all native','foreign operands','zero hash','missing workload','acceptance','window'])
def test_screen_rejects_unbound_acquisitions(tmp_path,fault):
    from regime_acquisition import load
    idx,files=receipts(tmp_path);p,r,ref=files['replay',0]
    if fault=='all native':
        # Keep replay declarations and clocks, but make the underlying execution native.
        with fixture_db(r['sqlite']) as c:c.execute("delete from NVTX_EVENTS where text like 'scaling_replay_io|%'")
        r['sqlite_sha256']=digest(r['sqlite']);cal=load(r['calibration']);cal['sqlite_sha256']=r['sqlite_sha256']
        cp=Path(r['calibration']['path']);cp.write_text(json.dumps(cal));r['calibration']=file_ref(cp)
    elif fault=='zero hash':r['workload_sha256']='0'*64
    elif fault=='foreign operands':r['workload_sha256']=files['replay',1][1]['workload_sha256']
    elif fault=='missing workload':Path(load(idx['plan'])['qualification']['path']).unlink()
    elif fault=='acceptance':
        child=load(r['producer']);child.pop('regime_screen');cp=Path(r['producer']['path']);cp.write_text(json.dumps(child));r['producer']=file_ref(cp)
    else:idx['steps']=[6]
    p.write_text(json.dumps(r));ref['sha256']=digest(p)
    with pytest.raises((KeyError,ValueError)):screen(idx)


@pytest.mark.parametrize('pilot', [2, None])
def test_clean_history_round_trip_and_formal_separation(tmp_path, pilot):
    from regime_acquisition import load
    from context_budget_protocol import validate_replay_mode
    from target_dense_timing_matrix import ordinary_capture
    idx, files = receipts(tmp_path,pilot)
    case=get_case(CASE).operand_window(pilot); result=screen(idx)
    assert result['basis']==('exploratory (non-decision window)' if pilot==2 else 'device-service candidate')
    assert result['pilot_steps']==pilot and all(m['candidate'] is (pilot is None) for m in result['modes'].values())
    assert result['warmup_steps']==idx['steps'][0] and len(files)==16
    validate_replay_mode(case,'nvtx',idx['warmup_steps'],False,screen_plan=idx['plan']['path'])
    with pytest.raises(ValueError,match='predeclared NVTX window'):
        validate_replay_mode(case,'nvtx',0,False,screen_plan=idx['plan']['path'])
    for _,r,_ in files.values():
        child=load(r['producer']); argv=child['arguments']
        assert argv[argv.index('--train-iters')+1]==str(case.steps) and len(child['samples'])==case.steps
        for artifact in (child,r,result):
            with pytest.raises(ValueError,match='regime screen'): ordinary_capture(artifact)


def test_real_pilot2_released_inventory():
    from context_operands import admit, require_release
    from regime_acquisition import workload, load, recorded_case, check_target_sources, PURPOSE
    from target_timing_cases import TASK
    case=get_case(CASE).operand_window(2)
    archive=H.parents[3]/'trace-fidelity-cp2-consolidation/task_memory'/TASK.name
    e=case.evidence(archive)
    if not e['qualification'].is_file(): pytest.skip('released pilot2 mirror unavailable')
    refs={key:file_ref(e[name]) for key,name in [('native_operands','native_business'),('native_release','native_submission'),
          ('native_verified','native_verified'),('qualification','qualification'),('qualification_release','qualification_submission')]}
    assert refs['qualification']['sha256']=='d50e525406b380a484ccf8dae5d8662663db88722fe4e414cbaf1dd0d3d5bc4e'
    assert refs['native_operands']['sha256']=='0124e8c4c00d31067610628c0e678aa4af4a77218cd47e083a182c4497788c71'
    q=load(refs['qualification']); b=load(refs['native_operands']); audits=[m['report_sha256'] for m in b['ranks']]
    p=dict(refs,case=CASE,purpose=PURPOSE,pilot_steps=2,warmup_steps=1,steps=[1],native_run='new-native',
           replay_runs=[f'new-singleton-{r}' for r in range(8)],configuration_sha256=digest(case.configuration),rank_audit_sha256=audits)
    assert [workload(p,case,r) for r in range(8)]==audits
    target = Path(load(refs['native_release'])['target_source'])
    check_target_sources(dict(target_source=str(target),source_sha256={str(f):digest(f) for f in target_files(target)}),b)
    # Exercise the unchanged wire admission against the original immutable path in the sibling worktree.
    assert admit(recorded_case(case,b),b,q,refs['native_operands']['sha256'],0)[0]==q['context_manifest']
    with pytest.raises(ValueError): require_release(get_case(CASE),load(refs['qualification_release']),refs['qualification']['sha256'],0)
    with pytest.raises(ValueError): workload(p,get_case(CASE),0)


@pytest.mark.parametrize('fault', ['warmup','ordinal','pilot','history','default','failed qualification','failed release','failed native','reused id'])
def test_pilot_refuses_foreign_history_or_release(tmp_path,fault):
    from regime_acquisition import load,workload,check_binding
    idx,files=receipts(tmp_path,2); p=load(idx['plan']);case=get_case(CASE).operand_window(2)
    child=load(files['native',0][1]['producer']); binding=child['regime_screen']['binding']
    if fault=='warmup': child['warmup_steps']=0
    elif fault=='ordinal': child['samples'][1]['ordinal']=0
    elif fault=='pilot': p['pilot_steps']=6
    elif fault=='history': child['arguments']=training_arguments(get_case(CASE),None)
    elif fault=='reused id': p['native_run']='record-job'
    else:
        key,field,value={'default':('native_operands','case',CASE.removesuffix('_det')),
            'failed qualification':('qualification','passed',False),'failed release':('qualification_release','freeze_released',False),
            'failed native':('native_release','owner_exit_code',1)}[fault]
        def mutate(key,field,value):
            obj=load(p[key]);obj[field]=value; f=Path(p[key]['path']);f.write_text(json.dumps(obj));p[key]=file_ref(f)
        mutate(key,field,value)
        if key=='qualification': mutate('qualification_release','qualification_sha256',p[key]['sha256'])
    with pytest.raises(ValueError): check_binding(binding,idx['plan'],p,case,'native',0,child)


def test_post_optimizer_bookkeeping_only_in_native_screen(tmp_path):
    db=tmp_path/'bookkeeping.sqlite'; trace(db,0,'native'); tid=(1<<24)+1
    label='cmd_trace|rank=0|stage=0|iter=5|op=all_reduce|cmd_uid=cmd-123456789abc|phase=comm|state=cooldown|batch=None'
    with fixture_db(db) as c:
        def read(mode='native'): return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),mode)
        expected=read(); assert len(expected)==9
        c.execute('insert into StringIds values(10,\'ncclDevKernel_AllReduce_Sum\')')
        c.execute('insert into NVTX_EVENTS values(26000,26500,?,?)',(tid,label))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(26020,26022,?,9999,1,0)',(tid,))
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(26040,26400,17,?,9999,10)',(1<<24,))
        assert read()==expected
        with pytest.raises(ValueError,match='collective lacks'):read('replay')
        for update in ["start=25000",'globalTid=globalTid+1',"text=replace(text,'rank=0','rank=1')",
                       "text=replace(text,'stage=0','stage=1')","text=replace(text,'iter=5','iter=3')",
                       "text=replace(text,'cmd-123456789abc','optimizer_step8')"]:
            c.execute('savepoint fault');c.execute('update NVTX_EVENTS set '+update+' where text=?',(label,))
            with pytest.raises(ValueError):read()
            c.execute('rollback to fault');c.execute('release fault')
        c.execute('insert into NVTX_EVENTS values(27000,27100,?,?)',(tid,label))
        with pytest.raises(ValueError,match='Conflicting'):read()


@pytest.mark.parametrize('foreign', [dict(torch='2.10.0+cu128'),dict(torch_commit='a'*40),dict(cuda='12.8'),dict(te='2.19'),
                                      dict(device='NVIDIA A100-SXM4-80GB',capability=[8,0],torch='2.10.0+cu128')])
def test_gpu_and_build_mismatch_precedes_cells(tmp_path,monkeypatch,foreign):
    from unittest.mock import patch
    # Simulate a foreign collector producing self-consistent, hash-bound SQL/receipts.
    with patch('regime_acquisition.check_binding'):
        idx,_=receipts(tmp_path,2,foreign)
    monkeypatch.setattr('extract_regime_screen.cells',lambda *_:pytest.fail('threshold evaluated before runtime match'))
    with pytest.raises(ValueError,match='GPU or runtime|GPU class or runtime'):screen(idx)


@pytest.mark.parametrize('change', ["name='NVIDIA A100'",'computeMajor=8',"uuid='different-H800'"])
def test_executing_device_must_match_export(tmp_path,change):
    idx,files=receipts(tmp_path,2); _,r,_=files['replay',7]; sql=Path(r['sqlite'])
    with fixture_db(sql) as c:c.execute('update TARGET_INFO_GPU set '+change)
    idx['replay'][7]=make_receipt(Path(r['producer']['path']),sql,tmp_path/'other.json')
    with pytest.raises(ValueError,match='SQLite inventory'):screen(idx)


@pytest.mark.parametrize('rank', [0,7])
def test_pp_sample_count_sequence_only_in_native_gap(tmp_path, rank):
    path = tmp_path/'sample-count.sqlite'; trace(path,rank,'native'); pid=(rank+1)<<24; tid=pid+1
    with fixture_db(path) as c:
        def read(mode='native'):
            return extract_rank(c,get_case(CASE),rank,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),mode)
        expected = read(); assert len(expected)==9
        def add(op,t,corr):
            label = f'cmd_trace|rank={rank}|stage={rank//2}|iter=5|op={op}|cmd_uid=cmd-{corr:012x}|phase=comm|state=cooldown|batch=None'
            c.execute('insert into NVTX_EVENTS values(?,?,?,?)',(t,t+240,tid,label))
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0)',(t+10,t+12,tid,corr))
            c.execute('insert into StringIds values(?,?)',(corr,'ncclDevKernel_'+op))
            c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,17,?,?,?)',(t+30,t+180,pid,corr,corr))
            return label
        if rank==7: add('all_reduce',22600,9998)
        label=add('broadcast',23000,9999)
        assert read()==expected
        with pytest.raises(ValueError,match='collective lacks'):read('replay')
        from analyze_nsys_launches import analyze
        with pytest.raises(ValueError,match='collective lacks'):
            analyze(c,'dense_native_sample',budget=dict(rank=rank,degree=2,observed_phases=True))
        if rank==0:
            c.execute('savepoint wrongstage'); add('all_reduce',22600,9998)
            with pytest.raises(ValueError,match='sample-count sequence'):read()
            c.execute('rollback to wrongstage'); c.execute('release wrongstage')
        for change in ['end=24300','start=21900','globalTid=globalTid+1',
                       f"text=replace(text,'rank={rank}','rank=3')", f"text=replace(text,'stage={rank//2}','stage=1')",
                       "text=replace(text,'iter=5','iter=6')", "text=replace(text,'00000000270f','00000000270e')" if rank==7
                       else "text=replace(text,'cmd-00000000270f','optimizer_step8')", "text=replace(text,'phase=comm','phase=compute')"]:
            c.execute('savepoint fault'); c.execute('update NVTX_EVENTS set '+change+' where text=?',(label,))
            with pytest.raises(ValueError): read()
            c.execute('rollback to fault'); c.execute('release fault')
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set shortName=0 where correlationId=9999')
        with pytest.raises(ValueError,match='not NCCL'): read()


@pytest.mark.parametrize('changes,reason', [
    ({'all_runtime':dict(torch='2.10.0+cu128',cuda='12.8',te='2.19.0')}, 'GPU or runtime'),
    ({'all_runtime':dict(device='NVIDIA H800 PCIe',pci='0x232210DE')}, 'GPU or runtime'),
    ({'all_runtime':dict(pci='0x232210DE')}, 'GPU or runtime'),
    ({'all_runtime':dict(driver='570.124.08')}, 'GPU or runtime'),
    ({'all_runtime':dict(library_changes={'triton':'3.5.0'})}, 'GPU or runtime'),
    ({'alternate_source':True}, 'target sources'),
    ({'replay_cpu':dict(omp='8',mkl='8')}, 'per-rank host settings'),
    ({'replay_cpu':dict(torch=8)}, 'per-rank host settings'),
    ({'replay_cpu':dict(affinity_count=8)}, 'per-rank host settings')])
def test_wrong_acquisition_refused_by_writer_and_screen(tmp_path,monkeypatch,changes,reason):
    from unittest.mock import patch
    # Model receipts from an unchecked writer. Independently rerun the public writer and reader.
    with patch('regime_acquisition.check_binding'):
        idx,files=receipts(tmp_path,2,**changes)
    mode='replay' if 'replay_cpu' in changes else 'native'
    r=files[mode,0][1]
    with pytest.raises(ValueError,match=reason):
        make_receipt(Path(r['producer']['path']),Path(r['sqlite']),tmp_path/'refused.json')
    monkeypatch.setattr('extract_regime_screen.cells', lambda *_: pytest.fail('evaluated a cell'))
    with pytest.raises(ValueError,match=reason+'|unmatched native/replay workload or environment'):screen(idx)


def test_physical_gpu_remapping_and_identity_conflicts(tmp_path):
    from regime_acquisition import load, check_binding, parse_bus_location, normalize_bus_location
    from extract_regime_screen import verify_executing_gpu
    idx, files = receipts(tmp_path,2)
    _, r, _ = files['native',0]; child = load(r['producer']); binding = child['regime_screen']['binding']
    member = binding['members'][0]; plan = load(idx['plan']); case = get_case(CASE).operand_window(2)
    assert parse_bus_location('00000000:4C:00.0') == (0,0x4c,0,0)
    assert binding['board']['pci_bus_id'] == member['pci_bus_id'] == normalize_bus_location('0000:4C:00.0')
    for invalid in ('00010000:4c:00.0','0000:4c:20.0','0000:4c:00.8','4c:00.0',None):
        with pytest.raises(ValueError,match='PCI bus location'): parse_bus_location(invalid)
    with fixture_db(r['sqlite']) as c:
        assert c.execute('select id from TARGET_INFO_GPU').fetchone() == (2,)
        # Ordinal 0 points at a different, otherwise identical H800.
        c.execute('insert into TARGET_INFO_GPU values(0,?,?,?,?,?)',
                  (r['runtime']['device'],9,0,binding['members'][1]['uuid'],'0000:4d:00.0'))
        verify_executing_gpu(c,0,binding,0)
        for change in ("uuid=upper((select uuid from TARGET_INFO_GPU where id=0))",
                       "busLocation='00000000:4D:00.0'", "busLocation='0000:fe:00.0'",
                       "uuid='11111111-2222-3333-4444-555555555555'", "busLocation='0:4c:0.0'"):
            c.execute('savepoint fault'); c.execute('update TARGET_INFO_GPU set '+change+' where id=2')
            with pytest.raises(ValueError,match='SQLite inventory'): verify_executing_gpu(c,0,binding,0)
            c.execute('rollback to fault'); c.execute('release fault')
        with pytest.raises(ValueError,match='CUDA device'): verify_executing_gpu(c,2,binding,0)
    for key, value in (('cuda_device',2), ('pci_bus_id','0000:de:00.0')):
        prior = member[key]; member[key] = value
        with pytest.raises(ValueError,match='inconsistent executing CUDA device'):
            check_binding(binding,idx['plan'],plan,case,'native',0,child)
        member[key] = prior


def test_cuda_properties_must_agree_with_driver_pci_location(tmp_path):
    with pytest.raises(ValueError,match='CUDA device PCI location differs'):
        receipts(tmp_path,2,all_runtime=dict(cuda_bus=0x4f))


@pytest.mark.parametrize('part', CP_PARTS)
def test_one_missing_exchange_range_refuses_even_when_other_restores_survive(tmp_path, part):
    idx, files = receipts(tmp_path)
    assert screen(idx)['basis'] == 'device-service candidate'
    _, r, _ = files['replay',7]; sql = Path(r['sqlite'])
    with fixture_db(sql) as c:
        label = cp_label(7,5,'forward',0,0,0,part)
        assert c.execute('delete from NVTX_EVENTS where text=?',(label,)).rowcount == 1
        assert c.execute("select count(*) from NVTX_EVENTS where text like '%|part=restore'").fetchone()[0] > 1
    idx['replay'][7] = make_receipt(Path(r['producer']['path']),sql,tmp_path/'incomplete.json')
    with pytest.raises(ValueError,match='missing, duplicate or foreign qualified restore range'): screen(idx)


def test_clean_dispatch_must_be_observed_and_match_qualified_operands(tmp_path):
    from regime_acquisition import load
    root = tmp_path/'foreign'; root.mkdir()
    with pytest.raises(ValueError, match='observed TE dispatch'):
        receipts(root,2,replay_runtime=dict(use_flash3=True))
    idx, files = receipts(tmp_path,2); _, r, _ = files['native',0]
    child = load(r['producer']); obs = child['regime_screen']['dispatch_samples']['1']
    assert obs['dispatch'] == r['dispatch'] and obs['calls'] == {'forward':32, 'backward':64}
    # A different native backend remains inadmissible even with internally consistent receipts.
    for layouts in (obs['dispatch'], child['regime_screen']['binding']['dispatch'], r['dispatch']):
        layouts['forward']['backend'] = 'flash3'
    other = tmp_path/'foreign-child.json'; other.write_text(json.dumps(child)); r['producer'] = file_ref(other)
    with pytest.raises(ValueError,match='resolved TE dispatch'): make_receipt(other,Path(r['sqlite']),tmp_path/'refused.json')
    receipt = tmp_path/'foreign-receipt.json'; receipt.write_text(json.dumps(r)); idx['native'][0] = file_ref(receipt)
    with pytest.raises(ValueError,match='resolved TE dispatch'): screen(idx)


def test_full_history_cold_window_cannot_select_basis(tmp_path):
    from regime_acquisition import load
    histories = []
    for warmup in (0,5):
        root = tmp_path/str(warmup); root.mkdir()
        idx, _ = receipts(root,None,warmup=warmup,history_steps=range(15)); report = screen(idx)
        histories.append(load(idx['plan'])['rank_audit_sha256'])
        assert report['steps'] == [warmup]
        assert all(c['threshold']=='at-or-above' for m in report['modes'].values() for c in m['cells'])
        assert all(m['candidate'] is (warmup==5) for m in report['modes'].values())
        assert report['basis'] == ('device-service candidate' if warmup else 'exploratory (non-decision window)')
    assert histories[0] == histories[1]


def test_only_provably_outside_orphan_leaves_result_unchanged(tmp_path):
    idx, files = receipts(tmp_path,None); _, r, _ = files['native',0]; sql = Path(r['sqlite'])
    expected = screen(idx)['modes']['native']['cells']
    child = Path(r['producer']['path'])
    def read(name):
        idx['native'][0] = make_receipt(child,sql,tmp_path/(name+'.json'))
        return screen(idx)['modes']['native']['cells']
    with fixture_db(sql) as c:
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,2,?,8100,0,0,1)',
                  (40000*SCALE,40100*SCALE,1<<24))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1,0)',(39990*SCALE,39991*SCALE,(1<<24)+1,8100))
    assert read('correlated') == expected
    with fixture_db(sql) as c: c.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=8100')
    assert read('after') == expected
    for device,ctx in [(1,1),(0,2),(None,None)]:
        with fixture_db(sql) as c:
            c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=?,contextId=? where correlationId=8100',(device,ctx))
        with pytest.raises(ValueError,match='without launch provenance'): read(f'foreign-{device}-{ctx}')
    with fixture_db(sql) as c: c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=0,contextId=1 where correlationId=8100')
    for name,start,end in [('crossing',31999*SCALE,40100*SCALE), ('inside',100*SCALE,150*SCALE), ('unknown',None,40100*SCALE)]:
        with fixture_db(sql) as c: c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=?,end=? where correlationId=8100',(start,end))
        with pytest.raises(ValueError,match='without launch provenance'): read(name)

    # Translate the trace so a real, positive timestamp fits before the first guard.
    with fixture_db(sql) as c:
        for table in ('NVTX_EVENTS','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'):
            c.execute(f'update {table} set start=start+10000000,end=end+10000000')
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set start=100,end=200 where correlationId=8100')
    assert read('early-same-device') == expected
    for dev,ctx in ((1,1),(0,2),(None,None)):
        with fixture_db(sql) as c:
            c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set deviceId=?,contextId=? where correlationId=8100',(dev,ctx))
        with pytest.raises(ValueError,match='without launch provenance'): read(f'early-foreign-{dev}-{ctx}')


def test_live_validation_delay_is_removed_from_parent_but_real_transport_and_wait_remain(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace as NS
    import context_operand_runtime as wire
    from context_operands import block_name

    # This CPU clock supplies its parent records below; no live capture hooks run.
    monkeypatch.setattr(wire, 'load_module', lambda *_: None)
    case = get_case(CASE); rank = 0; step = 5
    cp = wire.ContextOperands(case,tmp_path,'timed',device='cpu'); spec = cp.spec
    shape = [spec.batch,2,spec.sequence//2,spec.heads,spec.channels]
    frame = dict(ctx=NS(),qkv_format='bshd',k_shape=shape,v_shape=shape,attn_mask_type='causal',cp_size_a2a=1,
                 fp8=False,dropout_p=0.,deterministic=True,use_fused_attention=False,use_flash_attn_4=False,
                 use_flash_attn_3=False,i=0)
    layout, _ = spec.layout_and_round('forward',frame)
    rows = [dict(endpoint=ep,layout=layout,raw_sha256='a'*64) for phase in spec.rounds
            for mb in range(case.microbatches) for ep in spec.expected(rank,step,phase,mb)]
    cp.reference = dict(steps=[{}]*step+[dict(context_exchanges=rows)])
    cp.manifest = dict(ranks=[dict(steps=[None]*step+[seal(rows)])]); cp.clean_screen = True
    group = object(); dist = wire.torch.distributed
    monkeypatch.setattr(dist,'get_rank',lambda: rank)
    monkeypatch.setattr(dist,'get_backend',lambda g: 'fake')
    monkeypatch.setattr(dist,'get_process_group_ranks',lambda g: spec.members(rank))
    def preload(wanted):
        cp.blocks.update({(block_name(r['endpoint']),'irecv'): NS(record_stream=lambda _:None) for r in wanted})
        cp.preloaded = 'preloaded'
    monkeypatch.setattr(cp,'preload',preload)
    static = []; check = spec.check_layout
    def check_static(*args):
        static.append(cp.active); return check(*args)
    monkeypatch.setattr(spec,'check_layout',check_static)

    from context_operands import need
    def run(delay):
        monkeypatch.setattr(wire,'need',need)
        cp.ordinal = step; cp.active = False; static.clear(); cp.begin(group)
        assert static == [False]*len(rows)
        now = 100; parent_start = now; scopes = []; active = []; calls = {}; static.clear()
        def work(name, cost):
            nonlocal now
            calls[name] = now; now += cost; return True
        @contextmanager
        def region(label):
            active.append(label); start = now; yield; scopes.append((start,now,active.pop()))
        def live_check(*args):
            assert active, 'live replay validation outside a cut'
            need(*args)
        monkeypatch.setattr(wire,'need',live_check)
        monkeypatch.setattr(wire.torch.cuda.nvtx,'range',region)
        stream = NS(record_event=lambda: 'copied',wait_event=lambda event: work(event,15 if event=='copied' else 0))
        monkeypatch.setattr(wire.torch.cuda,'current_stream',lambda _:stream)
        class Inventory(dict):
            def pop(self, key):
                if key[1] == 'irecv': work('retire',2+delay)
                return super().pop(key)
        cp.native = Inventory(cp.native); cp.expected = cp.prepared['forward',0]; cp.microbatch = 0
        def records(endpoints,primitive,observe):
            work('validate',1+delay); observe('forward',frame)
            return [(None,row['endpoint'].copy()) for row in rows[:2]]
        cp.parent = NS(records=records)
        dest = NS(is_cuda=True,device='cuda',copy_=lambda _:work('copy',6))
        def post():
            work('post',20)
            return [NS(wait=lambda:work('consumer',30)),NS(wait=lambda:work('surplus',5))]
        work('compute',10)
        handle, = cp.exchange(post,[(None,dest,None)]*2,'batch_isend_irecv'); assert handle.wait()
        work('finish',10)
        assert not static  # No audit/layout verification inside the parent.
        assert [label for _,_,label in scopes] == [cp_label(rank,step,'forward',0,0,0,p) for p in CP_PARTS]
        assert [(a,b) for a,b,_ in scopes] == [(calls['validate'],calls['post']),
                (calls['copy'],calls['consumer']), (calls['retire'],calls['finish'])]

        clipped_parent = clipped([parent_start,now], [[parent_start,now]], [(a,b) for a,b,_ in scopes],0,0)
        assert clipped_parent['denominator_ns'] == clipped_parent['numerator_ns'] == 10+20+30+15+10
        return now-parent_start, sum(b-a for a,b,_ in scopes)

    fast, slow = run(0), run(123)
    assert slow[0]-fast[0] == slow[1]-fast[1] == 246


def test_exchange_order_and_launch_proof_before_classification(tmp_path):
    idx, files = receipts(tmp_path); _, r, _ = files['replay',7]; sql=Path(r['sqlite']); child=Path(r['producer']['path'])
    v,s,t = (cp_label(7,5,'forward',0,0,0,k) for k in CP_PARTS)
    def read(name):
        idx['replay'][7] = make_receipt(child,sql,tmp_path/(name+'.json'))
        return screen(idx)
    with fixture_db(sql) as c:
        a=100*SCALE; tid=(8<<24)+1
        def span(label): return c.execute('select start,end from NVTX_EVENTS where text=?',(label,)).fetchone()
        vs,ve=span(v); rs,re=span(s); ts,te=span(t)
        # R9-F003: with an actual hole in compute only the misclassified copy could clear 95%.
        for at,field,stamp in [(a,'end',a+360*SCALE),(a+5*SCALE,'start',a+720*SCALE)]:
            c.execute(f'update CUPTI_ACTIVITY_KIND_KERNEL set {field}=? where correlationId=(select correlationId '
                      'from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)',(stamp,at))
        assert c.execute('update CUPTI_ACTIVITY_KIND_MEMCPY set start=?,end=? where correlationId=(select correlationId '
                  'from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)',(a+350*SCALE,a+740*SCALE,rs+1)).rowcount == 1
    baseline=read('qualified'); cell=next(c for c in baseline['modes']['replay']['cells'] if c['rank']==7 and c['phase']=='forward')
    assert cell['threshold']=='below' and baseline['basis']=='local-readiness'
    # Retiring this Work after later exchanges in the same parent is legal.
    with fixture_db(sql) as c: c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(a+950*SCALE,a+951*SCALE,t))
    assert read('deferred')['basis']=='local-readiness'
    for fault,reason in [('after-retire','exchange order'),('overlap','overlapping replay'),('touch','exchange order'),
                         ('validate-launch','CUDA API'),('retire-launch','CUDA API'),('empty-restore','restore requires')]:
        with fixture_db(sql) as c:
            for label,start,end in [(v,vs,ve),(s,rs,re),(t,ts,te)]:
                c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(start,end,label))
            for table in ('RUNTIME','MEMCPY'): c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=99100')
            if fault=='after-retire': c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(a+830*SCALE,a+830*SCALE+re-rs,s))
            if fault in ('overlap','touch'): c.execute('update NVTX_EVENTS set end=? where text=?',(rs+(fault=='overlap'),v))
            if fault in ('validate-launch','retire-launch'):
                stamp=vs if fault=='validate-launch' else ts
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,99100,1,0)',(stamp,stamp+1,tid))
                c.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,2,?,99100,16)',(stamp+1,stamp+2,tid & ~0xffffff))
            if fault=='empty-restore': c.execute('update NVTX_EVENTS set start=? where text=?',(re-1,s))
        with pytest.raises(ValueError,match=reason): read(fault)


def test_replay_restore_cannot_move_onto_unrelated_memset(tmp_path):
    idx, files = receipts(tmp_path); _, receipt, _ = files['replay',7]
    sql, child = Path(receipt['sqlite']), Path(receipt['producer']['path'])
    a, pid = 100*SCALE, 8<<24
    restore, retire = [cp_label(7,5,'forward',0,7,0,k) for k in ('restore','retire')]
    def read(name):
        idx['replay'][7] = make_receipt(child,sql,tmp_path/(name+'.json'))
        return screen(idx)
    with fixture_db(sql) as c:
        for api, field, stamp in [(a,'end',a+360*SCALE),(a+5*SCALE,'start',a+720*SCALE)]:
            c.execute(f'update CUPTI_ACTIVITY_KIND_KERNEL set {field}=? where correlationId=('
                      'select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)',(stamp,api))
        c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(a+900*SCALE,a+901*SCALE,retire))
        c.execute("insert into StringIds values(78,'cudaMemsetAsync')")
        c.execute('create table CUPTI_ACTIVITY_KIND_MEMSET(start,end,streamId,globalPid,correlationId,contextId,deviceId)')
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,99990,78,0)',(a+470*SCALE,a+470*SCALE+1,pid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_MEMSET values(?,?,2,?,99990,1,7)',(a+470*SCALE+1,a+470*SCALE+30,pid))
    correct = read('deferred'); cell = next(c for c in correct['modes']['replay']['cells'] if (c['rank'],c['phase'])==(7,'forward'))
    assert (cell['numerator_ns'],cell['denominator_ns'],cell['threshold'],correct['basis']) == (105716,117236,'below','local-readiness')
    with fixture_db(sql) as c:
        c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(a+361*SCALE,a+719*SCALE,restore))
    with pytest.raises(ValueError,match='restore'): read('memset')


@pytest.mark.parametrize('fault',['failed','kernel API','wrong bytes','unknown bytes','other launch','foreign thread','duplicate copy'])
def test_restore_proves_success_type_issuer_and_unique_payload(tmp_path,fault):
    path=tmp_path/'replay'; trace(path,0,'replay',qualified=True); tid=(1<<24)+1
    with fixture_db(path) as c:
        corr, = c.execute('select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=455').fetchone()
        if fault=='failed': c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=1 where correlationId=?',(corr,))
        if fault=='kernel API': c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=1 where correlationId=?',(corr,))
        if fault in ('wrong bytes','unknown bytes'):
            c.execute('update CUPTI_ACTIVITY_KIND_MEMCPY set bytes=? where correlationId=?',(None if fault=='unknown bytes' else PAYLOAD+2,corr))
        if fault=='foreign thread': c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=? where correlationId=?',(tid+1,corr))
        if fault=='other launch': c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(454,455,?,99990,1,0)',(tid,))
        if fault=='duplicate copy':
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(457,458,?,99990,4,0)',(tid,))
            c.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(457,458,2,?,99990,?)',(1<<24,PAYLOAD))
        with pytest.raises(ValueError,match='restore|payload'):
            extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'replay',inventory=toy_inventory())


@pytest.mark.parametrize('mode',['native','replay'])
def test_observer_checks_its_own_host_submissions_and_half_open_boundaries(tmp_path,mode):
    path=tmp_path/mode; trace(path,0,mode,qualified=True); tid=(1<<24)+1
    with fixture_db(path) as c:
        def read(): return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),mode,inventory=toy_inventory())
        c.execute('update NVTX_EVENTS set start=448 where text=?',(f'{OBSERVER}|rank=0|step=5|index=0',))
        baseline=read()
        c.execute("insert into StringIds values(77,'cuLaunchKernel'),(78,'cudaMemsetAsync')")
        c.execute('create table CUPTI_ACTIVITY_KIND_DRIVER as select * from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
        c.execute('create table CUPTI_ACTIVITY_KIND_MEMSET(start,end,streamId,globalPid,correlationId)')
        c.execute('insert into CUPTI_ACTIVITY_KIND_MEMSET values(490,520,51,?,99992)',(1<<24,))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(449,450,?,99992,78,0)',(tid+5,))
        assert read()==baseline
        for table, name in [('DRIVER',77),('RUNTIME',1)]:
            for start,end,overlaps in [(447,448,False),(447,449,True),(449,450,True),(450,452,True),(451,452,False)]:
                c.execute(f'insert into CUPTI_ACTIVITY_KIND_{table} values(?,?,?,99993,?,0)',(start,end,tid,name))
                if overlaps:
                    with pytest.raises(ValueError,match='CUDA API inside dispatch observer'): read()
                else: assert read()==baseline
                c.execute(f'delete from CUPTI_ACTIVITY_KIND_{table} where correlationId=99993')


def test_native_observer_cannot_subtract_transport_before_its_launch(tmp_path):
    idx, files = receipts(tmp_path); _, receipt, _ = files['native',7]; sql=Path(receipt['sqlite'])
    label=f'{OBSERVER}|rank=7|step=5|index=7'; a, pid = 100*SCALE, 8<<24
    def read(name):
        idx['native'][7] = make_receipt(Path(receipt['producer']['path']),sql,tmp_path/(name+'.json'))
        return screen(idx)
    with fixture_db(sql) as c:
        for api,field,stamp in [(a,'end',a+360*SCALE),(a+5*SCALE,'start',a+720*SCALE)]:
            c.execute(f'update CUPTI_ACTIVITY_KIND_KERNEL set {field}=? where correlationId=('
                      'select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)',(stamp,api))
        c.execute("insert into NVTX_EVENTS values (?,?,?,'nccl:coalesced')",(a+350*SCALE,a+760*SCALE,pid+1))
        c.execute("insert into StringIds values(81,'ncclDevKernel_SendRecv')")
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,909092,1,0)',(a+735*SCALE,a+735*SCALE+1,pid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,37,?,909092,81,7,1)',(a+737*SCALE,a+762*SCALE,pid))
    correct=read('correct'); cell=next(v for v in correct['modes']['native']['cells'] if (v['rank'],v['phase'])==(7,'forward'))
    assert (cell['numerator_ns'],cell['denominator_ns'],cell['threshold']) == (116352,127872,'below')
    with fixture_db(sql) as c:
        c.execute('update NVTX_EVENTS set start=?,end=? where text=?',(a+361*SCALE,a+719*SCALE,label))
    with pytest.raises(ValueError,match='overlaps transport or consumer'): read('inside-nccl')


@pytest.mark.parametrize('fault,reason',[('late observer','does not precede'),('crosses next observer','does not precede'),
    ('foreign transport','does not precede'),('missing transport','missing, duplicate or unordered'),
    ('outside launch','lacks its correlated'),('consumer','overlaps transport or consumer')])
def test_native_observers_own_sequential_transports(tmp_path,fault,reason):
    path=tmp_path/'native'; trace(path,0,'native',qualified=True); tid=(1<<24)+1
    obs=f'{OBSERVER}|rank=0|step=5|index=0'; post=f'{TRANSPORT}|rank=0|step=5|index=0'
    with fixture_db(path) as c:
        if fault=='late observer': c.execute('update NVTX_EVENTS set start=456,end=457 where text=?',(obs,))
        if fault=='crosses next observer': c.execute('update NVTX_EVENTS set end=463 where text=?',(post,))
        if fault=='foreign transport': c.execute('update NVTX_EVENTS set globalTid=? where text=?',(tid+9,post))
        if fault=='missing transport': c.execute('delete from NVTX_EVENTS where text=?',(post,))
        if fault=='outside launch': c.execute('update NVTX_EVENTS set end=453 where text=?',(post,))
        if fault=='consumer': c.execute("insert into NVTX_EVENTS values(449,452,?,'c10d::wait')",(tid,))
        with pytest.raises(ValueError,match=reason):
            extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'native',inventory=toy_inventory())


@pytest.mark.parametrize('mode',['native','replay'])
def test_outer_dispatch_observer_excluded_from_public_parent(tmp_path,monkeypatch,mode):
    from contextlib import contextmanager
    from types import SimpleNamespace as NS
    from regime_acquisition import observe_dispatch
    case=get_case(CASE); spec=protocol(case); te=NS(); events=[]; now=0
    class Pair:
        @staticmethod
        def forward(): return te.flash_attn_p2p_communicate()
        @staticmethod
        def backward(): pass
    monkeypatch.setattr('regime_acquisition.dispatch_sites',lambda:(te,Pair)); monkeypatch.setattr('context_operands.protocol',lambda case:spec)
    @contextmanager
    def scope(label):
        start=now; yield; events.append((label,start,now))
    def measure(observer_delay, transport_delay, consumer_delay, *, cuda=False):
        nonlocal now
        now=0; events.clear()
        def layout(*args):
            nonlocal now
            now+=1+observer_delay
            return {'backend':'flash2'},0
        def post():
            nonlocal now
            now+=transport_delay
            def wait():
                nonlocal now
                now+=consumer_delay
            return wait
        te.flash_attn_p2p_communicate=post; monkeypatch.setattr(spec,'layout_and_round',layout)
        with observe_dispatch(case,0,5,NS(range=scope),native=mode=='native') as obs: Pair.forward()()
        label,begin,end=events[0]; assert label==f'{OBSERVER}|rank=0|step=5|index=0' and obs['calls']=={'forward':1}
        assert events[1:] == ([(f'{TRANSPORT}|rank=0|step=5|index=0',end,end+transport_delay)] if mode=='native' else [])
        path=tmp_path/f'{observer_delay}-{transport_delay}-{consumer_delay}-{cuda}'; trace(path,0,mode,qualified=True)
        with fixture_db(path) as c:
            # Insert the measured duration at its point on the trace. Transport and consumer gaps remain outside cuts.
            for at,delta in [(458,consumer_delay),(453,transport_delay),(450,end-begin-1)]:
                for table in ('NVTX_EVENTS','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'):
                    c.execute(f'update {table} set start=start+(start>?)*?,end=end+(end>?)*?',(at,delta,at,delta))
            if cuda:
                c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(450,451,?,99101,4,0)',((1<<24)+1,))
                c.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(452,453,2,?,99101,16)',(1<<24,))
            row=extract_rank(c,case,0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),mode,inventory=toy_inventory())[0]
        assert row['observer_cuts_ns'][0] == [450,451+observer_delay]
        return row['denominator_ns']
    base=measure(0,0,0)
    assert measure(250,0,0)==base
    assert measure(0,70,0)==base+70 and measure(0,0,90)==base+90
    with pytest.raises(ValueError,match='CUDA API inside dispatch observer'): measure(0,0,0,cuda=True)


@pytest.mark.parametrize('fault,reason', [('missing','unordered dispatch'),('duplicate','overlapping dispatch'),
    ('foreign thread','unbound dispatch observer'),('foreign step','malformed dispatch'),
    ('overlap validate','overlaps replay I/O'),('after validate','does not precede')])
def test_observer_inventory_requires_exchange_ownership(tmp_path,fault,reason):
    path=tmp_path/'replay.sqlite'; trace(path,0,'replay',qualified=True)
    label=f'{OBSERVER}|rank=0|step=5|index=0'
    with fixture_db(path) as c:
        if fault=='missing': c.execute('delete from NVTX_EVENTS where text=?',(label,))
        elif fault=='duplicate': c.execute('insert into NVTX_EVENTS select * from NVTX_EVENTS where text=?',(label,))
        elif fault=='foreign thread': c.execute('update NVTX_EVENTS set globalTid=globalTid+1 where text=?',(label,))
        elif fault=='foreign step': c.execute("update NVTX_EVENTS set text=replace(text,'step=5','step=6') where text=?",(label,))
        elif fault=='overlap validate': c.execute('update NVTX_EVENTS set end=453 where text=?',(label,))
        else: c.execute('update NVTX_EVENTS set start=453,end=454 where text=?',(label,))
        with pytest.raises(ValueError,match=reason):
            extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'replay',inventory=toy_inventory())


def test_durable_nine_job_handoff_and_documented_shells(tmp_path):
    import re
    import shutil
    import subprocess
    doc=(H/'LATE_PEER.md').read_text()
    blocks=re.findall(r'^```(sh|bash)\n(.*?)^```$',doc,re.M|re.S)
    assert {shell for shell,_ in blocks}=={'bash','sh'}
    for shell,body in blocks: subprocess.run([shell,'-n'],input=body,text=True,check=True)
    workers=tmp_path/'worker-scratch'; index,files=receipts(tmp_path,workers=workers)
    assert len(list(workers.iterdir()))==9
    shutil.rmtree(workers)
    for _,r,_ in files.values():
        root=Path(r['sqlite']).parent
        assert root.is_relative_to(tmp_path/'shared') and (root/'profile.nsys-rep').is_file()
        assert all(Path(r[k]['path']).parent==root for k in ('calibration','producer'))
    assert screen(index)['basis']=='device-service candidate'


@pytest.mark.parametrize('mode', ['replay', 'native'])
def test_padded_cut_cannot_subtract_an_issuer_fence(tmp_path, mode):
    index, files = receipts(tmp_path)
    rank, pid, a = 7, 8 << 24, 100*SCALE
    receipt = files[mode, rank][1]
    sql, child = Path(receipt['sqlite']), Path(receipt['producer']['path'])
    def read(name):
        index[mode][rank] = make_receipt(child, sql, tmp_path/(name+'.json'))
        return screen(index)
    with fixture_db(sql) as c:
        for api, field, stamp in [(a, 'end', a+360*SCALE), (a+5*SCALE, 'start', a+720*SCALE)]:
            c.execute(f'update CUPTI_ACTIVITY_KIND_KERNEL set {field}=? where correlationId='
                      '(select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=?)', (stamp, api))
        if mode == 'replay':
            label = cp_label(rank,5,'forward',0,7,0,'restore')
            # A producer-shaped restore on an earlier exchange remains admissible.
            first, = c.execute('select start from NVTX_EVENTS where text=?',
                               (cp_label(rank,5,'forward',0,0,0,'restore'),)).fetchone()
            c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=start+4,end=end+4 where start=?', (first+1,))
            c.execute('update CUPTI_ACTIVITY_KIND_MEMCPY set start=start+4,end=end+4 where start=?', (first+2,))
            c.execute("insert into StringIds values(81,'cudaStreamWaitEvent'),(82,'cudaEventRecord')")
            c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',
                          [(first+1, first+3, pid+1, 949491, 81), (first+8, first+9, pid+1, 949492, 82)])
            c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,949491,1,42,2,2)', (pid,))
            c.execute('update NVTX_EVENTS set start=?,end=? where text=?',
                      (a+900*SCALE, a+901*SCALE, cp_label(rank,5,'forward',0,7,0,'retire')))
            c.execute("insert into NVTX_EVENTS values(?,?,?,'c10d::wait')", (a+355*SCALE, a+718*SCALE, pid+1))
            field, padded, expected = 'end', a+719*SCALE, (105716, 117236)
        else:
            label = f'{OBSERVER}|rank={rank}|step=5|index=0'
            # Make room for the fence while preserving all native post/observer pairs.
            shift = 520*SCALE
            c.execute('update NVTX_EVENTS set start=start+?,end=end+? where start>=? and start<? and '
                      "(text like ? or text like ? or text='nccl:coalesced')",
                      (shift, shift, a+199*SCALE, a+290*SCALE, OBSERVER+'|%', TRANSPORT+'|%'))
            for table in ('RUNTIME','KERNEL'):
                c.execute(f'update CUPTI_ACTIVITY_KIND_{table} set start=start+?,end=end+? '
                          'where correlationId between 50000 and 50007', (shift, shift))
            field, padded, expected = 'start', a+360*SCALE, (116352, 127872)
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,949494,2,0)',
                  (a+361*SCALE, a+717*SCALE, pid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,949494,1,4294967295,2,3)', (pid,))
        # A simultaneous fence on another thread does not belong to this cut.
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME select start,end,globalTid+1,949495,2,0 '
                  'from NVTX_EVENTS where text=?', (label,))
    baseline = read('ordinary')
    cell, = [v for v in baseline['modes'][mode]['cells'] if (v['rank'], v['phase']) == (rank,'forward')]
    assert (cell['numerator_ns'], cell['denominator_ns']) == expected
    assert cell['threshold'] == 'below' and baseline['basis'] == 'local-readiness'
    with fixture_db(sql) as c:
        assert c.execute(f'update NVTX_EVENTS set {field}=? where text=?', (padded, label)).rowcount == 1
    with pytest.raises(ValueError, match='restore contains an unexpected CUDA API|CUDA API inside dispatch observer'):
        read('padded')


def test_restore_allows_only_the_ordered_copy_on_its_thread(tmp_path):
    path = tmp_path/'replay'; trace(path, 0, 'replay', qualified=True)
    tid = (1 << 24) + 1
    label = cp_label(0,5,'forward',0,0,0,'restore')
    with fixture_db(path) as c:
        # Expand this exchange in time so the exporter can distinguish all endpoints.
        for table in ('NVTX_EVENTS','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'):
            c.execute(f'update {table} set start=start*10,end=end*10')
        def read():
            return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),
                                'replay',inventory=toy_inventory())
        baseline = read()
        assert c.execute('select start,end from NVTX_EVENTS where text=?', (label,)).fetchone() == (4540,4570)
        names = ['cuStreamWaitEvent_v2','cudaEventCreateWithFlags','cudaEventRecord_v3020','cuCtxGetDevice',
                 'cudaEventQuery','cudaStreamSynchronize','cudaStreamGetPriority','cudaMalloc','cudaGraphLaunch',
                 'cudaMemsetAsync','cudaPeekAtLastError','unknown']
        c.executemany('insert into StringIds values(?,?)', enumerate(names, 70))
        c.execute('create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,syncType)')
        def api(corr, start, end, name, result=0):
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,?)', (start,end,tid,corr,name,result))
        api(90001,4541,4545,70); api(90002,4561,4564,71); api(90003,4564,4568,72); api(90004,4568,4569,73)
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,90001,2)', (1<<24,))
        c.execute("insert into NVTX_EVENTS values(4550,4560,?,'aten::copy_')", (tid,))
        assert read() == baseline
        def refuses(sql, args):
            c.execute('savepoint perturbation'); c.execute(sql, args)
            with pytest.raises(ValueError, match='restore'): read()
            c.execute('rollback to perturbation'); c.execute('release perturbation')
        for name in range(74,82):
            # Read-only last-error metadata is harmless only if successful.
            refuses('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(4547,4548,?,91000,?,?)', (tid,name,int(name==80)))
        refuses('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(4547,4548,?,91000,999,0)', (tid,))
        for corr, start, end in [(90001,4560,4561), (90002,4545,4547), (90003,4547,4548),
                                 (90004,4539,4541), (90004,4569,4571), (90004,4540,4541), (90004,4568,4570)]:
            refuses('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=?', (start,end,corr))
        for corr in (90001,90002,90003):
            refuses('insert into CUPTI_ACTIVITY_KIND_RUNTIME select start,end,globalTid,91000,nameId,0 '
                    'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?', (corr,))
        for corr in (90001,90002,90003,90004):
            refuses('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,?,3)', (1<<24,corr))
            refuses('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(4570,4571,2,?,?,16)', (1<<24,corr))
        for work in ('aten::add_', 'nccl:coalesced', 'c10d::wait', 'consumer', 'synchronize'):
            refuses('insert into NVTX_EVENTS values(4539,4542,?,?)', (tid,work))
        for start, end in ((4539,4560), (4551,4561), (4541,4569)):
            refuses("update NVTX_EVENTS set start=?,end=? where text='aten::copy_'", (start,end))


@pytest.mark.parametrize('part', ['observer', 'validate', 'retire'])
def test_pure_bookkeeping_requires_no_owner_work_or_cuda(tmp_path, part):
    sql = tmp_path/'replay'; trace(sql,0,'replay',qualified=True); tid=(1<<24)+1
    label = (f'{OBSERVER}|rank=0|step=5|index=0' if part=='observer' else cp_label(0,5,'forward',0,0,0,part))
    with fixture_db(sql) as c:
        start,end = c.execute('select start,end from NVTX_EVENTS where text=?', (label,)).fetchone()
        def read(): return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),
                                        'replay',inventory=toy_inventory())
        baseline = read()
        c.execute("insert into NVTX_EVENTS values(?,?,?,'c10d::wait')", (start-1,end,tid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,91001,2,0)', (start,end+1,tid+1))
        assert read() == baseline
        c.execute("update NVTX_EVENTS set globalTid=? where text='c10d::wait'", (tid,))
        with pytest.raises(ValueError, match='overlaps transport or consumer'): read()
        c.execute("delete from NVTX_EVENTS where text='c10d::wait'")
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=? where correlationId=91001', (tid,))
        with pytest.raises(ValueError, match='CUDA API inside'): read()


@pytest.mark.parametrize('kind', ['pipeline', 'reduction'])
def test_general_cut_cannot_consume_the_following_collective_or_wait(tmp_path, kind):
    sql = tmp_path/'general'; trace(sql, 0, 'replay', qualified=True)
    inv = toy_inventory(); owners = inv[5]['owners']; old = general_label(0,5,'reduction',8)
    label = general_label(0,5,kind,8); owners[label] = owners.pop(old)
    with fixture_db(sql) as c:
        start,end,tid = c.execute('select start,end,globalTid from NVTX_EVENTS where text=?',(old,)).fetchone()
        c.execute('update NVTX_EVENTS set text=? where text=?',(label,old))
        c.execute("insert into StringIds values (80,'cuStreamSynchronize_ptsz_v2'), (81,'cudaMalloc'), (83,'cudaEventQuery'), (84,'cuMemsetD8Async')")
        c.execute("insert into NVTX_EVENTS values(?,?,?,'aten::copy_')",(start+30,end-5,tid))
        c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',
                      [(start+32,start+34,tid,80001,4),(start+35,start+40,tid,80002,80),
                       (start+45,start+47,tid,80003,81)])
        c.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,2,?,80001,16)',(start+33,start+35,tid & ~0xffffff))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,80005,83,600)', (start+50,start+51,tid))
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,80006,84,0)', (start+60,start+61,tid))
        c.execute('create table CUPTI_ACTIVITY_KIND_MEMSET(start,end,streamId,globalPid,correlationId)')
        c.execute('insert into CUPTI_ACTIVITY_KIND_MEMSET values(?,?,2,?,80006)', (start+62,start+64,tid & ~0xffffff))
        def read():
            return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),
                                'replay',inventory=inv)[-1]
        assert read()['inventory']['replay_io/kernel'] == read()['inventory']['replay_io/memset'] == 1
        for name in ('cudaDeviceSynchronize', 'cuCtxSynchronize', 'cudaEventSynchronize', 'cudaStreamWaitEvent',
                     'cuStreamWaitValue32_v2', 'cuStreamBatchMemOp', 'cudaStreamSynchronize'):
            c.execute('savepoint change')
            c.execute('insert into StringIds values(82,?)',(name,))
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,80004,82,0)',(end+1,end+3,tid))
            assert read()['denominator_ns'] == 900
            c.execute('update NVTX_EVENTS set end=? where text=?',(end+4,label))
            with pytest.raises(ValueError, match='restore'): read()
            c.execute('rollback to change'); c.execute('release change')
        for name in ('aten::mm', 'c10d::allreduce_', 'c10d::wait'):
            c.execute('insert into NVTX_EVENTS values(?,?,?,?)',(end-2,end+2,tid,name))
            with pytest.raises(ValueError, match='consumer work'): read()
            c.execute('delete from NVTX_EVENTS where text=?',(name,))
        c.execute("update StringIds set value='wrapped_nccl_allreduce' where id=0")
        with pytest.raises(ValueError, match='conflicting launch'): read()


def test_producer_copy_scopes_and_cuda_targets_through_public_screen(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from context_operand_runtime import ordered_copy
    class Stream(torch.Stream):
        def wait_event(self, event): pass
        def record_event(self): return object()
    # CPU stream zero; this constructor is supported by both reader environments.
    stream = Stream(stream_id=0, device_index=0, device_type=0); block = torch.arange(4); dest = torch.empty_like(block)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: stream)
    lib = torch.library.Library('aten', 'IMPL', 'CPU')
    try:
        lib.impl('record_stream', lambda tensor, producer: None)
        with torch.autograd.profiler.profile(use_cuda=False, use_kineto=False) as profiler:
            ordered_copy(SimpleNamespace(is_cuda=True, device='cpu', copy_=dest.copy_), block, [], nullcontext, object())
    finally:
        del lib
    names = [r.name for r in profiler.function_events]
    assert names == ['aten::record_stream','aten::copy_'] and torch.equal(block, dest)
    idx, files = receipts(tmp_path); _, receipt, _ = files['replay',7]; sql = Path(receipt['sqlite'])
    versions = iter(range(40))
    def read():
        idx['replay'][7] = make_receipt(Path(receipt['producer']['path']),sql,tmp_path/f'restore-{next(versions)}.json')
        return screen(idx)['basis']
    label = cp_label(7,5,'forward',0,0,0,'restore')
    with fixture_db(sql) as c:
        a,tid = c.execute('select start,globalTid from NVTX_EVENTS where text=?',(label,)).fetchone(); pid = tid & ~0xffffff
        corr, = c.execute('select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start=? and globalTid=?',(a+1,tid)).fetchone()
        for t in ('RUNTIME','MEMCPY'):
            c.execute(f'update CUPTI_ACTIVITY_KIND_{t} set start=start+10,end=end+10 where correlationId=?',(corr,))
        c.executemany('insert into NVTX_EVENTS values(?,?,?,?)',[(a+5,a+7,tid,names[0]),(a+10,a+13,tid,names[1])])
        c.execute("insert into StringIds values (70,'cudaStreamWaitEvent'), (71,'cudaEventRecord')")
        c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',[(a+1,a+3,tid,90001,70),(a+14,a+16,tid,90002,71)])
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,90001,1,77,2,3)',(pid,))
        c.execute('create table CUPTI_ACTIVITY_KIND_CUDA_EVENT(globalPid,correlationId,deviceId,contextId,eventId,streamId)')
        c.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(?,90002,0,1,78,2)',(pid,))
    assert read() == 'device-service candidate'  # This exporter omits the copy context and device.
    with fixture_db(sql) as c:
        c.execute('alter table CUPTI_ACTIVITY_KIND_MEMCPY add column deviceId default 0')
        c.execute('alter table CUPTI_ACTIVITY_KIND_MEMCPY add column contextId default 1')
        c.execute('create table CUPTI_ACTIVITY_KIND_DRIVER as select * from CUPTI_ACTIVITY_KIND_RUNTIME where 0')
    assert read() == 'device-service candidate'
    original = sql.read_bytes()
    from regime_acquisition import check_binding, load
    from extract_regime_screen import calibrated_errors
    child = load(receipt['producer']); binding = child['regime_screen']['binding']
    case = get_case(CASE).operand_window(idx['pilot_steps'])
    inventory = check_binding(binding,idx['plan'],load(idx['plan']),case,'replay',7,child)
    with fixture_db(sql) as c:
        errors, _, window = calibrated_errors(receipt,c,binding)
    for kind in (2, 3):
        with fixture_db(sql) as c:
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=? where correlationId=90001', (kind,))
        assert read() == 'device-service candidate'
        for column in ('eventId', 'streamId'):
            for value in (None, 0xffffffff):
                with fixture_db(sql) as c:
                    c.execute(f'update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=?,{column}=? where correlationId=90001',
                              (kind,value))
                with pytest.raises(ValueError, match='restore wait'): read()
                sql.write_bytes(original)
        # The public clock proof needs both marker targets. Exercise older wait
        # schemas at the rank extractor without changing that independent requirement.
        with fixture_db(sql) as c:
            def rank():
                return extract_rank(c,case,7,receipt['sample_prefix'],idx['steps'],errors,'replay',
                                    inventory=inventory,calibrated_window=window)
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=? where correlationId=90001', (kind,))
            complete = rank()
            for column in ('eventId','streamId'):
                c.execute('savepoint older_schema')
                c.execute(f'alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION drop column {column}')
                assert rank() == complete
                (table, rowid) = next(iter(window['marker_fences']))
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=4 where correlationId='
                          f'(select correlationId from {table} where rowid=?)', (rowid,))
                with pytest.raises(ValueError, match='unjoined CUDA synchronization'): rank()
                c.execute('rollback to older_schema'); c.execute('release older_schema')
        sql.write_bytes(original)
    for stmt, args in [
        ('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=81 where correlationId=90001', ()),
        ('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set streamId=83', ()),
        ('update CUPTI_ACTIVITY_KIND_CUDA_EVENT set contextId=9', ()),
        ('update CUPTI_ACTIVITY_KIND_MEMCPY set deviceId=4,contextId=9 where correlationId=?', (corr,)),
        ("update NVTX_EVENTS set start=?,end=? where text='aten::record_stream'", (a+12,a+14)),
        ("update NVTX_EVENTS set text='aten::clone' where text='aten::record_stream'", ()),
        ('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,90003,70,0)', (a+5,a+6,tid)),
        ('insert into CUPTI_ACTIVITY_KIND_DRIVER select start,end+1,globalTid,correlationId,71,0 '
         'from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=90001', ()),
    ]:
        with fixture_db(sql) as c: c.execute(stmt, args)
        with pytest.raises(ValueError, match='restore|CUDA API rows'): read()
        sql.write_bytes(original)


@pytest.mark.parametrize('kind', ['pipeline', 'reduction'])
def test_general_restore_requires_provenance_for_timed_sync(tmp_path, kind):
    sql = tmp_path/'fence'; trace(sql, 0, 'replay', qualified=True)
    inv = toy_inventory(); owners = inv[5]['owners']; old = general_label(0,5,'reduction',8)
    label = general_label(0,5,kind,8); owners[label] = owners.pop(old)
    with fixture_db(sql) as c:
        start, tid = c.execute('select start, globalTid from NVTX_EVENTS where text=?',(old,)).fetchone()
        a = start-200; pid = tid & ~0xffffff
        c.execute('update NVTX_EVENTS set start=?,end=?,text=? where text=?',(a+760,a+767,label,old))
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where start=?',(a+763,a+764,a+226))
        c.execute('update CUPTI_ACTIVITY_KIND_KERNEL set end=? where correlationId=(select correlationId from '
                  'CUPTI_ACTIVITY_KIND_RUNTIME where start=?)',(a+765,a))
        c.execute("insert into StringIds values(80,'cudaStreamSynchronize_v3020')")
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,98765,80,0)',(a+780,a+980,tid))
        c.execute('create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,deviceId,'
                  'streamId,eventId,syncType,start,end)')
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,98765,1,0,2,4294967295,3,?,?)',
                  (pid,a+781,a+979))
        def read():
            return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),
                                'replay',inventory=inv,calibrated_window={'device_context':(0,1)})[-1]
        baseline = read(); assert baseline['ratio_bounds'][1] < .95
        c.execute('update NVTX_EVENTS set end=? where text=?',(a+995,label))
        with pytest.raises(ValueError, match='unowned stream fence'): read()
        c.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=98765')
        with pytest.raises(ValueError, match='unjoined CUDA synchronization.*98765'): read()
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=?',(a+995,a+999))
        outside = read(); assert outside['ratio_bounds'][0] >= .95
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set start=?,end=?,contextId=2',(a+781,a+979))
        assert read() == outside
        c.execute('create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId)')
        c.executemany('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(1,?,?)', [(1,0), (2,3), (2,4)])
        c.execute("insert into StringIds values(81,'cudaGetDevice'),(82,'cudaEventQuery')")
        for ctx, dev, kind_id, admitted in [(1,0,3,False), (1,4,3,False), (2,4,3,False), (99,4,3,True),
                                            (None,4,3,False), (99,None,3,False), (99,0,4,False)]:
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=?,deviceId=?,syncType=?',(ctx,dev,kind_id))
            if admitted:
                assert read() == outside
            else:
                with pytest.raises(ValueError, match='synchronization.*98765'): read()
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=1,deviceId=0,syncType=3')
        for thread, stamp in ((tid,a-200), (tid+1,a+781)):
            c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,98765,81,0)',(stamp,stamp+2,thread))
            with pytest.raises(ValueError, match='synchronization.*98765'): read()
            c.execute('delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=98765')
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=2,streamId=4294967295,eventId=42')
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,98765,82,600)',(a+780,a+783,tid+1))
        assert read() == outside
        for statement, args in [
            ('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where correlationId=98765',(a+990,a+991)),
            ('update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=1 where correlationId=98765',()),
            ('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,98765,81,0)',(a-200,a-198,tid)),
        ]:
            c.execute('savepoint query_owner'); c.execute(statement,args)
            with pytest.raises(ValueError, match='synchronization.*98765'): read()
            c.execute('rollback to query_owner'); c.execute('release query_owner')

        for corr in (None, 0):
            c.execute('savepoint unknown_id')
            for table in ('RUNTIME', 'SYNCHRONIZATION'):
                c.execute(f'update CUPTI_ACTIVITY_KIND_{table} set correlationId=? where correlationId=98765',(corr,))
            with pytest.raises(ValueError, match='unjoined CUDA synchronization'): read()
            c.execute('rollback to unknown_id'); c.execute('release unknown_id')
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=null,streamId=2,eventId=4294967295')
        for thread in (tid+1, tid):
            c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=? where correlationId=98765',(thread,))
            with pytest.raises(ValueError, match='synchronization|query has conflicting activity'): read()
        c.execute("insert into StringIds values(83,'cudaDeviceSynchronize')")
        c.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set nameId=83,returnValue=0,globalTid=? where correlationId=98765',(tid+1,))
        c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(1,99,0)')
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set contextId=99,streamId=4294967295')
        for typ in (4, None, 0):
            c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=?',(typ,))
            with pytest.raises(ValueError, match='unjoined CUDA synchronization'): read()


def test_foreign_stream_fence_with_optional_sync_type(tmp_path):
    idx, files = receipts(tmp_path); rank = 7
    _, receipt, _ = files['replay', rank]; sql = Path(receipt['sqlite']); child = Path(receipt['producer']['path'])
    with fixture_db(sql) as c:
        a,b,tid = c.execute('select start,end,globalTid from NVTX_EVENTS where text like ? order by start limit 1',
                            (OBSERVER+'|%',)).fetchone()
        c.execute('insert into TARGET_INFO_CUDA_CONTEXT_INFO values(8,99,0)')
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column start')
        c.execute('alter table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION add column end')
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,991234,2,0)', (a-1,b+1,tid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,991234,99,4294967295,43,null,?,?)',
                  (tid & ~0xffffff,a,b))
    for kind in (3, None, 0):
        for timed in (True, False):
            with fixture_db(sql) as c:
                c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=?,start=?,end=? where correlationId=991234',
                          (kind, a if timed else None, b if timed else None))
            idx['replay'][rank] = make_receipt(child, sql, tmp_path/f'foreign-{kind}-{timed}.json')
            assert screen(idx)['basis'] == 'device-service candidate'


@pytest.mark.parametrize('kind', [None, 0])
def test_untyped_foreign_stream_fence_requires_matching_target_and_owner(tmp_path, kind):
    sql = tmp_path/'foreign.sqlite'; trace(sql, 0, 'replay', qualified=True)
    with fixture_db(sql) as c:
        a,b,tid = c.execute('select start,end,globalTid from NVTX_EVENTS where text like ? order by start limit 1',
                            (OBSERVER+'|%',)).fetchone()
        c.executescript('''create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
            insert into TARGET_INFO_CUDA_CONTEXT_INFO values(1,1,0),(1,99,0);
            create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(globalPid,correlationId,contextId,eventId,streamId,syncType,start,end);
            insert into StringIds values(90,'cudaStreamSynchronize'),(91,'cuCtxSynchronize');''')
        c.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,991234,90,0)', (a-1,b+1,tid+1))
        c.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(?,991234,99,4294967295,43,null,?,?)',
                  (tid & ~0xffffff,a,b))
        def read():
            return extract_rank(c,get_case(CASE),0,'dense_native_sample',[5],dict(host_ns=0,gpu_ns=0),'replay',
                                inventory=toy_inventory(),calibrated_window={'device_context': (0,1)})
        c.execute('update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set syncType=? where correlationId=991234', (kind,))
        assert len(read()) == 9
        host = 'CUPTI_ACTIVITY_KIND_RUNTIME'; sync = 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
        for statement in [f'delete from {host}', f'insert into {host} select start,end,globalTid+1,correlationId,nameId,returnValue from {host}',
                          f'insert into {sync} select * from {sync}',
                          *(f'update {host} set {v}' for v in ('returnValue=1', 'start=start+2', 'end=end-2',
                                                               'end=start-1', 'nameId=2', 'nameId=91')),
                          *(f'update {sync} set {v}' for v in ('start=null','end=null','streamId=4294967295','streamId=null',
                                                               'eventId=42','eventId=null','syncType=4','contextId=1'))]:
            c.execute('savepoint fault'); c.execute(statement + ' where correlationId=991234')
            with pytest.raises(ValueError, match='unjoined CUDA synchronization in cut: correlation 991234'):
                read()
            c.execute('rollback to fault'); c.execute('release fault')
