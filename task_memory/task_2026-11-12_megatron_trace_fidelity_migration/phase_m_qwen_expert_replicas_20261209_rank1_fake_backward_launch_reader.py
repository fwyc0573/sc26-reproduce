"""Compare host launch timing at consecutive cross-stream kernel starts within one backward command."""
from collections import Counter, defaultdict
import hashlib, json, pickle, sqlite3, subprocess, sys
from pathlib import Path
from analyze_nsys_launches import analyze, step_ordinal

q, mode = Path(sys.argv[1]), sys.argv[2]
read=lambda p: json.loads(Path(p).read_bytes())
j=q/'expert-fake-rank1'; n=q/'expert-release/nvtx'; case=read(j/'plan.json'); task=Path(case['plan_path']).parent
prior=read(task/'phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_streams.json')
source=read(task/'phase_m_qwen_expert_replicas_20261209_rank1_fake_command_compute.json')['modes']; rows=source[0] if mode=='native' else next(a for a in source if a['mode']==mode)
assert case['rank']==1 and case['case']=='expert_replicas' and mode in ('native','nvtx','on_nvtx')
if mode=='native':
    meta=read(n/'repetition0_nvtx.export.json'); db=Path(meta['database']); uid=meta['uid']; profile=meta['sha256']; assert (uid,profile)==(rows['native_uid'],rows['native_profile_sha256']) and db.stat().st_size==meta['sqlite_bytes']
    child=subprocess.Popen([sys.executable,'-B',str(n/'native-rank-steps.py'),'0','1'],stdout=subprocess.PIPE); steps=(pickle.load(child.stdout) for _ in range(15))
else:
    db=j/(mode+'.sqlite'); meta=read(j/(mode+'.export.json')); profile=meta['profile_sha256']; uid=rows['fake_uid']; assert profile==rows['fake_profile_sha256']
    with db.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sqlite_sha256']
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn: trace=analyze(conn,'dense_native_sample',warmup_steps=5)
    assert not trace['orphan_correlations']; steps=iter(trace['steps'])
conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)
results={}
for step in steps:
    num=step_ordinal(step['label']); assert step['label']==f'dense_native_sample|rank=1|sample={num}'
    if num not in (5,7,13): continue
    acts=[a for a in step['activities'] if a['kind']=='compute' and a['op']=='backward_step' and a['activity']=='kernel']; assert all(a['cmd_uid'] for a in acts)
    expected=next(x for x in prior['samples'] if x['ordinal']==num and x['mode']==('on_nvtx' if mode=='native' else mode)); streams=expected['native_streams' if mode=='native' else 'replay_streams']; assert len(acts)==sum(s['counts'].get('kernel',0) for s in streams)
    targets={(a['launch_tid'],a['correlation_id'],a['launch_ns']) for a in acts}; api={}
    lo=min(a['launch_ns'] for a in acts); hi=max(a['launch_ns'] for a in acts)
    for tid,corr,begin,end,rc,name in conn.execute('select a.globalTid,a.correlationId,a.start,a.end,a.returnValue,s.value from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds s on a.nameId=s.id where a.start between ? and ?',(lo,hi)):
        k=(tid,corr,begin)
        if k in targets:
            assert k not in api and end>=begin and rc==0 and 'launch' in name.lower(), (name,rc); api[k]=end
    assert set(api)==targets
    groups=defaultdict(list)
    for a in acts: groups[a['cmd_uid']].append(a)
    counts=Counter(); examples={};pairs_by_cmd={}; ties=0
    for cmd,ks in groups.items():
        ordered=sorted(ks,key=lambda a:(a['start_ns'],a['end_ns'],a['activity_id'])); by=Counter()
        starts=Counter(a['start_ns'] for a in ordered)
        for previous,current in zip(ordered,ordered[1:]):
            if previous['stream']==current['stream']:continue
            if max(starts[a['start_ns']] for a in (previous,current))>1: ties+=1;continue
            end=previous['end_ns']; enter=current['launch_ns']; returned=api[current['launch_tid'],current['correlation_id'],enter]; begin=current['start_ns']
            gpu='overlap' if begin<end else 'no_overlap'; host='entered_after_or_at_prior_end' if enter>=end else ('returned_before_or_at_prior_end' if returned<=end else 'call_spans_prior_end'); label=gpu+'__'+host; counts[label]+=1;by[label]+=1
            if label not in examples: examples[label]=dict(cmd_uid=cmd,prior_kernel_id=previous['activity_id'],next_kernel_id=current['activity_id'],prior_stream=previous['stream'],next_stream=current['stream'],prior_gpu_end_ns=end,next_gpu_start_ns=begin,next_api_start_ns=enter,next_api_end_ns=returned,next_correlation_id=current['correlation_id'],next_launch_tid=current['launch_tid'])
        pairs_by_cmd[cmd]=dict(by)
    assert len(groups)>0 and sum(counts.values())>0 and all(not k.startswith('overlap__entered_after') for k in counts)
    results[num]=dict(kernels=len(acts),matched_runtime_calls=len(api),backward_commands=len(groups),cross_stream_pairs=sum(counts.values()),excluded_pair_with_tied_start=ties,counts=dict(counts),per_command=pairs_by_cmd,examples=examples)
conn.close()
if mode=='native':assert not child.stdout.read(1) and child.wait()==0
assert set(results)=={5,7,13};print(json.dumps(dict(case=case['case'],rank=1,repetition=0,mode=mode,uid=uid,profile_sha256=profile,samples=results),allow_nan=False))
