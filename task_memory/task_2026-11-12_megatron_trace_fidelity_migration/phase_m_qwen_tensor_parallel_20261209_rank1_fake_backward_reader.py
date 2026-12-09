"""Compare operator activity on the original TP rank-one backward samples."""
import collections,hashlib,json,os,pickle,sqlite3,subprocess,sys
from pathlib import Path
from analyze_nsys_launches import analyze,step_ordinal,summarize
from target_timing_cases import get_case
q=Path(sys.argv[1]);mode=sys.argv[2];v=q/'tp-release/nvtx';j=q/'tp-fake-rank1';rd=lambda f:json.loads(Path(f).read_bytes());p=rd(j/'plan.json');r=Path(p['plan_path']).parent;src=r/'phase_m_qwen_tensor_parallel_20261209_rank1_fake_command_compute.json';prior=rd(src)['modes']; assert len(prior)==2; rows={i['ordinal']:i for i in prior[0]['phases']['backward']['samples']}; ops=get_case(p['case']).phases['backward'];native=mode=='native'; assert native or mode in ('nvtx','on_nvtx'); assert p['case']=='tensor_parallel' and set(rows)==set(range(5,15));
if native:
 export=rd(v/'repetition0_nvtx.export.json');assert export['uid']==prior[0]['native_uid'] and export['sha256']==prior[0]['native_profile_sha256'];proc=subprocess.Popen([sys.executable,'-B',str(v/'native-rank-steps.py'),'0','1'],stdout=subprocess.PIPE); steps=(pickle.load(proc.stdout) for _ in range(15));uid=export['uid'];profile=export['sha256']
else:
 ref,=[a for a in prior if a['mode']==mode];rows={i['ordinal']:i for i in ref['phases']['backward']['samples']}; exp=rd(j/(mode+'.export.json'));assert exp['profile_sha256']==ref['fake_profile_sha256'];db=j/(mode+'.sqlite');
 with db.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==exp['sqlite_sha256']
 with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:trace=analyze(conn,'dense_native_sample',warmup_steps=5)
 assert not trace['orphan_correlations'];steps=iter(trace['steps']);uid=ref['fake_uid'];profile=exp['profile_sha256']
result={}
for step in steps:
 o=step_ordinal(step['label']);assert step['label']==f'dense_native_sample|rank=1|sample={o}'
 if o<5:continue
 acts=[x for x in step['activities'] if x['kind']=='compute' and x['op'] in ops];total=summarize(acts)['active_ms'];assert abs(total-rows[o]['actual_ms' if native else 'predicted_ms'])<1e-9;groups={}
 for op in sorted({x['op'] for x in acts}):
  a=[x for x in acts if x['op']==op];times=summarize(a); groups[op]=dict(summed_activity_ms=sum(x['end_ns']-x['start_ns'] for x in a)/1e6,active_ms=times['active_ms'],activities=dict(collections.Counter(x['activity'] for x in a)),commands=len({x['cmd_uid'] for x in a}))
 overlap=sum(g['active_ms'] for g in groups.values())-total;assert overlap>=-1e-9;result[o]=dict(active_ms=total,group_ms_sum_minus_union=overlap,operators=groups)
if native:assert not proc.stdout.read(1) and proc.wait()==0
assert sorted(result)==list(range(5,15));print(json.dumps(dict(case=p['case'],rank=1,repetition=0,mode=mode,uid=uid,profile_sha256=profile,comparison_file_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),backward=result),allow_nan=False))
