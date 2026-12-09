"""Compare the two original rank-four profiles for the selected non-overlap case with the frozen per-ordinal forecast."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys

from analyze_nsys_launches import analyze, step_ordinal
from analyze_target_dense_q6 import Inputs, capture_residual_policy
from target_dense_residuals import explain_fake
from target_timing_admission import canonical_sha256
from target_timing_cases import get_case

j=Path(sys.argv[1]).resolve()
q=j.parent
read=lambda path:json.loads(Path(path).read_bytes())
sha=lambda blob:hashlib.sha256(blob).hexdigest()
p=read(j/'plan.json'); r=Path(p['plan_path']).parent; c=r.parents[1]
reference=r/'phase_m_qwen_nonoverlap_20261209_fake_profile_preflight.json'
original=subprocess.check_output(['git','-C',str(c),'show','b66283d:'+str(reference.relative_to(c))]); assert original==reference.read_bytes()
forecast,=[v for v in json.loads(original)['cases'] if v['case']==p['case']];assert forecast==read(q/(p['case']+'-prospective-fake.json')) and forecast['observed_profile_count']==0
rank=p['rank']; unit,=[u for u in forecast['units'] if u['rank']==rank];assert rank==4 and unit['plan']==canonical_sha256(p)==read(j/'cpu-prepared.json')['canonical_plan']; assert unit['expected_per_profiled_step']=={'kernel':25,'memcpy':9}; assert unit['work_directory']==p['cloud_directory'] and unit['qualified_input_sha256']==p['configuration_matching']['qualification_sha256']; case=get_case(p['case']); history=r/forecast['historical_fake_policy']; hist=read(history); assert sha(history.read_bytes())==forecast['historical_fake_policy_sha256']
assert capture_residual_policy(Inputs(j),case,'fake',None,p) is None
try: capture_residual_policy(Inputs(j),case,'fake',history,p)
except ValueError as err:assert str(err)==unit['historical_fake_refusal']
else:raise AssertionError('the historical policy must be rejected')
pins={row['executed']:row['current_sha256'] for row in unit['capture_source_checks']};assert len(pins)==len(hist['source_sha256']) and all(p['source_sha256'][k]==v==sha(Path(k).read_bytes()) for k,v in pins.items()); assert {g['group']:g['counts_by_rank'][str(rank)] for g in hist['groups']}==unit['expected_group_counts']
# These are the old selectors under their new source identities, solely for testing the prediction.
shapes=dict(hist,source_sha256=pins,evidence='Diagnostic test only: rank 4 rep0, selectors/counts frozen in b66283d before either original profile.')
assert capture_residual_policy(Inputs(j),case,'fake',shapes,p)==shapes
mode=sys.argv[2]
if mode=='plan':print(json.dumps({'rank':rank,'plan':unit['plan'],'forecast_sha256':sha(original),'groups':len(hist['groups']),'per_measured_step':unit['expected_per_profiled_step'],'historical_policy_accepted':False}));sys.exit(0)
assert mode in ('nvtx','on_nvtx')
proof=read(Path(p['plan_path']).with_name(Path(p['plan_path']).stem.removesuffix('_plan')+'_verified.json'));receipt=read(p['receipt_path']);b=read(p['local_report']);cmd,=[v for v in p['commands'] if v['mode']==mode];fact=proof['artifacts'][mode]['profile']; assert proof['passed'] and proof['uid']==receipt['uid']==b['owner']['uid'] and proof['plan_sha256']==unit['plan'] and proof['rank']==rank and proof['phase']=='Succeeded' and fact['path']==cmd['profile']; root=Path(p['cloud_directory']);src=Path(fact['path']);assert src.is_relative_to(root) and '..' not in src.parts
raw=j/(mode+'.nsys-rep'); db=j/(mode+'.sqlite');remote='''from pathlib import Path
import sys, os, pwd, shutil
root=Path('/mnt/ws-jfs/ycfeng'); p=root/Path(sys.argv[1]).relative_to('/mnt/codesign-exp/ycfeng');assert p.resolve(strict=True)==p and os.path.ismount(root.parent) and pwd.getpwuid(os.getuid()).pw_name=='i-fengyicheng'
with p.open('rb') as f:shutil.copyfileobj(f,sys.stdout.buffer)'''
if not raw.exists():
 with raw.open('xb') as out:subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','shai-ycfeng',shlex.join(['python3','-',str(src)])],input=remote.encode(),stdout=out,check=True,timeout=60)
assert raw.stat().st_size==fact['bytes'] and sha(raw.read_bytes())==fact['sha256']; ns=q.parent/'qwen-event-sample/nsight/opt/nvidia/nsight-systems/2025.5.2/bin/nsys'
export=j/(mode+'.export.json')
if not export.is_file():
 assert not db.exists()
 with (j/(mode+'.export.log')).open('x') as out:subprocess.run([ns,'export','--type=sqlite','--output='+str(db),str(raw)],stdout=out,stderr=subprocess.STDOUT,check=True,timeout=60)
 export.open('x').write(json.dumps(dict(profile_sha256=fact['sha256'],sqlite_sha256=sha(db.read_bytes())))+'\n')
meta=read(export);assert meta=={'profile_sha256':fact['sha256'],'sqlite_sha256':sha(db.read_bytes())}
with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as conn:
 obs=analyze(conn,'dense_native_sample',warmup_steps=p['protocol']['warmup_steps'])
 devices=[dict(id=i,name=n,uuid=u,kernels=count) for i,n,u,count in conn.execute('SELECT g.id,g.name,g.uuid,count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN TARGET_INFO_GPU g ON g.id=k.deviceId GROUP BY g.id,g.name,g.uuid')]
 kernel_count,=conn.execute('SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
board=proof['placement'];same_board=(len(devices)==1 and devices[0]['kernels']==kernel_count and kernel_count>0 and devices[0]['name']==board['runtime']['model'] and devices[0]['uuid'].lower().removeprefix('gpu-')==board['uuid'].lower().removeprefix('gpu-'))
samples=[]; seen=set(); scoped=Counter(); group_totals={g:Counter() for g in unit['expected_group_counts']};ids=lambda acts:[[v['activity'],v['activity_id'],v['correlation_id']] for v in acts]
for step in obs['steps']:
 ordinal=step_ordinal(step['label']); parsed=dict(k.split('=',1) for k in step['label'].split('|')[1:]);assert int(parsed['rank'])==rank
 if ordinal<p['protocol']['warmup_steps']:continue
 result=explain_fake(step,rank,shapes); unknown=Counter(v['activity'] for v in step['unknown_activities']);scoped.update(unknown)
 groups={g['group']:{'expected':g['expected_counts'],'actual':g['counts'],'exact':g['exact_counts'],'activities':ids(g['activities'])} for g in result['groups']};unassigned=ids(result['unexplained_activities']);identified=[v for g in groups.values() for v in g['activities']]+unassigned; actual=ids(step['unknown_activities']);assert Counter(map(tuple,actual))==Counter(map(tuple,identified)); keys={(v[0],v[1]) for v in actual};assert len(keys)==len(actual) and not seen.intersection(keys);seen.update(keys)
 for k,g in groups.items():group_totals[k].update(g['actual']); assert g['expected']==unit['expected_group_counts'][k]
 assert set(groups)==set(unit['expected_group_counts']); samples.append(dict(ordinal=ordinal,label=step['label'],explicit_activity_count=len(step['activities']),out_of_command_counts=dict(unknown),groups=groups,unassigned=unassigned,unexplained_by_provenance=result['unexplained_by_provenance'],matches_prediction=result['qualified'] and unknown==Counter(unit['expected_per_profiled_step'])))
coverage=[s['label'] for s in obs['steps']]; complete=sorted(step_ordinal(v) for v in coverage)==list(range(15)) and sorted(s['ordinal'] for s in samples)==list(range(5,15)); matched=sum(s['matches_prediction'] for s in samples);res=dict(uid=proof['uid'],replica_uid=proof['replica_uid'],case=case.name,rank=rank,repetition=cmd['repetition'],mode=mode,profile=fact,sqlite_sha256=meta['sqlite_sha256'],forecast_sha256=sha(original),plan_sha256=unit['plan'],capture_source_sha256=pins,historical_policy_refusal=unit['historical_fake_refusal'],expected_per_step=unit['expected_per_profiled_step'],explicit_step_labels=coverage,all_expected_ordinals=complete,profile_kernel_devices=devices,kernels=kernel_count,same_device_as_worker=same_board,orphan_correlations=obs['orphan_correlations'],orphans_before_window=obs['orphans_before_window'],orphans_after_window=obs['orphans_after_window'],distinct_measured_activities=len(seen),out_of_command_counts=dict(scoped),counts_by_group=group_totals,matched_samples=matched,samples=samples,prediction_matched=complete and matched==10 and not obs['orphan_correlations'],formal_accuracy=False,registered_policy=False)
with (j/(mode+'.comparison.json')).open('x') as out:json.dump(res,out,separators=(',',':'),allow_nan=False);out.write('\n')
print(json.dumps({k:res[k] for k in ('uid','mode','matched_samples','all_expected_ordinals','out_of_command_counts','prediction_matched')}))
