"""Resolve GPU kernel names and launch dimensions for the observed backward outliers."""
import collections,hashlib,json,os,pickle,sqlite3,subprocess,sys
from pathlib import Path
from analyze_nsys_launches import analyze,step_ordinal,summarize
from target_timing_cases import get_case
q=Path(sys.argv[1]);mode=sys.argv[2];v=q/'expert-release/nvtx';j=q/'expert-fake-rank1';rd=lambda f:json.loads(Path(f).read_bytes());p=rd(j/'plan.json');r=Path(p['plan_path']).parent;src=r/'phase_m_qwen_expert_replicas_20261209_rank1_fake_command_compute.json';prior=rd(src)['modes']; assert len(prior)==2; rows={i['ordinal']:i for i in prior[0]['phases']['backward']['samples']}; ops=get_case(p['case']).phases['backward'];native=mode=='native'; assert native or mode in ('nvtx','on_nvtx'); assert sorted(x for x,i in rows.items() if not i['within_tolerance'])==[5,7,13];
if native:
 export=rd(v/'repetition0_nvtx.export.json');assert export['uid']==prior[0]['native_uid'] and export['sha256']==prior[0]['native_profile_sha256'];proc=subprocess.Popen([sys.executable,'-B',str(v/'native-rank-steps.py'),'0','1'],stdout=subprocess.PIPE); steps=(pickle.load(proc.stdout) for _ in range(15));uid=export['uid'];profile=export['sha256']
else:
 ref,=[a for a in prior if a['mode']==mode];rows={i['ordinal']:i for i in ref['phases']['backward']['samples']}; exp=rd(j/(mode+'.export.json'));assert exp['profile_sha256']==ref['fake_profile_sha256'];db=j/(mode+'.sqlite');
 with db.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==exp['sqlite_sha256']
 with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:trace=analyze(conn,'dense_native_sample',warmup_steps=5)
 assert not trace['orphan_correlations'];steps=iter(trace['steps']);uid=ref['fake_uid'];profile=exp['profile_sha256']
database=Path(export['database']) if native else db
conn=sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True)
tables={'kernel':'CUPTI_ACTIVITY_KIND_KERNEL','memcpy':'CUPTI_ACTIVITY_KIND_MEMCPY','memset':'CUPTI_ACTIVITY_KIND_MEMSET'}
boards=dict(conn.execute('select id,uuid from TARGET_INFO_GPU')); assert boards
result={}
for step in steps:
 o=step_ordinal(step['label']);assert step['label']==f'dense_native_sample|rank=1|sample={o}'
 if o not in (5,7,13):continue
 acts=[x for x in step['activities'] if x['kind']=='compute' and x['op']=='backward_step'];kernel={x['activity_id']:x for x in acts if x['activity']=='kernel'}; ids=sorted(kernel);groups={};seen=set()
 for start in range(0,len(ids),400):
  batch=ids[start:start+400];params=','.join('?' for _ in batch)
  sql=f'SELECT k.rowid,k.start,k.end,k.correlationId,d.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d ON d.id=k.demangledName WHERE k.rowid IN ({params})'
  for ident,begin,end,corr,name,*dims in conn.execute(sql,batch):
   x=kernel[ident];assert x['start_ns']==begin and x['end_ns']==end and x['correlation_id']==corr and ident not in seen and name;seen.add(ident);key=(name,tuple(dims)); bucket=groups.setdefault(key,[0,0]);bucket[0]+=1;bucket[1]+=end-begin
 assert seen==set(ids)
 identities=set(); streams={}; by_stream=collections.defaultdict(list)
 for activity in sorted({x['activity'] for x in acts}):
  indexed={x['activity_id']:x for x in acts if x['activity']==activity};idx=sorted(indexed)
  assert len(idx)==sum(x['activity']==activity for x in acts)
  for start in range(0,len(idx),400):
   part=idx[start:start+400]; qs=','.join('?' for _ in part)
   for rid,begin,end,dev,ctx,stream,pid,corr in conn.execute(f'select rowid,start,end,deviceId,contextId,streamId,globalPid,correlationId from {tables[activity]} where rowid in ({qs})',part):
    x=indexed[rid];assert (begin,end,corr,stream)==(x['start_ns'],x['end_ns'],x['correlation_id'],x['stream']);key=dev,ctx,stream,pid;assert (activity,rid) not in identities;identities.add((activity,rid));by_stream[key].append(x)
 assert len(identities)==len(acts) and len({key[0] for key in by_stream})==1
 for key,a in sorted(by_stream.items()):
  dev,ctx,stream,pid=key;times=summarize(a);streams[str(key)]=dict(device=dev,uuid=boards[dev],context=ctx,stream=stream,pid=pid,counts=dict(collections.Counter(x['activity'] for x in a)),active_ms=times['active_ms'],summed_ms=times['gpu_activity_ms'])
 other=[x for x in acts if x['activity']!='kernel'];active=summarize(acts)['active_ms'];total=sum(x['end_ns']-x['start_ns'] for x in acts)/1e6;memory=sum(x['end_ns']-x['start_ns'] for x in other)/1e6;assert abs(sum(row[1] for row in groups.values())/1e6+memory-total)<1e-8
 result[o]=dict(streams=streams,active_ms=active,sum_ms=total,memory_sum_ms=memory,overlap_ms=total-active,kernel_signatures=[dict(name=key[0],grid_block=key[1],calls=vals[0],summed_ns=vals[1]) for key,vals in sorted(groups.items())]);
conn.close()
if native:assert not proc.stdout.read(1) and proc.wait()==0
assert sorted(result)==[5,7,13];print(json.dumps(dict(case=p['case'],rank=1,repetition=0,mode=mode,uid=uid,profile_sha256=profile,comparison_file_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),backward=result),allow_nan=False))
