"""Count three recorded blocking CUDA APIs within the original same-thread Qwen backward ranges."""
from collections import Counter, defaultdict
import hashlib, json, sqlite3, sys
from pathlib import Path

q=Path(sys.argv[1]);case,mode=sys.argv[2:];prefix={'expert_replicas':'expert','tensor_parallel':'tp'}[case];native=mode=='native';assert native or mode in ('nvtx','on_nvtx');rd=lambda f:json.loads(Path(f).read_bytes());j=q/(prefix+'-fake-rank1');t=Path(rd(j/'plan.json')['plan_path']).parent;source=t/f'phase_m_qwen_{case}_20261209_rank1_fake_command_compute.json';earlier=rd(source)['modes'];reference=earlier[0] if native else next(v for v in earlier if v['mode']==mode)
if native:
 n=q/(prefix+'-release')/'nvtx';meta=rd(n/'repetition0_nvtx.export.json');db=Path(meta['database']);profile=meta['sha256'];uid=meta['uid'];assert (uid,profile)==(reference['native_uid'],reference['native_profile_sha256']) and db.stat().st_size==meta['sqlite_bytes']
else:
 db=j/(mode+'.sqlite');meta=rd(j/(mode+'.export.json'));uid=reference['fake_uid'];profile=meta['profile_sha256'];assert profile==reference['fake_profile_sha256']
 with db.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sqlite_sha256']
conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True);names=('cudaDeviceSynchronize','cudaEventSynchronize','cudaStreamSynchronize');ranges=defaultdict(list);steps={}
for a,b,tid,text in conn.execute("select start,end,globalTid,coalesce(text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where end>start and (coalesce(text,s.value) like 'dense_native_sample|rank=1|sample=%' or coalesce(text,s.value) like 'cmd_trace|rank=1|op=backward_step|%')"):
 tag,*fields=text.split('|');d=dict(kv.split('=',1) for kv in fields);assert d['rank']=='1'
 if tag=='dense_native_sample':o=int(d['sample']);assert o not in steps;steps[o]=(a,b,tid)
 else:ranges[tid].append((a,b,d))
assert sorted(steps)==list(range(15));terms={};result={}
for sid,value in conn.execute("select id,value from StringIds where value like 'cuda%Synchronize%'"):
 base=value.split('_v')[0];
 if base in names:terms[sid]=base
assert terms;active={v[2] for v in steps.values()};assert len(active)==1;tid=next(iter(active));calls=list(conn.execute('select start,end,correlationId,nameId,returnValue from CUPTI_ACTIVITY_KIND_RUNTIME where globalTid=? and nameId in ('+','.join('?' for _ in terms)+') order by start',(tid,*terms)));assert all(b>=a for a,b,*rest in calls)
for o in range(5,15):
 a,b,_=steps[o];rr=[x for x in ranges[tid] if a<=x[0] and x[1]<=b];parents=sorted((p for p in rr if 'phase' not in p[2]), key=lambda x:x[0]);assert parents and all(x[1]<=y[0] for x,y in zip(parents,parents[1:]));children=defaultdict(list)
 for f,g,d in rr:
  if 'phase' not in d:continue
  pp,=(x for x in parents if x[2]['cmd_uid']==d['cmd_uid'] and x[0]<=f<=g<=x[1]);children[d['cmd_uid']].append((f,g,d['phase']))
 counts=Counter();time_ns=Counter();examples={};foreign=0
 for start,end,corr,idx,rc in calls:
  if not a<=start<b:continue
  match=[p for p in parents if p[0]<=start<p[1]]
  if not match:foreign+=1;continue
  assert len(match)==1 and rc==0 and end<=match[0][1];cs=sorted((x for x in children[match[0][2]['cmd_uid']] if x[0]<=start<x[1]),key=lambda x:(x[1]-x[0]));scope=cs[0][2] if cs else 'parent_only';assert not cs or end<=cs[0][1];key=scope+'|'+terms[idx];counts[key]+=1;time_ns[key]+=end-start
  if key not in examples:examples[key]=dict(start_ns=start,end_ns=end,correlation_id=corr,cmd_uid=match[0][2]['cmd_uid'])
 result[o]=dict(backward_commands=len(parents),captured_child_phases=sorted({i[2] for parts in children.values() for i in parts}),counts=dict(counts),inclusive_api_ns=dict(time_ns),example=examples,same_thread_sync_calls_outside_backward=foreign)
conn.close();print(json.dumps(dict(case=case,rank=1,repetition=0,mode=mode,uid=uid,profile_sha256=profile,prior_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),host_tid=tid,queried_apis=names,samples=result)))
