"""Measure native communication-kernel coverage during the union of matched launch-to-start intervals."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sqlite3,sys
s=Path(__file__).resolve().parent;q=s.parent;rd=lambda f:json.loads(Path(f).read_bytes());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();n=q/'expert-release/nvtx';m=rd(n/'repetition0_nvtx.export.json');db=Path(m['database']);a,b=(rd(s/(k+'.autograd.json')) for k in ('native','on_nvtx'));parent=rd(s/'matched-autograd.json');assert m['uid']==a['uid']==parent['native_uid'] and m['sha256']==a['profile_sha256']==parent['native_profile_sha256'];census=rd(n/'repetition0_nvtx.rank1.json');assert census['profile_sha256']==m['sha256'] and census['pid'];pid=census['pid'];conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True);output={}
for o,z in parent['samples'].items():
    pairs={};clips=[]
    for cmd,x in a['commands'].items():
        if cmd.split('|')[0]!=o:continue
        y=b['commands'][cmd];assert [(a['signatures'][r[-1]],r[-2]) for r in x]==[(b['signatures'][r[-1]],r[-2]) for r in y]
        for j in range(1,len(x)):
            if not all(t[j][0]==t[j-1][0]+1 and t[j][4]!=t[j-1][4] and t[j][6]==t[j-1][6] for t in (x,y)):continue
            v=x[j-1];assert v[2]>v[1] and v[5] not in pairs and v[-2]=='_GroupedLinearBackward';pairs[v[5]]=list(v);clips.append((v[1],v[2]));
    assert len(clips)==z['pair_count'];events=defaultdict(Counter);ids={};names=Counter();devices=set();start=min(b for b,e in clips);end=max(e for b,e in clips)
    for t,u in clips:events[t]['window']+=1;events[u]['window']-=1
    for rid,t,u,dev,stream,nm in conn.execute('select k.rowid,k.start,k.end,k.deviceId,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.globalPid=? and k.start<=? and k.end>=?',(pid,end,start)):
        assert nm and u>t;label='nccl' if nm.lower().startswith('nccl') else 'other';events[t][label]+=1;events[u][label]-=1;devices.add(dev)
        if rid in pairs:assert (t,u,stream)==tuple(pairs[rid][2:5]);ids[rid]=nm
        if label=='nccl':names[nm]+=1
    assert len(devices)==1 and set(ids)==set(pairs) and all(nm.startswith('nvjet_') for nm in ids.values());cur=Counter();tot=Counter();weighted=Counter();last=None
    for tick,changes in sorted(events.items()):
        if last is not None and cur['window']>0:
            label='both' if cur['other'] and cur['nccl'] else 'nccl_only' if cur['nccl'] else 'other_only' if cur['other'] else 'no_recorded_kernel';dt=tick-last;tot[label]+=dt;weighted[label]+=dt*cur['window']
        cur.update(changes);assert min(cur.values())>=0;last=tick
    assert not any(cur.values()) and sum(weighted.values())==sum(e-b for b,e in clips)==z['measures']['previous_launch_to_gpu_start']['native_sum_ns'];output[o]=dict(pairs=len(pairs),unweighted_union_ns=sum(tot.values()),interval_ns=dict(tot),per_pair_total_ns=dict(weighted),nccl_kernel_names=dict(names),device=next(iter(devices)),pid=pid,scope='NCCL identifies the recorded demangled kernel name prefix. No trace of remote peer readiness or causal attribution.')
conn.close();print(json.dumps(dict(uid=a['uid'],profile_sha256=m['sha256'],matched_comparison_sha256=sha(s/'matched-autograd.json'),hypothesis='Test whether recorded local NCCL kernels cover a majority of both the union and the pair-weighted native launch-to-start intervals on each selected ordinal. Do not assign peer waits from coexistence.',samples=output),indent=2))
