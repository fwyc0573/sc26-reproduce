"""Compare enqueue margins only for identical ordered kernel signatures in the same command."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import hashlib,json,sys
s=Path(sys.argv[1]);read=lambda f:json.loads(Path(f).read_bytes());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest(); assert all((s/(mode+'.autograd.exit')).read_text().strip()=='0' for mode in ('native','on_nvtx'));a,b=(read(s/(mode+'.autograd.json')) for mode in ('native','on_nvtx'));assert set(a['commands'])==set(b['commands']) and len(a['commands'])==24
samples=defaultdict(lambda:{'matching_command_sequences':0,'different_sequences':[],'pairs':[],'commands':[]}); measures=('previous_launch_to_gpu_start','previous_kernel_duration','host_launch_entry_spacing','previous_gpu_end_minus_next_launch_entry')
for key in sorted(a['commands']):
    group=samples[key.split('|')[0]];x,y=a['commands'][key],b['commands'][key];sig=lambda z,rows:[(z['signatures'][v[-1]],v[-2]) for v in rows];assert x and y
    if sig(a,x)!=sig(b,y):group['different_sequences'].append(dict(command=key,native_length=len(x),replay_length=len(y)));continue
    group['matching_command_sequences']+=1;used=0
    for i in range(1,len(x)):
        before=x[i-1],y[i-1];after=x[i],y[i];
        if any(v[0]!=u[0]+1 or v[4]==u[4] or v[6]!=u[6] for u,v in zip(before,after)):continue
        both=[];observed=[]
        for u,v in zip(before,after):
            pos,enter,start,end,stream,rid,thread,node,signature=u;space=v[1]-enter;lag=start-enter;duration=end-start;margin=end-v[1];assert margin==lag+duration-space and min(lag,duration,space)>=0;both.append((lag,duration,space,margin));observed.append(max(u[2],v[2])<min(u[3],v[3]))
        group['pairs'].append((both[0],both[1],observed));used+=1
    group['commands'].append({'key':key,'nvjet_kernel_count':len(x),'eligible_pairs':used})
result={}
for o,v in samples.items():
    pairs=v.pop('pairs');out=dict(**v,pair_count=len(pairs));result[o]=out
    if not pairs:continue
    stats={}
    for idx,name in enumerate(measures):
        n=[p[0][idx] for p in pairs];r=[p[1][idx] for p in pairs];stats[name]=dict(native_sum_ns=sum(n),replay_sum_ns=sum(r),native_mean_ns=sum(n)/len(n),replay_mean_ns=sum(r)/len(r),native_minus_replay_sum_ns=sum(n)-sum(r),native_median_ns=median(n),replay_median_ns=median(r));
    diffs=[stats[k]['native_minus_replay_sum_ns'] for k in measures];assert diffs[-1]==diffs[0]+diffs[1]-diffs[2];out.update(measures=stats,positive_margin_pairs={mode:sum(p[i][3]>0 for p in pairs) for i,mode in enumerate(('native','on_nvtx'))},actual_gpu_overlap_pairs={mode:sum(p[2][i] for p in pairs) for i,mode in enumerate(('native','on_nvtx'))})
print(json.dumps(dict(hypothesis=(s/'cadence-hypothesis.txt').read_text().strip(),native_uid=a['uid'],replay_uid=b['uid'],native_profile_sha256=a['profile_sha256'],replay_profile_sha256=b['profile_sha256'],inputs_sha256={m:sha(s/(m+'.autograd.json')) for m in ('native','on_nvtx')},samples=result,scope='Arithmetic of matched adjacent CUDA kernel launches, not a causal estimate or a timing correction.'),indent=2))
