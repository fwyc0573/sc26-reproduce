"""Attribute the native backward activity overlap to disjoint intervals of exact recorded names."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,hashlib,json,pickle,sqlite3,subprocess,sys
q=Path(sys.argv[1]);d=q/'expert-overlap-names';n=q/'expert-release/nvtx';r=Path(json.loads((q/'expert-fake-rank1/plan.json').read_text())['plan_path']).parent
read=lambda f:json.loads(f.read_bytes()); sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
manifest=r/'phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_signatures.json.gz';scope=read(r/'phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_streams.json');sig=json.loads(gzip.decompress(manifest.read_bytes()));native=sig['native'];meta=read(n/'repetition0_nvtx.export.json');assert meta['uid']==native['uid'] and meta['sha256']==native['profile_sha256'];assert (d/'hypothesis.txt').stat().st_size
child=subprocess.Popen([sys.executable,'-B',str(n/'native-rank-steps.py'),'0','1'],stdout=subprocess.PIPE); db=Path(meta['database']);assert db.stat().st_size==meta['sqlite_bytes'];conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True);results={}
for ordinal in range(15):
    step=pickle.load(child.stdout);assert step['label']==f'dense_native_sample|rank=1|sample={ordinal}';key=str(ordinal)
    if key not in native['backward']:continue
    old=native['backward'][key];a=[x for x in step['activities'] if x['kind']=='compute' and x['op']=='backward_step']; kernels={x['activity_id']:x for x in a if x['activity']=='kernel'}; idx=sorted(kernels); names={}; grouped=Counter()
    for i in range(0,len(idx),400):
        block=idx[i:i+400]; sql='select k.rowid,k.start,k.end,k.streamId,k.correlationId,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.rowid in ('+','.join('?' for _ in block)+')'
        for rid,b,e,stream,corr,*rest in conn.execute(sql,block):
            v=kernels[rid];assert (b,e,stream,corr)==(v['start_ns'],v['end_ns'],v['stream'],v['correlation_id']);nm=rest[-1];names[rid]=nm;grouped[nm,tuple(rest[:-1])]+=1
    assert grouped==Counter({(s['name'],tuple(s['grid_block'])):s['calls'] for s in old['kernel_signatures']});events=defaultdict(list)
    for x in a:
        ident=(x['activity'],x['activity_id']);name=names[x['activity_id']] if x['activity']=='kernel' else x['activity'];assert x['end_ns']>x['start_ns'];z=(ident,name,x['stream'],x['cmd_uid']);events[x['start_ns']].append((1,z));events[x['end_ns']].append((-1,z))
    last=None;active={};cost=Counter();combos=Counter();union=0;total=0;overlap_commands=Counter();intervals=Counter();example={}
    for tick,changes in sorted(events.items()):
        if last is not None and active:
            span=tick-last;k=len(active);total+=k*span;union+=span
            if k>1:
                labels=tuple(sorted(v[1] for v in active.values()));assert len({v[2] for v in active.values()})==k
                cat=('nvjet_only' if all(x.startswith('nvjet_') for x in labels) else 'nvjet_and_other' if any(x.startswith('nvjet_') for x in labels) else 'other_only');savings=span*(k-1);cost[cat]+=savings;combos[labels]+=savings;intervals[cat]+=span;scope_label='one_command' if len({v[3] for v in active.values()})==1 else 'multiple_commands';overlap_commands[scope_label]+=savings
                if cat not in example:example[cat]={'start_ns':last,'end_ns':tick,'activities':list(active.values())}
        for sign,z in sorted(changes,key=lambda x:x[0]):
            if sign<0:assert active.pop(z[0])==z
            else:assert z[0] not in active;active[z[0]]=z
        last=tick
    assert not active and total-union==sum(cost.values())==sum(combos.values()) and union==round(old['active_ms']*1e6) and total==round(old['sum_ms']*1e6) and total-union>0
    assert all(round(sig[m]['backward'][key]['overlap_ms']*1e6)==0 for m in ('on_nvtx','nvtx'))
    results[key]=dict(activities=len(a),union_ns=union,sum_ns=total,overlap_ns=total-union,extra_concurrent_ns=dict(cost),wall_ns_with_overlap=dict(intervals),overlap_by_command_ns=dict(overlap_commands),majority_nvjet_only=cost['nvjet_only']*2>total-union,share_nvjet_only=cost['nvjet_only']/(total-union),top_exact_name_combinations=[dict(names=names,extra_concurrent_ns=ns) for names,ns in combos.most_common(5)],example=example)
assert not child.stdout.read(1) and child.wait()==0 and set(results)=={'5','7','13'};conn.close();print(json.dumps(dict(case='expert_replicas',rank=1,rep=0,uid=meta['uid'],profile_sha256=meta['sha256'],signature_manifest_sha256=sha(manifest),hypothesis=(d/'hypothesis.txt').read_text().strip(),samples=results),allow_nan=False))
