"""Compare within-compute overlap with concurrent NCCL device intervals on the same native GPU."""
from pathlib import Path
from bisect import bisect_right
import json,pickle,sqlite3,subprocess,sys,hashlib
from analyze_nsys_launches import breakdown,step_ordinal

def union(segments):
    out=[]
    for a,b in sorted(segments):
        if out and out[-1][1]>=a:out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out

q=Path(sys.argv[1]); v=q/'tp-release/nvtx'; read=lambda p:json.loads(p.read_bytes());p=read(q/'tp-strict-rank2/plan.json');t=Path(p['plan_path']).parent;rank=p['rank'];assert rank==2 and p['case']=='tensor_parallel'; n=t/'phase_m_qwen_tensor_parallel_20261209_compute_rep0.json';source=read(n);selfile=v/'repetition0_nvtx.rank2.json';sel=read(selfile);meta=read(v/'repetition0_nvtx.export.json');assert (sel['uid'],sel['profile_sha256'])==(meta['uid'],meta['sha256'])==(source['uid'],source['profile_sha256']); cov=read(t/'phase_m_qwen_nonoverlap_20261209_native_overlap_coverage.json');case,=[x for x in cov['cases'] if x['case']==p['case']];row,=[x for x in case['rows'] if (x['rank'],x['repetition'])==(rank,0)];assert row['below_one_ms_ordinals']==[8,9] and case['native_uid']==sel['uid'];act={x['ordinal']:x for x in row['samples']};db=Path(meta['database']);assert db.stat().st_size==meta['sqlite_bytes'];pid=sel['pid'];conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True);dev,=conn.execute('select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL where globalPid=?',(pid,));name,uuid=conn.execute('select name,uuid from TARGET_INFO_GPU where id=?',dev).fetchone();assert name=='NVIDIA H800';nccl=union(conn.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.globalPid=? and k.deviceId=? and lower(s.value) like 'nccl%'",(pid,dev[0])));assert nccl;ends=[b for _,b in nccl];reader=v/'native-rank-steps.py';rows=[]
with subprocess.Popen([sys.executable,'-B',str(reader),'0',str(rank)],stdout=subprocess.PIPE) as proc:
    for i in range(15):
        step=pickle.load(proc.stdout);assert step_ordinal(step['label'])==i and step['label']==f'dense_native_sample|rank={rank}|sample={i}'
        if i<5:continue
        segments=[(a['start_ns'],a['end_ns']) for a in step['activities'] if a['kind']=='compute']; merged=union(segments);s=sum(b-a for a,b in segments);active=sum(b-a for a,b in merged);assert s==act[i]['activity_ns'] and active==act[i]['active_ns']; overlap=0
        for a,b in merged:
            j=bisect_right(ends,a)
            while j<len(nccl) and nccl[j][0]<b:
                lo,hi=nccl[j];overlap+=min(b,hi)-max(a,lo);j+=1
        assert 0<=overlap<=active;rows.append(dict(ordinal=i,compute_sum_ns=s,compute_union_ns=active,within_compute_overlap_ns=s-active,concurrent_named_nccl_ns=overlap,compute_without_named_nccl_ns=active-overlap))
    assert not proc.stdout.read(1) and proc.wait()==0
assert [r['ordinal'] for r in rows]==list(range(5,15));print(json.dumps(dict(case=p['case'],rank=rank,repetition=0,uid=meta['uid'],profile_sha256=meta['sha256'],native_compute_sha256=hashlib.sha256(n.read_bytes()).hexdigest(),per_rank_reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),device_id=dev[0],uuid=uuid,model=name,pid=pid,rows=rows,scope='Union intersection on one physical GPU: explicit-command compute compared with every same-process kernel whose Nsight short name starts with nccl, regardless of its enclosing command. Elapsed kernel presence does not distinguish waiting from transfer or give a peer arrival timestamp.'),indent=2))
