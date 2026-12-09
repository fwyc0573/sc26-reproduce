"""Extract ordered launches for comparison at matching logical backward commands."""
import hashlib,json,pickle,sqlite3,subprocess,sys
from collections import defaultdict
from pathlib import Path
from analyze_nsys_launches import analyze,step_ordinal
s=Path(__file__).resolve().parent;q=s.parent;mode=sys.argv[1];assert mode in ('native','on_nvtx');n=q/'expert-release/nvtx';j=q/'expert-fake-rank1';read=lambda f:json.loads(Path(f).read_bytes());t=Path(read(j/'plan.json')['plan_path']).parent;f=t/'phase_m_qwen_expert_replicas_20261209_rank1_fake_command_compute.json';entry,=[v for v in read(f)['modes'] if v['mode']=='on_nvtx']
if mode=='native':
    m=read(n/'repetition0_nvtx.export.json');db=Path(m['database']);uid=m['uid'];profile=m['sha256'];assert uid==entry['native_uid'] and profile==entry['native_profile_sha256'] and db.stat().st_size==m['sqlite_bytes'];child=subprocess.Popen([sys.executable,'-B',str(n/'native-rank-steps.py'),'0','1'],stdout=subprocess.PIPE);steps=(pickle.load(child.stdout) for _ in range(15))
else:
    db=j/'on_nvtx.sqlite';m=read(j/'on_nvtx.export.json');uid=entry['fake_uid'];profile=m['profile_sha256'];assert profile==entry['fake_profile_sha256'];
    with db.open('rb') as data:assert hashlib.file_digest(data,'sha256').hexdigest()==m['sqlite_sha256']
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:analysis=analyze(conn,'dense_native_sample',warmup_steps=5)
    assert not analysis['orphan_correlations'];steps=iter(analysis['steps'])
conn=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True);tags={}; nodes=defaultdict(list)
for b,e,tid,text in conn.execute("select n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on s.id=n.textId where end>start and coalesce(n.text,s.value) like 'cmd_trace|rank=1|op=backward_step|%'"):
    fields=dict(part.split('=',1) for part in text.split('|')[1:]);
    if 'autograd_node' in fields and 'phase' not in fields:nodes[fields['cmd_uid'],tid].append((b,e,fields['autograd_node']))
    if set(fields)=={'rank','op','state','stage','batch','iter','cmd_uid'}:
        cid=fields.pop('cmd_uid');assert cid not in tags;tags[cid]=(b,e,tid,fields)
records={};sigs={}
for step in steps:
    ordinal=step_ordinal(step['label']); assert step['label']==f'dense_native_sample|rank=1|sample={ordinal}'
    if ordinal not in (5,7,13):continue
    kernel={a['activity_id']:a for a in step['activities'] if a['activity']=='kernel' and a['kind']=='compute' and a['op']=='backward_step'};wanted=sorted(kernel);entries=defaultdict(list)
    for i in range(0,len(wanted),400):
        ids=wanted[i:i+400];sql='select k.rowid,k.start,k.end,k.streamId,k.correlationId,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where k.rowid in ('+','.join('?' for _ in ids)+')'
        for rid,b,e,stream,corr,name,*dims in conn.execute(sql,ids):
            a=kernel[rid];cid=a['cmd_uid'];begin,end,tid,tag=tags[cid];assert int(tag['iter'])==ordinal and (b,e,stream,corr)==(a['start_ns'],a['end_ns'],a['stream'],a['correlation_id']) and begin<=a['launch_ns']<end and b>=a['launch_ns'];key='|'.join(tag[k] for k in ('iter','stage','state','batch'));sig=None;node=None
            if name.startswith('nvjet_'):
                child_nodes=[(e-b,nm) for b,e,nm in nodes[cid,a['launch_tid']] if b<=a['launch_ns']<e];assert child_nodes,(key,name,a['launch_tid']);node=min(child_nodes)[1]
                tup=(name,*dims);sig=sigs.setdefault(tup,len(sigs))
            entries[key].append((a['launch_ns'],b,e,stream,rid,a['launch_tid'],node,sig))
    assert len(entries)==8 and sum(map(len,entries.values()))==len(kernel)
    for key,rows in entries.items():
        rows.sort();assert len({r[0] for r in rows})==len(rows) and key not in records;records[key]=[[i,*a] for i,a in enumerate(rows) if a[-1] is not None]
conn.close()
if mode=='native':assert not child.stdout.read(1) and child.wait()==0
assert len(records)==24;print(json.dumps(dict(uid=uid,profile_sha256=profile,mode=mode,signatures=[k for k in sigs],commands=records),separators=(',',':')))
