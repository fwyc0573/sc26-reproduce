"""Test the Qwen stream-order predicate on a real, deliberately reused CUDA event."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from late_peer_profile import (EventRecordings, Missing, ProcessDependencies, breakdown, calls, columns,
                               contained, need, one, record_activities, wait_activity)
from analyze_nsys_launches import cuda_operation, compatible_launch
from read_qwen_bucket_profile import device_edge


def inspect(db):
    labels = 'coalesce(n.text,s.value)' if 'textId' in columns(db, 'NVTX_EVENTS') else 'n.text'
    join = 'left join StringIds s on s.id=n.textId' if 'textId' in columns(db, 'NVTX_EVENTS') else ''
    ranges = {}
    for name, tid, start, end in db.execute(f'select {labels},n.globalTid,n.start,n.end from NVTX_EVENTS n '
                                             f'{join} where {labels} like "sample:%" and n.end>n.start'):
        need(name not in ranges, 'duplicate sample range')
        ranges[name] = dict(tid=tid, start=start, end=end)
    pairs = ('flagged', 'overwritten', 'unlinked', 'same')
    need(set(ranges) == {'sample:warm', 'sample:foreign_record'} | {
        f'sample:{pair}:{role}' for pair in pairs for role in ('source', 'sink')}, 'incomplete sample ranges')
    pid = one({breakdown.derive_global_pid(v['tid']) for v in ranges.values()}, 'multiple sampled processes')
    deps = ProcessDependencies(db, pid)
    recordings = EventRecordings(db, pid, dependencies=deps)
    tids = {t for table in deps.apis for t, in db.execute(f'select distinct globalTid from {table} '
                                                            'where (globalTid & ?)=?', (~breakdown.GLOBAL_TID_LOCAL_MASK,pid))}
    start, end = min(v['start'] for v in ranges.values()), max(v['end'] for v in ranges.values())
    apis = [a for tid in tids for a in calls(db, dict(tid=tid,start=start,end=end))]

    def node(scope):
        launch = one((a for a in apis if contained(a,scope) and compatible_launch('kernel',a['name'])),
                     'kernel launch not unique in sample range')
        owner = deps.launch_owner(pid,launch['corr'],'kernel')
        need(owner and (owner['table'],owner['rowid']) == (launch['table'],launch['rowid']), 'unbound kernel API')
        row = one(db.execute('select k.start,k.end,k.contextId,k.deviceId,k.streamId,s.value '
                             'from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName '
                             'where k.globalPid=? and k.correlationId=?',(pid,launch['corr'])), 'ambiguous sampled kernel')
        need('write_sample' in row[5], 'foreign sampled kernel')
        return dict(zip(('start','end','context','device','stream','name'),row),api=launch)

    results = {}
    for pair in pairs:
        a,b = [node(ranges[f'sample:{pair}:{r}']) for r in ('source','sink')]
        api_rows = []
        for call in apis:
            op = cuda_operation(call['name'])
            if not a['api']['end'] <= call['start'] <= call['end'] <= b['api']['start'] or op not in (
                    'EventRecord','EventRecordWithFlags','StreamWaitEvent'):
                continue
            record = op != 'StreamWaitEvent'
            info = dict(op=op,tid=call['tid'],corr=call['corr'],table=call['table'],result=call['result'],
                        start=call['start'],end=call['end'],
                        instance=recordings.instance(recordings.instances if record else recordings.wait_instances,call['corr']))
            try:
                if record:
                    info['targets']=record_activities(db,pid,call)
                else:
                    wait=wait_activity(db,(pid>>24)&0xffffff,call,'missing wait activity')
                    info['targets']=[(wait['context'],wait['device'],wait['stream'],wait['event'])]
            except Missing as err:
                info['reason']=str(err)
            api_rows.append(info)
        try:
            edge=device_edge(db,pid,a,b,apis,deps,recordings)
        except Missing as err:
            edge=dict(kind='unknown',reason=str(err))
        results[pair]=dict(source=a,sink=b,api=sorted(api_rows,key=lambda x:x['start']),edge=edge)

    positive, overwritten = (results[k]['api'] for k in ('flagged','overwritten'))
    def match(row):
        return row['result']==0 and type(row['instance']) is int and row['instance'] not in (-1,0xffffffff) and len(row.get('targets',[]))==1
    def target(row):return row['targets'][0]
    same_object=False
    if ([r['op'] for r in positive]==['EventRecordWithFlags','StreamWaitEvent'] and
        [r['op'] for r in overwritten]==['EventRecordWithFlags','EventRecord','StreamWaitEvent'] and
        all(match(r) for r in positive+overwritten)):
        p,w=positive; orig,other,consumed=overwritten;foreign=ranges['sample:foreign_record']
        same_object=(all((target(r)[0],target(r)[1],target(r)[3])==(target(p)[0],target(p)[1],target(p)[3]) for r in positive+overwritten)
                     and p['instance']==w['instance'] and other['instance']==consumed['instance']
                     and len({p['instance'],orig['instance'],other['instance']})==3 and orig['tid']!=other['tid']
                     and contained(other,foreign) and orig['end']<=other['start']<=other['end']<=consumed['start']
                     and target(orig)[2]==results['overwritten']['source']['stream'] and target(orig)[2]!=target(other)[2])
    kinds={key:row['edge']['kind'] for key,row in results.items()}
    passed=same_object and kinds==dict(flagged='record_wait',overwritten='unknown',unlinked='unknown',same='same_stream_order')
    return dict(capability='observed' if passed else 'unknown',cases=results,matched_generations=same_object,
                scope='CUDA event-sampling capability only; no Qwen operands, native backend or timing acceptance.')


def read(path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as db:
        try:return inspect(db)
        except (Missing,sqlite3.Error) as err:return dict(capability='unknown',reason=str(err))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path); parser.add_argument('output',type=Path); args=parser.parse_args()
    with args.output.open('x') as out:json.dump(read(args.profile),out,indent=2);out.write('\n')
