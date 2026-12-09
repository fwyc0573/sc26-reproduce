"""Exercise Nsight event-instance attribution and refusal on a controlled SQLite export."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

from read_qwen_bucket_profile import Missing, inspect, inspect_window


def fixture(evidence, operands, prefix, manifest_bytes):
    from observe_qwen_ep_exchange import exchange_record

    manifest = json.loads(manifest_bytes)
    original = exchange_record(evidence, manifest)
    selected = original['group_ordinal']
    control = selected + 1
    ep_label = f"ep:{original['rank']}:{original['step']}:{selected}"
    control_label = f"ep:{original['rank']}:{original['step']}:{control}"
    pid = 23 << 24
    tid = pid + 31
    names = ['cudaLaunchKernel_v7000', 'cudaEventRecordWithFlags_v11010', 'cudaStreamWaitEvent_v3020',
             'ncclDevKernel_SendRecv', 'wg_gemm', 'ncclDevKernel_AllReduce_Sum_bf16']
    db = sqlite3.connect(':memory:')
    db.executescript('''create table NVTX_EVENTS(start,end,globalTid,text);
        create table StringIds(id,value);
        create table TARGET_INFO_CUDA_CONTEXT_INFO(processId,contextId,deviceId);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,contextId,deviceId,streamId,globalPid,correlationId,shortName);
        create table CUPTI_ACTIVITY_KIND_CUDA_EVENT(contextId,deviceId,streamId,eventId,globalPid,correlationId,cudaEventSyncId);
        create table CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(contextId,deviceId,streamId,eventId,globalPid,correlationId,cudaEventSyncId,syncType);
        insert into TARGET_INFO_CUDA_CONTEXT_INFO values(23,1,0);''')
    db.executemany('insert into StringIds values(?,?)',enumerate(names,1))
    bucket, = (r for r in evidence['bucket_evidence'] if r['buffer'] == 'expert' and r['bucket'] == 0)
    ex = evidence['example']; params = bucket['parameters']; layer = ex['layer'].split('.',1)[1]+'.experts.linear_fc2'
    native = dict(rank=0,native_pid=23,profile_id='fixture:23',native_exit_after_prefix=True,formal_eligible=False,
        completed_iterations=list(range(6)),initial=prefix['ranks']['0']['initial'],prefix=prefix['ranks']['0']['prefix'],
        exchange=dict(rank=0,step=5,group_ordinal=selected,control_group_ordinal=control,
            members=original['members'], group_calls=sum(r['members']==original['members'] for r in manifest['records']),
            **{k+'_identity':original[k+'_identity'] for k in ('input','output')}),
        backward=dict(rank=0,iteration=5,microbatch=7,buffer='expert',bucket=0,group=[0,2],all_reduce=[{}],
            host_events=dict(registrations=[dict(parameter=p) for p in params],start_grad_sync=[dict(
                registering_parameter=params[-1],counts_match=True,first_batch=False)]),
            fc2_wgrad=dict(layer=layer,gemm_calls=[{}],grad_output=operands['parameters'])))
    ep_call = dict(method='alltoall_base', async_op=False, returns_work=False, members=original['members'],
                   backend='nccl', thread=tid-pid, device=0, stream_handle=10)
    native['exchange']['backend_calls'] = {str(selected):ep_call.copy(), str(control):ep_call.copy()}
    native['backward']['backend_call'] = dict(ep_call, method='allreduce_coalesced', async_op=True, returns_work=True, members=bucket['group'])
    for start,end,label in [(3,21,ep_label+':alltoall_base'),(71,79,control_label+':alltoall_base'),
             (51,63,'bucket:0:5:expert:0:allreduce_coalesced'),(1,200,'window:fixture:23'),(2,22,ep_label),(36,47,'wgrad:0:5:7:'+layer),
             (48,65,'bucket:0:5:expert:0'),(49,51,'bucket:0:5:expert:0:all_reduce'),(70,80,control_label)]:
        db.execute('insert into NVTX_EVENTS values(?,?,?,?)',(start,end,tid,'qwen:'+label))
    for i,t,k in [(1,5,1),(2,10,2),(3,15,3),(4,40,1),(5,52,2),(6,54,3),(7,56,1),(8,72,1)]:
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?,0)',(t,t+1,tid,i,k))
    for i,start,end,stream,name in [(1,20,30,8,4),(4,43,51,4,5),(7,58,61,9,6),(8,75,85,8,4)]:
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,1,0,?,?,?,?)',(start,end,stream,pid,i,name))
    for rec,wait,src,dst,eid,inst in [(2,3,8,4,10,100),(5,6,4,9,11,101)]:
        db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,?,?,?,?,?)',(src,eid,pid,rec,inst))
        db.execute('insert into CUPTI_ACTIVITY_KIND_SYNCHRONIZATION values(1,0,?,?,?,?,?,3)',(dst,eid,pid,wait,inst))
    native['exchanges'] = {str(selected): native.pop('exchange')}
    native['backward']['fc2_wgrads'] = {ex['layer']: native['backward'].pop('fc2_wgrad')}
    return db, native


def exercise(evidence, operands, prefix, manifest_bytes, historical_profile=None):
    db, native = fixture(evidence, operands, prefix, manifest_bytes)
    selected, = evidence['example']['exact_matching_EP_group_ordinals']
    control_label = f"ep:{evidence['rank']}:{evidence['step']}:{selected+1}"
    tid = db.execute('select globalTid from NVTX_EVENTS limit 1').fetchone()[0]
    pid = tid & ~0xffffff
    def read(n=native):
        try:
            return inspect(db,n,evidence,operands,prefix,manifest_bytes)
        except Missing as exc:
            return dict(status='unknown',reason=str(exc))
    good=read()
    assert good['status']=='observed',good
    assert [e['kind'] for e in good['edges'].values()] == ['record_wait','record_wait','unknown']
    db.execute('savepoint prior_record')
    db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(7,8,?,9,2,0)', (tid,))
    db.execute('insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values(1,0,8,10,?,9,99)', (pid,))
    reused = read()
    db.execute('rollback to prior_record'); db.execute('release prior_record')
    assert reused['status'] == 'observed' and reused['edges']['ep->wgrad'] == good['edges']['ep->wgrad'], reused
    # Keep the reduction kernel in the method, but move its event pair outside it.
    db.execute('savepoint dispatch')
    db.execute("update NVTX_EVENTS set start=56 where text='qwen:bucket:0:5:expert:0:allreduce_coalesced'")
    outside = read()
    db.execute('rollback to dispatch'); db.execute('release dispatch')
    assert outside['edges']['wgrad->bucket']['kind'] == 'record_wait'
    assert outside['status'] == 'unknown', 'An unrelated stream edge was credited to the DDP method'
    assert good['bucket_input_handoff']['record_corr'] == 5 and good['bucket_input_handoff']['wait_corr'] == 6
    refused = {'ddp_event_outside_dispatch': outside['bucket_input_handoff']['reason']}
    failures = {'missing_wait':'delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=3',
        'reused_event':'update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set cudaEventSyncId=102 where correlationId=3',
        'missing_instance':'update CUPTI_ACTIVITY_KIND_CUDA_EVENT set cudaEventSyncId=null where correlationId=2',
        'wrong_control':f'delete from NVTX_EVENTS where text="qwen:{control_label}"',
        'ambiguous_launch':'insert into CUPTI_ACTIVITY_KIND_RUNTIME select * from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=4',
        'ambiguous_gemm':'insert into CUPTI_ACTIVITY_KIND_KERNEL select * from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=4',
        'wrong_context':'update CUPTI_ACTIVITY_KIND_KERNEL set contextId=10 where correlationId=1',
        'wrong_consumer_stream':'update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set streamId=12 where correlationId=3'}
    db.execute('savepoint same_bucket')
    db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set streamId=4 where correlationId=7')
    same_bucket = read()
    db.execute('rollback to same_bucket'); db.execute('release same_bucket')
    assert same_bucket['edges']['wgrad->bucket']['kind'] == 'same_stream_order'
    assert same_bucket['status'] == 'unknown' and same_bucket['bucket_input_handoff']['kind'] == 'unknown'
    refused['same_stream_without_ddp_event'] = same_bucket['bucket_input_handoff']['reason']
    for label,sql in failures.items():
        db.execute('savepoint baseline'); db.execute(sql); result=read(); db.execute('rollback to baseline'); db.execute('release baseline')
        assert result['status']=='unknown',(label,result)
        refused[label]=result.get('reason') or result['edges']['ep->wgrad']['reason']
    other=deepcopy(native);other['profile_id']='different:23';assert read(other)['status']=='unknown'
    db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set streamId=4 where correlationId=1')
    same=read();assert same['edges']['ep->wgrad']['kind']=='same_stream_order'
    for key, replacement in [('members',[0,2]), ('group_calls', 1)]:
        other=deepcopy(native);other['exchanges'][str(selected)][key]=replacement
        rejected=read(other);assert rejected['status']=='unknown'
        refused['ep_'+key]=rejected['reason']
    for field, value in [('backend','gloo'),('returns_work',True),('thread',17),('device',1)]:
        other=deepcopy(native);other['exchanges'][str(selected)]['backend_calls'][str(selected)][field]=value
        rejected=read(other);assert rejected['status']=='unknown'
        refused['backend_'+field]=rejected['reason']
    db.close()
    historical = None
    if historical_profile is not None:
        from contextlib import closing
        import hashlib
        with closing(sqlite3.connect(historical_profile.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True)) as old:
            try:
                inspect(old,native,evidence,operands,prefix,manifest_bytes)
            except Missing as exc:
                assert str(exc) == 'missing or duplicate NVTX range: qwen:window:fixture:23', str(exc)
                with historical_profile.open('rb') as original_file:
                    historical = dict(status='unknown', reason=str(exc),
                                      sha256=hashlib.file_digest(original_file, 'sha256').hexdigest())
            else:
                raise AssertionError('An unrelated native trace matched the Qwen fixture')
    return dict(historical_export=historical,scope='Controlled Nsight SQLite fixture. No hardware execution or timing acceptance.',
                reused_event_match=reused['edges']['ep->wgrad'], known_device_edges=good['edges'], same_stream=same['edges']['ep->wgrad'], refused=refused,
                mismatched_native_run_refused=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-profile',type=Path)
    for name in ('bucket-evidence','fc2-operands','prefix','manifest','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args();result=exercise(*(json.loads(p.read_bytes()) for p in (args.bucket_evidence,args.fc2_operands,args.prefix)), args.manifest.read_bytes(), args.historical_profile)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2);out.write('\n')
