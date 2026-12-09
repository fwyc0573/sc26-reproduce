"""Check device order for the single native Qwen EP, grouped FC2 GEMM and expert bucket."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from analyze_nsys_launches import compatible_launch, concrete_id, cuda_operation
from late_peer_profile import (EventRecordings, Missing, ProcessDependencies, RECORD_OPS, breakdown, calls,
    check_api_target, columns, contained, context_device, need, one, record_activities, wait_activity)


def kernel(conn, pid, scope, deps, operation):
    proc = (pid >> 24) & 0xffffff
    kernel_table = 'CUPTI_ACTIVITY_KIND_KERNEL'
    launches = [a for a in calls(conn, scope) if contained(a, scope) and compatible_launch('kernel', a['name'])]
    selected = []
    observed_kernels = 0
    for api in launches:
        owner = deps.launch_owner(pid, api['corr'], 'kernel')
        need(owner and (owner['table'],owner['rowid']) == (api['table'],api['rowid']), 'ambiguous launch owner')
        for start,end,ctx,dev,stream,name in conn.execute(
                f'select k.start,k.end,k.contextId,k.deviceId,k.streamId,s.value from {kernel_table} k '
                'left join StringIds s on s.id=k.shortName where k.globalPid=? and k.correlationId=?', (pid, api['corr'])):
            need(name and all(concrete_id(v) for v in (ctx,dev,stream)) and context_device(conn,proc,ctx) == dev,
                 'kernel has no unambiguous name, context, device or stream')
            check_api_target(api,ctx,dev,stream,'kernel conflicts with its API target')
            need(api['start'] <= start < end, 'kernel has invalid device times')
            observed_kernels += 1
            label = name.lower()
            match = ('nccl' in label and ('sendrecv' in label or 'alltoall' in label) if operation == 'exchange' else
                     'nccl' in label and 'allreduce' in label if operation == 'reduce' else
                     'gemm' in label or 'xmma' in label)
            if match:
                selected.append(dict(name=name, start=start, end=end, context=ctx, device=dev, stream=stream, api=api))
    if operation == 'gemm':
        need(observed_kernels == 1 and len(launches) == 1 and cuda_operation(launches[0]['name']) != 'GraphLaunch',
             'cannot assign both FC2 slots to one device GEMM')
    return one(selected, f'expected exactly one recognizable {operation} kernel in its host range')


def device_edge(conn, pid, a, b, apis, deps, recordings):
    need((a['context'], a['device']) == (b['context'], b['device']), 'different CUDA device or context')
    need(a['api']['end'] <= b['api']['start'] and a['end'] <= b['start'], 'producer and consumer are not ordered')
    if a['stream'] == b['stream']:
        return dict(kind='same_stream_order', stream=a['stream'])
    proc = (pid >> 24) & 0xffffff
    between = [v for v in apis if a['api']['end'] <= v['start'] <= v['end'] <= b['api']['start']]
    records, waits = [], []
    for api in between:
        op = cuda_operation(api['name'])
        if op in RECORD_OPS:
            target = deps.record_targets.get((api['table'],api['rowid']))
            if target and (target['context'],target['device'],target['stream']) == (a['context'],a['device'],a['stream']):
                deps.require_record_owner(api)
                ctx,dev,stream,eid = one(record_activities(conn,pid,api), 'ambiguous event record activity')
                check_api_target(api,ctx,dev,stream,'record conflicts with its API target')
                if concrete_id(eid):
                    records.append((api,eid))
        elif op == 'StreamWaitEvent':
            target = deps.targets.get((api['table'],api['rowid']))
            if target and (target['context'],target['device'],target['stream']) == (b['context'],b['device'],b['stream']):
                deps.require_owner(api)
                waits.append(wait_activity(conn,proc,api,'ambiguous wait activity'))
    mismatch = False
    for rec, eid in records:
        for wait in waits:
            if wait['event'] != eid or rec['end'] > wait['call']['start']:
                continue
            source = recordings.instance(recordings.instances, rec['corr'])
            consumed = recordings.instance(recordings.wait_instances, wait['call']['corr'])
            if source is not None and consumed is not None and source != consumed:
                mismatch = True
                continue
            if not recordings.check_instance(rec, wait):
                continue
            recordings.prove_source(rec, wait)
            return dict(kind='record_wait', context=a['context'], device=a['device'], event=eid,
                        instance=source,
                        record_corr=rec['corr'], wait_corr=wait['call']['corr'],
                        producer_stream=a['stream'], consumer_stream=b['stream'])
    if mismatch:
        raise Missing('wait identifies a different event recording instance')
    raise Missing('no matching device event recording instance on the producer and consumer streams')


def inspect(conn, native, evidence, operands, prefix, manifest_bytes):
    from observe_qwen_ep_exchange import exchange_record

    need(hashlib.sha256(manifest_bytes).hexdigest() == evidence['source_digests']['ep_manifest'],
         'different historical EP manifest')
    manifest = json.loads(manifest_bytes)
    original = exchange_record(evidence, manifest)
    step = evidence['step']; rank = evidence['rank']
    selected, = evidence['example']['exact_matching_EP_group_ordinals']
    bucket, = (r for r in evidence['bucket_evidence'] if r['buffer'] == 'expert' and r['bucket'] == 0)
    need(native['rank'] == rank and native['native_exit_after_prefix'] and not native['formal_eligible']
         and native['completed_iterations'] == list(range(step+1)), 'native window is incomplete')
    ref = prefix['ranks'][str(rank)]
    need(prefix['case'] == operands['case'] == evidence['case'] and prefix['iteration'] == step
         and prefix['target_commit'] == evidence['target_commit'] and ref['report_sha256'] == evidence['source_digests']['audit']
         and all(native[k] == ref[k] for k in ('initial','prefix')) and prefix['business_sha256'] == evidence['source_digests']['business'],
         'native state is not the historical initialization and prefix')
    exchange, backward = native['exchanges'][str(selected)], native['backward']
    ex = evidence['example']
    need((exchange['rank'],exchange['step'],exchange['group_ordinal'],exchange['control_group_ordinal']) ==
         (rank,step,selected,selected+1) and exchange['members'] == original['members']
         and exchange['group_calls'] == sum(r['members'] == original['members'] for r in manifest['records'])
         and all(exchange[k+'_identity'][field] == original[k+'_identity'][field]
                 for k in ('input','output') for field in ('raw_sha256','dtype','shape')), 'native EP group or operands differ')
    fc2 = backward['fc2_wgrads'][ex['layer']]; events = backward['host_events']; arrivals = events['registrations']
    ready = one(events['start_grad_sync'], 'missing or ambiguous native bucket launch')
    need((backward['rank'], backward['iteration'], backward['microbatch'], backward['bucket'], backward['group']) ==
         (rank,step,ex['microbatch'],bucket['bucket'],bucket['group']) and ready['counts_match'] and not ready['first_batch']
         and ready['registering_parameter'] in bucket['parameters'] and arrivals[-1]['parameter'] == ready['registering_parameter']
         and backward['buffer'] == bucket['buffer'] and {a['parameter'] for a in arrivals} == set(bucket['parameters']) and len(backward['all_reduce']) == 1,
         'native bucket submission does not match the final steady-state registration')
    layer = ex['layer'].split('.', 1)[1] + '.experts.linear_fc2'
    need((operands['rank'], operands['step'], operands['microbatch'], operands['group_ordinal'], operands['bucket']) ==
         (rank, step, ex['microbatch'], selected, bucket['bucket']) and fc2['layer'] == layer and
         all(name == f"{layer}.weight{row['slot']}" and name in bucket['parameters'] for name,row in operands['parameters'].items())
         and operands['source_sha256'] == evidence['source_digests'] and set(fc2['grad_output']) == set(operands['parameters']) and
         all(all(fc2['grad_output'][name][k] == row[k] for k in ('shape','dtype','raw_sha256'))
             for name,row in operands['parameters'].items()) and len(fc2['gemm_calls']) == 1, 'native FC2 operands differ')
    label = f"qwen:bucket:{rank}:{step}:{bucket['buffer']}:{bucket['bucket']}"
    labels = dict(window='qwen:window:'+native['profile_id'], ep=f'qwen:ep:{rank}:{step}:{selected}',
                  control=f'qwen:ep:{rank}:{step}:{selected+1}', wgrad=f"qwen:wgrad:{rank}:{step}:{ex['microbatch']}:{fc2['layer']}",
                  bucket=label, all_reduce=label+':all_reduce')
    parents = {'ep_dispatch':'ep', 'control_dispatch':'control', 'ddp_dispatch':'bucket'}
    calls_by_scope = {k: exchange['backend_calls'][str(i)] for k,i in [('ep_dispatch', selected), ('control_dispatch',selected+1)]}
    calls_by_scope['ddp_dispatch'] = backward['backend_call']
    for k,parent in parents.items():
        c = calls_by_scope[k]
        is_ddp = k == 'ddp_dispatch'
        method = 'allreduce_coalesced' if is_ddp else 'alltoall_base'
        need(c['method'] == method and c['backend'] == 'nccl' and c['async_op'] is is_ddp and c['returns_work'] is is_ddp
             and c['members'] == (bucket['group'] if is_ddp else original['members']) and type(c['stream_handle']) is int,
             'unexpected native process group backend, call or transport result')
        labels[k] = labels[parent]+':'+method
    cols = columns(conn,'NVTX_EVENTS')
    need(cols and columns(conn,'CUPTI_ACTIVITY_KIND_KERNEL'), 'missing NVTX or kernel activity')
    text = 'coalesce(n.text,s.value)' if 'textId' in cols else 'n.text'
    join = 'left join StringIds s on s.id=n.textId' if 'textId' in cols else ''
    scopes = {k: dict(zip(('start','end','tid'), one(conn.execute(
        f'select n.start,n.end,n.globalTid from NVTX_EVENTS n {join} where {text}=? and n.end>n.start', (v,)),
        'missing or duplicate NVTX range: '+v), strict=True)) for k,v in labels.items()}
    window = scopes['window']; pid = breakdown.derive_global_pid(window['tid'])
    need((pid >> 24) & 0xffffff == native['native_pid'] and all(window['start'] <= r['start'] < r['end'] <= window['end']
         and breakdown.derive_global_pid(r['tid']) == pid for r in scopes.values()), 'range belongs to another process/window')
    need(contained(scopes['all_reduce'], scopes['bucket']), 'wrong host owner for native bucket reduction')
    for k,parent in parents.items():
        need(contained(scopes[k], scopes[parent]) and (scopes[k]['tid'] & breakdown.GLOBAL_TID_LOCAL_MASK) == calls_by_scope[k]['thread'],
             'backend call outside its submitting thread or host range')
    need(scopes['all_reduce']['end'] <= scopes['ddp_dispatch']['start'], 'coalesced dispatch predates the Python submission')
    deps = ProcessDependencies(conn,pid); recordings = EventRecordings(conn,pid,dependencies=deps)
    nodes = {k: kernel(conn,pid,scopes[scope],deps,op) for k,scope,op in [('ep','ep_dispatch','exchange'),
             ('control','control_dispatch','exchange'),('wgrad','wgrad','gemm'),('bucket','ddp_dispatch','reduce')]}
    for k,parent in parents.items():
        need(nodes[parent]['device'] == calls_by_scope[k]['device'], 'backend call on a different CUDA device')
    tids = {tid for tab in deps.apis for tid, in conn.execute(f'select distinct globalTid from {tab} '
            'where (globalTid & ?)=? and start>=? and end<=?', (~breakdown.GLOBAL_TID_LOCAL_MASK,pid,window['start'],window['end']))}
    apis = [c for tid in tids for c in calls(conn, window | {'tid':tid})]
    edges = {}
    for a,b in [('ep','wgrad'),('wgrad','bucket'),('control','wgrad')]:
        try:
            edges[a+'->'+b] = device_edge(conn,pid,nodes[a],nodes[b],apis,deps,recordings)
        except Missing as exc:
            edges[a+'->'+b] = dict(kind='unknown', reason=str(exc))
    # Select submissions from this invocation; recording ownership still uses every thread.
    ddp_apis = [api for api in apis if contained(api, scopes['ddp_dispatch'])]
    try:
        handoff = device_edge(conn, pid, nodes['wgrad'], nodes['bucket'], ddp_apis, deps, recordings)
        need(handoff['kind'] == 'record_wait', 'same-stream order alone does not identify a DDP input event')
    except Missing as exc:
        handoff = dict(kind='unknown', reason=str(exc))
    observed = edges['ep->wgrad']['kind'] != 'unknown' and handoff['kind'] == 'record_wait'
    return dict(status='observed' if observed else 'unknown',
                scope='One local device execution order and an input event within the selected allreduce_coalesced call. '
                      'No internal C++ call site, complete bucket wait set, peer completion time, or formal timing result. '
                      'The adjacent control is not an established value dependency.',
                ready_parameter=ready['registering_parameter'], kernels=nodes, edges=edges, bucket_input_handoff=handoff)


def inspect_window(conn, native, evidence, operands, prefix, manifest_bytes):
    from capture_qwen_bucket_profile import bucket_targets

    targets = bucket_targets(evidence, operands)
    layers = {}
    recordings = {}
    for row, weights in targets:
        layer = row['example']['layer']
        try:
            result = inspect(conn, native, row, weights, prefix, manifest_bytes)
        except (Missing, sqlite3.Error, KeyError, ValueError, IndexError) as exc:
            result = dict(status='unknown', reason=str(exc))
        layers[layer] = result
        handoff = result.get('bucket_input_handoff', {})
        if handoff.get('kind') == 'record_wait':
            key = handoff['record_corr'], handoff['wait_corr']
            recordings.setdefault(key, []).append(layer)
    return dict(status='observed' if all(v['status'] == 'observed' for v in layers.values()) else 'unknown',
                layers=layers, bucket_handoffs=[dict(record_corr=r, wait_corr=w, layers=v)
                                                for (r, w), v in recordings.items()],
                scope='One PID, prefix and bucket invocation. A shared record/wait pair counts once. '
                      'No remote completion, unique last device producer or downstream consumer is inferred.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bucket-evidence','fc2-operands'):
        parser.add_argument('--'+name, type=Path, required=True, action='append')
    for name in ('profile','native','prefix','manifest','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    opt = parser.parse_args()
    with closing(sqlite3.connect(opt.profile.resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as conn:
        try:
            read = lambda p: json.loads(p.read_bytes())
            report = inspect_window(conn, read(opt.native), list(map(read, opt.bucket_evidence)),
                                    list(map(read, opt.fc2_operands)), read(opt.prefix), opt.manifest.read_bytes())
        except (Missing, sqlite3.Error, KeyError, ValueError, IndexError) as exc:
            report = dict(status='unknown', reason=str(exc))
    with opt.output.open('x') as out:
        json.dump(report,out,indent=2);out.write('\n')
