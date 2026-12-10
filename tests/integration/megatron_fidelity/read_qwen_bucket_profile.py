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


def kernel_launches(conn, pid, scope, deps):
    proc = (pid >> 24) & 0xffffff
    launches = [a for a in calls(conn, scope) if contained(a, scope) and compatible_launch('kernel', a['name'])]
    for api in launches:
        owner = deps.launch_owner(pid, api['corr'], 'kernel')
        need(owner and (owner['table'], owner['rowid']) == (api['table'], api['rowid']), 'ambiguous launch owner')
        rows = conn.execute('select k.start,k.end,k.contextId,k.deviceId,k.streamId,s.value '
                            'from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on s.id=k.shortName '
                            'where k.globalPid=? and k.correlationId=?', (pid, api['corr']))
        nodes = []
        for start, end, ctx, dev, stream, name in rows:
            need(name and all(concrete_id(v) for v in (ctx, dev, stream)) and context_device(conn, proc, ctx) == dev,
                 'kernel has no unambiguous name, context, device or stream')
            check_api_target(api, ctx, dev, stream, 'kernel conflicts with its API target')
            need(api['start'] <= start < end, 'kernel has invalid device times')
            nodes.append(dict(name=name, start=start, end=end, context=ctx, device=dev, stream=stream, api=api))
        yield api, nodes


def kernel(conn, pid, scope, deps, operation):
    launches = list(kernel_launches(conn, pid, scope, deps))
    nodes = [node for _, rows in launches for node in rows]
    if operation == 'gemm':
        need(len(nodes) == len(launches) == 1 and cuda_operation(launches[0][0]['name']) != 'GraphLaunch',
             'cannot assign both FC2 slots to one device GEMM')
    def matches(node):
        name = node['name'].lower()
        if operation == 'exchange':
            return 'nccl' in name and ('sendrecv' in name or 'alltoall' in name)
        if operation == 'reduce':
            return 'nccl' in name and 'allreduce' in name
        return 'gemm' in name or 'xmma' in name
    return one(filter(matches, nodes), f'expected exactly one recognizable {operation} kernel in its host range')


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


def te_group_order(conn, pid, scopes, deps, recordings, ep, control, reduction, backend):
    """Prove order for the kernels in a TE group, without assigning slots to launches."""
    wgrad = scopes['wgrad']
    def ranges(name, outer):
        cols = columns(conn, 'NVTX_EVENTS')
        label = 'coalesce(n.text,s.value)' if 'textId' in cols else 'n.text'
        join = 'left join StringIds s on s.id=n.textId' if 'textId' in cols else ''
        return [dict(start=a, end=b, tid=outer['tid']) for a, b in conn.execute(
            f'select n.start,n.end from NVTX_EVENTS n {join} where {label}=? and n.globalTid=? '
            'and n.start>=? and n.end<=? and n.end>n.start order by n.start',
            (name, outer['tid'], outer['start'], outer['end']))]
    need(backend == 'general_grouped_gemm', 'unidentified grouped FC2 backend')
    group = one(ranges('nvte_multi_tensor_gemm', wgrad), 'no unique TE grouped GEMM range')
    children = ranges('nvte_cublas_gemm_v2', group)
    need(len(children) > 1 and all(a['end'] <= b['start'] for a, b in zip(children, children[1:])),
         'ambiguous grouped GEMM child ranges')
    launches = list(kernel_launches(conn, pid, wgrad, deps))
    need(len(launches) == len(children), 'grouped FC2 has unattributed launches')
    nodes = []
    for child in children:
        api, rows = one(((api, rows) for api, rows in launches if contained(api, child)), 'ambiguous TE child launch')
        need(cuda_operation(api['name']) != 'GraphLaunch', 'graph launch cannot identify one TE child')
        nodes.append(one(rows, 'ambiguous TE child device activity'))
    # A copy or clear with a recorded device activity needs its own ordering proof.
    # Some exports retain only the API call; report it without assigning device work to a slot.
    memory_calls = []
    for api in calls(conn, wgrad):
        if not contained(api, wgrad):
            continue
        for kind in ('memcpy', 'memset'):
            if compatible_launch(kind, api['name']):
                table = 'CUPTI_ACTIVITY_KIND_' + kind.upper()
                need(columns(conn, table), 'missing memory activity table: ' + table)
                need(not conn.execute(f'select 1 from {table} where globalPid=? and correlationId=? limit 1',
                                      (pid, api['corr'])).fetchone(), 'group has additional device memory activity')
                memory_calls.append(dict(api=api['name'], corr=api['corr']))
    group_apis = [api for api in calls(conn, group) if contained(api, group)]
    # A real kernel on the submission stream between the group and the DDP dispatch
    # connects the group joins and the DDP input event. Its numerical result is not inferred.
    anchors = [node for _, rows in kernel_launches(conn, pid, scopes['bucket'], deps) for node in rows
               if group['end'] <= node['api']['start'] and node['api']['end'] <= scopes['ddp_dispatch']['start']
               and node['stream'] == ep['stream']
               and (node['context'], node['device']) == (ep['context'], ep['device'])]
    need(anchors, 'missing submission-stream activity before bucket dispatch')
    anchor = max(anchors, key=lambda node: node['api']['end'])
    dispatch = [a for a in calls(conn, scopes['ddp_dispatch']) if contained(a, scopes['ddp_dispatch'])]
    handoff = device_edge(conn, pid, anchor, reduction, dispatch, deps, recordings)
    need(handoff['kind'] == 'record_wait', 'DDP input event not identified')
    lanes = {}
    control_edges = {}
    for stream in sorted({n['stream'] for n in nodes}):
        lane = sorted((n for n in nodes if n['stream'] == stream), key=lambda n:n['api']['start'])
        need(all(n['api']['tid'] == wgrad['tid'] and (n['context'],n['device']) == (ep['context'],ep['device'])
                 for n in lane) and all(a['end'] <= b['start'] and a['api']['end'] <= b['api']['start']
                 for a,b in zip(lane,lane[1:])), 'inconsistent grouped GEMM stream order')
        edges = [device_edge(conn,pid,a,b,group_apis,deps,recordings) for a,b in [(ep,lane[0]),(lane[-1],anchor)]]
        need(all(e['kind']=='record_wait' for e in edges), 'group stream lacks an entry or return event')
        try:
            control_edges[str(stream)] = device_edge(conn, pid, control, lane[0], group_apis, deps, recordings)
        except Missing as exc:
            control_edges[str(stream)] = dict(kind='unknown', reason=str(exc))
        lanes[str(stream)] = dict(kernels=[n['api']['corr'] for n in lane], entry=edges[0], join=edges[1])
    return dict(status='observed', scope='Order of the recorded kernels in this grouped FC2 call only. '
                'Individual slot-to-kernel assignments, the last bucket producer and downstream consumers are unknown.',
                group_streams=lanes, memory_calls_without_device_activity=memory_calls, grouped_kernel_count=len(nodes), submission_stream_anchor=anchor['api']['corr'],
                kernels={'ep':ep,'control':control,'bucket':reduction}, bucket_input_handoff=handoff,
                edges={'ep->wgrad':{'kind':'group_stream_events'}, 'wgrad->bucket':{'kind':'group_stream_events'},
                       'control->wgrad':{'kind':'group_stream_events' if all(e['kind'] != 'unknown'
                           for e in control_edges.values()) else 'unknown', 'streams':control_edges}})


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
             ('control','control_dispatch','exchange'),('bucket','ddp_dispatch','reduce')]}
    for k,parent in parents.items():
        need(nodes[parent]['device'] == calls_by_scope[k]['device'], 'backend call on a different CUDA device')
    if len(list(kernel_launches(conn, pid, scopes['wgrad'], deps))) > 1:
        result = te_group_order(conn, pid, scopes, deps, recordings, nodes['ep'], nodes['control'], nodes['bucket'],
                                fc2['gemm_calls'][0].get('backend'))
        return result | dict(ready_parameter=ready['registering_parameter'])
    nodes['wgrad'] = kernel(conn,pid,scopes['wgrad'],deps,'gemm')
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
