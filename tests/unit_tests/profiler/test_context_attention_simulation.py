"""Structural CP admission. The recorded parent intervals are deliberately unrelated to the costs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from test_target_overlap_simulation import INTEGRATION, ROOT, synthetic_traces, trace_line


COSTS = {phase: dict(remainder_ms=.13, partial_ms=.10, correction_ms=.02) for phase in ('forward', 'backward')}
EDGE = 'rep0/sample14/forward/mb0/cp0,1/inv0/round0/0->1'


def launches(rank, members, phase, layers, kv_bytes, start):
    from src.core.context_attention import ATTENTION_STRATEGIES
    stride, rounds = ATTENTION_STRATEGIES['p2p'].rounds(len(members), phase)
    idx = members.index(rank)
    directions = [('isend', rank, members[(idx + stride) % len(members)]),
                  ('irecv', members[(idx - stride) % len(members)], rank)]
    for inv in range(layers):
        for turn, blocks in enumerate(rounds):
            t = round(start + (inv * len(rounds) + turn + 1) * .01, 2)
            for op, src, dst in directions[::1 if idx % 2 == 0 else -1]:
                yield (f'trace_src_func={op},duration=0.0,timestamp={t},group=cp,comm_func={op},'
                       f'primitive=batch_isend_irecv,pass={phase},invocation={inv},round={turn},group_ranks={members},'
                       f'source_rank={src},destination_rank={dst},input__shape={[blocks * kv_bytes // 2]},'
                       f'input__dtype=torch.bfloat16,payload_bytes={blocks * kv_bytes},op_semantics=async_launch,'
                       f'launch_start_ms={t},launch_return_ms={t+.001}')


def native_sample(directory, mutation=None):
    from analyze_target_dense_q6 import trace_utils
    from context_exchanges import PARENT_BASIS
    from probe_target_model_constructors import expected_control
    from target_timing_cases import get_case, training_arguments
    case = get_case('dense_te_cp2')
    directory.mkdir()
    ranks, sidecars = {}, {}
    for rank, lines in synthetic_traces(overlap=False, ordinal=0).items():
        raw, commands = [], []
        members = list(case.stage_ranks(rank // 2))

        def append(name, fields):
            line = trace_line(rank, name, **fields)
            raw.append(line)
            if fields.get('group_kind') != 'pp':
                commands.append(dict(name=name, trace=line, sub_operations=fields['sub_operations'],
                                     duration_ms=fields['duration'], timing_basis=fields.get('timing_basis')))

        for line in lines:
            _, name, fields = trace_utils.parse_trace_line(line)
            batch = fields['batch_id']
            if fields.get('group_kind') == 'pp':
                width = 64 if mutation == 'pp-extent' and (rank, name, batch) == (1, 'send_forward', 0) else 128
                fields.update(input__shape=[width, 1, 4096], input__dtype='torch.bfloat16')
            if name in ('forward_step', 'backward_step'):
                phase = name.split('_')[0]
                children = list(launches(rank, members, phase, 16, 2097152, fields['timestamp'] - fields['duration']))
                if batch == 0 and rank == 0 and phase == 'forward' and mutation == 'peer':
                    children[0] = children[0].replace('destination_rank=1', 'destination_rank=2')
                if batch == 0 and rank == 1 and phase == 'forward' and mutation == 'invocation':
                    children[:4] = children[2:4] + children[:2]
                if batch == 0 and phase == 'backward' and rank < 2 and mutation == 'terminal':
                    children = [c for c in children if 'invocation=0,round=1,' not in c]
                if batch == 0 and phase == 'backward' and rank == 1 and mutation == 'round':
                    children[0] = children[0].replace('round=0,', 'round=1,')
                if batch == 0 and phase == 'forward' and rank == 1 and mutation == 'shape':
                    children[0] = children[0].replace('[1048576]', '[1024, 1024]')
                if rank >= 2 and phase == 'forward':
                    for reduction in ('MAX', 'SUM', 'SUM'):
                        children.append(f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]},'
                            f'input__shape=[128, 1],input__dtype=torch.float32,group=tp,group_ranks=[{rank}],'
                            f'async_op=False,reduce_op=RedOpType.{reduction},source_rank=None,comm_func=allreduce')
                fields.update(sub_operations=children, timing_basis=PARENT_BASIS)
            if name == 'dp_allreduce':
                group = f',group_ranks={members}'
                if rank == 0:
                    group = {'missing': '', 'singleton': ',group_ranks=[0]', 'stage': ',group_ranks=[0, 2]'}.get(mutation, group)
                fields['sub_operations'] = [f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]-.1},'
                    f'group=dp,comm_func=allreduce{group},input__shape=[10000000],input__dtype=torch.float32,'
                    'reduce_op=RedOpType.SUM,async_op=False,bucket_id=0,bucket_offset=0,bucket_numel_unpadded=9999999']
                extent = 25600 if rank == 0 and mutation == 'embedding-extent' else 51200
                fields['sub_operations'].append(f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]},'
                    f'input__shape=[{extent}, 4096],input__dtype=torch.float32,group=ep,group_ranks={[rank % 2, rank % 2 + 2]},'
                    'reduce_op=RedOpType.SUM,comm_func=allreduce')
                if mutation == 'split' and rank == 0:
                    fields['sub_operations'].append(fields['sub_operations'][1].replace('group=ep', 'group=tp')
                                                   .replace('group_ranks=[0, 2]', 'group_ranks=[0]'))
            if name == 'optimizer_step':
                op = 'MAX' if rank == 0 and mutation == 'optimizer-op' else 'SUM'
                fields['sub_operations'] = [f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]},'
                    f'input__shape=[1],input__dtype=torch.float32,group=mp,group_ranks={[rank % 2, rank % 2 + 2]},'
                    f'reduce_op=RedOpType.{op},comm_func=allreduce']
            if name == 'get_batch':
                fields['sub_operations'] = [f'trace_src_func=broadcast,duration=0.0,timestamp={fields["timestamp"]},'
                    f'input__shape={shape},input__dtype={dtype},group=tp,group_ranks=[{rank}],source_rank={rank},'
                    'async_op=False,reduce_op=None,comm_func=broadcast' for shape, dtype in
                    [([1, 256], 'torch.int64'), ([1, 256], 'torch.float32' if rank >= 2 else 'torch.int64'),
                     ([1, 1, 256, 256], 'torch.bool')]]
            if name == 'backward_step' and rank >= 2:
                append('loss_func', dict(stage_id=1, batch_id=batch, mg_state='warmup', duration=.03,
                       timestamp=fields['timestamp']-fields['duration'], cmd_uid=f'loss-r{rank}-{batch}', sub_operations=[]))
            append(name, fields)
        text = '\n'.join(raw) + '\n'
        path = directory / f'rank{rank}.txt'
        path.write_text(text)
        sidecar = dict(case=case.name, rank=rank, execution_completed=True, timing_mode='on',
                       arguments=training_arguments(case, None), resolved_configuration=expected_control(case),
                       context_attention={'cp_comm_type': 'p2p', 'num_query_groups': 32, 'kv_channels': 128},
                       trace_sha256=sha256(text.encode()).hexdigest(),
                       samples=[dict(ordinal=i, measured=False) for i in range(14)] +
                               [dict(ordinal=14, measured=True, commands=commands)])
        sidecars[rank] = path.with_suffix('.json')
        sidecars[rank].write_text(json.dumps(sidecar))
        ranks[rank] = path.read_text().splitlines()
    return ranks, sidecars


def formal(arm, ranks, reports, costs=COSTS):
    from analyze_target_dense_q6 import simulate_sample
    report = simulate_sample('event_on', 0, 14, ranks, None, arm, python=sys.executable, case='dense_te_cp2',
                             context_mode="structural", context_reports=reports, attention_costs=costs)
    return json.loads(Path(report['simulation']).read_text())


def test_one_edge_moves_only_dependent_attention(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    from analyze_target_dense_q6 import trace_utils
    ranks, reports = native_sample(tmp_path / 'native')
    # Observe the real backend in the subprocess. Only the second arm modifies a returned cost.
    import os
    shim = tmp_path / 'observer'
    shim.mkdir()
    (shim / 'sitecustomize.py').write_text('''import os, json
from src.core.cc_backend.analytical_backend import AnalyticalCCBackend
predict = AnalyticalCCBackend.predict
def observed(self, request):
    measured = predict(self, request)
    key = request.metadata.get('transfer_id')
    predicted = measured + (1. if key and key == os.environ.get('DELAY_EDGE') else 0.)
    with open(os.environ['REQUEST_LOG'], 'a') as f:
        print(json.dumps([key, request.op_name, request.comm_group, request.data_size_bytes, predicted]), file=f)
    return predicted
AnalyticalCCBackend.predict = observed
''')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(shim), str(ROOT / 'megatron-sim-engine'), os.environ.get('PYTHONPATH','')]))
    requests = []
    arms = []
    terminal = EDGE.replace('forward', 'backward').replace('round0', 'round1')
    for arm, delay in [('base', ''), ('delay', EDGE), ('backward', terminal)]:
        log = tmp_path / f'{arm}.requests'
        monkeypatch.setenv('REQUEST_LOG', str(log))
        monkeypatch.setenv('DELAY_EDGE', delay)
        arms.append(formal(tmp_path / arm, ranks, reports))
        requests.append([json.loads(line) for line in log.read_text().splitlines()])
    base, delayed, backward = arms
    changes = [(a[0], b[-1] - a[-1]) for a,b in zip(requests[0], requests[1], strict=True) if a != b]
    assert changes == [(EDGE, pytest.approx(1.))]
    assert [(b[0], b[-1] - a[-1]) for a, b in zip(requests[0], requests[2], strict=True) if a != b] == [
        (terminal, pytest.approx(1.))]
    report = base['attention']
    assert report['reconciliation'] == dict(source_children=1620, accounted_children=1620, scheduled_endpoints=1536,
        scheduled_dense_buckets=4, scheduled_other_collectives=8, local_singletons=72)
    assert base['execution_completed'] and report['no_pending_work'] and report['pending_joins'] == []
    assert report['unmatched_transfers'] == 0 and base['topology']['cp_size'] == 2 and base['topology']['dp_size'] == 1
    assert base['parallel_groups'] == dict(cp_groups=[[0,1],[2,3]], dp_groups=[[0],[1],[2],[3]],
                                          dp_cp_groups=[[0,1],[2,3]], pp_groups=[[0,2],[1,3]])
    links = {e['id']: e for e in report['transfers']}
    assert len(links) == len(report['transfers']) == 768
    assert Counter(row[0] for row in requests[0] if row[0]) == Counter({key: 1 for key in links})
    assert sum(e['prediction_bytes'] for e in links.values()) == 1610612736
    assert len(report['parents']) == 32
    for p in report['parents']:
        assert p['observed_inclusive_ms'] == {'forward':2.,'backward':4.}[p['phase']]
    for result in arms:
        attention = result['attention']
        nodes = {n['id']: n for n in attention['nodes'] + attention['transfers']}
        for n in nodes.values():
            if n['predecessors']:
                assert n['ready_ms'] == max(nodes[p]['finish_ms'] for p in n['predecessors'])
        assert all(nodes[p['join_id']]['finish_ms'] == pytest.approx(p['predicted_start_ms'] + p['predicted_elapsed_ms'])
                   for p in attention['parents'])
    for e in links.values():
        send, recv = e['endpoints']
        assert [send['rank'], recv['rank']] == e['prediction_group'] == [send['launch']['source_rank'], recv['launch']['destination_rank']]
        assert {send['name'], recv['name']} == {'send_cp', 'recv_cp'}
        assert all(ep['reference_ms'][0] <= ep['launch']['launch_start_ms'] <= ep['reference_ms'][1] for ep in (send,recv))
        assert e['duration_ms'] > 0 and e['timing_provenance'] == 'analytical/send_recv'
    views = Counter()
    assert len(base['ranks']) == 4
    assert report['completed_ranks'] == [0, 1, 2, 3]
    for r in base['ranks']:
        rank = r['rank']
        local = [c for op in r['compute'] for c in op.get('local_calls', [])]
        assert Counter(c['parent'] for c in local) == Counter(get_batch=12, forward_step=12 if rank >= 2 else 0)
        assert r['counts']['forward_step'] == r['counts']['backward_step'] == 4
        views.update(op['transfer_id'] for op in r['communication'] if op['group_kind'] == 'cp')
        bucket, = [op for op in r['communication'] if op['name'] == 'dp_allreduce']
        assert bucket['trace_metadata']['group_ranks'] == bucket['prediction_group'] == base['parallel_groups']['dp_cp_groups'][rank // 2]
        assert bucket['prediction_bytes'] == 40000000 and bucket['trace_metadata']['bucket_numel_unpadded'] == 9999999
        assert bucket['trace_metadata']['reduce_op'] == 'RedOpType.SUM' and bucket['duration'] > 0
        embedding, scalar = [op for op in r['communication'] if op['group_kind'] in ('ep', 'mp')]
        assert embedding['prediction_bytes'] == 838860800 and scalar['prediction_bytes'] == 4
        assert embedding['prediction_group'] == scalar['prediction_group'] == [rank % 2, rank % 2 + 2]
        pp = [op for op in r['communication'] if op['group_kind'] == 'pp']
        prepared = (Path(base['trace_directory']) / f'rank{rank}.txt').read_text().splitlines()
        for lines in (ranks[rank], prepared):
            extents = [fields['input__shape'] for _,_,fields in map(trace_utils.parse_trace_line, lines) if fields.get('group_kind') == 'pp']
            assert extents == [[128,1,4096]] * 8
        assert len(pp) == 8 and all(op['tensor_shape'] == [128,1,4096] and op['tensor_dtype'] == 'torch.bfloat16'
                                    and op['prediction_bytes'] == 1048576 for op in pp)
        compute = [op for op in r['compute'] if op['name'] in ('non_attention','partial_attention','correction')]
        assert sum(op['duration'] for op in compute) == pytest.approx(8*(.13 + 16*2*(.10+.02)))
        assert all(op['duration']==0 for op in r['compute'] if op['name'] in ('forward_step','backward_step'))
        assert r['compute_ms'] == pytest.approx(sum(op['duration'] for op in r['compute']))
    assert views == Counter({edge: 2 for edge in links})
    nodes = [{n['id']:n for n in a['attention']['nodes']} for a in arms]
    prefix = EDGE.split('/inv')[0] + '/r1/inv0/'
    for kind in ('first_use','partial_attention'):
        first = prefix + 'block1/' + kind
        assert nodes[0][first]['ready_ms'] == links[EDGE]['finish_ms']
        assert nodes[1][first]['ready_ms'] - nodes[0][first]['ready_ms'] == pytest.approx(1.,abs=.005)
    independent = prefix+'block0/partial_attention'
    assert nodes[0][independent] == nodes[1][independent]
    prefix = terminal.split('/inv')[0] + '/r1/inv0/block1/'
    assert nodes[0][prefix+'partial_attention'] == nodes[2][prefix+'partial_attention']
    for i in (0, 2):
        edge = next(e for e in arms[i]['attention']['transfers'] if e['id'] == terminal)
        correction = nodes[i][prefix+'correction']
        assert terminal in correction['predecessors'] and correction['ready_ms'] == edge['finish_ms']
    assert nodes[2][prefix+'correction']['ready_ms'] - nodes[0][prefix+'correction']['ready_ms'] == pytest.approx(1.)


@pytest.mark.parametrize('mutation, message', [
    ('embedding-extent', 'rank 0 parent dp_allreduce batch 0 child 1:'),
    ('optimizer-op', 'rank 0 parent optimizer_step batch 0 child 0:'),
    ('pp-extent', 'rank 1 parent send_forward batch 0 command ordinal'),
    ('peer', 'rank 0 forward invocation 0 round 0 isend 0->2'),
    ('invocation', 'rank 1 forward invocation 0 round 0: unmatched irecv 0->1'),
    ('round', 'rank 1 backward invocation 0 round 1 irecv 0->1'),
    ('terminal', 'rank 0 backward invocation 0 round 1: missing isend 0->1'),
    ('shape', 'rank 1 forward invocation 0 round 0: unmatched irecv 0->1'),
    ('missing', 'rank 0 parent dp_allreduce batch 0 child 0 bucket 0'), ('singleton', 'rank 0 parent dp_allreduce batch 0 child 0 bucket 0'), ('stage', 'rank 0 parent dp_allreduce batch 0 child 0 bucket 0'),
])
def test_invalid_sample_has_no_export(tmp_path, monkeypatch, mutation, message):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    ranks, reports = native_sample(tmp_path / 'native', mutation)
    with pytest.raises(RuntimeError, match='Simulator exited'):
        formal(tmp_path / 'run', ranks, reports)
    folder = tmp_path / 'run/event_on/repetition0_sample14'
    assert message in (folder / 'simulation.log').read_text()
    assert not (folder / 'simulation.json').exists()


@pytest.mark.parametrize('phase,remote', [('forward', 3), ('backward', 1)])
def test_four_rank_ring_uses_the_recorded_pair(monkeypatch, phase, remote):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.syspath_prepend(str(ROOT / 'megatron-sim-engine'))
    from src.core.context_trace import AttentionReplay, PARENT_BASIS, paired_exchanges, read_children
    from src.core.cc_backend.analytical_backend import AnalyticalCCBackend
    from src.core.simu_engine import (CMD_SUBOP_PARALLELISM, Operation, TimelinesManager,
                                      _cmd_has_parallel_suboperations)
    from types import SimpleNamespace

    members = list(range(4))
    topology = SimpleNamespace(tp_size=1, exp_size=1, cp_size=4)
    parents, commands, rows = {}, [], {}
    for r in members:
        for p in ('forward', 'backward', 'bucket'):
            name = p+'_step' if p != 'bucket' else 'dp_allreduce'
            texts = list(launches(r, members, p, 1, 2097152, 1.)) if p != 'bucket' else [
                f'trace_src_func=all_reduce,group=dp,group_ranks={members},comm_func=allreduce,async_op=False,'
                'bucket_id=0,bucket_offset=0,bucket_numel_unpadded=2,input__shape=[2],input__dtype=torch.float32,'
                'reduce_op=RedOpType.SUM']
            fields = dict(duration=3., cmd_uid=f'{name}-{r}', batch_id=0, timing_basis=PARENT_BASIS, sub_operations=texts)
            children = read_children(r, name, fields, dict(cp=members, dp=members))
            commands.append((r, name, fields, children))
            if p != 'bucket':
                op = Operation(name, wrank_id=r, batch_id=0, cmd_uid=fields['cmd_uid'], end_timestamp=4., trace_metadata=fields)
                op.attention_phase = p
                parents[r, p] = op
                if p == phase:
                    rows[r] = [c.fields for c in children]
    assert 'cp' in CMD_SUBOP_PARALLELISM[phase+'_step'] and _cmd_has_parallel_suboperations(phase+'_step', topology, rows[2])
    spec = dict(repetition=0, ordinal=0, compute_costs=COSTS, context_attention={'cp_comm_type': 'p2p'},
                invocations=1, kv_bytes=2097152, dtype='torch.bfloat16')
    memberships = [dict(cp=members, dp=members) for r in members]
    replay = AttentionReplay(commands, memberships, 1, spec)
    with pytest.raises(ValueError, match='Missing scheduled CP parents'):
        replay.bind([])
    without_transfers = [(r, n, dict(f, sub_operations=[]), []) if n == phase+'_step' else (r, n, f, cs)
                         for r, n, f, cs in commands]
    with pytest.raises(ValueError, match=f'rank 0 {phase} invocation 0 round 0: missing isend'):
        AttentionReplay(without_transfers, memberships, 1, spec)
    replay.bind(parents.values())
    backend = AnalyticalCCBackend(None)
    requests = {}

    def predict(request):
        requests[request.metadata['transfer_id']] = request
        return backend.predict(request)

    for p in ('forward', 'backward'):
        for r in members:
            completed = replay.arrive(parents[r, p], .1 * r, predict, topology)
        if p == phase:
            graph = completed
    assert not replay.pending
    first = f'{graph.identity}/inv0/round0/2->{remote}'
    assert requests[first].comm_group == (2, remote) and requests[first].metadata['group_ranks'] == members
    assert graph.nodes[first]['duration_ms'] > 0 and graph.arrivals[2] == .2

    # The first other member is 0 in both phases. Reject that peer on the wire,
    # and refuse all legacy paths that would price a peer without the matched send and receive.
    send = next(row for row in rows[2] if row['comm_func'] == 'isend')
    send['destination_rank'] = 0
    with pytest.raises(ValueError, match=f'rank 2 {phase} invocation 0 round 0 isend 2->0'):
        list(paired_exchanges(rows, members, phase, 'p2p', 1, 2097152, 'torch.bfloat16'))
    runtime = TimelinesManager.__new__(TimelinesManager)
    endpoint = Operation('send_cp', wrank_id=2, group_kind='cp', mg_state='steady', op_kind='comm',
                         trace_metadata={'group_ranks': members})
    assert runtime._get_comm_operation_kind_and_parallel_dimension(endpoint) == ('p2p', 'cp')
    with pytest.raises(ValueError, match='Rank 2 send_cp'):
        runtime._build_comm_request_metadata(endpoint, [endpoint], members, 'p2p')
    for kind, dimension in [('p2p', 'pp'), ('allreduce', 'cp')]:
        with pytest.raises(ValueError, match='Rank 2 send_cp'):
            runtime._get_comm_matching_operation_name_and_wrank_id(endpoint, kind, dimension, None)


def test_substep_work_reaches_the_parent_join(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    ranks, reports = native_sample(tmp_path / 'native')
    costs = {p: dict(budget, correction_ms=.004) for p, budget in COSTS.items()}
    result = formal(tmp_path / 'substep', ranks, reports, costs)
    attention = result['attention']
    nodes = {n['id']: n for n in attention['nodes'] + attention['transfers']}
    for parent in attention['parents']:
        rank = result['ranks'][parent['rank']]
        children = [op for op in rank['compute'] if op.get('parent_uid') == parent['cmd_uid']]
        assert all(op['phase'] == parent['phase'] for op in children)
        assert sum(op['duration'] for op in children) == pytest.approx(.13 + 32 * (.1 + .004))
        assert sum(op['finish_time'] - op['join_time'] for op in children) == pytest.approx(sum(op['duration'] for op in children))
        for op in children:
            node = nodes[op['attention_node_id']]
            assert (op['join_time'], op['finish_time']) == (node['ready_ms'], node['finish_ms'])
        marker, = [op for op in rank['compute'] if op['cmd_uid'] == parent['cmd_uid'] and op['name'] == parent['phase']+'_step']
        assert nodes[parent['join_id']]['finish_ms'] == marker['join_time'] == marker['finish_time']
        if (parent['phase'] == 'forward') == (rank['rank'] < 2):
            phase = parent['phase']
            peer = result['ranks'][rank['rank'] ^ 2]
            send, = [op for op in rank['communication'] if op['name'] == 'send_'+phase and op['batch_id'] == marker['batch_id']]
            recv, = [op for op in peer['communication'] if op['name'] == 'recv_'+phase and op['batch_id'] == marker['batch_id']]
            assert send['join_time'] >= marker['finish_time']
            start = max(send['join_time'], recv['join_time'])
            assert send['finish_time'] == recv['finish_time'] == start + send['duration']
    for node in nodes.values():
        assert node['finish_ms'] - node['ready_ms'] == pytest.approx(node['duration_ms'])
        if node['predecessors']:
            assert node['ready_ms'] == max(nodes[p]['finish_ms'] for p in node['predecessors'])


def test_child_intake_precedes_topology_and_command_filters(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'megatron-sim-engine'))
    from src.core.context_trace import read_children
    from src.core.simu_engine import _cmd_has_parallel_suboperations
    from types import SimpleNamespace

    def read(parent, text, cp=(0, 1)):
        return read_children(0, parent, dict(batch_id=0, cmd_uid='cmd-0', sub_operations=[text]),
                             dict(cp=list(cp), dp=[0, 1], tp=[0, 2], exp=[0, 2], mp=[0, 2], ep=[0, 2]))

    send = next(launches(0, [0, 1], 'forward', 1, 32, 1.))
    for parent, cp in [('get_batch', (0, 1)), ('forward_step', (0,))]:
        with pytest.raises(ValueError, match=f'rank 0 parent {parent}.*unexpected CP endpoint.*isend'):
            read(parent, send, cp)
    reduction = ('trace_src_func=all_reduce,duration=0.0,timestamp=1.0,input__shape=[20],input__dtype=torch.float32,'
                 'reduce_op=RedOpType.SUM,async_op=False,comm_func=allreduce')
    bucket = reduction + ',group=dp,group_ranks=[0, 1],bucket_id=0,bucket_offset=0,bucket_numel_unpadded=21'
    for text, error in [(reduction+',group=dp', 'invalid dense reduction'), (bucket, 'invalid dense reduction'),
                        (bucket+',group_ranks=[0, 2]', 'duplicate child field group_ranks')]:
        with pytest.raises(ValueError, match='rank 0 parent dp_allreduce batch 0 child 0.*'+error):
            read('dp_allreduce', text)
    for group in ('tp', 'exp'):
        with pytest.raises(ValueError, match=f'rank 0 parent forward_step.*unsupported {group} child.*all_reduce'):
            read('forward_step', reduction+f',group={group},group_ranks=[0, 2]')
    for parent, group, members in [('forward_step', 'tp', [0]), ('optimizer_step', 'mp', [0]),
                                   ('dp_allreduce', 'ep', [0, 1])]:
        with pytest.raises(ValueError, match=f'rank 0 parent {parent} batch 0 child 0'):
            read(parent, reduction+f',group={group},group_ranks={members}')
    for members in ([0], [0, 1]):
        with pytest.raises(ValueError, match='rank 0 parent dp_allreduce batch 0 child 0 bucket None'):
            read('dp_allreduce', reduction.replace('[20]', '[1]')+f',group=dp,group_ranks={members}')
    scalar, = read('optimizer_step', reduction.replace('[20]', '[1]')+',group=mp,group_ranks=[0, 2]')
    assert scalar.kind == 'collective'
    with pytest.raises(AttributeError, match='tp_size'):
        _cmd_has_parallel_suboperations('forward_step', SimpleNamespace(exp_size=1, cp_size=1), [reduction])
    assert not _cmd_has_parallel_suboperations('forward_step', SimpleNamespace(tp_size=1, exp_size=1, cp_size=1), [reduction])


def test_completed_views_and_local_owners(monkeypatch, tmp_path):
    from dataclasses import replace
    monkeypatch.syspath_prepend(str(INTEGRATION))
    from analyze_target_dense_q6 import prepare_sample, bind_structural_sample
    from target_timing_cases import get_case
    import simulate_trace_step as runner

    case = get_case('dense_te_cp2')
    ranks, reports = native_sample(tmp_path / 'native', 'split')
    traces, schedule = prepare_sample(ranks, tmp_path / 'run', case)
    binding = traces.parent / 'context_attention.json'
    binding.write_text(json.dumps(bind_structural_sample(case, ranks, reports, traces, 0, 14, COSTS)))
    report = runner.attention_report

    def inspect(timelines):
        rank = timelines.stages_timeline_process_dict[0]
        op = next(o for o in rank.comm_timeline if o.name == 'send_cp')
        graph = timelines.attention.parents[0, 'forward', op.batch_id]
        request = graph.requests[op.transfer_id]
        with monkeypatch.context() as patch:
            patch.setitem(op.trace_metadata, 'payload_bytes', request.data_size_bytes // 2)
            with pytest.raises(ValueError, match='rank 0 parent forward_step batch 0 child 0'):
                report(timelines)
        with monkeypatch.context() as patch:
            patch.setitem(graph.requests, op.transfer_id, replace(request, data_size_bytes=request.data_size_bytes // 2))
            with pytest.raises(ValueError, match='rank 0 parent forward_step batch 0 child 0'):
                report(timelines)
        op.trace_metadata['input__shape'][0] //= 2
        with pytest.raises(ValueError, match='rank 0 parent forward_step batch 0 child 0'):
            report(timelines)
        op.trace_metadata['input__shape'][0] *= 2
        batches = [o for o in rank.final_merge_timeline if o.name == 'get_batch']
        call = batches[0].local_calls.pop(0)
        for other in (batches[1], next(o for o in rank.final_merge_timeline if o.name == 'optimizer_step')):
            with monkeypatch.context() as patch:
                patch.setattr(other, 'local_calls', [call, *getattr(other, 'local_calls', ())], raising=False)
                with pytest.raises(ValueError, match='rank 0 parent get_batch batch 0 child 0: singleton carried by'):
                    report(timelines)
        batches[0].local_calls.insert(0, call)
        return report(timelines)

    monkeypatch.setattr(runner, 'attention_report', inspect)
    result = runner.simulate(traces, schedule, world_size=4, local_size=4, pp_size=2, tp_size=1, exp_size=1,
                             microbatches=4, case=case, context_sample=binding)
    assert result['attention']['reconciliation']['local_singletons'] == 73
    segments = result['ranks'][0]['compute'] + result['ranks'][0]['communication']
    split, = [op for op in segments if any(c['parent'] == 'dp_allreduce' for c in op.get('local_calls', []))]
    assert split['name'] != 'dp_allreduce'


def test_prepared_pipeline_must_match_raw_capture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    from analyze_target_dense_q6 import prepare_sample, bind_structural_sample
    from target_timing_cases import get_case

    case = get_case('dense_te_cp2')
    ranks, reports = native_sample(tmp_path / 'native')
    traces, _ = prepare_sample(ranks, tmp_path / 'run', case)
    for rank, name in [(1, 'send_forward'), (3, 'recv_forward')]:
        path = traces / f'rank{rank}.txt'
        lines = path.read_text().splitlines()
        index = next(i for i, line in enumerate(lines) if f':{name}(' in line)
        lines[index] = lines[index].replace('[128, 1, 4096]', '[64, 1, 4096]')
        path.write_text('\n'.join(lines) + '\n')
    with pytest.raises(ValueError, match=r'Rank 1 parent send_forward batch 0 command ordinal .*input__shape'):
        bind_structural_sample(case, ranks, reports, traces, 0, 14, COSTS)


# (local partial start, local correction start, join), in milliseconds since parent arrival.
@pytest.mark.parametrize('lanes,held,early,late', [
    ('independent-streams', (), (2, 6, 9), (2, 6, 16)),
    ('independent-streams', ('partial_start',), (3, 7, 10), (12, 16, 19)),
    ('independent-streams', ('drain_return',), (2, 6, 9), (2, 12, 16)),
    ('independent-streams', ('partial_start', 'drain_return'), (3, 7, 10), (12, 16, 19)),
    ('serial-in-issue-order/queue-held', (), (2, 9, 12), (2, 15, 18)),
    ('serial-in-issue-order/ready-stream', (), (2, 9, 12), (2, 6, 16)),
    *((f'serial-in-issue-order/{policy}', held, early, late)
      for policy in ('queue-held', 'ready-stream') for held, early, late in [
          (('partial_start',), (3, 10, 13), (12, 19, 22)),
          (('drain_return',), (2, 9, 12), (2, 15, 18))]),
])
def test_peer_release_composes_the_same_join_in_graph_and_projection(monkeypatch, lanes, held, early, late):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(INTEGRATION))
    from context_budget import STRATEGIES, get_case, project
    from src.core.context_attention import AttentionGraph, PeerHolds

    case = get_case('dense_te_cp2')
    prices = {'before': 2., 'setup': 0., 'partial.0': 4., 'partial.1': 3., 'correction.0': 2.,
              'correction.1': 1., 'finish': 2., 'after': 1.}
    ranks = {r: SimpleNamespace(cmd_uid=str(r), attention_phase='forward') for r in (0, 1)}
    edges = [SimpleNamespace(identity=str(r), send=SimpleNamespace(rank=r, name='send'),
                             recv=SimpleNamespace(rank=1-r, name='recv'), request=lambda _, src=r: src) for r in ranks]
    graph = AttentionGraph('test', ranks, lambda r, role: prices[role])
    execution = dict(forward_lanes=lanes, peer_holds=PeerHolds(**dict.fromkeys(held, True)))
    STRATEGIES[case.context_operands].graph.build(graph, 'forward', {0: {0: edges}}, **execution)
    graph.arrivals = dict.fromkeys(ranks, 0.)
    # Both directions can be the slow one; compare the last early schedule to the first.
    for releases, expected in [((3., 2.5), early), ((3., 12.), late), ((3., 2.5), early)]:
        charged = []
        def predict(src):
            charged.append(src)
            return releases[src] - 2.
        graph.schedule(predict, None)
        assert sorted(charged) == [0, 1] and len(graph.transfers) == 2
        for edge in edges:
            link = graph.nodes[edge.identity]
            assert (link['ready_ms'], link['finish_ms']) == (2., releases[edge.send.rank])
        release = max(releases)
        parent = dict(phase='forward', waits=[dict(invocation=0, block=0, copy_ready_ms=release)])
        _, [projected] = project(case, parent, lambda i, role: prices[role], replay_copy=False, **execution)
        seen = set()
        for key, node in graph.nodes.items():
            assert set(node['predecessors']) <= seen
            seen.add(key)
        for rank in ranks:
            nodes = graph.nodes; prefix = f'test/r{rank}/inv0/block0'
            partial = nodes[prefix+'/partial_attention']; correction = nodes[prefix+'/correction']
            join = nodes[graph.landmarks[rank, 0, 0]['join']]['finish_ms']
            assert (partial['ready_ms'], correction['ready_ms'], join) == expected
            assert {k:v[0] for k,v in projected.items()} == dict(post=2., local_ready=2.,
                partial_start=expected[0], correction_start=expected[1], join=expected[2])
            assert nodes[graph.joins[rank]]['finish_ms'] == join + 3.
            assert nodes[f'test/r{rank}/inv0/block1/first_use']['ready_ms'] == release
            assert nodes[prefix+'/first_use']['finish_ms'] == 2.
            assert set(partial['predecessors']) & graph.transfers.keys() == (graph.transfers.keys() if 'partial_start' in held else set())
            if 'drain_return' in held:
                drain = nodes[prefix+'/drain_return']; issue = nodes[prefix+'/correction_issue']
                assert set(drain['predecessors']) == graph.transfers.keys() and drain['duration_ms'] == 0.
                assert issue['predecessors'] == [drain['id']] and issue['finish_ms'] == release
                assert issue['id'] in correction['predecessors'] and drain['id'] not in partial['predecessors']


def test_forward_peer_holds_leave_backward_graph_and_prices_unchanged(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(INTEGRATION))
    from context_budget import STRATEGIES, get_case
    from src.core.context_attention import AttentionGraph, ForwardLanes, PeerHolds

    ranks = {r: SimpleNamespace(cmd_uid=str(r), attention_phase='backward') for r in (0, 1)}
    turns = {b: [SimpleNamespace(identity=f'{b}/{r}', request=lambda _, src=r: src,
             send=SimpleNamespace(rank=r, name='send'), recv=SimpleNamespace(rank=1-r, name='recv')) for r in ranks]
             for b in (0, 1)}
    def backward(holds):
        graph = AttentionGraph('test', ranks, lambda r, role: r + 1.)
        STRATEGIES[get_case('dense_te_cp2').context_operands].graph.build(graph, 'backward', {0: turns},
                forward_lanes=ForwardLanes.READY, peer_holds=holds)
        graph.arrivals = dict.fromkeys(ranks, 0.)
        graph.schedule(lambda src: 1. if src else 10., None)
        assert len(graph.requests) == len(graph.transfers) == 4
        return graph.nodes
    original = backward(PeerHolds())
    for holds in (PeerHolds(partial_start=True), PeerHolds(drain_return=True), PeerHolds(True, True)):
        assert backward(holds) == original


@pytest.mark.parametrize('held,early_join,late_joins', [(None, 12., (18., 16.)),
    ('partial_start', 13., (22., 22.)), ('drain_return', 12., (18., 18.))])
@pytest.mark.parametrize('lanes', ['queue-held', 'ready-stream'])
def test_numerical_entry_applies_and_reports_the_bound_execution(tmp_path, monkeypatch, lanes, held, early_join, late_joins):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    import context_budget
    from analyze_target_dense_q6 import bind_structural_sample, prepare_sample
    from simulate_trace_step import simulate
    from src.core.cc_backend.analytical_backend import AnalyticalCCBackend

    case = context_budget.get_case('dense_te_cp2')
    ranks, reports = native_sample(tmp_path / 'native')
    traces, schedule = prepare_sample(ranks, tmp_path / 'run', case)
    ref = dict(path='fixture', sha256='1'*64, qualification_sha256='2'*64)
    sample = tmp_path / 'context.json'
    sample.write_text(json.dumps(bind_structural_sample(case, ranks, reports, traces, 0, 14, None, ref, context_mode="budget_diagnostic")))

    # Use known prices and two link latencies so the join times distinguish all three policies.
    prices = {'setup': 2., 'partial.0': 4., 'partial.1': 3., 'correction.0': 2., 'correction.1': 1.}
    strategy = context_budget.STRATEGIES[case.context_operands].graph
    cells = {context_budget.cell_key(*divmod(rank, case.cp), phase, role): prices.get(role, 0.)
             for rank in range(case.world) for phase in ('forward', 'backward')
             for role in strategy.roles(phase, case.cp)}
    regime = dict(policy='serial-in-issue-order/'+lanes, identity={'case': case.name, 'device': 'test fixture'},
                  peer_holds={key: key == held for key in ('partial_start', 'drain_return')},
                  verdict='serial-in-issue-order', invocations=2560)
    bound = context_budget.BoundBudget(cells, {}, regime)
    monkeypatch.setattr(context_budget, 'bound_budget', lambda *args, **kwargs: bound)
    predict = AnalyticalCCBackend.predict

    def peer_delay(self, request):
        if transfer := request.metadata.get('transfer_id'):
            return 10. if '/inv1/' in transfer else 1.
        return predict(self, request)

    monkeypatch.setattr(AnalyticalCCBackend, 'predict', peer_delay)
    result = simulate(traces, schedule, world_size=4, local_size=4, pp_size=2, tp_size=1, exp_size=1,
                      microbatches=4, case=case, context_sample=sample)
    attention = result['attention']
    assert attention['lane_regime'] == regime and attention['budget_ref'] == ref
    nodes = {node['id']: node for node in attention['nodes']}
    assert len(attention['transfers']) == 768 and attention['no_pending_work']
    for rank in (0, 1):
        for inv, expected in [(0, early_join), (1, late_joins[lanes == 'ready-stream'])]:
            prefix = f'rep0/sample14/forward/mb0/cp0,1/r{rank}/inv{inv}'
            start = nodes[prefix+'/attention_setup']['ready_ms']
            partial_start = (3. if inv == 0 else 12.) if held == 'partial_start' else 2.
            assert nodes[prefix+'/block0/partial_attention']['ready_ms'] - start == pytest.approx(partial_start)
            assert nodes[prefix+'/join']['finish_ms'] - start == pytest.approx(expected)


def test_context_price_provenance_is_declared(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    import context_budget
    from simulate_trace_step import context_prices

    case = context_budget.get_case('dense_te_cp2')
    prices = {'compute_costs': {'forward': 1., 'backward': 2.}}
    path = tmp_path / 'frozen.json'
    header = dict(case=case.name, synthetic_fixture=False, transferable=True, qualification_sha256='a'*64)
    path.write_text(json.dumps(header | {'format': context_budget.FORMAT}))
    ref = {'budget_ref': dict(path=str(path), sha256=context_budget.digest(path), qualification_sha256='a'*64)}
    assert context_prices(case, prices | {'context_mode': 'structural'}) is None
    for ambiguous in (prices, ref, prices | ref):
        with pytest.raises(ValueError, match='Declare CP context_mode'):
            context_prices(case, ambiguous)
    for mode in ('structural', 'formal', 'budget_diagnostic'):
        with pytest.raises(ValueError, match='Inline CP budget'):
            context_prices(case, ref | {'context_mode': mode, 'budget_cells': {}})
        with pytest.raises(ValueError):
            context_prices(case, prices | ref | {'context_mode': mode})
    with pytest.raises(ValueError, match='placeholders refused'):
        context_prices(case, prices | {'context_mode': 'formal'})
    with pytest.raises(ValueError, match='GPU-active union'):
        context_prices(case, ref | {'context_mode': 'formal'})
    # An unknown format cannot select the diagnostic union reader through the formal entry.
    path.write_text(json.dumps(header | {'format': 'elapsed-reader-test-double'}))
    ref['budget_ref']['sha256'] = context_budget.digest(path)
    monkeypatch.setattr(context_budget, 'bound_budget', lambda *a, **kw: kw['formal'])
    with pytest.raises(ValueError, match='unknown price format'):
        context_prices(case, ref | {'context_mode': 'formal'})
    assert context_prices(case, ref | {'context_mode': 'budget_diagnostic'}) is False
