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
    from context_exchanges import EXCHANGE_ROUNDS
    stride = 1 if phase == 'forward' else -1
    idx = members.index(rank)
    directions = [('isend', rank, members[(idx + stride) % len(members)]),
                  ('irecv', members[(idx - stride) % len(members)], rank)]
    rounds = EXCHANGE_ROUNDS['p2p'](len(members))[phase]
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
                fields.update(input__shape=[128, 1, 4096], input__dtype='torch.bfloat16')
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
                    # Last-stage cross entropy records a TP singleton even when TP=1.
                    children.append(f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]},'
                        f'input__shape=[128, 1],input__dtype=torch.float32,group=tp,group_ranks=[{rank}],'
                        'async_op=False,reduce_op=RedOpType.SUM,source_rank=None,comm_func=allreduce')
                fields.update(sub_operations=children, timing_basis=PARENT_BASIS)
            if name == 'dp_allreduce':
                group = f',group_ranks={members}'
                if rank == 0:
                    group = {'missing': '', 'singleton': ',group_ranks=[0]', 'stage': ',group_ranks=[0, 2]'}.get(mutation, group)
                fields['sub_operations'] = [f'trace_src_func=all_reduce,duration=0.0,timestamp={fields["timestamp"]-.1},'
                    f'group=dp,comm_func=allreduce{group},input__shape=[10000000],input__dtype=torch.float32,'
                    'reduce_op=RedOpType.SUM,async_op=False,bucket_id=0,bucket_offset=0,bucket_numel_unpadded=9999999']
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


def formal(arm, ranks, reports):
    from analyze_target_dense_q6 import simulate_sample
    report = simulate_sample('event_on', 0, 14, ranks, None, arm, python=sys.executable, case='dense_te_cp2',
                             context_reports=reports, attention_costs=COSTS)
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
    for arm, delay in [('base', ''), ('delay', EDGE)]:
        log = tmp_path / f'{arm}.requests'
        monkeypatch.setenv('REQUEST_LOG', str(log))
        monkeypatch.setenv('DELAY_EDGE', delay)
        arms.append(formal(tmp_path / arm, ranks, reports))
        requests.append([json.loads(line) for line in log.read_text().splitlines()])
    base, delayed = arms
    changes = [(a[0], b[-1] - a[-1]) for a,b in zip(*requests, strict=True) if a != b]
    assert changes == [(EDGE, pytest.approx(1.))]
    report = base['attention']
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
        assert r['counts']['forward_step'] == r['counts']['backward_step'] == 4
        views.update(op['transfer_id'] for op in r['communication'] if op['group_kind'] == 'cp')
        bucket, = [op for op in r['communication'] if op['name'] == 'dp_allreduce']
        assert bucket['trace_metadata']['group_ranks'] == bucket['prediction_group'] == base['parallel_groups']['dp_cp_groups'][rank // 2]
        assert bucket['prediction_bytes'] == 40000000 and bucket['trace_metadata']['bucket_numel_unpadded'] == 9999999
        assert bucket['trace_metadata']['reduce_op'] == 'RedOpType.SUM' and bucket['duration'] > 0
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


@pytest.mark.parametrize('mutation, message', [
    ('peer', 'rank 0 forward invocation 0 round 0 isend 0->2'),
    ('invocation', 'rank 1 forward invocation 0 round 0: unmatched irecv 0->1'),
    ('round', 'rank 1 backward invocation 0 round 1 irecv 0->1'),
    ('terminal', 'rank 0 backward invocation 0 round 1: missing isend 0->1'),
    ('shape', 'rank 1 forward invocation 0 round 0: unmatched irecv 0->1'),
    ('missing', 'rank 0 dense bucket 0'), ('singleton', 'rank 0 dense bucket 0'), ('stage', 'rank 0 dense bucket 0'),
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
    from context_exchanges import paired_exchanges, trace_fields
    from src.core.cc_backend.analytical_backend import AnalyticalCCBackend
    from src.core.context_attention import AttentionReplay
    from src.core.simu_engine import (CMD_SUBOP_PARALLELISM, Operation, TimelinesManager,
                                      _cmd_has_parallel_suboperations)
    from types import SimpleNamespace

    members = list(range(4))
    topology = SimpleNamespace(tp_size=1, exp_size=1, cp_size=4)
    name = phase + '_step'
    rows = {r: [trace_fields(s) for s in launches(r, members, phase, 1, 2097152, 1.)] for r in members}
    assert 'cp' in CMD_SUBOP_PARALLELISM[name] and _cmd_has_parallel_suboperations(name, topology, rows[2])
    parents = {r: Operation(name, wrank_id=r, batch_id=0, cmd_uid=f'r{r}', end_timestamp=4.,
                            trace_metadata={'duration': 3.}) for r in members}
    for op in parents.values():
        op.attention_phase = phase
    replay = AttentionReplay(dict(repetition=0, ordinal=0, compute_costs=COSTS, context_attention={'cp_comm_type': 'p2p'}))
    replay.bind(members, phase, 0, parents, paired_exchanges(rows, members, phase, 'p2p', 1, 2097152, 'torch.bfloat16'))
    backend = AnalyticalCCBackend(None)
    requests = {}

    def predict(request):
        requests[request.metadata['transfer_id']] = request
        return backend.predict(request)

    for r in members:
        graph = replay.arrive(parents[r], .1 * r, predict, topology)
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
