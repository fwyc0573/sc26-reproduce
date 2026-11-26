"""The pinned target's CPU 1F1B command stream, with explicit structural fixture operands."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

from test_context_attention_simulation import COSTS, launches
from test_target_overlap_simulation import INTEGRATION, trace_line


@pytest.fixture(scope='module', params=(1, 2), ids=('cp1', 'cp2'))
def structural_sample(request, tmp_path_factory):
    sys.path.insert(0, str(INTEGRATION))
    from analyze_target_dense_q6 import trace_utils
    from context_exchanges import PARENT_BASIS
    from context_operands import protocol
    from probe_target_model_constructors import expected_control
    import target_dense_timing_matrix as timing
    from target_timing_cases import get_case, training_arguments

    case = get_case(f'dense_te_cp{request.param}_s4096_pp4')
    directory = tmp_path_factory.mktemp(case.name)
    schedule, samples = directory / 'schedule', directory / 'samples'
    subprocess.run([sys.executable, '-B', str(INTEGRATION / 'probe_target_pipeline_schedule.py'),
                    '--target-source', str(timing.TARGET), '--case', case.name,
                    '--output-directory', str(schedule)], check=True)
    samples.mkdir()
    args = training_arguments(case, None)
    number = lambda flag: int(args[args.index(flag) + 1])
    hidden, local_seq = number('--hidden-size'), number('--seq-length') // case.cp
    batch = number('--micro-batch-size')
    spec = protocol(case) if case.context_operands else None
    ranks, reports = {}, {}
    for rank in range(case.world):
        stage = rank // case.cp
        group = list(case.stage_ranks(stage))
        lane = list(range(rank % case.cp, case.world, case.cp))
        lines, commands = [], []
        for i, raw in enumerate((schedule / f'rank{rank}.txt').read_text().splitlines()):
            _, name, fields = trace_utils.parse_trace_line(raw)
            # Structural costs only; CPU wall clocks do not measure H800 work.
            fields.update(timestamp=3. * (i + 1), duration=1.)
            ts = fields['timestamp']
            children = []
            if fields['group_kind'] == 'pp':
                fields.update(duration=0., input__shape=[local_seq, batch, hidden], input__dtype='torch.bfloat16')
            if name in ('forward_step', 'backward_step') and spec:
                phase = name.split('_')[0]
                children.extend(launches(rank, group, phase, spec.invocations, spec.elements * 2, ts - 1.))
                fields['timing_basis'] = PARENT_BASIS
            if name == 'dp_allreduce':
                children.append(f'trace_src_func=all_reduce,duration=0.0,timestamp={ts},group=dp,'
                                f'comm_func=allreduce,group_ranks={group},input__shape=[256],input__dtype=torch.float32,'
                                'reduce_op=RedOpType.SUM,async_op=False,bucket_id=0,bucket_offset=0,bucket_numel_unpadded=256')
                if rank in (lane[0], lane[-1]):
                    children.append(f'trace_src_func=all_reduce,duration=0.0,timestamp={ts},group=ep,'
                                    f'comm_func=allreduce,group_ranks={[lane[0], lane[-1]]},input__shape=[51200, {hidden}],'
                                    'input__dtype=torch.float32,reduce_op=RedOpType.SUM')
            if name == 'optimizer_step':
                children.append(f'trace_src_func=all_reduce,duration=0.0,timestamp={ts},group=mp,'
                                f'comm_func=allreduce,group_ranks={lane},input__shape=[1],input__dtype=torch.float32,'
                                'reduce_op=RedOpType.SUM')
            fields['sub_operations'] = children
            line = trace_line(rank, name, **fields)
            lines.append(line)
            if fields['group_kind'] != 'pp':
                commands.append(dict(name=name, trace=line, duration_ms=fields['duration'], sub_operations=children,
                                     timing_basis=fields.get('timing_basis')))
        ranks[rank] = lines
        path = samples / f'rank{rank}.txt'
        path.write_text('\n'.join(lines) + '\n')
        reports[rank] = path.with_suffix('.json')
        reports[rank].write_text(json.dumps(dict(case=case.name, rank=rank, execution_completed=True, timing_mode='on',
            arguments=args, resolved_configuration=expected_control(case), trace_sha256=timing.sha256(path),
            context_attention=dict(cp_comm_type='p2p', num_query_groups=number('--num-attention-heads'),
                                   kv_channels=hidden // number('--num-attention-heads')),
            samples=[dict(ordinal=j, measured=False) for j in range(case.steps - 1)] +
                    [dict(ordinal=case.steps-1, measured=True, commands=commands)])))
    return case, directory, ranks, reports


def test_structural_intake(structural_sample, monkeypatch):
    from analyze_target_dense_q6 import simulate_sample
    from probe_context_operands import match_structural_rows
    case, directory, ranks, reports = structural_sample
    options = {}
    if case.context_operands:
        observed = match_structural_rows(directory, case)
        assert observed == dict(ranks=8, matched_transfers=768, sent_bytes=24 * 2**30, endpoint_rows=1536)
        options.update(context_mode='structural', context_reports=reports, attention_costs=COSTS)
    if options:
        row = simulate_sample('event_on', 0, case.steps-1, ranks, None, directory / 'run',
                              python=sys.executable, case=case, **options)
        result = json.loads(Path(row['simulation']).read_bytes())
        check_interior_agreement(structural_sample)
    else:
        # The legacy control report omits request metadata; observe the real analytical backend.
        from analyze_target_dense_q6 import prepare_sample
        from simulate_trace_step import simulate
        from src.core.cc_backend.analytical_backend import AnalyticalCCBackend
        requests = []
        predict = AnalyticalCCBackend.predict
        def observe(self, request):
            if request.group_kind == 'pp':
                requests.append((tuple(request.comm_group), request.data_size_bytes))
            return predict(self, request)
        monkeypatch.setattr(AnalyticalCCBackend, 'predict', observe)
        traces, schedule = prepare_sample(ranks, directory/'run', case)
        result = simulate(traces, schedule, world_size=case.world, local_size=case.world, pp_size=case.pp,
                          tp_size=case.tp, exp_size=case.ep, microbatches=case.microbatches, case=case)
        assert set(requests) == {((i, i+1), 32*2**20) for i in range(case.pp-1)}
    assert result['execution_completed'] and len(result['ranks']) == case.world
    if options:
        assert result['attention']['no_pending_work'] and not result['attention']['unmatched_transfers']
    for timeline in result['ranks']:
        rank = timeline['rank']
        previous, following = case.pipeline_neighbors(rank)
        pp = [op for op in timeline['communication'] if op['group_kind'] == 'pp']
        expected = {name:case.microbatches for peer, names in ((previous, ('recv_forward', 'send_backward')),
                     (following, ('send_forward', 'recv_backward'))) if peer is not None for name in names}
        assert Counter(op['name'] for op in pp) == expected
        for op in pp:
            peer = previous if op['name'] in ('recv_forward', 'send_backward') else following
            assert op['tensor_shape'] == [4096 // case.cp, 1, 4096] and op['tensor_dtype'] == 'torch.bfloat16'
            if not options:
                continue
            assert op['prediction_group'] == sorted((rank, peer))
            assert op['prediction_bytes'] == 32 * 2**20 // case.cp


def check_interior_agreement(structural_sample):
    from context_exchanges import context_spec, rank_commands
    from src.core.context_trace import AttentionReplay, read_children
    case, _, ranks, reports = structural_sample
    commands = []
    for rank, path in reports.items():
        report = json.loads(path.read_bytes())
        spec = context_spec(case, report['context_attention'], report['resolved_configuration'], report['arguments'])
        for name, fields in rank_commands(case, rank, '\n'.join(ranks[rank]), report['samples'][-1]['commands']):
            commands.append((rank, name, fields, read_children(rank, name, fields, spec['memberships'][rank])))
    # Rank 2's forward receive (from 0) and send (to 4) used to share the same agreement key.
    # Give the 2->4 cut a distinct but consistent extent. Then break only its opposite endpoint.
    affected = [f for r,n,f,_ in commands if (r,n) in ((2,'send_forward'), (4,'recv_forward')) and f['batch_id'] == 0]
    assert len(affected) == 2
    for fields in affected:
        fields['input__shape'] = [1024, 1, 4096]
    AttentionReplay(commands, spec['memberships'], case.microbatches, spec)
    affected[1]['input__shape'] = [2048, 1, 4096]
    with pytest.raises(ValueError, match=r'rank 2 parent send_forward batch 0 .*disagrees with rank 4 parent recv_forward'):
        AttentionReplay(commands, spec['memberships'], case.microbatches, spec)
