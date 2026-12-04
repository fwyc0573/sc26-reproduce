"""Exercise the pinned callers in a fresh interpreter (the suite also imports old Megatron)."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
TARGET = Path('/data/ycfeng/tmp/megatron-target-685fb8b')
INTEGRATION = ROOT / 'tests/integration/megatron_fidelity'


def check_launch_boundary(meter, command_type, group, rank):
    import torch
    import torch.distributed as dist
    from megatron.core.context_parallel.sequence_roll import roll_contiguous_fields

    posted = []
    native = dist.batch_isend_irecv

    @wraps(native)
    def counted(ops):
        work = native(ops)
        posted.append(work)
        return work

    with patch.object(dist, 'batch_isend_irecv', counted), meter.cp_primitives(group):
        tokens = torch.tensor([rank * 2, rank * 2 + 1])
        with pytest.raises(ValueError, match=f'Cannot identify CP forward invocation on rank {rank}'):
            with meter.operation('forward_step', 'steady'):
                roll_contiguous_fields((tokens,), group)
        assert posted == []

        class Pair(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                recv = torch.empty_like(value)
                ops = [dist.P2POp(op, tensor, 1 - rank, group)
                       for op, tensor in ((dist.isend, value), (dist.irecv, recv))]
                work = dist.batch_isend_irecv(ops)
                assert len(posted) == 1 and work is posted[0]
                for request in work:
                    request.wait()
                assert recv.item() == 1 - rank
                return recv

        encode = command_type._format_sub_operation
        directions = []

        def fail_second(direction, *args):
            directions.append(direction)
            if len(directions) == 2:
                raise LookupError('second endpoint')
            return encode(direction, *args)

        before = list(meter.traces[rank])
        with patch.object(command_type, '_format_sub_operation', staticmethod(fail_second)):
            with pytest.raises(ValueError, match=f'Rank {rank} forward_step: invalid launch capture: second endpoint'):
                with meter.operation('forward_step', 'steady') as command:
                    Pair.apply(torch.tensor([rank]))
                    assert command.sub_operations == [] and directions == ['isend', 'irecv']
        assert meter.current['capture_error'] and meter.traces[rank] == before and not meter.current['commands']
        print(f'Rank {rank}: unsupported roll posted 0; second endpoint failed; 1 native batch, original Work drained', flush=True)


def worker(rank, world, directory, bucket):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.context_parallel.sequence_roll import roll_contiguous
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import flash_attn_p2p_communicate
    from context_exchanges import trace_fields
    from probe_target_capture import load

    cmd = load('cmd_cpu', ROOT / 'megatron/profiler/cmd.py')
    capture = load('capture_cpu', ROOT / 'megatron/profiler/core020_capture.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    meter = capture.CoarseCapture(Command, 0, 'on')
    meter.rank, meter.stage = rank, 0
    meter.current = {'ordinal': 0, 'commands': []}
    dist.init_process_group('gloo', init_method=(directory / 'rdv').as_uri(), rank=rank, world_size=world)
    try:
        with ExitStack() as stack:
            # Only CUDA allocation-device lookup, stream bookkeeping and CMD's enclosing
            # CPU clock use fixtures. All groups, work objects and tensor movement are real.
            stack.enter_context(patch.object(torch.cuda, 'current_device', lambda: 'cpu'))
            stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
            if bucket:
                from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
                from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
                from megatron.core.transformer.transformer_config import TransformerConfig
                ps.initialize_model_parallel(context_parallel_size=2, pipeline_model_parallel_size=2,
                                             create_gloo_process_groups=False)
                stack.callback(ps.destroy_model_parallel)
                config = TransformerConfig(num_layers=2, hidden_size=8, num_attention_heads=2,
                                           context_parallel_size=2, pipeline_model_parallel_size=2,
                                           pipeline_dtype=torch.float32, use_cpu_initialization=True)
                ddp = DistributedDataParallel(config, DistributedDataParallelConfig(), torch.nn.Linear(8, 2))
                assert ddp.dp_group.size() == 1 and ddp.dp_cp_group.size() == 2
                stack.enter_context(patch.object(torch.cuda, 'current_stream', lambda: None))
                stack.enter_context(patch.object(_ParamAndGradBucketGroup, 'start_grad_sync',
                    meter.gradient_buckets(_ParamAndGradBucketGroup.start_grad_sync)))
                # Exercise group-relative peers on both PP stages (including global
                # ranks 2 and 3) and pass the resulting raw CMDs to the worker reader.
                group = ps.get_context_parallel_group()
                meter.stage = ps.get_pipeline_model_parallel_rank()

                def exchange(value):
                    peer = 1 - group.rank()
                    recv = torch.empty_like(value)
                    send = value.contiguous()
                    sending = dist.isend(send, group=group, group_dst=peer)
                    dist.irecv(recv, group=group, group_src=peer).wait()
                    sending.wait()
                    return recv

                class Exchange(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, value):
                        return exchange(value)

                    @staticmethod
                    def backward(ctx, grad):
                        return exchange(exchange(grad))

                with meter.operation('get_batch', 'steady'):
                    pass
                with meter.parallel_collectives(cp_size=2):
                    with meter.operation('forward_step', 'steady'):
                        x = torch.full((16,), rank, dtype=torch.bfloat16, requires_grad=True)
                        y = Exchange.apply(x)
                        assert torch.all(y == (rank ^ 1))
                    with meter.operation('backward_step', 'steady'):
                        y.sum().backward()
                # The native pipeline observer writes these two messages only to TXT.
                # Carry a real tensor in both directions between the two Gloo stages.
                peer = rank ^ 2
                meter.state, meter.warmup_microbatches = 'steady', 0
                meter.current['forward_count'] = 1

                def pipeline(communicator, **kwargs):
                    send = kwargs['tensor_send_next'] if meter.stage == 0 else kwargs['tensor_send_prev']
                    recv = torch.empty_like(send)
                    for work in dist.batch_isend_irecv([dist.P2POp(dist.isend, send, peer),
                                                       dist.P2POp(dist.irecv, recv, peer)]):
                        work.wait()
                    assert recv.item() == peer

                tensor = torch.tensor([rank], dtype=torch.bfloat16)
                meter.pipeline(pipeline)(SimpleNamespace(config=SimpleNamespace(pipeline_dtype=tensor.dtype)),
                    tensor_send_next=tensor if meter.stage == 0 else None, recv_next=meter.stage == 0,
                    tensor_send_prev=tensor if meter.stage == 1 else None, recv_prev=meter.stage == 1,
                    tensor_shape=tensor.shape)
                if meter.stage == 1:
                    with meter.operation('loss_func', 'steady'):
                        pass
                ddp(torch.full((1, 8), float(rank + 1))).sum().backward()
                with meter.operation('dp_allreduce', 'finalize'):
                    ddp.finish_grad_sync()
                expected = float((rank // 2) * 2) + 1.5
                assert torch.all(ddp.module.weight.main_grad == expected)
                rows = [trace_fields(x) for x in meter.current['commands'][-1]['sub_operations']]
                assert len(rows) == 1 and rows[0]['comm_func'] == 'allreduce' and rows[0]['group'] == 'dp'
                assert rows[0]['group_ranks'] == dist.get_process_group_ranks(ddp.dp_cp_group)
                result = rows[0]
                with meter.operation('optimizer_step', 'finalize'):
                    pass
                (directory / f'capture{rank}.json').write_text(json.dumps(meter.current['commands']))
                (directory / f'rank{rank}.txt').write_text('\n'.join(meter.traces[rank]) + '\n')
            else:
                group = dist.new_group(backend='gloo')
                if world == 2:
                    check_launch_boundary(meter, Command, group, rank)
                members = dist.get_process_group_ranks(group)
                stack.enter_context(patch.object(ps, 'get_context_parallel_group', lambda check_initialized=True: group))
                stack.enter_context(meter.parallel_collectives())
                result = {}
                for batched in (False, True):
                    def rounds(phase):
                        stride = 1 if phase == 'forward' else -1
                        dst, src = members[(rank + stride) % world], members[(rank - stride) % world]
                        for turn in range(world - int(phase == 'forward')):
                            width = 6 if phase == 'forward' or turn in (0, world - 1) else 12
                            send = torch.full((width,), float(rank + turn), dtype=torch.bfloat16)
                            recv = torch.empty_like(send)
                            for work in flash_attn_p2p_communicate(rank, send, dst, recv, src, group, batched):
                                work.wait()
                            assert torch.all(recv == src + turn)

                    class Ring(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, value):
                            rounds('forward')
                            return value.clone()

                        @staticmethod
                        def backward(ctx, grad):
                            rounds('backward')
                            return grad

                    with meter.operation('forward_step', 'steady'):
                        x = torch.ones(1, requires_grad=True)
                        y = Ring.apply(Ring.apply(x))
                    with meter.operation('backward_step', 'steady'):
                        y.sum().backward()
                    result[str(batched)] = [[trace_fields(x) for x in c['sub_operations']]
                        for c in meter.current['commands'][-2:]]
                with meter.operation('forward_step', 'steady'):
                    value = (torch.arange(4.) + 4 * rank).requires_grad_()
                    rolled = roll_contiguous(value, 0, group)
                    assert rolled[-1] == (0 if rank == world - 1 else 4 * (rank + 1))
                with meter.operation('backward_step', 'steady'):
                    rolled.sum().backward()
                    assert value.grad[0] == int(rank > 0)
                result['roll'] = [[trace_fields(x) for x in c['sub_operations']]
                                  for c in meter.current['commands'][-2:]]
        (directory / f'rank{rank}.json').write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def run_gloo(directory, world, kind):
    subprocess.run([sys.executable, '-B', __file__, str(directory), str(world), kind],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'), check=True, timeout=150)
    return [json.loads((directory / f'rank{r}.json').read_text()) for r in range(world)]



def test_cp_primitives_fresh_import_does_not_load_training():
    """The replay seam must remain importable without the native training stack."""
    code = f"""
import importlib.util
import sys
from pathlib import Path

path = Path({str(ROOT / 'megatron/profiler/cp_primitives.py')!r})
spec = importlib.util.spec_from_file_location('cp_primitives_fresh', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.ExchangeParent.__module__ == 'cp_primitives_fresh'
assert module.intercept_cp.__module__ == 'cp_primitives_fresh'
assert not any(name == 'megatron.training' or name.startswith('megatron.training.')
               for name in sys.modules)
print('CP_PRIMITIVES_FRESH_IMPORT_PASS')
"""
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert 'CP_PRIMITIVES_FRESH_IMPORT_PASS' in result.stdout


@pytest.mark.parametrize('world', [2, 4])
def test_cp_primitives(world, tmp_path):
    sys.path.insert(0, str(INTEGRATION))
    from context_exchanges import match_exchanges
    rows = run_gloo(tmp_path, world, 'ring')
    for batch in (False, True):
        for p, phase in enumerate(('forward', 'backward')):
            records = {r: row[str(batch)][p] for r, row in enumerate(rows)}
            assert all(child['primitive'] == ('batch_isend_irecv' if batch else child['comm_func'])
                       for children in records.values() for child in children)
            matched = match_exchanges(records, list(range(world)), phase, 'p2p', 2, 12, 'torch.bfloat16')
            count = (world - 1 if p == 0 else world) * 2 * world
            assert matched == {'matched_transfers': count,
                'sent_bytes': 12 * 2 * world * ((world - 1) if p == 0 else 2 * world - 2)}
            print(world, batch, phase, matched)
    for p, stride in enumerate((-1, 1)):
        sends, receives = [], []
        for row in rows:
            for child in row['roll'][p]:
                edge = child['source_rank'], child['destination_rank']
                assert edge[1] == edge[0] + stride and child['payload_bytes'] == 4
                (sends if child['comm_func'] == 'isend' else receives).append(edge)
        assert sorted(sends) == sorted(receives) and len(set(sends)) == world - 1

    crossed = {r: deepcopy(row['False'][0]) for r, row in enumerate(rows)}
    for child in crossed[1]:
        child['invocation'] = 1 - child['invocation']
    with pytest.raises(ValueError, match=r'rank \d+ forward invocation 0 round 0: unmatched irecv \d+->\d+; channel post 0'):
        match_exchanges(crossed, list(range(world)), 'forward', 'p2p', 2, 12, 'torch.bfloat16')

    if world == 4:
        original = {r: row['False'][1] for r, row in enumerate(rows)}
        for mutation in ('wrong peer', 'swapped round', 'missing final gradient', 'unmatched receive'):
            records = deepcopy(original)
            sends = [x for x in records[0] if x['comm_func'] == 'isend' and x['invocation'] == 0]
            if mutation == 'wrong peer':
                sends[0]['destination_rank'] = 1
            elif mutation == 'swapped round':
                sends[0]['round'], sends[1]['round'] = sends[1]['round'], sends[0]['round']
            elif mutation == 'missing final gradient':
                # Remove both endpoints on *every* rank. Pairing alone would pass.
                for rank in records:
                    records[rank] = [x for x in records[rank] if (x['invocation'], x['round']) != (0, world - 1)]
            else:
                # Counts, neighbors and bytes are still correct. Only comparison
                # with the remote send exposes the unmatched receive shape.
                next(x for x in records[0] if x['comm_func'] == 'irecv')['input__shape'] = [2, 3]
            with pytest.raises(ValueError, match=r'rank \d+ .*round \d+.*i(send|recv) \d+->\d+') as err:
                match_exchanges(records, list(range(world)), 'backward', 'p2p', 2, 12, 'torch.bfloat16')
            print(mutation, err.value)


@pytest.fixture(scope="module")
def captured_step(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("cp_step")
    rows = run_gloo(tmp_path, 4, 'bucket')
    assert [row['group_ranks'] for row in rows] == [[0, 1], [0, 1], [2, 3], [2, 3]]
    print('bucket memberships', [row['group_ranks'] for row in rows])

    # A scaled, differently named registry entry with a two-step report envelope.
    # The traced step (both microbatch commands and the bucket) comes from the Gloo workers.
    sys.path.insert(0, str(INTEGRATION))
    from probe_target_model_constructors import expected_control, te_stage_matches
    from target_timing_cases import get_case, training_arguments
    prior = get_case('dense_te_cp2')
    case = replace(prior, name='small_attention', configuration=tmp_path / 'frozen.json',
                   microbatches=1, global_batch=1)
    frozen = json.loads(prior.configuration.read_text())
    frozen['case'] = case.name
    argv = frozen['arguments']
    for opt, value in {'--train-iters': 2, '--num-layers': 2, '--seq-length': 8, '--global-batch-size': 1,
                       '--hidden-size': 2, '--num-attention-heads': 1}.items():
        argv[argv.index(opt) + 1] = str(value)
    case.configuration.write_text(json.dumps(frozen))
    assert case.dense_te and training_arguments(case, None) == argv
    resolved = expected_control(case)
    assert resolved['train_iters'] == 2 and resolved['seq_length'] == 8
    samples = tmp_path / 'samples'
    samples.mkdir()
    for rank in range(case.world):
        pp_rank = rank // 2
        assert te_stage_matches({'pp_rank': pp_rank, 'layers': 1, 'pre_process': pp_rank == 0,
            'post_process': pp_rank == 1, 'mask': 'causal',
            'core_attention': 'megatron.core.extensions.transformer_engine.TEDotProductAttention'}, case, rank, argv)
        commands = json.loads((tmp_path / f'capture{rank}.json').read_text())
        (samples / f'rank{rank}.txt').write_bytes((tmp_path / f'rank{rank}.txt').read_bytes())
        (samples / f'rank{rank}.json').write_text(json.dumps({'case': case.name, 'rank': rank,
            'execution_completed': True, 'timing_mode': 'on', 'arguments': argv, 'resolved_configuration': resolved,
            'context_attention': {'cp_comm_type': 'p2p', 'num_query_groups': 1, 'kv_channels': 2},
            'trace_sha256': sha256((samples / f'rank{rank}.txt').read_bytes()).hexdigest(),
            'samples': [{'ordinal': 0, 'measured': False}, {'ordinal': 1, 'measured': True, 'commands': commands}]}))
    return case, tmp_path


def test_ddp_cp_bucket_membership(captured_step):
    from context_exchanges import inspect_capture
    case, tmp_path = captured_step
    ranks, totals = inspect_capture(case, tmp_path)
    assert len(ranks) == 4 and totals == {'matched_transfers': 12, 'sent_bytes': 384}
    from probe_context_operands import match_structural_rows
    # Direct Gloo endpoints match the structural inventory, but are not the TE batched operand protocol.
    with pytest.raises(ValueError, match="structural endpoint .*'primitive': 'isend'.*differs from .*'batch_isend_irecv'"):
        match_structural_rows(tmp_path, case)
    # The same complete, real capture presented to the long reader is foreign.
    from target_timing_cases import get_case
    with pytest.raises(ValueError, match='Incomplete structural capture for rank 0'):
        match_structural_rows(tmp_path, get_case('dense_te_cp2_s4096'))
    print('worker matched raw CP2/PP2 traces', totals)


@pytest.mark.parametrize(('change', 'diagnostic'), [
    ('duplicate', 'forward_step.*<end>'), ('omit', 'expected sidecar parent .*forward_step'),
    ('reorder', 'expected sidecar parent .*forward_step'), ('omit pipeline', 'inventory.*send_forward'),
    ('semantics', 'isend 0->1: invalid direction, primitive or op_semantics'),
    ('direction', 'isend 0->1: invalid direction'), ('endpoint group', 'isend 0->1: unmatched endpoint'),
    ('bucket group', 'dp_allreduce.*bucket 1: invalid dense reduction'),
    ('bucket members', 'dp_allreduce.*bucket 1: invalid dense reduction'),
    ('bucket neither', 'dp_allreduce.*bucket 1: invalid dense reduction'),
    ('binding', 'SHA-256 differs'), ('timing basis', 'forward_step.*inclusive parent timing basis'),
])
def test_raw_capture_refuses(captured_step, tmp_path, change, diagnostic):
    from context_exchanges import inspect_capture
    from shutil import copytree

    case, original = captured_step
    samples = copytree(original / 'samples', tmp_path / 'samples')
    raw = samples / 'rank0.txt'
    sidecar = raw.with_suffix('.json')
    report = json.loads(sidecar.read_text())
    commands = {c['name']: c for c in report['samples'][-1]['commands']}
    cmd = commands['dp_allreduce' if change.startswith('bucket') else 'forward_step']
    lines = raw.read_text().splitlines()
    i = lines.index(cmd['trace'])
    pipeline = next(j for j, line in enumerate(lines) if ':send_forward(' in line)
    if change == 'duplicate':
        lines.append(lines[i])
    elif change == 'omit':
        del lines[i]
    elif change == 'reorder':
        j = lines.index(commands['backward_step']['trace'])
        lines[i], lines[j] = lines[j], lines[i]
    elif change == 'omit pipeline':
        del lines[pipeline]
    elif change == 'binding':
        lines[pipeline] = lines[pipeline].replace('cmd_uid=cmd-', 'cmd_uid=other-')
    elif change == 'timing basis':
        cmd.pop('timing_basis')
    else:
        children = cmd['sub_operations']
        if change.startswith('bucket'):
            child = children[0].replace('bucket_id=0', 'bucket_id=1')
            if change != 'bucket group':
                child = child.replace('group_ranks=[0, 1],', '')
            if change != 'bucket members':
                child = child.replace('group=dp,', '')
            children.append(child)
        elif change == 'semantics':
            children.append(children[0].replace('op_semantics=async_launch,', ''))
        elif change == 'direction':
            children[0] = children[0].replace('trace_src_func=isend', 'trace_src_func=irecv')
        else:
            children[0] = children[0].replace('group=cp,', '')
        cmd['trace'] = lines[i] = lines[i].rsplit(',sub_operations=', 1)[0] + f',sub_operations={children})'
    raw.write_text('\n'.join(lines) + '\n')
    if change != 'binding':  # Prove semantic rejection even with a matching file digest.
        report['trace_sha256'] = sha256(raw.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=r'[Rr]ank 0 .*' + diagnostic) as err:
        inspect_capture(case, tmp_path)
    print(change, err.value)


if __name__ == '__main__':
    sys.path[:0] = [str(TARGET), str(INTEGRATION)]
    import torch
    import megatron.core
    # Fork after importing the pinned stack to keep CPU/Gloo tests small.
    import megatron.training.training
    import transformer_engine.pytorch.attention.dot_product_attention.context_parallel
    directory, world, kind = sys.argv[1:]
    torch.multiprocessing.start_processes(worker, args=(int(world), Path(directory), kind == 'bucket'),
                                          nprocs=int(world), start_method='fork')
