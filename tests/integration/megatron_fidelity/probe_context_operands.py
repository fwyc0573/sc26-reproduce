"""CPU gate: actual TE batch helper, Gloo and FakeWork; scaled blocks, full schedule inventory."""

import argparse
from contextlib import ExitStack, contextmanager
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import wraps
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

import context_operands as wire
import target_dense_timing_matrix as timing
from target_timing_cases import get_case


def fixture(directory, original):
    return replace(original, configuration=directory / 'fixture.json', name='cpu_pair', global_batch=8)


def refused(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), (text, str(error))
        return str(error)
    raise AssertionError(f'accepted invalid input: {text}')


def worker(rank, directory, mode, original, fault=None, pilot_steps=None):
    import megatron.training.training as training
    import megatron.core.pipeline_parallel.schedules as schedules
    from megatron.core import parallel_state as ps
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import flash_attn_p2p_communicate
    from capture_target_native import load_module
    import context_operand_runtime as runtime
    from context_operand_runtime import ContextOperands
    from target_work_audit import NativeWorkAudit

    case = fixture(directory, original).operand_window(pilot_steps)
    stage = rank // case.cp
    members = list(case.stage_ranks(stage))
    if mode == 'native':
        dist.init_process_group('gloo', init_method=(directory / 'rdv').as_uri(), rank=rank, world_size=case.world)
    else:
        dist.init_process_group('fake', store=FakeStore(), rank=rank, world_size=case.world)
    groups = [dist.new_group(list(case.stage_ranks(i))) for i in range(case.pp)]
    group = groups[stage]
    root = directory / 'context'
    audit = NativeWorkAudit(None, directory, case=case)
    audit.report.update(logical_rank=rank, case=case.name)
    args = NS(rank=rank, world_size=case.world, tensor_model_parallel_size=1, pipeline_model_parallel_size=case.pp,
              expert_model_parallel_size=1, context_parallel_size=case.cp, use_distributed_optimizer=False,
              overlap_grad_reduce=False, global_batch_size=8, ddp_bucket_size=None)
    refused(lambda: audit.validate_configuration(args), 'active registered')
    meter = None
    if mode == 'native':
        cp = ContextOperands(case, root, mode, device='cpu')
    else:
        business = json.loads((directory / 'business.json').read_bytes())
        qualified = json.loads((directory / 'qualification.json').read_bytes())
        reference = json.loads((directory / f'rank{rank}.json').read_bytes())
        cp = ContextOperands.replay(case, root, business, qualified, timing.sha256(directory / 'business.json'),
                                    rank, reference, timed=mode != 'strict', device='cpu')
        if mode == 'strict':
            audit.cp_mode = 'strict'
        else:
            cmd = load_module('cpu_cmd', timing.ROOT / 'megatron/profiler/cmd.py').CMD
            class Command(cmd):
                def __init__(self, **kw):
                    super().__init__(use_cuda=False, **kw)
            meter = cp.capture.CoarseCapture(Command, 5, 'off' if mode == 'off' else 'on')
            cp.io_range = lambda: cmd.replay_io_range(meter.cmd_args)
    reads = Counter()
    def counted_read(directory, row, owner):
        direction = row['endpoint']['comm_func']
        assert direction == 'irecv' or mode == 'strict', 'timed replay read its own send'
        reads[direction] += 1
        return wire.read_block(directory, row, owner)

    # Bracket the outer batch wrapper and subtract its execute() (trace decorator + fake transport).
    # Both timestamps for execute() are taken inside that outer interval, per exchange.
    samples = []
    exchange, primitives = cp.exchange, cp.primitives
    before = after = None
    def measured_exchange(execute, endpoints, primitive):
        def transport():
            nonlocal before, after
            before = perf_counter_ns()
            result = execute()
            after = perf_counter_ns()
            return result
        return exchange(transport, endpoints, primitive)

    @contextmanager
    def measured_primitives():
        with primitives():
            batch = dist.batch_isend_irecv
            def measured_batch(ops):
                if cp.ordinal < meter.warmup_steps or ops[0].group is not group:
                    return batch(ops)
                start = perf_counter_ns()
                result = batch(ops)
                stop = perf_counter_ns()
                assert start <= before <= after <= stop
                samples.append((before - start, stop - after))
                return result
            with patch.object(dist, 'batch_isend_irecv', measured_batch):
                yield

    local = members.index(rank)
    peer = members[1-local]
    # Stage 1 exercises the non-leading sequence-half axis, with batch > 1.
    fmt = 'bshd' if stage else 'sbhd'
    shape = [2, 2, 2, 1, 2]  # b=2 and local sequence length=4 in this fixture.
    base = torch.arange(cp.spec.elements, dtype=torch.bfloat16)
    records_posted = []
    underlying = dist.batch_isend_irecv
    class Counted:
        def __init__(self, works):
            self.works, self.waits = works, 0
        def wait(self):
            self.waits += 1
            # Gloo P2P has a consumptive wait. Model the repeatable NCCL handle after
            # draining each real request once; FakeWork gets every actual wait.
            if self.waits == 1 or mode != 'native':
                for w in self.works:
                    assert w.wait() is not False
            return True

    @wraps(underlying)
    def native_batch(ops):
        works = underlying(ops)
        assert len(works) == 2
        handles = ([Counted(works)] if cp.ordinal % 2 == 0 else [Counted([w]) for w in works])
        records_posted.append(handles)
        return handles

    def block(src, phase, turn, layer):
        value = base.clone()
        value[:7] = torch.tensor([src, cp.ordinal, cp.microbatch, layer, phase == 'forward', turn, 1])
        value[-1] = 0.
        if phase == 'backward' and turn == 1 and src == members[1]:
            value.view(2, *shape).select(1 + fmt.index('s'), 1).fill_(999)
        return value

    def communicate(phase, i, layer):
        data = block(rank, phase, i, layer)
        if mode == 'strict':
            data[-1] = -0.
            if phase == 'backward' and i == 1 and local:
                data.view(2, *shape).select(1 + fmt.index('s'), 1).fill_(-99)
                if fault == 'defined bit':
                    data.view(torch.int16)[0] ^= 1
        # Live send and receive both alias larger allocations at nonzero offsets.
        send = torch.empty(3 * data.numel(), dtype=data.dtype)[data.numel():2*data.numel()]
        send.copy_(data)
        storage = torch.full((2 * data.numel() + 1,), -77., dtype=data.dtype)
        dest = storage[1:1+data.numel()]; alias = dest.view(-1)
        before = (dest.untyped_storage().data_ptr(), dest.storage_offset(), dest.shape, dest.dtype)
        works = flash_attn_p2p_communicate(local, send, peer, dest, peer, group, True)
        originals = records_posted.pop()
        assert (works is originals) == (mode == 'native')
        assert all(w.waits == int(mode == 'native') for w in originals)
        for _ in range(2):
            for w in works:
                assert w.wait() is True
        assert all(w.waits == 2 + int(mode == 'native') for w in originals)
        assert before == (dest.untyped_storage().data_ptr(), dest.storage_offset(), dest.shape, dest.dtype)
        assert torch.equal(alias, block(peer, phase, i, layer)) and storage[0] == storage[-1] == -77

    class Ring(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, layer):
            qkv_format = ctx.qkv_format = fmt
            k_shape = v_shape = ctx.k_shape = ctx.v_shape = shape
            attn_mask_type = ctx.attn_mask_type = 'causal'
            cp_size_a2a = ctx.cp_size_a2a = 1
            fp8 = ctx.fp8 = False
            dropout_p = ctx.dropout_p = 0.1
            deterministic = ctx.deterministic = case.attention_deterministic
            use_fused_attention = ctx.use_fused_attention = True
            fused_attn_backend = 'cpu fixture'
            ctx.layer = layer
            i = 0
            communicate('forward', i, layer)
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            fused_attn_backend = 'cpu fixture'
            turns = range(2)
            if ctx.layer == cp.spec.invocations - 1:
                if fault == 'swapped live rounds':
                    turns = (1, 0)
                elif fault == 'short invocation':
                    turns = (0,)
            for i in turns:
                communicate('backward', i, ctx.layer)
            return grad, None

    class Model(torch.nn.Module):
        ddp_config = NS(overlap_grad_reduce=False)
        def forward(self):
            value = torch.tensor(1., requires_grad=True)
            for layer in range(cp.spec.invocations):
                value = Ring.apply(value, layer)
            return value

    model = Model()
    def train_step(model, optimizer, config, iteration):
        if meter is None:
            audit.validate_configuration(args)
        if iteration == 0:
            refused(lambda: dist.isend(base, peer, group), 'batched pair')
            # WORLD is a genuinely distinct process group. Direct peer operations still work.
            outside = torch.full_like(base, -1.)
            sent = dist.isend(base + rank, peer)
            dist.irecv(outside, peer).wait(); sent.wait()
            expected = base + peer if mode == 'native' else torch.full_like(base, -1)
            assert torch.equal(outside, expected)
            outside.fill_(-1)
            works = flash_attn_p2p_communicate(local, base + rank, peer, outside, peer, dist.group.WORLD, True)
            assert works is records_posted.pop() and all(work.waits == 0 for work in works)
            for work in works:
                work.wait()
            assert torch.equal(outside, expected)
        audit.report['steps'].append({})
        pending = []
        for mb in range(case.microbatches):
            pending.append(schedules.forward_step())
            if len(pending) == 2:
                schedules.backward_step(pending.pop(0))
        schedules.backward_step(pending.pop())
        return 17

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(runtime, 'read_block', counted_read))
            if mode == 'timed':
                stack.enter_context(patch.object(cp, 'exchange', measured_exchange))
                stack.enter_context(patch.object(cp, 'primitives', measured_primitives))
                if fault == 'timed send inventory':
                    send = next(row for row in reference['steps'][0]['context_exchanges']
                                if row['endpoint']['comm_func'] == 'isend')
                    send['raw_sha256'] = '0' * 64
            stack.enter_context(patch.object(dist, 'batch_isend_irecv', native_batch))
            stack.enter_context(patch.object(ps, 'get_context_parallel_group', lambda **kw: group))
            stack.enter_context(patch.object(schedules, 'forward_step', lambda: model()))
            stack.enter_context(patch.object(schedules, 'backward_step', lambda x: x.backward()))
            stack.enter_context(patch.object(training, 'train_step', train_step))
            if meter is not None:
                for obj, attr, fn in ((torch.cuda,'synchronize',lambda: None),
                    (cp.capture, 'get_num_microbatches',lambda: case.microbatches), (cp.capture,'get_args',lambda: args),
                    (ps, 'get_pipeline_model_parallel_rank',lambda: stage),
                    (ps, 'get_pipeline_model_parallel_world_size',lambda: case.pp)):
                    stack.enter_context(patch.object(obj, attr, fn))
                stack.enter_context(meter.installed(NS(get_batch=lambda: None)))
            stack.enter_context(cp.installed(audit=None if meter else audit, capture=meter))
            for ordinal in range(case.steps):
                result = training.train_step([model], NS(step=lambda: None), NS(grad_sync_func=None, finalize_model_grads_func=None), ordinal)
                assert result == 17 and not records_posted
        if mode == 'native':
            (directory / f'rank{rank}.json').write_text(json.dumps(audit.report))
        if mode == 'strict':
            for step, expected in zip(audit.report['steps'], reference['steps'], strict=True):
                sends = [r for r in expected['context_exchanges'] if r['endpoint']['comm_func'] == 'isend']
                observed = step['context_local_sends']
                assert [r['endpoint'] for r in observed] == [r['endpoint'] for r in sends]
                assert any(a['raw_sha256'] != b['raw_sha256'] for a,b in zip(observed, sends, strict=True))
        if mode != 'native':
            per_direction = sum(len(s['context_exchanges']) // 2 for s in reference['steps'])
            assert reads == Counter(irecv=per_direction, isend=per_direction if mode == 'strict' else 0), reads
        if mode == 'off':
            assert len(meter.samples) == case.steps and not any(s['commands'] for s in meter.samples)
        if mode == 'timed':
            assert len(meter.samples) == case.steps and not any(s['commands'] for s in meter.samples[:meter.warmup_steps])
            pairs = sum(map(len, cp.spec.rounds.values())) * cp.spec.invocations * case.microbatches
            assert len(samples) == (case.steps - meter.warmup_steps) * pairs
            (directory / f'timed_host_rank{rank}.json').write_text(json.dumps({
                'samples_ns': samples, 'block_reads': reads, 'dispatch_ns': dispatch_cost(cp, group, base, peer)}))
            for sample in meter.samples[meter.warmup_steps:]:
                assert check_published_rows(sample, rank, case) == 2 * pairs
        print('CP_OPERAND_RANK_PASS', rank, mode, cp.ordinal, flush=True)
    finally:
        dist.destroy_process_group()


def dispatch_cost(cp, group, tensor, peer):
    """Cost of the extra two in-batch direct wrappers that c10d calls inside its host clock.

    Use the real interceptor and c10d's component call signatures. Compare against the
    identical two no-ops without the operand wrapper; exclude all tensor/transport work.
    """
    def noop(*args, **kwargs):
        pass
    def pair(send, recv):
        start = perf_counter_ns()
        for _ in range(256):
            send(tensor, group=group, tag=0, group_dst=1)
            recv(tensor, group=group, tag=0, group_src=1)
        return perf_counter_ns() - start
    def batch(ops):
        deltas = []
        for i in range(51):
            wrapped = (ops[0].op, ops[1].op)
            if i % 2:
                baseline, elapsed = pair(noop, noop), pair(*wrapped)
            else:
                elapsed, baseline = pair(*wrapped), pair(noop, noop)
            deltas.append((elapsed - baseline) / 256)
        return deltas
    with patch.object(dist, 'isend', noop), patch.object(dist, 'irecv', noop), \
         patch.object(dist, 'batch_isend_irecv', batch), \
         cp.capture.intercept_cp(group, lambda g: g is group, lambda execute, *_: execute()):
        return dist.batch_isend_irecv([NS(op=op, group=group, tensor=tensor, peer=peer) for op in (dist.isend, dist.irecv)])


def host_cost(directory, case):
    reports = [json.loads((directory / f'timed_host_rank{rank}.json').read_bytes()) for rank in range(case.world)]
    samples = [pair for report in reports for pair in report['samples_ns']]
    payload = next(wire.protocol(case).expected(0, 0, 'forward', 0))['payload_bytes']
    return {'exchanges': len(samples), 'fixture_payload_bytes': payload, 'clock': 'perf_counter_ns',
            'pre_execute_median_us': median(pre for pre, post in samples) / 1000,
            'post_execute_median_us': median(post for pre, post in samples) / 1000,
            'exchange_minus_execute_median_us': median(pre + post for pre, post in samples) / 1000,
            'in_clock_two_direct_wrappers_median_us': median(t for r in reports for t in r['dispatch_ns']) / 1000,
            'timed_block_reads': dict(sum((Counter(r['block_reads']) for r in reports), Counter()))}


def check_published_rows(sample, rank, case):
    from context_exchanges import trace_fields
    spec = wire.protocol(case)
    checked = 0
    microbatches = dict.fromkeys(spec.rounds, 0)
    for cmd in sample['commands']:
        phase = cmd['name'].removesuffix('_step')
        if phase not in spec.rounds:
            continue
        mb = microbatches[phase]
        microbatches[phase] += 1
        children = [r for text in cmd['sub_operations'] if (r := trace_fields(text))['group'] == 'cp']
        endpoints = spec.expected(rank, sample['ordinal'], phase, mb)
        for idx, (child, expected) in enumerate(zip(children, endpoints, strict=True)):
            for key in ('step', 'microbatch', 'role'):
                expected.pop(key)
            start, stop = child.pop('launch_start_ms'), child.pop('launch_return_ms')
            assert start <= stop and float(child.pop('timestamp')) == round(start, 2)
            if idx % 2:
                assert (start, stop) == previous
            previous = start, stop
            assert child.pop('op_semantics') == 'async_launch' and float(child.pop('duration')) == 0.
            timing.require(child.pop('trace_src_func') == expected['comm_func'] and child == expected,
                           f'{case.name} rank {rank}: structural endpoint {child} differs from {expected}')
            checked += 1
    assert set(microbatches.values()) == {case.microbatches}
    return checked


def match_structural_rows(directory, case):
    from context_exchanges import inspect_capture
    spec = wire.protocol(case)
    for rank in range(case.world):
        for suffix in ('json', 'txt'):
            path = directory / 'samples' / f'rank{rank}.{suffix}'
            timing.require(path.is_file(), f'{case.name}: missing measured structural capture {path}')
    ranks, counts = inspect_capture(case, directory)
    transfers = sent = checked = 0
    for row in ranks:
        rank = row['rank']
        sample = json.loads(Path(row['report']).read_bytes())['samples'][-1]
        checked += check_published_rows(sample, rank, case)
        for phase in spec.rounds:
            for mb in range(case.microbatches):
                for endpoint in spec.expected(rank, sample['ordinal'], phase, mb):
                    if endpoint['comm_func'] == 'isend':
                        transfers += 1
                        sent += endpoint['payload_bytes']
    timing.require(counts == {'matched_transfers': transfers, 'sent_bytes': sent} and checked == 2 * transfers,
                   f'{case.name}: measured structural exchanges differ from the frozen operand protocol')
    return dict(counts, ranks=len(ranks), endpoint_rows=checked)


def check_returned_loss(directory, case, reject, attention=None):
    from audit_old_dense_work import tensor_identity
    from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay
    from target_dense_fake_work import compare_work
    from target_work_audit import returned_loss

    # Use the existing reduction recorder/replayer for the detached numerator/token pair.
    members = list(case.stage_ranks(case.pp - 1))
    numerator = torch.tensor(6., requires_grad=True)
    tokens = torch.tensor(3.)
    differentiated = numerator / tokens
    differentiated.backward()
    inputs = [torch.stack((numerator.detach(), tokens)), torch.tensor([12., 3.])]
    reductions = directory / 'loss_reductions'
    for i, rank in enumerate(members):
        tensor = inputs[i].clone()
        recorder = DenseReductionCapture(reductions, rank, 0)
        recorder.all_reduce(tensor, 'SUM', members, lambda: tensor.add_(inputs[1-i]))
        recorder.finish()
    ratio = tensor[0] / tensor[1]
    replay = DenseReductionReplay(reductions, members[0], 0)
    tensor = inputs[0].clone()
    replay.all_reduce(tensor, 'SUM', members)
    replay.finish()
    assert replay.results[0]['local_input_exact'] and replay.results[0]['output_exact']
    assert tensor[0] / tensor[1] == ratio and returned_loss({}, False) == {}
    reject('loss on non-last stage', lambda: returned_loss({'lm loss': ratio}, False), 'Invalid returned loss dictionary for last_stage=False')
    init = dict.fromkeys(('parameter_shapes', 'optimizer_initial_state', 'scheduler_initial_state',
                          'gradient_scaling_factors', 'shared_weights', 'initial_rng_state'), {})
    fields = ('iteration forward_count backward_count finalization_count optimizer_count batches rng_before_step '
              'pre_dp_grads post_dp_grads grads_before_optimizer optimizer optimizer_state model_weights_after_optimizer '
              'scheduler_before_step rng_after_step')
    step = dict.fromkeys(fields.split(), 1)
    step.update(pipeline=[{'output': tensor_identity(differentiated), 'num_tokens': tensor_identity(tokens),
                           'input_gradient': tensor_identity(numerator.grad)}], collective_count=len(replay.results),
                returned_loss=returned_loss({'lm loss': ratio}, True))
    reference = dict(init, execution_completed=True, steps=[step])
    if case.requires_attention_readback:
        reference['attention_setting'] = attention
    candidate = deepcopy(reference)
    candidate['steps'][0]['returned_loss'] = returned_loss({'lm loss': tensor[0] / tensor[1]}, True)
    assert compare_work(reference, candidate, case)['exact']
    candidate['steps'][0]['returned_loss'] = returned_loss({'lm loss': ratio + 1}, True)
    verdict = compare_work(reference, candidate, case)
    assert not verdict['exact'] and [k for k,v in verdict['steps'][0]['fields_equal'].items() if not v] == ['returned_loss']
    return {'reduced_input_and_output_exact': True, 'differentiated_loss_unchanged': True,
            'only_failed_field': 'returned_loss', 'non_last_empty': True}


def check_source_drift(case, business, audits, directory, reject):
    # Freeze a separate copy of the fixture receipt with all source bytes in scratch, so
    # we can really edit them after qualification, including the target and installed files.
    scratch = directory / 'source_drift'
    packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    original = wire.source_paths(case, timing.TARGET, packages)
    case = replace(case, configuration=scratch / 'case.json')
    python = scratch / 'env/bin/python'
    target = scratch / 'target'
    with patch.object(wire, '__file__', scratch / 'work/tests/integration/megatron_fidelity/context_operands.py'), \
         patch.object(timing, 'TARGET', target), patch.object(timing, 'PYTHON', str(python)):
        paths = wire.source_paths(case, target, python.parents[1] / 'lib/python3.12/site-packages')
        hashes = {}
        for src, dst in zip(original, paths, strict=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            hashes[str(dst)] = business['context_source_sha256'][str(src)]
        business = dict(deepcopy(business), context_source_sha256=hashes)
        digest = wire.seal(business)
        cert, _ = wire.qualify(case, business, audits, directory / 'context', digest)
        q = dict(passed=True, execution_completed=True, case=case.name, pilot_steps=case.pilot_steps,
                 native_business_sha256=digest, context_manifest=cert)
        changed = [p for p in paths if p.name in ('target_dense_fake_work.py', 'core020_capture.py')]
        submitted, unobserved = changed
        for path in changed:
            with path.open('ab') as stream:
                stream.write(b'\n')
        new_cert, drift = wire.qualify(case, business, audits, directory / 'context', digest, [submitted])
        assert new_cert == cert and drift == {'refrozen': [str(submitted)], 'unobserved': [str(unobserved)]}
        assert wire.admit(case, business, q, digest, 1, [submitted]) == (cert, drift)
        from context_operand_runtime import ContextOperands
        replay = ContextOperands.replay(case, directory / 'context', business, q, digest, 1, audits[1], timed=True,
                                        device='cpu', submitted=[submitted])
        assert replay.harness_source_drift == {'context_native': drift}
        # Exercise every gated file and require the specific filename, even for invalid config bytes.
        for path, policy in paths.items():
            assert policy == ('reported' if path.is_relative_to(scratch / 'work') else 'gating')
            if policy == 'gating':
                saved = path.read_bytes()
                path.write_bytes(saved + b'!')
                reject('changed source ' + path.name, lambda: wire.admit(case, business, q, digest, 1), str(path))
                path.write_bytes(saved)
        with patch.dict(wire.CausalPair.partial_send, defined_half=1):
            reject('changed defined lanes', lambda: wire.admit(case, business, q, digest, 1), 'protocol or lane rule')
        return drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--structural-directory', type=Path, required=True)
    parser.add_argument('--case', help='Expected registry identity of the structural capture')
    parser.add_argument('--structural-business', type=Path, help='Released business receipt of the structural worker')
    options = parser.parse_args()
    directory = options.directory.resolve()
    rank_zero = options.structural_directory / 'samples/rank0.json'
    timing.require(rank_zero.is_file(), f'Missing measured structural capture: {rank_zero}')
    original = get_case(json.loads(rank_zero.read_bytes())['case'])
    timing.require(options.case in (None, original.name), 'Foreign structural case')
    from probe_target_model_constructors import checked_attention
    startup = checked_attention(original)
    timing.require(not original.attention_deterministic or options.structural_business is not None,
                   'Deterministic wire gate requires the released structural business')
    structural = match_structural_rows(options.structural_directory, original)
    structural_receipt = options.structural_business or timing.TASK / f'{original.prefix}_exchanges_business_{original.native_marker}.json'
    timing.require(structural_receipt.is_file(), f'{original.name}: missing native structural receipt {structural_receipt}')
    if options.structural_business is not None:
        from fit_wire_preparation import released_structural_plan, checked_structural_release, mirror_path
        plan = released_structural_plan(original)
        timing.require(structural_receipt.resolve() == Path(plan['local_report']).resolve() and
                       options.structural_directory.resolve() == mirror_path(plan).resolve(), 'Foreign structural producer')
        checked_structural_release(plan)
    structural_bytes = structural_receipt.read_bytes()
    structural_sha = wire.sha256(structural_bytes).hexdigest()
    recorded = json.loads(structural_bytes)
    timing.require(recorded['case'] == original.name and recorded['execution_completed']
                   and recorded['exchanges'] == {k: structural[k] for k in ('matched_transfers', 'sent_bytes')},
                   f'{original.name}: structural capture differs from its native receipt')
    for rank, row in zip(range(original.world), recorded['ranks'], strict=True):
        path = rank_zero.with_name(f'rank{rank}.json')
        timing.require(row['rank'] == rank and row['report_sha256'] == timing.sha256(path)
                       and row['trace_sha256'] == timing.sha256(path.with_suffix('.txt')),
                       f'{original.name}: rank {rank} structural capture differs from its native receipt')
    directory.mkdir(exist_ok=False)
    case = fixture(directory, original)
    from fit_wire_preparation import scaled_configuration, outcome_sources
    frozen = scaled_configuration(original)
    case.configuration.write_text(json.dumps(frozen))
    sys.path.insert(0, str(timing.TARGET))
    # Fork after heavy imports; groups and the installed training wrappers remain process-local.
    import megatron.training.training
    import transformer_engine.pytorch.attention.dot_product_attention.context_parallel
    from probe_context_copy import cpu_order

    def run(mode, path=directory, pilot_steps=None):
        torch.multiprocessing.start_processes(worker, (path, mode, original, None, pilot_steps), nprocs=case.world, start_method='fork')
    run('native')
    def publish(window, path):
        spec = wire.protocol(window)
        audits = {r: json.loads((path / f'rank{r}.json').read_bytes()) for r in range(window.world)}
        sources = wire.source_paths(window, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages')
        business = {'case': window.name, 'pilot_steps': window.pilot_steps, 'total_rank_steps': window.steps * window.world,
                    'qualified_native_operands': True, 'source_hashes_unchanged': True, 'execution_completed': True,
                    'context_source_sha256': {str(p): timing.sha256(p) for p in sources},
                    'context_registration': spec.registration, 'ranks': []}
        for rank, audit in audits.items():
            steps = [{'ordinal': i, 'context_sha256': wire.check_step(spec, rank, i, s['context_exchanges'])}
                     for i, s in enumerate(audit['steps'])]
            business['ranks'].append({'rank': rank, 'steps': steps, 'report_sha256': timing.sha256(path / f'rank{rank}.json')})
        business_file = path / 'business.json'
        business_file.write_text(json.dumps(business))
        digest = timing.sha256(business_file)
        cert, drift = wire.qualify(window, business, audits, path / 'context', digest)
        assert drift == {'refrozen': [], 'unobserved': []}
        q = dict(passed=True, execution_completed=True, case=window.name, pilot_steps=window.pilot_steps,
                 context_manifest=cert, native_business_sha256=digest)
        dispatch, = {row['layout']['deterministic'] for audit in audits.values() for step in audit['steps']
                     for row in step['context_exchanges']}
        q['wire_origin'] = dict(case=original.name, configuration_sha256=timing.sha256(original.configuration),
                                structural_business_sha256=structural_sha,
                                attention_setting=dict(startup, dispatch_deterministic=dispatch))
        timing.write_json(path / 'qualification.json', q, exclusive=True)
        return audits, business, digest, cert, q

    audits, business, digest, cert, q = publish(case, directory)
    def qualify():
        return wire.qualify(case, business, audits, directory / 'context', digest)
    run('strict')
    run('timed')
    run('off')
    refusals = {}
    from fit_wire_preparation import check_refusals, refusal_diagnostics
    expected_refusals = refusal_diagnostics(original)
    def reject(name, fn, text):
        refusals[name] = refused(fn, expected_refusals[name])
        assert text in refusals[name], (name, text, refusals[name])
    for mode, fault, diagnostic in [('strict', 'defined bit', 'defined local send differs'),
                                     ('timed', 'short invocation', 'live round 0'),
                                     ('timed', 'timed send inventory', 'rank inventory changed'),
                                     ('timed', 'swapped live rounds', 'live round 1')]:
        reject(fault, lambda: worker(1, directory, mode, original, fault), diagnostic)
        assert 'CP rank 1 exchange' in refusals[fault]
    pilot = directory / 'pilot2'
    pilot.mkdir()
    fixture(pilot, original).configuration.write_bytes(case.configuration.read_bytes())
    run('native', pilot, 2)
    _, pilot_business, pilot_sha, _, pilot_report = publish(fixture(pilot, original).operand_window(2), pilot)
    run('strict', pilot, 2)
    from context_operand_runtime import ContextOperands
    reject('pilot timed replay', lambda: ContextOperands.replay(fixture(pilot, original).operand_window(2), pilot / 'context',
           pilot_business, pilot_report, pilot_sha, 1, {}, timed=True), 'pilot is for strict replay only')
    reject('pilot qualification', lambda: wire.admit(case, pilot_business, pilot_report, pilot_sha, 0),
           'CP rank 0 exchange manifest binding')
    # Put the real, separately qualified pilot files in the formal slots. Exercise the
    # existing chain entry points, not just the shared admission predicate.
    from submit_target_dense_overlap_qualification import prepare_plan as qualification_plan
    task = directory / 'formal_receipts'
    task.mkdir()
    files = case.evidence(task)
    for key in ('native_business', 'qualification', 'readiness', 'native_verified', 'cpu_qualification',
                'native_submission', 'qualification_submission'):
        payload = {'native_business': pilot_business, 'qualification': pilot_report,
                   'readiness': {'pilot_steps': None, 'context_operand_gates': case.context_operands}}.get(key, {})
        files[key].write_text(json.dumps(payload))
    reject('pilot at formal qualification planner', lambda: qualification_plan(case, task), 'CP rank all exchange manifest binding')
    reject('pilot at formal timing matrix', lambda: timing.prerequisites([], case, task), 'CP rank all exchange manifest binding')
    reject('ticket 02 receipt', lambda: wire.binding(original, recorded,
           timing.sha256(structural_receipt), 'all'), 'CP rank all exchange manifest binding')
    from submit_target_overlap_operands import validate_control_readiness
    reject('pilot readiness', lambda: validate_control_readiness(case, {'pilot_steps': 2}, case.configuration),
           'CP rank all exchange readiness')
    reject('unreleased qualification', lambda: wire.require_release(case, {}, timing.sha256(directory/'qualification.json'), 0),
           'CP rank 0 exchange manifest binding')
    rows = audits[0]['steps'][0]['context_exchanges']
    for field, value in [('destination_rank',3), ('round',1), ('role','dkv')]:
        ep = rows[0]['endpoint']; saved = ep[field]; ep[field] = value
        reject(field, qualify,'CP rank 0 exchange');ep[field] = saved
    first = rows[0]
    reject('unresolved defined lanes', lambda: wire.protocol(case).check_layout(0, first['endpoint'],
           dict(first['layout'], format='thd')), 'unsupported resolved layout')
    idx = next(i for i,r in enumerate(rows) if r['endpoint']['pass']=='backward')
    rows[idx:idx+4] = rows[idx+2:idx+4] + rows[idx:idx+2]
    reject('swapped equal-shape rounds',qualify,'CP rank 0 exchange');rows[idx:idx+4]=rows[idx+2:idx+4]+rows[idx:idx+2]
    final = rows.pop();reject('missing final gradient',qualify,'CP rank 0 exchange');rows.append(final)
    rows.append(rows[-1]);reject('unused record',qualify,'CP rank 0 exchange');rows.pop()
    file = directory/'context'/wire.block_name(rows[0]['endpoint']); saved = file.read_bytes()
    file.write_bytes(bytes([saved[0]^1])+saved[1:]);reject('file byte',qualify,'changed wire bytes');file.write_bytes(saved)
    orphan = file.with_name('extra.bin')
    orphan.write_bytes(saved)
    reject('unreferenced stored block', qualify, 'CP rank 0 exchange rank0/step0/extra.bin')
    orphan.unlink()
    # Odd dKV: alter an ignored half on the completed receive only, re-seal the inventory to exercise the wire check.
    row = next(r for r in rows if r['endpoint']['comm_func']=='irecv' and r['endpoint']['role']=='dkv')
    block = torch.frombuffer(bytearray(wire.read_block(directory/'context',row,0)),dtype=torch.bfloat16)
    grad = block.view(2, *row['layout']['k'])
    old = row['raw_sha256']
    grad.view(torch.int16)[0, 1, 0, 0, 0, 0] ^= 1  # one bit of the undefined key-gradient half
    from context_operand_runtime import raw
    row['raw_sha256'] = wire.sha256(raw(block)).hexdigest()
    business['ranks'][0]['steps'][0]['context_sha256'] = wire.seal(rows)
    reject('unused wire byte',qualify,'peer wire mismatch');row['raw_sha256']=old
    business['ranks'][0]['steps'][0]['context_sha256'] = wire.seal(rows)
    for name, altered in [('missing manifest',{}),('wrong case',dict(q,case='dense_te_cp1')),
                          ('stale manifest',dict(q,native_business_sha256='a'*64)),
                          ('changed protocol',dict(q,context_manifest=dict(cert,protocol='other'))),
                          ('changed manifest lanes',dict(q,context_manifest=dict(cert,partial_local_send={}))),
                          ('changed binding',dict(q,context_manifest=dict(cert,ranks=cert['ranks'][:-1])))]:
        reject(name,lambda:wire.admit(case,business,altered,digest,0),'CP rank 0 exchange manifest binding')
    for name, altered in [('structural-only',dict(business,qualified_native_operands=False)),('pilot',dict(business,pilot_steps=2))]:
        reject(name,lambda:wire.admit(case,altered,q,digest,0),'CP rank 0 exchange manifest binding')
    drift = check_source_drift(case, business, audits, directory, reject)
    cost = host_cost(directory, case)
    loss = check_returned_loss(directory, case, reject, recorded['ranks'][0].get('attention_setting'))
    cpu_order()
    steps = business['total_rank_steps']; pilot_steps = pilot_business['total_rank_steps']
    blocks = sum(row['endpoint']['comm_func'] == 'isend' for audit in audits.values()
                 for step in audit['steps'] for row in step['context_exchanges'])
    result = {**q['wire_origin'], 'scaled_configuration': frozen, 'source_sha256': outcome_sources(original), 'passed':True,'native_steps':steps,'strict_steps':steps,'timed_steps':steps,'timing_off_steps':steps,
                      'pilot_native_steps':pilot_steps,'pilot_strict_steps':pilot_steps,'blocks':blocks,'structural':structural,'loss':loss,
                      'qualification_sha256':timing.sha256(directory/'qualification.json'),'refusals':refusals,
                      'harness_source_drift':drift, 'timed_host_cost':cost}
    check_refusals(original, result)
    path = directory / 'result.json'
    timing.write_json(path, result, exclusive=True)
    print(json.dumps(dict(result, result_sha256=timing.sha256(path)), indent=2))

if __name__ == '__main__':
    main()
