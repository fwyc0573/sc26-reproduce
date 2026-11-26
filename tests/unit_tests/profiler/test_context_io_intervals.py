"""Audit ordinary CP replay with CMD's own CPU clock reads and real BF16 operands."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from test_context_operand_refusals import ROOT, block_value, small_world_qualification
from capture_target_native import load_module
import context_operand_runtime as runtime
from context_operand_runtime import ContextOperands, raw
from context_operands import block_name, wire_key
from context_replay_completion import ReplayOperands


def check_copy(events, where):
    # The two floats are the actual calls inside CMD.replay_io_range. A copy
    # delayed until after its exit still produces exactly two clock samples.
    order = ['clock' if isinstance(x, float) else x for x in events]
    assert order == ['clock', 'copy begin', 'copy end', 'clock'], f'{where}: {order}'
    assert events[-1] > events[0], where
    return events[0], events[-1]


def exercise(qualification, rank, mode, monkeypatch, output, late=False):
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules
    from megatron.training import training

    case, blocks, business, qualified, digest, audits = qualification
    ref = audits[rank]
    cmd_module = load_module('cpu_interval_cmd', ROOT / 'megatron/profiler/cmd.py')
    cmd = cmd_module.CMD
    commands = []

    class HostCMD(cmd):
        def __init__(self, **kw):
            super().__init__(use_cuda=False, **kw)
            commands.append(self)

    if mode == 'native':
        live = ContextOperands(case, output, 'native', device='cpu')
    else:
        replay = ReplayOperands if mode == 'timed' else ContextOperands
        live = replay.replay(case, blocks, business, qualified, digest, rank, ref,
                             timed=mode == 'timed', device='cpu',
                             io_range=lambda: cmd.replay_io_range(meter.cmd_args if meter else None))
    meter = live.capture.CoarseCapture(HostCMD, 5, 'on') if mode == 'timed' else None
    if meter:
        meter.cmd_args.fake_current_rank_id = rank
        meter.cmd_args.is_scaling_mode = True

    # Tap only clock reads production already makes. No extra clock surrounds an
    # operation. On Linux these two Python clocks have the same monotonic epoch.
    assert time.get_clock_info('monotonic').implementation == time.get_clock_info('perf_counter').implementation
    events, ranges, before_step = [], [], []
    def clock():
        stamp = time.perf_counter()
        if sys._getframe(1).f_code is cmd.replay_io_range.__wrapped__.__code__:
            events.append(stamp)
        return stamp
    monkeypatch.setattr(cmd_module, 'time', NS(perf_counter=clock))

    def step_clock():
        stamp = time.perf_counter()
        if sys._getframe(1).f_code.co_name == 'step':
            before_step.append(stamp)
        return stamp
    monkeypatch.setattr(live.capture, 'time', NS(perf_counter=step_clock))

    members = live.spec.members(rank)
    peer = members[1 - members.index(rank)]
    group = NS(size=lambda: len(members))
    dist = torch.distributed
    monkeypatch.setattr(dist, 'get_rank', lambda: rank)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda group: members)
    monkeypatch.setattr(dist, 'get_backend', lambda group: 'gloo' if mode == 'native' else 'fake')
    def batch_isend_irecv(ops):
        return [NS(wait=lambda: True) for op in ops]
    monkeypatch.setattr(dist, 'batch_isend_irecv', batch_isend_irecv)
    monkeypatch.setattr(parallel_state, 'get_context_parallel_group', lambda **kw: group)
    monkeypatch.setattr(parallel_state, 'get_pipeline_model_parallel_rank', lambda: rank // 2)
    monkeypatch.setattr(parallel_state, 'get_pipeline_model_parallel_world_size', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(live.capture, 'get_num_microbatches', lambda: case.microbatches)
    monkeypatch.setattr(live.capture, 'get_args', lambda: NS(rank=rank, context_parallel_size=2))

    writes, snapshots = [], []
    if mode == 'native':
        def writer_clock():
            stamp = time.monotonic()
            if sys._getframe(1).f_code is ContextOperands.exchange.__code__:
                assert cmd.get_current_cmd() is None
                writes.append(stamp)
            return stamp
        monkeypatch.setattr(runtime, 'time', NS(monotonic=writer_clock))
    snapshot = runtime.cpu_block
    def cpu_block(tensor):
        assert cmd.get_current_cmd() is None
        snapshots.append(tensor.nbytes)
        return snapshot(tensor)
    monkeypatch.setattr(runtime, 'cpu_block', cpu_block)

    reads, staged = [], []
    load, stage = live.load, live.stage
    def pre_step():
        assert cmd.get_current_cmd() is None
        if meter:
            assert meter.current is None and len(meter.samples) == live.ordinal
    def read(row):
        pre_step()
        result = load(row)
        pre_step()
        reads.append((block_name(row['endpoint']), row['endpoint']['comm_func']))
        return result
    def stage_block(wire):
        pre_step()
        tensor = stage(wire)
        pre_step()
        staged.append(tensor.nbytes)
        return tensor
    monkeypatch.setattr(live, 'load', read)
    monkeypatch.setattr(live, 'stage', stage_block)

    receives = {wire_key(r['endpoint'])[:5]: r for s in ref['steps'] for r in s['context_exchanges']
                if r['endpoint']['comm_func'] == 'irecv'}
    contexts = [torch.autograd.function.FunctionCtx() for _ in range(live.spec.invocations)]
    def post(phase, turn, invocation):
        n = live.spec.elements
        value = block_value(live.ordinal, peer, phase, turn)
        send = torch.full((n,), block_value(live.ordinal, rank, phase, turn), dtype=torch.bfloat16)
        dest = torch.full_like(send, value if mode == 'native' else -1)
        ops = [NS(op=op, tensor=t, peer=peer, group=group) for op, t in ((dist.isend, send), (dist.irecv, dest))]
        row = receives[live.ordinal, phase, live.microbatch, invocation, turn]
        where = f'rank {rank} step {live.ordinal} {phase} mb {live.microbatch} inv {invocation} round {turn}'
        delayed = []
        saved = torch.Tensor.copy_
        def observe(tensor, source):
            assert tensor is dest and source.nbytes == dest.nbytes
            events.append('copy begin')
            result = saved(tensor, source)
            events.append('copy end')
            return result
        def copy(tensor, source):
            if late and live.ordinal == 14 and phase == 'backward' and turn == 1:
                delayed.append((tensor, source))
                return tensor
            return observe(tensor, source)
        events.clear()
        with patch.object(torch.Tensor, 'copy_', copy):
            works = dist.batch_isend_irecv(ops if rank % 2 == 0 else ops[::-1])
        for args in delayed:
            observe(*args)  # Same destination and bytes, after ordered_copy returned.
        for work in works:
            assert work.wait() is True
        assert sha256(raw(dest)).hexdigest() == row['raw_sha256'], where
        owner = cmd.get_current_cmd()
        if meter and live.ordinal >= meter.warmup_steps:
            assert owner.name_cmd == phase + '_step', where
            ranges.append((owner, *check_copy(events, where)))
        else:
            assert owner is None
            assert events == ([] if mode == 'native' else ['copy begin', 'copy end']), where

    def forward(ctx, invocation):
        layout = receives[live.ordinal, 'forward', live.microbatch, invocation, 0]['layout']
        qkv_format = ctx.qkv_format = layout['format']
        k_shape = ctx.k_shape = layout['k']
        v_shape = ctx.v_shape = layout['v']
        attn_mask_type = ctx.attn_mask_type = layout['mask']
        cp_size_a2a = ctx.cp_size_a2a = layout['a2a_size']
        fp8 = ctx.fp8 = layout['fp8']
        dropout_p = ctx.dropout_p = layout['dropout']
        deterministic = ctx.deterministic = layout['deterministic']
        use_fused_attention = ctx.use_fused_attention = True
        fused_attn_backend = layout['backend']
        i = 0
        post('forward', i, invocation)

    def backward(ctx, invocation):
        fused_attn_backend = receives[live.ordinal, 'backward', live.microbatch, invocation, 0]['layout']['backend']
        for i in range(2):
            post('backward', i, invocation)

    class Model:
        ddp_config = NS(overlap_grad_reduce=False)
        def forward(self):
            for invocation, ctx in enumerate(contexts):
                forward(ctx, invocation)

    model = Model()
    def backward_step():
        for invocation, ctx in enumerate(contexts):
            backward(ctx, invocation)

    audit = NS(report={'steps': []}, cp_operands=None)
    def train_step(model, optimizer, config, iteration):
        assert live.admits(case, rank, mode)
        for _ in range(case.microbatches):
            schedules.forward_step()
            schedules.backward_step()
        audit.report['steps'].append({})
    monkeypatch.setattr(schedules, 'forward_step', lambda: model.forward())
    monkeypatch.setattr(schedules, 'backward_step', backward_step)
    monkeypatch.setattr(training, 'train_step', train_step)

    with ExitStack() as stack:
        if meter:
            stack.enter_context(meter.installed(NS(get_batch=lambda: None)))
        stack.enter_context(live.installed(capture=meter, audit=None if meter else audit))
        for i, sample in enumerate(ref['steps']):
            for items in (reads, staged, commands, ranges, before_step, writes, snapshots):
                items.clear()
            training.train_step([model], NS(step=lambda: None), NS(grad_sync_func=None, finalize_model_grads_func=None), i)
            eps = [r['endpoint'] for r in sample['context_exchanges']]
            wanted = [ep for ep in eps if mode == 'strict' or mode == 'timed' and ep['comm_func'] == 'irecv']
            assert Counter(reads) == Counter((block_name(ep), ep['comm_func']) for ep in wanted)
            assert staged == [ep['payload_bytes'] for ep in wanted if ep['comm_func'] == 'irecv']
            snaps = [ep['payload_bytes'] for ep in eps if mode == 'native' or mode == 'strict' and ep['comm_func'] == 'isend']
            assert snapshots == snaps
            if mode == 'native':
                native = audit.report['steps'][i]
                assert native['context_exchanges'] == sample['context_exchanges']
                writer = native['context_writer']
                assert writer['bytes'] == 3 * live.spec.elements * 2 and 0 < writer['write_seconds'] <= writer['step_seconds']
                assert len(writes) == len(eps) and writes == sorted(writes)
                pairs = list(zip(writes[::2], writes[1::2], strict=True))
                assert all(live.started <= a < b <= live.started + writer['step_seconds'] for a,b in pairs)
                assert sum(b-a for a,b in pairs) == writer['write_seconds']
                offsets = ' '.join(f'{1000*(t-live.started):.4f}' for t in writes)
                print(f"CPU_RECORD {rank} {i} {1000*writer['step_seconds']:.4f} | {offsets}")
                for ep in eps:
                    if ep['comm_func'] == 'isend':
                        assert (output / block_name(ep)).read_bytes() == (blocks / block_name(ep)).read_bytes()
            if meter:
                enter, exit = before_step
                assert live.started < enter < exit
                # All file reads/SHA and staging finished before capture even opened
                # this sample. Upper bound, not a claim about individual read latency.
                ms = lambda x: (x-live.started)*1000
                row = [f'{rank} {i} {ms(enter):.4f} {ms(exit):.4f}']
                published = meter.samples[i]['commands']
                if i < meter.warmup_steps:
                    assert not ranges and not published
                else:
                    assert [c.name_cmd for c in commands] == ['forward_step', 'backward_step'] * case.microbatches
                    for c, report in zip(commands, published, strict=True):
                        cuts = [(a,b) for owner,a,b in ranges if owner is c]
                        assert len(cuts) == live.spec.invocations * len(live.spec.rounds[c.name_cmd.removesuffix('_step')])
                        edges = [c.start_time, *(x for pair in cuts for x in pair), c.stop_time]
                        assert enter <= edges[0] < edges[-1] <= exit and edges == sorted(edges)
                        kept = sum(b-a for a,b in zip(edges[::2], edges[1::2], strict=True))
                        assert round(kept*1000, 2) == c.duration == report['duration_ms']
                        row.append(' '.join(f'{ms(x):.4f}' for x in edges) + f' = {c.duration:.2f}')
                print('CPU_IO', ' | '.join(row))
    assert live.ordinal == case.steps and not live.active
    if mode == 'timed':
        assert len(live.completed_steps) == case.steps


@pytest.mark.parametrize('rank', range(4))
@pytest.mark.parametrize('mode', ['native', 'strict', 'timed'])
def test_qualified_intervals(small_world_qualification, rank, mode, monkeypatch, tmp_path):
    exercise(small_world_qualification, rank, mode, monkeypatch, tmp_path)


def test_copy_after_range_is_detected(small_world_qualification, monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match=r"rank 3 step 14 backward mb 0 inv 0 round 1: \['clock', 'clock', 'copy begin', 'copy end'\]"):
        exercise(small_world_qualification, 3, 'timed', monkeypatch, tmp_path, late=True)
