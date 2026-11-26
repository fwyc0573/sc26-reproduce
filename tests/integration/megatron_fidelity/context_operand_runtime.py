"""Untimed CP recording and qualified replay at the installed attention library's P2P boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch

import torch

from capture_target_native import load_module
from context_operands import admit, block_name, check_step, need, protocol, read_block


def cpu_block(tensor):
    # Force a compact immutable snapshot even if the caller is a CPU view at a nonzero offset.
    return tensor.detach().to(device='cpu', copy=True, memory_format=torch.contiguous_format)


def raw(tensor):
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def defined_digest(spec, block, ep, layout):
    lanes = spec.defined(block, ep, layout).contiguous().clone()
    lanes[lanes == 0] = 0  # Existing state equality treats signed zeros alike.
    return sha256(raw(lanes)).hexdigest()


class CopyCompletion:
    """One batch/round, possibly many native Works and many consuming streams."""

    def __init__(self, device, ready, exchange):
        self.device, self.ready, self.exchange = device, ready, exchange

    def wait(self, work, args, kwargs):
        result = work.wait(*args, **kwargs)
        if self.ready is not None:
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(self.ready)
        return result


class OrderedWork:
    def __init__(self, work, completion):
        self.work, self.completion = work, completion

    def wait(self, *args, **kwargs):
        return self.completion.wait(self.work, args, kwargs)

    def __getattr__(self, name):
        return getattr(self.work, name)


def ordered_copy(destination, block, works, io_range, preloaded, exchange=None):
    with torch.no_grad(), io_range():
        if destination.is_cuda:
            producer = torch.cuda.current_stream(destination.device)
            producer.wait_event(preloaded)
            block.record_stream(producer)
        destination.copy_(block)
        ready = torch.cuda.current_stream(destination.device).record_event() if destination.is_cuda else None
    completion = CopyCompletion(destination.device, ready, exchange)
    return [OrderedWork(work, completion) for work in works]


class ContextOperands:
    def __init__(self, case, directory, mode, *, manifest=None, reference=None, io_range=nullcontext, device='cuda'):
        self.case, self.spec = case, protocol(case)
        self.dtype = getattr(torch, self.spec.dtype)
        self.directory, self.mode = Path(directory), mode
        self.manifest, self.reference = manifest, reference
        self.io_range, self.device = io_range, torch.device(device)
        self.completed_steps = []
        self.ordinal, self.active, self.parent = 0, False, None

    @classmethod
    def replay(cls, case, directory, business, qualified, business_sha, rank, reference, *, timed, submitted=(),
               **kwargs):
        need(case.pilot_steps is None, rank, 'manifest binding', 'formal replay requires a full window')
        manifest, drift = admit(case, business, qualified, business_sha, rank, submitted)
        need(reference.get('logical_rank') == rank and reference.get('case') == case.name and
             len(reference['steps']) == case.steps, rank, 'manifest binding', 'wrong rank audit')
        replay = cls(case, directory, 'timed' if timed else 'strict', manifest=manifest, reference=reference, **kwargs)
        replay.harness_source_drift = {'context_native': drift}
        return replay

    def admits(self, case, rank, mode):
        return self.active and self.case == case and self.rank == rank and self.mode == mode and (
            mode == 'native' or self.manifest is not None)

    def load(self, row):
        """A received block's wire bytes, or the digest of the defined bytes of a block this rank sent."""
        ep = row['endpoint']
        wire = read_block(self.directory, row, self.rank)
        if ep['comm_func'] == 'irecv':
            return wire
        return defined_digest(self.spec, torch.frombuffer(wire, dtype=self.dtype), ep, row['layout'])

    def begin(self, group):
        dist = torch.distributed
        self.rank, self.group = dist.get_rank(), group
        self.members = dist.get_process_group_ranks(group)
        need(self.members == self.spec.members(self.rank) and self.ordinal < self.case.steps,
             self.rank, f'step {self.ordinal}', 'unexpected group or step')
        need((dist.get_backend(group) == 'fake') == (self.mode != 'native'), self.rank, self.ordinal, 'wrong transport')
        self.started = time.monotonic()
        self.writer_bytes = self.write_seconds = 0
        self.handle_counts = {}
        self.counts = dict.fromkeys(self.spec.rounds, 0)
        self.records, self.preloaded, self.native, self.blocks = [], None, {}, {}
        if self.mode != 'native':
            rows = self.reference['steps'][self.ordinal].get('context_exchanges', [])
            digest = check_step(self.spec, self.rank, self.ordinal, rows)
            need(digest == self.manifest['ranks'][self.rank]['steps'][self.ordinal], self.rank,
                 f'step {self.ordinal} binding', 'rank inventory changed')
            self.inventory_sha256 = digest
            self.endpoint_count = len(rows)
            wanted = []
            for row in rows:
                ep = row['endpoint']
                self.native[block_name(ep), ep['comm_func']] = row
                if ep['comm_func'] == 'irecv' or self.mode == 'strict':
                    wanted.append(row)
            # Storage reads dominate a replay step; they finish here, before any timed interval starts.
            with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as readers:
                for row, loaded in zip(wanted, readers.map(self.load, wanted)):
                    ep = row['endpoint']
                    received = ep['comm_func'] == 'irecv'
                    self.blocks[block_name(ep), ep['comm_func']] = (
                        torch.frombuffer(loaded, dtype=self.dtype).to(self.device) if received else loaded)
            if self.device.type == 'cuda':
                self.preloaded = torch.cuda.current_stream(self.device).record_event()
        self.active = True

    @contextmanager
    def training_parent(self, phase):
        if not self.active:
            yield
            return
        mb = self.counts[phase]
        need(mb < self.case.microbatches and self.parent is None, self.rank, (self.ordinal, phase, mb), 'excess parent')
        self.counts[phase] += 1
        self.parent = self.spec.parent(self.capture, phase, self.rank, self.members)
        self.expected = iter(self.spec.expected(self.rank, self.ordinal, phase, mb))
        self.microbatch = mb
        try:
            yield
            missing = next(self.expected, None)
            need(missing is None, self.rank, missing, 'parent did not consume endpoint')
        finally:
            self.parent = None

    def primitives(self):
        return self.spec.intercept(self.capture, self.group, self.exchange)

    def exchange(self, execute, endpoints, primitive):
        where = (self.ordinal, getattr(self.parent, 'phase', None), getattr(self, 'microbatch', None), primitive)
        self.spec.check_post(self.rank, where, primitive, endpoints)
        need(self.parent is not None, self.rank, where, 'post outside registered training parent')
        def observe(phase, frame):
            nonlocal layout, turn
            try:
                layout, turn = self.spec.layout_and_round(phase, frame)
            except (AttributeError, KeyError, TypeError) as error:
                raise ValueError(f'CP rank {self.rank} exchange {where}: unresolved TE layout or round: {error}') from error
        layout = turn = None
        rows = self.parent.records(endpoints, primitive, observe)
        pending = []
        for (_, ep), (_, tensor, _) in zip(rows, endpoints, strict=True):
            expected = next(self.expected, None)
            roles = self.spec.rounds[ep['pass']]
            ep.update(step=self.ordinal, microbatch=self.microbatch,
                      role=roles[turn] if type(turn) is int and 0 <= turn < len(roles) else None)
            need(ep == expected and ep['round'] == turn, self.rank, ep, f'expected {expected}, live round {turn}')
            self.spec.check_layout(self.rank, ep, layout)
            key = block_name(ep), ep['comm_func']
            if self.mode != 'native':
                row = self.native.pop(key, None)
                need(row is not None and row['endpoint'] == ep and row['layout'] == layout,
                     self.rank, ep, 'missing or changed qualified endpoint/layout')
                if self.mode == 'strict' and ep['comm_func'] == 'isend':
                    block = cpu_block(tensor)
                    full = sha256(raw(block)).hexdigest()
                    need(defined_digest(self.spec, block, ep, layout) == self.blocks.pop(key), self.rank, ep,
                         f'defined local send differs; observed full digest {full}')
                    self.records.append({'endpoint': ep, 'raw_sha256': full})
            pending.append((ep, tensor, key))
        works = execute()
        need(bool(works), self.rank, where, 'transport returned no work')
        if self.mode == 'native':
            self.handle_counts[len(works)] = self.handle_counts.get(len(works), 0) + 1
            for work in works:
                need(work.wait() is not False, self.rank, where, 'native wait failed')
            for ep, tensor, key in pending:
                block = cpu_block(tensor)
                data = raw(block)
                self.records.append({'endpoint': ep, 'layout': layout, 'raw_sha256': sha256(data).hexdigest()})
                if ep['comm_func'] == 'isend':
                    path = self.directory / key[0]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    start = time.monotonic()
                    with path.open('xb') as stream:
                        need(stream.write(data) == len(data), self.rank, ep, 'short write')
                    self.writer_bytes += len(data)
                    self.write_seconds += time.monotonic() - start
                del data, block
            return works
        ep, dest, key = next(item for item in pending if item[0]['comm_func'] == 'irecv')
        return ordered_copy(dest, self.blocks.pop(key), works, self.io_range, self.preloaded, ep)

    def end(self):
        for phase, count in self.counts.items():
            need(count == self.case.microbatches, self.rank, (self.ordinal, phase, count), 'missing training parent')
        need(not self.native and not self.blocks, self.rank, next(iter(self.native or self.blocks), None), 'unused record')
        if self.mode != 'native':
            # Every inventory entry was popped exactly once, including the last backward round.
            self.completed_steps.append(dict(ordinal=self.ordinal, inventory_sha256=self.inventory_sha256,
                                             endpoints_consumed=self.endpoint_count))
        self.active = False
        self.ordinal += 1

    @contextmanager
    def installed(self, audit=None, capture=None):
        import megatron.training.training as training
        import megatron.core.pipeline_parallel.schedules as schedules
        from megatron.core import parallel_state
        self.capture = load_module('cp_boundary', Path(__file__).resolve().parents[3] / 'megatron/profiler/core020_capture.py')
        need(all(hasattr(self.capture, name) for name in ('ExchangeParent', 'intercept_cp')) and
             (capture is None or hasattr(capture, 'cp_operands')), 'all', 'capture hooks',
             'the qualified CP exchange observer is missing from this worker capture')
        original = training.train_step

        @wraps(original)
        def step(*args, **kwargs):
            self.begin(parallel_state.get_context_parallel_group())
            try:
                with self.primitives() if capture is None else nullcontext():
                    result = original(*args, **kwargs)
                self.end()
                if audit is not None:
                    name = 'context_exchanges' if self.mode == 'native' else 'context_local_sends'
                    last = audit.report['steps'][-1]
                    last[name] = self.records
                    if self.mode == 'native':
                        last['context_writer'] = {'bytes': self.writer_bytes, 'write_seconds': self.write_seconds,
                            'step_seconds': time.monotonic() - self.started, 'batch_handle_counts': self.handle_counts,
                            'process_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                        if self.device.type == 'cuda':
                            last['context_writer'].update(device_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                                          device_peak_reserved_bytes=torch.cuda.max_memory_reserved())
                return result
            finally:
                self.active = False
                self.blocks.clear()

        def parent(fn, phase):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                with self.training_parent(phase):
                    return fn(*args, **kwargs)
            return wrapped

        with ExitStack() as stack:
            if capture is not None:
                stack.enter_context(patch.object(capture, 'cp_operands', self))
            if audit is not None:
                stack.enter_context(patch.object(audit, 'cp_operands', self))
            stack.enter_context(patch.object(training, 'train_step', step))
            for phase in self.spec.rounds:
                name = phase + '_step'
                stack.enter_context(patch.object(schedules, name, parent(getattr(schedules, name), phase)))
            yield
            need(self.ordinal == self.case.steps, getattr(self, 'rank', 'unknown'), f'step {self.ordinal}', 'incomplete run')
