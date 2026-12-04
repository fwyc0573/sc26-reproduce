"""Untimed CP recording and qualified replay at the installed attention library's P2P boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial, wraps
from hashlib import sha256
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch
from weakref import ref

import torch

from capture_target_native import load_module


class _CaptureBoundary:
    """Expose CP primitives eagerly and native capture attributes lazily."""

    _primitive_names = frozenset(("ExchangeParent", "intercept_cp"))

    def __init__(self):
        object.__setattr__(self, "_primitives", load_module(
            "cp_primitives", Path(__file__).resolve().parents[3] / "megatron/profiler/cp_primitives.py"
        ))
        object.__setattr__(self, "_native", None)

    def _native_module(self):
        native = object.__getattribute__(self, "_native")
        if native is None:
            native = load_module(
                "cp_native_capture", Path(__file__).resolve().parents[3] / "megatron/profiler/core020_capture.py"
            )
            object.__setattr__(self, "_native", native)
        return native

    def __getattr__(self, name):
        primitives = object.__getattribute__(self, "_primitives")
        if name in self._primitive_names:
            return getattr(primitives, name)
        return getattr(self._native_module(), name)

    def __setattr__(self, name, value):
        if name in ("_primitives", "_native"):
            object.__setattr__(self, name, value)
        elif name in self._primitive_names:
            setattr(object.__getattribute__(self, "_primitives"), name, value)
        else:
            setattr(self._native_module(), name, value)

    def __delattr__(self, name):
        if name in self._primitive_names:
            delattr(object.__getattribute__(self, "_primitives"), name)
        else:
            delattr(self._native_module(), name)


def load_cp_boundary():
    return _CaptureBoundary()
from context_operands import admit, block_name, check_step, need, protocol, read_block


def cpu_block(tensor):
    # Force a compact immutable snapshot even if the caller is a CPU view at a nonzero offset.
    return tensor.detach().to(device='cpu', copy=True, memory_format=torch.contiguous_format)


def raw(tensor):
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def destination_digest(destination):
    # Called on the consumer stream after its wait. Only own CPU chunks;
    # TE owns the flat receive view and its storage, including any nonzero offset.
    tensor = destination()
    if tensor is None or tensor.ndim != 1 or not tensor.is_contiguous():
        raise ValueError('Missing contiguous CP destination at consumer wait')
    digest = sha256()
    for chunk in tensor.detach().split(1 << 20):
        digest.update(raw(chunk.cpu()))
    return digest.hexdigest()


def defined_digest(spec, block, ep, layout):
    lanes = spec.defined(block, ep, layout).contiguous().clone()
    lanes[lanes == 0] = 0  # Existing state equality treats signed zeros alike.
    return sha256(raw(lanes)).hexdigest()


class CopyCompletion:
    """One batch/round, possibly many native Works and many consuming streams."""

    def __init__(self, device, ready, exchange, on_consume=None):
        self.device, self.ready, self.exchange = device, ready, exchange
        self.on_consume = on_consume

    def wait(self, work, args, kwargs):
        result = work.wait(*args, **kwargs)
        if result is False and self.exchange is not None:
            need(False, self.exchange['destination_rank'], self.exchange, 'consumer wait failed')
        if self.ready is not None:
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(self.ready)
        elif self.exchange is not None and torch.device(self.device).type == 'cuda':
            need(False, self.exchange['destination_rank'], self.exchange, 'consumer has no copy completion event')
        if self.on_consume is not None:
            self.on_consume()
            self.on_consume = None
        return result


class OrderedWork:
    def __init__(self, work, completion):
        self.work, self.completion = work, completion

    def wait(self, *args, **kwargs):
        return self.completion.wait(self.work, args, kwargs)

    def __getattr__(self, name):
        return getattr(self.work, name)


def single_native_work(works, exchange):
    # Retire the extra fake handles once, before TE can iterate or revisit the batch.
    for work in works[1:]:
        need(work.wait() is not False, exchange['destination_rank'], exchange, 'surplus fake Work failed')
    return works[:1]


def ordered_copy(destination, block, works, io_range, preloaded, exchange=None, *, native_batch=False, release=None,
                 on_consume=None, elapsed=False):
    with torch.no_grad(), io_range():
        if destination.is_cuda:
            producer = torch.cuda.current_stream(destination.device)
            producer.wait_event(preloaded)
            block.record_stream(producer)
        destination.copy_(block)
        ready = (release(producer) if release else producer.record_event()) if destination.is_cuda else None
        if native_batch and not elapsed:
            works = single_native_work(works, exchange)
    if native_batch and elapsed:
        # All elapsed controls charge surplus waits after copy I/O, including marker-free.
        works = single_native_work(works, exchange)
    completion = CopyCompletion(destination.device, ready, exchange, on_consume)
    return [OrderedWork(work, completion) for work in works]


class ContextOperands:
    def __init__(self, case, directory, mode, *, manifest=None, reference=None, io_range=nullcontext, device='cuda'):
        self.case, self.spec = case, protocol(case)
        self.dtype = getattr(torch, self.spec.dtype)
        self.directory, self.mode = Path(directory), mode
        self.manifest, self.reference = manifest, reference
        self.io_range, self.device = io_range, torch.device(device)
        self.capture = load_cp_boundary()
        self.memory_pilot = None
        self.native_batch = self.clean_screen = self.elapsed = False
        self.copy_release = self.preload_release = None
        self.ordinal, self.active, self.parent = 0, False, None

    @classmethod
    def replay(cls, case, directory, business, qualified, business_sha, rank, reference, *, timed, submitted=(),
               diagnostic_capture=None, attention_capture=None, attention=None, operand_capture=None, screen_plan=None, screen_capture=None, **kwargs):
        if (timed and case.pilot_steps is not None) or attention is not None or screen_plan is not None:
            from context_budget_protocol import validate_replay_mode
            capture = diagnostic_capture if attention is None else attention_capture
            if screen_plan is not None:
                capture = screen_capture
            if operand_capture is not None:
                capture = operand_capture
            validate_replay_mode(case, getattr(capture, 'timing_mode', 'timed') if timed else None,
                                 getattr(capture, 'warmup_steps', None), diagnostic_capture is not None, attention,
                                 operand_pilot=operand_capture is not None, screen_plan=screen_plan)
        manifest, drift = admit(case, business, qualified, business_sha, rank, submitted)
        need(reference.get('logical_rank') == rank and reference.get('case') == case.name and
             len(reference['steps']) == case.steps, rank, 'manifest binding', 'wrong rank audit')
        replay = cls(case, directory, 'timed' if timed else 'strict', manifest=manifest, reference=reference, **kwargs)
        if attention is not None:
            from attention_elapsed_plan import observer_rules
            layout = observer_rules(case)['layout']
            for sample in reference['steps']:
                need(all(all(row['layout'].get(k) == v for k, v in layout.items()) for row in sample['context_exchanges']),
                     rank, 'dispatch registration', 'no TE dispatch sites for this qualified layout/backend')
        if attention is not None or screen_plan is not None:
            for sample in reference['steps']:
                counts = sample['context_writer']['batch_handle_counts']
                batches = len(sample['context_exchanges']) // 2  # one send and one receive
                need(counts == {'1': batches}, rank, 'native Work inventory', f'expected one Work per batch: {counts}')
            replay.native_batch = True
            replay.clean_screen = screen_plan is not None
            replay.elapsed = attention is not None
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
        if self.memory_pilot is not None:
            self.receives = []
        if self.mode != 'native':
            rows = self.reference['steps'][self.ordinal].get('context_exchanges', [])
            digest = check_step(self.spec, self.rank, self.ordinal, rows)
            need(digest == self.manifest['ranks'][self.rank]['steps'][self.ordinal], self.rank,
                 f'step {self.ordinal} binding', 'rank inventory changed')
            wanted = []
            for row in rows:
                ep = row['endpoint']
                self.native[block_name(ep), ep['comm_func']] = row
                if ep['comm_func'] == 'irecv' or self.mode == 'strict':
                    wanted.append(row)
            self.preload(wanted)
            if self.clean_screen:
                from regime_acquisition import CP_PARTS, cp_label
                # check_step already validated every registered coordinate and both layouts.
                # Bind immutable rows, staged blocks and range names before entering a CMD.
                self.prepared = {}
                for row in rows:
                    ep = row['endpoint']
                    parent = ep['pass'], ep['microbatch']
                    batches = self.prepared.setdefault(parent, {})
                    coord = ep['invocation'], ep['round']
                    batch = batches.setdefault(coord, [])
                    key = block_name(ep), ep['comm_func']
                    batch.append((row, key))
                for parent, batches in self.prepared.items():
                    ready = []
                    for coord, batch in batches.items():
                        recv, = [key for row, key in batch if key[1] == 'irecv']
                        labels = tuple(cp_label(self.rank, self.ordinal, *parent, *coord, part) for part in CP_PARTS)
                        ready.append((batch, recv, labels))
                    self.prepared[parent] = iter(ready)
        self.active = True

    def preload(self, wanted):
        # Join every reader and stage the receives before the timed step begins.
        with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as readers:
            for row, loaded in zip(wanted, readers.map(self.load, wanted)):
                ep = row['endpoint']
                received = ep['comm_func'] == 'irecv'
                self.blocks[block_name(ep), ep['comm_func']] = (
                    self.stage(loaded) if received else loaded)
        if self.device.type == 'cuda':
            producer = torch.cuda.current_stream(self.device)
            self.preloaded = self.preload_release(producer) if self.preload_release else producer.record_event()

    def stage(self, wire):
        return torch.frombuffer(wire, dtype=self.dtype).to(self.device)

    @contextmanager
    def training_parent(self, phase):
        if not self.active:
            yield
            return
        mb = self.counts[phase]
        need(mb < self.case.microbatches and self.parent is None, self.rank, (self.ordinal, phase, mb), 'excess parent')
        self.counts[phase] += 1
        self.parent = self.spec.parent(self.capture, phase, self.rank, self.members)
        self.expected = (self.prepared.pop((phase, mb)) if self.clean_screen else
                         iter(self.spec.expected(self.rank, self.ordinal, phase, mb)))
        self.microbatch = mb
        try:
            yield
            missing = next(self.expected, None)
            need(missing is None, self.rank, missing, 'parent did not consume endpoint')
        finally:
            self.parent = None

    def primitives(self):
        return self.spec.intercept(self.capture, self.group, self.exchange)

    def clean_exchange(self, execute, endpoints, primitive):
        try:
            rows, recv, (validate, restore, retire) = next(self.expected)
        except (AttributeError, StopIteration) as exc:
            raise ValueError(f'CP rank {self.rank} step {self.ordinal}: unexpected clean replay exchange') from exc
        region = torch.cuda.nvtx.range
        with region(validate):
            need(self.parent is not None, self.rank, self.ordinal, 'post outside registered training parent')
            self.spec.check_post(self.rank, self.ordinal, primitive, endpoints)
            def observe(phase, frame):
                nonlocal layout, turn
                layout, turn = self.spec.layout_and_round(phase, frame)
            layout = turn = None
            live = self.parent.records(endpoints, primitive, observe)
            for (_, ep), (_, tensor, _), (row, key) in zip(live, endpoints, rows, strict=True):
                expected = row['endpoint']
                ep.update(step=self.ordinal, microbatch=self.microbatch, role=expected['role'])
                need(ep == expected and turn == ep['round'] and layout == row['layout'],
                     self.rank, ep, 'changed qualified endpoint, round or dispatch')
                if key == recv:
                    dest = tensor
                else:
                    self.native.pop(key)

        works = execute()  # Real transport post; never part of a restore cut.
        with region(restore):
            need(bool(works), self.rank, self.ordinal, 'transport returned no work')
            def consumed():
                # CopyCompletion calls this only after the consumer's actual wait and dependency.
                with region(retire):
                    self.native.pop(recv)
            return ordered_copy(dest, self.blocks.pop(recv), works, nullcontext, self.preloaded,
                                self.native[recv]['endpoint'], native_batch=True, on_consume=consumed)

    def exchange(self, execute, endpoints, primitive):
        if self.clean_screen:
            return self.clean_exchange(execute, endpoints, primitive)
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
                row = self.native.get(key)
                need(row is not None and row['endpoint'] == ep and row['layout'] == layout,
                     self.rank, ep, 'missing or changed qualified endpoint/layout')
                if ep['comm_func'] == 'isend':
                    if self.mode == 'strict':
                        self.check_local_send(tensor, key, ep, layout)
                    self.native.pop(key)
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
                if self.case.pilot_steps is not None and ep['comm_func'] == 'isend':
                    self.records[-1]['defined_sha256'] = defined_digest(self.spec, block, ep, layout)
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
        # Posting restores the bytes. Retire the receive only when TE orders its first
        # consumer after the copy. All Works and repeated waits share that completion.
        consume = (partial(self.consume_destination, key, ref(dest)) if self.memory_pilot is not None
                   else partial(self.native.pop, key))
        return ordered_copy(dest, self.blocks.pop(key), works, self.io_range, self.preloaded, ep,
                            native_batch=self.native_batch, release=self.copy_release, elapsed=self.elapsed,
                            on_consume=consume)

    def consume_destination(self, key, destination):
        native = self.native.pop(key)
        def observe():
            self.receives.append(dict(endpoint=native['endpoint'], raw_sha256=destination_digest(destination)))
        self.memory_pilot.diagnose(observe)

    def check_local_send(self, tensor, key, ep, layout):
        block = cpu_block(tensor)
        full = sha256(raw(block)).hexdigest()
        defined = defined_digest(self.spec, block, ep, layout)
        matches = defined == self.blocks.pop(key)
        record = {'endpoint': ep, 'raw_sha256': full}
        if self.memory_pilot is not None:
            from memory_pilot import finite_cpu, context_may_differ
            from tensor_difference import tensor_difference
            lanes = self.spec.defined(block, ep, layout)
            self.memory_pilot.diagnose(lambda: finite_cpu(lanes))
            record['defined_sha256'] = defined
            if matches and full != self.native[key]['raw_sha256']:
                record['only_undefined_or_signed_zero'] = True
            if not matches and context_may_differ(ep, self.memory_pilot.changed_weights):
                # Strict preload retains only a send digest. Re-read a differing send on CPU;
                # do not extend a staged block's lifetime or stage another tensor on device.
                def distance():
                    wire = read_block(self.directory, self.native[key], self.rank)
                    native = self.spec.defined(torch.frombuffer(wire, dtype=self.dtype), ep, layout)
                    record['defined_difference'] = tensor_difference(lanes, native, bitwise=False)
                self.memory_pilot.diagnose(distance)
            else:
                need(matches, self.rank, ep, 'defined local send differs at a required memory boundary')
        else:
            need(matches, self.rank, ep, f'defined local send differs; observed full digest {full}')
            if self.case.pilot_steps is not None and (self.case.requires_attention_readback or full != self.native[key]['raw_sha256']):
                record['defined_sha256'] = defined
        self.records.append(record)

    def end(self):
        for phase, count in self.counts.items():
            need(count == self.case.microbatches, self.rank, (self.ordinal, phase, count), 'missing training parent')
        need(not self.native and not self.blocks, self.rank, next(iter(self.native or self.blocks), None), 'unused record')
        self.active = False
        self.ordinal += 1

    @contextmanager
    def installed(self, audit=None, capture=None):
        import megatron.training.training as training
        import megatron.core.pipeline_parallel.schedules as schedules
        from megatron.core import parallel_state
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
                    if self.memory_pilot is not None:
                        last['context_receives'] = self.receives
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
