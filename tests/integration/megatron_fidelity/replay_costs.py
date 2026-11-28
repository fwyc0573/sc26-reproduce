"""Operational CP2 replay costs, independent of CMD/profiler mode and numerical timing.

All main-thread wall rows are exclusive. The CP pool overlaps reads, SHA and staging:
its worker details are unions by activity, never additional wall rows. Install live
caller wrappers for strict/warmup steps only, outside CoarseCapture's train_step.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import math
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch


CHILD = 'replay-cost.json'


def payload(identity):
    import torch
    return math.prod(identity['shape']) * getattr(torch, identity['dtype'].removeprefix('torch.')).itemsize


def identity_payload(tree):
    if isinstance(tree, dict):
        if {'shape', 'dtype', 'sha256', 'raw_sha256'} <= tree.keys():
            return payload(tree)
        return sum(map(identity_payload, tree.values()))
    if isinstance(tree, (list, tuple)):
        return sum(map(identity_payload, tree))
    return 0


def union_ns(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


class ReplayCosts:
    def __init__(self, rank, mode, warmups, start=None, *, diagnose=None, case=None):
        self.case = case
        self.rank, self.mode, self.warmups = rank, mode or 'strict', warmups or 0
        self.diagnose = diagnose
        self.start = monotonic_ns() if start is None else start
        self.wall, self.calls = Counter(), Counter()
        self.bytes = defaultdict(Counter)
        self.stack, self.cp_details, self.events = [], [], []
        self.device_ms = Counter()
        self.finished_reductions = []

    def observe(self, fn):
        return fn() if self.diagnose is None else self.diagnose(fn)

    def bracket(self, hook, *args):
        """Only enter/exit are diagnostics. The enclosed operation runs exactly once and can fail."""
        if self.diagnose is None:
            return hook(*args)
        return self._optional_bracket(hook, args)

    @contextmanager
    def _optional_bracket(self, hook, args):
        stack = ExitStack()
        self.diagnose(lambda: stack.enter_context(hook(*args)))
        try:
            yield
        finally:
            self.diagnose(stack.close)

    @contextmanager
    def phase(self, name):
        # Only the invoking thread uses this stack; pool tasks use local intervals.
        a = monotonic_ns()
        self.stack.append([name, 0])
        try:
            yield
        finally:
            _, children = self.stack.pop()
            elapsed = monotonic_ns() - a
            self.wall[name] += elapsed - children
            self.calls[name] += 1
            if self.stack:
                self.stack[-1][1] += elapsed

    def section(self, ordinal):
        if self.mode == 'strict':
            return 'strict'
        return 'warmup' if ordinal < self.warmups else 'measured'

    def read(self, path):
        data = Path(path).read_bytes()
        self.observe(lambda: self.bytes['source.verify'].update(read=len(data)))
        return data

    @contextmanager
    def sources(self):
        import target_dense_timing_matrix as timing
        sha = timing.sha256

        def counted(path):
            digest = sha(path)
            self.observe(lambda: self.bytes['source.verify'].update(hashed_file_extent=Path(path).stat().st_size))
            return digest

        with self.bracket(self.phase, 'source.verify'), patch.object(timing, 'sha256', counted):
            yield

    @contextmanager
    def stream_interval(self, name, device):
        # Diagnostic elapsed on this caller's actual stream, including host submission gaps.
        # Never add these to wall time or describe them as DMA engine active time.
        import torch
        stream = torch.cuda.current_stream(device)
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record(stream)
        try:
            yield
        finally:
            b.record(stream)
            self.events.append((name, a, b))

    def wrap(self, stack, obj, attr, name, byte_counts=None, device_arg=None):
        original = getattr(obj, attr)

        @wraps(original)
        def call(*args, **kw):
            if name == 'strict.state.identities' and any(s[0] == 'checkpoint.restore_verify' for s in self.stack):
                return original(*args, **kw)
            with self.bracket(self.phase, name):
                device = self.observe(lambda: device_arg(args)) if device_arg else None
                if device is not None and device.type == 'cuda':
                    with self.bracket(self.stream_interval, name, device):
                        value = original(*args, **kw)
                else:
                    value = original(*args, **kw)
                if byte_counts:
                    self.observe(lambda: self.bytes[name].update(byte_counts(args, value)))
                return value

        stack.enter_context(patch.object(obj, attr, call))

    @contextmanager
    def live(self, section, audit=None):
        """Installed and removed outside the step clock; never called for measured steps."""
        import dense_reduction_replay as red
        import target_dense_replay as pp
        if section not in ('strict', 'warmup'):
            raise ValueError('live instrumentation cannot run during measured ordinals')
        with ExitStack() as stack:
            def watch(obj, attr, caller, count=None, device=None):
                self.wrap(stack, obj, attr, section + '.' + caller, count, device)

            extent = lambda args, _: {'file_extent': Path(args[0]).stat().st_size}
            size = lambda args, _: {'tensor_payload': args[0].nbytes}
            source_device = lambda args: args[0].device
            watch(pp, 'load_pipeline', 'pp.load', extent)
            watch(pp, 'check_pipeline', 'pp.identity', size)
            watch(pp, 'copy_pipeline', 'pp.copy', size, source_device)
            watch(red.DenseReductionReplay, 'all_reduce', 'reduction.reconstruct_and_dispatch')
            watch(red, 'load_operand', 'reduction.load', extent)
            watch(red, 'local_snapshot', 'reduction.check_snapshot', size, source_device)
            watch(red, 'reconstruction_snapshot', 'reduction.reconstruction_snapshot', size, source_device)
            watch(red, 'to_replay_device', 'reduction.to_device', size, lambda args: args[1])
            watch(red, 'check_local', 'reduction.check_local', size)
            if self.diagnose is None:
                watch(red, 'tensor_identity', 'reduction.output_identity', size)
            else:
                # Account for the complete pilot output check, without replacing the hash function.
                watch(red.MemoryReductionReplay, '_check_output', 'reduction.output_check',
                      lambda args, _: {'tensor_payload': args[1].nbytes})
            if audit is not None:
                import target_work_audit as state
                def state_bytes(_, result):
                    return {'identity_payload': identity_payload(result)}

                attrs = ('_named_identities', 'state_identities')
                if self.diagnose is None:
                    attrs += ('tensor_identity',)
                for attr in attrs:
                    watch(state, attr, 'state.identities', state_bytes)
            yield

    def preload(self, original, cp, wanted):
        with self.bracket(self.preload_timing, cp):
            return original(wanted)

    @contextmanager
    def preload_timing(self, cp):
        """One enclosing bracket includes executor shutdown and all staging submissions."""
        section = self.section(cp.ordinal)
        key = section + '.cp.read_check_stage'
        intervals = defaultdict(list)
        with self.phase(key), ExitStack() as stack:
            if section != 'measured':
                import context_operands as wire

                def observe(obj, attr, name):
                    fn = getattr(obj, attr)

                    @wraps(fn)
                    def call(*args):
                        a = self.observe(monotonic_ns)
                        try:
                            if name == 'stage' and cp.device.type == 'cuda':
                                with self.bracket(self.stream_interval, key + '.stage', cp.device):
                                    return fn(*args)
                            return fn(*args)
                        finally:
                            if a is not None:
                                self.observe(lambda: intervals[name].append((a, monotonic_ns())))
                    stack.enter_context(patch.object(obj, attr, call))

                observe(wire, 'read_payload', 'read')
                observe(wire, 'check_payload', 'wire_sha')
                observe(cp, 'stage', 'stage')
            yield
        if intervals:
            self.cp_details.append(dict(ordinal=cp.ordinal, section=section,
                active_union_ns={k: union_ns(v) for k, v in intervals.items()},
                any_active_ns=union_ns([pair for spans in intervals.values() for pair in spans])))

    @contextmanager
    def installed(self, cp, audit):
        import megatron.training.training as training
        import target_dense_replay as pp
        original_step = training.train_step
        original_preload = cp.preload

        @wraps(original_step)
        def step(*args, **kwargs):
            section = self.observe(lambda: self.section(cp.ordinal))
            if cp.ordinal == 0:
                # Pretrain setup ends at entry to the outermost step wrapper.
                def startup():
                    self.wall['startup'] += monotonic_ns() - self.start - sum(self.wall.values())
                    self.calls['startup'] += 1
                self.observe(startup)
            if section is None or section == 'measured':
                return original_step(*args, **kwargs)
            with self.bracket(self.phase, section + '.step_other'), self.bracket(self.live, section, audit):
                return original_step(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(training, 'train_step', step))
            stack.enter_context(patch.object(cp, 'preload', lambda wanted: self.preload(original_preload, cp, wanted)))
            self.wrap(stack, pp, 'restore_initial_state', 'checkpoint.restore_verify',
                      lambda a, _: {'mmap_file_extent': Path(a[3]).stat().st_size})
            if audit is not None:
                self.wrap(stack, cp, 'check_local_send', 'strict.cp.local_send', lambda a, _: {'tensor_payload': a[0].nbytes})
            yield

    def reductions_finished(self, ordinal, records):
        # One reference to JSON metadata after capture returns. No operands or results are cached.
        self.finished_reductions.append((ordinal, records))

    def inventory(self, reference):
        # Reconcile logical extents after pretrain exits, including measured ordinals.
        if [i for i, _ in self.finished_reductions] != list(range(len(reference['steps']))):
            raise ValueError('incomplete replay cost reduction inventory')
        for ordinal, records in self.finished_reductions:
            row = self.bytes[self.section(ordinal) + '.reduction.inventory']
            for record in records:
                n = payload(record['input_identity'])
                row.update(local_snapshot_payload=2*n, output_check_payload=n,
                           reference_input_payload=len(record['members'])*n)
        for i, step in enumerate(reference['steps']):
            section = self.section(i)
            cp = self.bytes[section + '.cp.read_check_stage']
            for block in step['context_exchanges']:
                ep = block['endpoint']
                recv = ep['comm_func'] == 'irecv'
                if recv or section == 'strict':
                    n = ep['payload_bytes']
                    cp.update(wire_read=n, wire_sha=n, stage_payload=n if recv else 0)
            pp = self.bytes[section + '.pp.inventory']
            for boundary in step['pipeline']:
                for key in ('input', 'output_gradient'):
                    if boundary[key] is not None:
                        n = payload(boundary[key])
                        pp.update(reference_payload=n, identity_payload=n, copy_payload=n)

    def receipt(self, samples=()):
        for name, start, end in self.events:
            end.synchronize()  # command finalization, not in a training step
            self.device_ms[name] += start.elapsed_time(end)
        self.events.clear()
        wall = dict(self.wall)
        # Reuse the existing synchronized clock; inner PP/reduction costs are intentionally unsplit.
        wall['measured.step_including_live_replay'] = sum(round(s['wall_ms'] * 1e6) for s in samples if s['measured'])
        end = monotonic_ns()
        residual = end - self.start - sum(wall.values())
        if residual < 0 or self.stack:
            raise ValueError('overlapping main-thread replay cost brackets')
        return dict(schema='dense-replay-cost-v1', **({'case': self.case.name} if self.case else {}), rank=self.rank, mode=self.mode,
            warmups=self.warmups if self.mode != 'strict' else 0, measured_steps=sum(s['measured'] for s in samples),
            start_monotonic_ns=self.start, end_monotonic_ns=end, elapsed_ns=end-self.start,
            exclusive_wall_ns=wall, residual_ns=residual, calls=dict(self.calls), bytes=dict(self.bytes),
            warmup_or_strict_stream_elapsed_ms=dict(self.device_ms), cp_worker_overlap=self.cp_details)


def write_cost(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2)


def worker_receipt(child_path, *, rank, mode, opened, launched, joined, validated, published,
                   artifacts, published_bytes, case=None):
    """Join same-host CLOCK_MONOTONIC brackets; profile finalization is an upper bound.

    The launcher may be nsys, so its exit also includes target shutdown. Never equate
    the tail with pure Nsight time. Publication ends *after* the worker's ordinary save.
    """
    from hashlib import sha256
    data = Path(child_path).read_bytes()
    child = json.loads(data)
    # Untagged v1 costs are historical default-kernel observations. They cannot qualify a deterministic run.
    if 'case' in child or (case is not None and case.attention_deterministic):
        if case is None or child.get('case') != case.name:
            raise ValueError('replay cost child/worker case mismatch')
    start, end = child['start_monotonic_ns'], child['end_monotonic_ns']
    if (child['schema'] != 'dense-replay-cost-v1' or (rank, mode) != (child['rank'], child['mode'])
            or not opened <= launched <= start <= end <= joined <= validated <= published
            or end-start != child['elapsed_ns']
            or sum(child['exclusive_wall_ns'].values()) + child['residual_ns'] != end-start):
        raise ValueError('replay cost child/worker bracket or identity mismatch')
    phases = dict(worker_setup=launched-opened, process_launch=start-launched, child=end-start,
                  process_exit_and_profile_flush=joined-end, worker_artifact_validation=validated-joined,
                  worker_publication=published-validated)
    return dict(schema='dense-replay-worker-cost-v1', **({'case': child['case']} if 'case' in child else {}), rank=rank, mode=mode, elapsed_ns=published-opened,
                exclusive_wall_ns=phases, child_path=str(child_path), child_sha256=sha256(data).hexdigest(),
                artifact_file_bytes={k: Path(p).stat().st_size for k, p in artifacts.items() if p},
                published_bytes=published_bytes)
