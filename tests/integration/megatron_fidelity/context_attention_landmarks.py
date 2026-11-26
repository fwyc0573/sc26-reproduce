"""Unprofiled stream landmarks of the qualified causal BF16 pair. Installed only by request."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch
from uuid import uuid4

from context_budget_diagnostic import budget_source_paths
from context_operands import seal

PROTOCOL = 'cp-attention-elapsed-v1'
TE_SOURCE = '4e2b1d2fa2786d6527a0d1aeeec922fd5731b4c29d63e944fdb81d4513c421c5'


def pinned_attention(te):
    if sha256(Path(te.__file__).read_bytes()).hexdigest() != TE_SOURCE:
        raise ValueError('Unregistered Transformer Engine attention landmark sites')
    return te.AttnFuncWithCPAndKVP2P


@contextmanager
def forward_sites(cuda, fwd, active, scope, joined):
    """Both instruments bracket TE's actual stream contexts and the final wait_stream."""
    select, join = cuda.stream, cuda.Stream.wait_stream

    def lane(stream):
        ctx = select(stream)
        frame = sys._getframe(1)
        if not active() or frame.f_code is not fwd:
            return ctx
        sweep = frame.f_locals['i']
        slot = frame.f_locals['flash_attn_streams'].index(stream)
        @contextmanager
        def selected():
            with ctx, scope(sweep, slot):
                yield
        return selected()

    def finish(stream, other):
        if not active() or sys._getframe(1).f_code is not fwd:
            return join(stream, other)
        return joined(stream, other)

    with patch.object(cuda, 'stream', lane), patch.object(cuda.Stream, 'wait_stream', finish):
        yield


def source_policies(case, target, packages):
    return budget_source_paths(case, target, packages) | {
        Path(__file__): 'instrument', Path(__file__).with_name('report_attention_landmarks.py'): 'reported'}


def replay_identity(case, rank, purpose, manifest, qualification, target, torch):
    paths = source_policies(case, target, Path(torch.__file__).resolve().parents[1])
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True)
    return dict(protocol=PROTOCOL, purpose=purpose, run=uuid4().hex, case=case.name, rank=rank,
        pilot_steps=case.pilot_steps, report_only=True, manifest=seal(manifest), qualification_sha256=qualification,
        CUDA_DEVICE_MAX_CONNECTIONS=os.getenv('CUDA_DEVICE_MAX_CONNECTIONS'),
        hardware=dict(name=props.name, uuid=str(props.uuid), capability=[props.major, props.minor]),
        runtime=dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                     driver=sorted(set(driver.splitlines())), transformer_engine=version('transformer-engine')),
        sources={str(p): dict(policy=policy, sha256=sha256(p.read_bytes()).hexdigest()) for p, policy in paths.items()})


class AttentionLandmarks:
    def __init__(self, cp, capture, cuda, identity):
        self.cp, self.capture, self.cuda, self.identity = cp, capture, cuda, identity
        self.origin = cuda.Event(enable_timing=True)
        self.origin.record()
        self.host_origin = time.perf_counter_ns()
        self.pool, self.steps = [], []
        self.step = self.parent = self.command = None
        self.inv = ContextVar('attention_invocation', default=None)
        self.block = ContextVar('attention_exchange', default=None)
        self.draining = ContextVar('attention_drain', default=None)
        self.corrected = ContextVar('attention_corrected_block', default=None)
        self.joining = ContextVar('attention_join', default=False)

    def now(self):
        return time.perf_counter_ns() - self.host_origin

    def mark(self, name, *, stream=None, event=None, **fields):
        stream = self.cuda.current_stream() if stream is None else stream
        if event is None:
            if self.used == len(self.pool):
                if self.step['step'] >= self.capture.warmup_steps:
                    raise ValueError(f'Attention landmark inventory exceeds warmed events at {name}')
                self.pool.append(self.cuda.Event(enable_timing=True))
            event = self.pool[self.used]
            self.used += 1
            event.record(stream)
        row = dict(boundary=name, invocation=self.inv.get(), block=fields.pop('block', self.block.get()), host_ns=self.now(),
                   tid=threading.get_native_id(), stream=stream.cuda_stream, **fields)
        target = self.step if self.parent is None else self.parent
        target['events'].append((event, row))
        return event, row

    def begin(self, fn, group):
        self.used = 0
        self.step = dict(step=self.cp.ordinal, events=[], parents=[])
        self.mark('preload.start')
        fn(group)
        self.mark('preload.end')

    def end(self, fn):
        # CoarseCapture's existing end-of-step global completion precedes ContextOperands.end.
        fn()
        step = self.step
        if step['step'] >= self.capture.warmup_steps:
            for region in [step, *step['parents']]:
                epoch = region['events'][0][0]
                region['origin_ms'] = self.origin.elapsed_time(epoch)
                if 'command_io' in region:
                    region['command_io'] = [[epoch.elapsed_time(a), epoch.elapsed_time(b)]
                                            for a, b in region['command_io']]
                    region['preload_ready_ms'] = -self.cp.preloaded.elapsed_time(epoch)
                events = []
                for event, row in region['events']:
                    row['offset_ms'] = epoch.elapsed_time(event)
                    events.append(row)
                region['events'] = events
            self.steps.append(step)
        self.step = None

    @contextmanager
    def operation(self, original, name, *args, **kwargs):
        with original(name, *args, **kwargs) as cmd:
            if self.step is None or name not in ('forward_step', 'backward_step'):
                yield cmd
                return
            if self.parent is not None:
                raise ValueError('Nested attention command')
            phase = name.removesuffix('_step')
            self.parent = dict(phase=phase, microbatch=self.cp.microbatch, events=[])
            self.step['parents'].append(self.parent)
            self.command = cmd
            self.mark('parent.origin', event=cmd.start_event)
            yield cmd
            stream = self.cuda.current_stream()
            host_end = self.now()
        # Reuse the independent CMD stop. Its host submission preceded CMD's global sync.
        _, row = self.mark('parent.end', event=cmd.stop_event, stream=stream)
        row['host_ns'] = host_end
        self.parent['command_io'] = cmd._replay_intervals
        self.parent = self.command = None

    def replay_io(self, original):
        @contextmanager
        def bracket():
            if self.step is None:
                with original():
                    yield
                return
            cmd = self.capture.cmd_type.get_current_cmd()
            if cmd is None or cmd.start_event is None:
                self.mark('io.start', command_io=False)
                with original():
                    yield
                self.mark('io.end', command_io=False)
                return
            # CMD exposes its event pair only on range exit. Reserve the start's place in
            # issue order; use those exact events for both reports without another record.
            events = (self.step if self.parent is None else self.parent)['events']
            index, count = len(events), len(cmd._replay_intervals)
            _, row = self.mark('io.start', event=cmd.start_event, command_io=cmd is self.command)
            with original():
                yield
            if len(cmd._replay_intervals) != count + 1:
                raise ValueError('Missing or nested CMD replay I/O bracket')
            start, stop = cmd._replay_intervals[count]
            events[index] = start, row
            self.mark('io.end', event=stop, command_io=cmd is self.command)
        return bracket

    def invocation(self, fn, phase):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            cp = self.cp
            if not cp.active:
                return fn(*args, **kwargs)
            if (self.parent is None or self.parent['phase'] != phase or cp.parent.phase != phase
                    or self.capture.active_command.name_cmd != phase + '_step'):
                raise ValueError(f'Attention {phase} invocation outside its parent')
            token = self.inv.set(cp.parent.next_index)
            try:
                self.mark('invocation.start')
                result = fn(*args, **kwargs)
                self.mark('invocation.end')
                return result
            finally:
                self.inv.reset(token)
        return staticmethod(wrapped)

    def installed(self, operands):
        import torch.distributed as dist
        from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
        import context_operand_runtime as runtime
        return self.causal_pair(operands, te, runtime, dist)

    @contextmanager
    def causal_pair(self, operands, te, runtime, dist):
        from report_attention_landmarks import check_exchange

        cuda, cp, capture = self.cuda, self.cp, self.capture
        function = pinned_attention(te)
        fwd, bwd = function.forward.__code__, function.backward.__code__
        begin, end, operation = cp.begin, cp.end, capture.operation
        te_post, batch, exchange = te.flash_attn_p2p_communicate, dist.batch_isend_irecv, cp.exchange
        join = cuda.Stream.wait_stream
        record, wait_event, drain = cuda.Stream.record_event, cuda.Stream.wait_event, runtime.CopyCompletion.wait

        @wraps(te_post)
        def post(*args, **kwargs):
            if self.inv.get() is None:
                return te_post(*args, **kwargs)
            block = sys._getframe(1).f_locals['i']
            token = self.block.set(block)
            try:
                self.mark('exchange.start')
                works = te_post(*args, **kwargs)
                completion = works[0].completion
                if not all(w.completion is completion for w in works):
                    raise ValueError('Qualified round has multiple completions')
                ep = completion.exchange
                check_exchange(ep, cp.rank, cp.ordinal, cp.microbatch, cp.parent.phase, self.inv.get(), block)
                self.mark('exchange.end', exchange=ep, handles=len(works))
                return works
            finally:
                self.block.reset(token)

        @wraps(batch)
        def transport(*args, **kwargs):
            if self.block.get() is None:
                return batch(*args, **kwargs)
            _, issue = self.mark('post.issue')
            issue['call_ns'] = self.now()
            works = batch(*args, **kwargs)
            returned = self.now()
            self.mark('post.return', call_ns=returned)
            return works

        def qualified(execute, endpoints, primitive):
            self.mark('validation.start')
            def native():
                self.mark('validation.end')
                works = execute()
                self.mark('restore.start')
                return works
            works = exchange(native, endpoints, primitive)
            self.mark('restore.end')
            return works

        def record_ready(stream, event=None):
            code = sys._getframe(1).f_code
            if self.step is not None and code in (begin.__func__.__code__, runtime.ordered_copy.__code__):
                name = 'preload.ready' if code is begin.__func__.__code__ else 'peer.ready'
                return self.mark(name, stream=stream)[0]
            if self.joining.get() and code is join.__code__ and event is None:
                return self.mark('join.release', stream=stream)[0]
            if self.inv.get() is not None and code is fwd:
                self.mark('correction.release', stream=stream)
            return record(stream, event)

        def wait(stream, event):
            completion = self.draining.get()
            kind = ('peer' if completion is not None and event is completion.ready else
                    'preload' if self.block.get() is not None and event is cp.preloaded else None)
            if kind is None and self.inv.get() is not None and sys._getframe(1).f_code is fwd:
                kind = 'correction'
            if kind is None:
                return wait_event(stream, event)
            self.mark(kind + '.local', stream=stream)
            result = wait_event(stream, event)
            self.mark(kind + '.resumed', stream=stream)
            return result

        def work_wait(completion, work, args, kwargs):
            if self.inv.get() is None:
                return drain(completion, work, args, kwargs)
            ep = completion.exchange
            check_exchange(ep, cp.rank, cp.ordinal, cp.microbatch, cp.parent.phase, self.inv.get(), ep['round'])
            block = self.block.set(ep['round'])
            active = self.draining.set(completion)
            try:
                self.mark('drain.start')
                result = drain(completion, work, args, kwargs)
                self.mark('drain.end')
                return result
            finally:
                self.draining.reset(active)
                self.block.reset(block)

        @contextmanager
        def lane(i, slot):
            role = 'partial' if slot == i else 'correction'
            self.mark(role + '.start', block=slot, lane=slot)
            yield
            self.mark(role + '.end', block=slot, lane=slot)

        def joined(stream, other):
            self.mark('join.start', stream=stream, source_stream=other.cuda_stream)
            token = self.joining.set(True)
            try:
                result = join(stream, other)
            finally:
                self.joining.reset(token)
            self.mark('join.end', stream=stream)
            return result

        # These are inside TE's own stream scopes, after *all* Works in a drain.
        # Disable unrelated bytecode sites on first visit; do not trace Python globally.
        sites = {fwd: {1945: 'partial.use'}, bwd: {2694: 'correction.end', 2699: 'block.start', 2731: 'partial.start', 2733: 'partial.use',
            2957: 'correction.start', 3048: 'join.end', **dict.fromkeys(
                (2996, 3001, 3009, 3014, 3017, 3036), 'correction.use')}}
        monitor = sys.monitoring
        def boundary(code, line):
            name = sites[code].get(line)
            if name is None:
                return monitor.DISABLE
            if self.inv.get() is not None:
                if name == 'correction.end':
                    i = self.corrected.get()
                    if i is not None:
                        self.mark(name, block=i, lane=0)
                        self.corrected.set(None)
                    return
                i = sys._getframe(1).f_locals['i']
                if name == 'correction.use':
                    self.corrected.set(i)
                if name == 'join.end':
                    self.mark(name)
                else:
                    self.mark(name, block=i, lane=i if code is fwd else 0)

        with operands, ExitStack() as stack:
            tool = next((i for i in range(6) if monitor.get_tool(i) is None), None)
            if tool is None:
                raise ValueError('No free Python local monitoring slot for attention landmarks')
            monitor.use_tool_id(tool, PROTOCOL)
            stack.callback(monitor.free_tool_id, tool)
            monitor.register_callback(tool, monitor.events.LINE, boundary)
            stack.callback(monitor.register_callback, tool, monitor.events.LINE, None)
            for code in sites:
                monitor.set_local_events(tool, code, monitor.events.LINE)
                stack.callback(monitor.set_local_events, tool, code, 0)
            for obj, attr, fn in ((cp, 'begin', lambda group: self.begin(begin, group)), (cp, 'end', lambda: self.end(end)),
                    (capture, 'operation', lambda *a, **kw: self.operation(operation, *a, **kw)),
                    (cp, 'exchange', qualified), (te, 'flash_attn_p2p_communicate', post),
                    (dist, 'batch_isend_irecv', transport),
                    (cuda.Stream, 'record_event', record_ready), (cuda.Stream, 'wait_event', wait),
                    (runtime.CopyCompletion, 'wait', work_wait)):
                stack.enter_context(patch.object(obj, attr, fn))
            stack.enter_context(forward_sites(cuda, fwd, lambda: self.inv.get() is not None, lane, joined))
            for phase in ('forward', 'backward'):
                stack.enter_context(patch.object(function, phase, self.invocation(getattr(function, phase), phase)))
            yield

    def write(self, path):
        from report_attention_landmarks import conserve
        for step in self.steps:
            sample = self.capture.samples[step['step']]
            commands = [c for c in sample['commands'] if c['name'] in ('forward_step', 'backward_step')]
            for parent, cmd in zip(step['parents'], commands, strict=True):
                if cmd['name'] != parent['phase'] + '_step':
                    raise ValueError('Attention parent order differs from CMD report')
                try:
                    totals = conserve(parent, self.cp.spec, self.cp.rank, step['step'], cmd['duration_ms'])
                    parent['wait_exposure'] = totals['waits']
                    parent['local_joins'] = totals['local_joins']
                except ValueError as error:
                    # A nonserial observation is still timing evidence. Preserve the raw clocks;
                    # the serial reader must independently refuse to quote local increments.
                    parent['serial_path_refusal'] = str(error)
        payload = json.dumps(dict(identity=self.identity, host_clock='perf_counter_ns since run origin',
            device_clock='CUDA event milliseconds: region origin from run origin plus offset from region origin',
            steps=self.steps), allow_nan=False).encode()
        with path.open('xb') as stream:
            stream.write(payload)
        return sha256(payload).hexdigest()
