"""Sparse, unprofiled dispatch brackets for the qualified causal pair."""

from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from attention_dispatch_sites import registration, sites
from attention_elapsed_plan import PROTOCOL, RULES, read_plan, require, sparse_boundary
from context_budget_diagnostic import budget_source_paths
from context_operands import seal


def source_policies(case, target, packages):
    h = Path(__file__).parent
    return budget_source_paths(case, target, packages) | dict.fromkeys(
        (
            Path(__file__),
            RULES,
            h / 'context_budget_protocol.py',
            h / 'attention_dispatch_sites.py',
            h / 'attention_elapsed_plan.py',
            h / 'report_attention_landmarks.py',
            h / 'run_attention_landmark_pilot.sh',
            packages / 'transformer_engine/pytorch/cpp_extensions/fused_attn.py',
        ),
        'instrument',
    )


def replay_identity(case, rank, purpose, manifest, qualification, target, torch, plan_path, slot):
    plan, digest = read_plan(plan_path)
    (launch,) = [r for r in plan['launches'] if r['slot'] == slot]
    require(
        (rank, purpose, case.name, case.pilot_steps, qualification, seal(manifest))
        == (
            launch['rank'],
            launch['purpose'],
            plan['case'],
            plan['pilot_steps'],
            plan['qualification_sha256'],
            plan['manifest'],
        ),
        'launch differs from plan',
    )
    paths = source_policies(case, target, Path(torch.__file__).resolve().parents[1])
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True
    )
    return dict(
        protocol=PROTOCOL,
        **launch,
        plan_sha256=digest,
        run=slot,
        case=case.name,
        pilot_steps=case.pilot_steps,
        stage=rank // case.cp,
        cp_position=rank % case.cp,
        report_only=True,
        manifest=seal(manifest),
        qualification_sha256=qualification,
        CUDA_DEVICE_MAX_CONNECTIONS=os.environ['CUDA_DEVICE_MAX_CONNECTIONS'],
        placement=dict(
            host=socket.gethostname(),
            boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            affinity=sorted(os.sched_getaffinity(0)),
            omp=os.getenv('OMP_NUM_THREADS'),
            mkl=os.getenv('MKL_NUM_THREADS'),
        ),
        hardware=dict(name=props.name, uuid=str(props.uuid), capability=[props.major, props.minor]),
        runtime=dict(
            python=sys.version,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            driver=sorted(set(driver.splitlines())),
            transformer_engine=version('transformer-engine'),
        ),
        sources={
            str(p): dict(policy=policy, sha256=sha256(p.read_bytes()).hexdigest()) for p, policy in paths.items()
        },
    )


class AttentionLandmarks:
    host_clock = 'perf_counter_ns'
    device_clock = 'CUDA event ms from enclosing CMD start'
    columns = ('boundary', 'invocation', 'block', 'stream', 'tid', 'host_ns', 'offset_ms', 'site')

    def __init__(self, cp, capture, cuda, identity):
        self.cp, self.capture, self.cuda, self.identity = cp, capture, cuda, identity
        self.purpose, self.position = identity['purpose'], identity['position']
        self.enabled = self.purpose != 'installed'
        self.device = self.purpose in ('selective', 'placement')
        self.pool, self.steps, self.high_water = [], [], []
        self.step = self.parent = self.inv = None
        self.issuer = threading.local()
        self.clock = time.perf_counter_ns

    def tid(self):
        if not hasattr(self.issuer, 'tid'):
            self.issuer.tid = threading.get_native_id()
        return self.issuer.tid

    def event(self, stream):
        if self.used == len(self.pool):
            require(
                self.cp.ordinal < self.capture.warmup_steps, 'device event pool exceeds warmup high-water mark'
            )
            self.pool.append(self.cuda.Event(enable_timing=True))
        event = self.pool[self.used]
        self.used += 1
        event.record(stream)
        return event

    def wants(self, group):
        return self.enabled and (self.position is None or self.position == group or group == 'parent')

    def mark(self, name, stream, block=None, device=True, site=None, event=None):
        if not self.enabled or (
            self.position and not sparse_boundary(self.position, self.phase, self.inv, block, name)
        ):
            return None
        issue = name.endswith(".issue")
        tick = None if issue else self.clock()
        if self.device and device and event is None:
            event = self.event(stream)
        self.parent['rows'].append(
            (
                name,
                self.inv,
                block,
                stream.cuda_stream,
                self.issuer.tid,
                self.clock() if issue else tick,
                event,
                site,
            )
        )
        return event

    def begin(self, fn, group):
        self.used = 0
        self.tid()
        start = self.clock() if self.enabled else None
        self.step = dict(step=self.cp.ordinal, parents=[], outside_io=[])
        fn(group)
        if self.enabled:
            self.step['preload_ns'] = [start, self.clock()]

    def end(self, fn):
        step = self.step
        fn()  # Capture already completed the step on all streams.
        self.high_water.append(self.used)
        if step['step'] >= self.capture.warmup_steps:
            for p in step['parents']:
                epoch = p.pop('epoch')
                if self.device:
                    p['preload_ms'] = (
                        -self.cp.preloaded.elapsed_time(epoch) if self.purpose == 'selective' else None
                    )
                p['command_io'] = [[epoch.elapsed_time(a), epoch.elapsed_time(b)] for a, b in p['command_io']]
                p['rows'] = [
                    (*r[:6], epoch.elapsed_time(r[6]) if r[6] is not None else None, r[7]) for r in p['rows']
                ]
            step['outside_io'] = [
                (tid, stream, start, stop, a.elapsed_time(b) if a is not None else None)
                for tid, stream, start, stop, a, b in step['outside_io']
            ]
            self.steps.append(step)
        self.step = None

    @contextmanager
    def operation(self, original, name, *args, **kwargs):
        with original(name, *args, **kwargs) as cmd:
            if not self.enabled or self.step is None or name not in ('forward_step', 'backward_step'):
                yield cmd
                return
            require(self.parent is None, 'nested attention CMD')
            self.tid()
            stream = self.cuda.current_stream()
            self.phase = name.removesuffix('_step')
            self.command = cmd
            self.parent = dict(
                phase=self.phase, microbatch=self.cp.microbatch, rows=[], exchanges=[], epoch=cmd.start_event
            )
            self.step['parents'].append(self.parent)
            self.mark('parent.entry', stream, device=False, event=cmd.start_event)
            yield cmd
            end = self.clock()
        self.parent['rows'].append(
            ('parent.exit', None, None, stream.cuda_stream, self.issuer.tid, end, cmd.stop_event, None)
        )
        self.parent['command_io'] = cmd._replay_intervals
        self.parent = None

    def replay_io(self, original):
        @contextmanager
        def bracket():
            if self.step is not None and self.parent is None and self.wants('exclusions'):
                cmd = self.capture.cmd_type.get_current_cmd()
                timed = cmd is not None and cmd.start_event is not None
                stream = self.cuda.current_stream()
                tid = self.tid()
                start = self.clock()
                a = None if timed or not self.device else self.event(stream)
                with original():
                    yield
                stop = self.clock()
                if timed:
                    a, b = cmd._replay_intervals[-1]
                else:
                    b = self.event(stream) if self.device else None
                self.step['outside_io'].append((tid, stream.cuda_stream, start, stop, a, b))
                return
            if self.parent is None or not self.wants('exclusions'):
                with original():
                    yield
                return
            self.tid()
            stream = self.cuda.current_stream()
            cmd = self.capture.cmd_type.get_current_cmd()
            measured = cmd is not None and cmd.start_event is not None
            # Reuse CMD's real pair when present. Untimed nested I/O still needs a bracket.
            index = len(self.parent['rows'])
            block = self.block if self.inv is not None else None
            self.mark('io.entry', stream, block, not measured, site=cmd is self.command)
            with original():
                yield
            if measured:
                a, b = cmd._replay_intervals[-1]
                rows = self.parent['rows']
                r = rows[index]
                rows[index] = (*r[:6], a, r[7])
            self.mark(
                'io.exit',
                stream,
                block,
                not measured,
                site=cmd is self.command,
                event=b if measured else None,
            )

        return bracket

    def invocation(self, fn, phase):
        params = list(inspect.signature(fn).parameters)
        slot = params.index('cp_stream') if phase == 'forward' else None

        @wraps(fn)
        def called(*args, **kw):
            if not self.enabled or not self.cp.active:
                return fn(*args, **kw)
            require(
                self.parent is not None and self.phase == self.cp.parent.phase == phase and self.inv is None,
                'unowned TE invocation',
            )
            self.tid()
            base = self.cuda.current_stream()
            self.lanes = (
                (base, kw['cp_stream'] if 'cp_stream' in kw else args[slot]) if slot is not None else (base, base)
            )
            self.inv = self.cp.parent.next_index
            self.block = None
            try:
                self.mark('invocation.entry', base)
                out = fn(*args, **kw)
                self.mark('invocation.exit', base)
                return out
            finally:
                self.inv = None

        return staticmethod(called)

    @staticmethod
    def dispatch_name(role, part, edge):
        if part == 'prepare':
            return role + '.prepare'
        if role in ('setup', 'partial', 'correction'):
            return '.'.join((role, part, edge))
        if role == 'work':
            return 'work.' + edge
        if part in ('preload', 'peer', 'join'):
            return part + '.' + edge
        return 'correction.' + role + '.' + edge

    def dispatch(self, point):
        role, part, edge, line, name = point
        if part == 'prepare':
            # Materializing a TE frame's many locals on each submission is expensive.
            # Read its actual loop index once at preparation, including on autograd.
            i = sys._getframe(2).f_locals['i']
            if role == 'partial':
                self.block = i
            else:
                i -= self.phase == 'forward'
                self.correction = i
            self.mark(name, self.lanes[i], i, False, site=line)
        elif role in ('setup', 'partial', 'correction'):
            i = None if role == 'setup' else self.correction if role == 'correction' else self.block
            self.mark(name, self.lanes[i or 0], i, part != 'inside', site=line)
        elif role == 'work':
            self.mark(name, self.consumer, self.drained, False, site=line)
        elif part == 'preload':
            if edge == 'issue':
                self.producer = sys._getframe(2).f_locals['producer']
            self.mark(name, self.producer, self.block, site=line)
        elif part == 'peer':
            self.mark(name, self.consumer, self.drained, site=line)
        elif part == 'join':
            self.mark(name, self.lanes[0], site=line)
            self.joining = edge == 'issue'
        else:
            self.mark(name, self.lanes[0 if role == 'signal' else 1], site=line)

    def installed(self, operands):
        import torch.distributed as dist
        from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
        import context_operand_runtime as runtime

        cp = self.cp
        rank = self.identity['rank']
        pos = cp.spec.members(rank).index(rank)
        points = registration(te, runtime.CopyCompletion, pos)
        text, start = inspect.getsourcelines(runtime.ordered_copy)
        (line,) = [start + i for i, s in enumerate(text) if 'producer.wait_event(' in s]
        points[runtime.ordered_copy.__code__] = sites(runtime.ordered_copy.__code__, {line: ('wait', 'preload')})
        return self.causal_pair(operands, te, runtime, dist, points)

    @contextmanager
    def causal_pair(self, operands, te, runtime, dist, points):
        cp, cap, cuda = self.cp, self.capture, self.cuda
        cls = te.AttnFuncWithCPAndKVP2P
        monitor = sys.monitoring
        begin, end, operation = cp.begin, cp.end, cap.operation
        original_post, batch, exchange = te.flash_attn_p2p_communicate, dist.batch_isend_irecv, cp.exchange
        drain, record = runtime.CopyCompletion.wait, cuda.Stream.record_event
        self.joining = False

        points = {
            code: {offset: (*site, self.dispatch_name(*site[:3])) for offset, site in calls.items()}
            for code, calls in points.items()
        }

        def instruction(code, offset):
            point = points[code].get(offset)
            if point is None:
                return monitor.DISABLE
            if self.inv is not None:
                self.dispatch(point)

        @wraps(original_post)
        def post(*args, **kw):
            if self.inv is None:
                return original_post(*args, **kw)
            self.block = sys._getframe(1).f_locals['i']
            works = original_post(*args, **kw)
            if self.position is None:
                self.parent['exchanges'].append((self.inv, self.block, works[0].completion.exchange, len(works)))
            return works

        @wraps(batch)
        def transport(*args, **kw):
            if (
                self.inv is None
                or not self.wants('post')
                or (
                    self.position
                    and not sparse_boundary(self.position, self.phase, self.inv, self.block, 'post.issue')
                )
            ):
                return batch(*args, **kw)
            stream = self.lanes[0]
            lane = stream.cuda_stream
            tid = self.issuer.tid
            before = self.event(stream) if self.device else None
            start = self.clock()
            out = batch(*args, **kw)
            stop = self.clock()
            after = self.event(stream) if self.device else None
            self.parent['rows'].append(('post.issue', self.inv, self.block, lane, tid, start, before, None))
            self.parent['rows'].append(
                ('post.return', self.inv, self.block, lane, tid, stop, after, (start, stop))
            )
            return out

        def qualify(execute, endpoints, primitive):
            if self.inv is None or not self.wants('exclusions'):
                return exchange(execute, endpoints, primitive)
            stream = self.lanes[0]
            i = self.block
            self.mark('validation.entry', stream, i)

            def submit():
                self.mark('validation.exit', stream, i)
                out = execute()
                self.mark('restore.entry', stream, i)
                return out

            out = exchange(submit, endpoints, primitive)
            self.mark('restore.exit', stream, i)
            return out

        def wait(completion, work, args, kw):
            if self.inv is None:
                return drain(completion, work, args, kw)
            self.drained = completion.exchange['round']
            self.consumer = self.lanes[self.phase == 'forward']
            self.mark('drain.entry', self.consumer, self.drained)
            out = drain(completion, work, args, kw)
            self.mark('drain.exit', self.consumer, self.drained, False)
            return out

        def preload(stream):
            if self.wants('exclusions'):
                self.step['preload_source'] = (self.issuer.tid, stream.cuda_stream, self.clock())
                if self.device:
                    return self.event(stream)
            return record(stream)

        def ready(stream):
            event = self.mark('copy.ready', stream, self.block) if self.inv is not None else None
            return event if event is not None else record(stream)

        def join_release(stream, event=None):
            if self.joining and event is None and stream == self.lanes[1]:
                mark = self.mark('join.release', stream)
                if mark is not None:
                    return mark
            return record(stream, event)

        with operands, ExitStack() as stack:
            tool = next((i for i in range(6) if monitor.get_tool(i) is None), None)
            require(tool is not None, 'no free local Python monitoring slot')
            monitor.use_tool_id(tool, PROTOCOL)
            stack.callback(monitor.free_tool_id, tool)
            ev = monitor.events.INSTRUCTION
            monitor.register_callback(tool, ev, instruction)
            stack.callback(monitor.register_callback, tool, ev, None)
            for code in points:
                monitor.set_local_events(tool, code, ev)
                stack.callback(monitor.set_local_events, tool, code, 0)
            for obj, attr, fn in (
                (cp, 'begin', lambda group: self.begin(begin, group)),
                (cp, 'end', lambda: self.end(end)),
                (cap, 'operation', lambda *a, **kw: self.operation(operation, *a, **kw)),
                (cp, 'exchange', qualify),
                (te, 'flash_attn_p2p_communicate', post),
                (dist, 'batch_isend_irecv', transport),
                (runtime.CopyCompletion, 'wait', wait),
                (cuda.Stream, 'record_event', join_release),
                (cp, 'copy_release', ready),
                (cp, 'preload_release', preload),
            ):
                stack.enter_context(patch.object(obj, attr, fn))
            for phase in ('forward', 'backward'):
                stack.enter_context(patch.object(cls, phase, self.invocation(getattr(cls, phase), phase)))
            yield

    def write(self, path):
        payload = json.dumps(
            dict(
                identity=self.identity,
                columns=self.columns,
                host_clock=self.host_clock,
                device_clock=self.device_clock,
                pool_high_water=self.high_water,
                steps=self.steps,
            ),
            allow_nan=False,
        ).encode()
        with path.open('xb') as f:
            f.write(payload)
        return sha256(payload).hexdigest()
