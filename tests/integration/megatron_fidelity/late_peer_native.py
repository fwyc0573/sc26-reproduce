"""Passive forward scopes on real TE/c10d. Only the designated peer can wait at the gate."""
from collections import Counter
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, wraps
from hashlib import sha256
from importlib.metadata import version
import math
import mmap
import os
from pathlib import Path
import sys
from threading import Condition, Thread
import time
from unittest.mock import patch

from late_peer_plan import CALIBRATION_PURPOSE, ENV, NCCL_TRANSPORT_ENV, communicator_blocking, digest, protocol, rank_trials, require, seal, verify_design

TE_SOURCE = '4e2b1d2fa2786d6527a0d1aeeec922fd5731b4c29d63e944fdb81d4513c421c5'


def pinned_attention(te):
    if sha256(Path(te.__file__).read_bytes()).hexdigest() != TE_SOURCE:
        raise ValueError('Unregistered Transformer Engine attention landmark sites')
    return te.AttnFuncWithCPAndKVP2P


@contextmanager
def forward_sites(cuda, fwd, active, scope, joined):
    """Bracket TE's own stream contexts and its closing wait_stream inside the forward code object."""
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


def signal_post(trial, rank, flags, spec, region, *, sleep=time.sleep, clock=time.monotonic_ns):
    if trial['condition'] == 'undisturbed':
        return
    slot = trial['slot']
    with region('signal'):
        if rank == trial['receiver']:
            flags[slot] = 1
            return
        require(rank == trial['peer'], 'signal from wrong peer')
        seen = flags[slot]
    if trial['condition'] == 'late-peer':
        with region('await_signal'):
            deadline = clock() + spec['signal_timeout_ns']
            while not seen:
                require(clock() < deadline, 'receiver did not signal before deadline')
                sleep(0)
                seen = flags[slot]
        with region('delay'):
            sleep(spec['delay_ns'] / 1e9)


def regime(torch, group, spec):
    dist = torch.distributed
    backend = group._get_backend(torch.device('cuda'))
    require(isinstance(backend, dist.ProcessGroupNCCL), 'native CP group must use NCCL')
    env = {k: os.getenv(k) for k in ENV}
    require(env == spec['environment'], 'worker connection/blocking settings differ from plan')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    te_version = version('transformer-engine')
    require(spec['device'] in props.name and spec['te_version'] == te_version, 'worker device/TE differs from plan')
    libs = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libnccl.so' in line}
    require(len(libs) == 1, 'cannot identify loaded NCCL library')
    lib, = libs
    transport = {k:os.getenv(k) for k in NCCL_TRANSPORT_ENV}
    return dict(cpu=cpu_settings(torch),transport=transport,environment=env, blocking_wait=(env[ENV[1]] or env[ENV[2]] or '0') == '1',
                wait_timeout='kNoTimeout', group_timeout_s=backend.options._timeout.total_seconds(),
                high_priority=backend.options.is_high_priority_stream, nccl_options_blocking=communicator_blocking(backend.options.config.blocking, transport),
                nccl_build=list(backend.get_build_nccl_version()), nccl_runtime=list(backend.get_runtime_nccl_version()),
                nccl_library=lib, nccl_sha256=digest(lib), cuda=torch.version.cuda, torch=str(torch.__version__),
                torch_commit=torch.version.git_version, te=te_version, device=props.name, uuid=str(props.uuid),
                capability=[props.major, props.minor], pid=os.getpid(), group=dist.get_process_group_ranks(group))


def cpu_settings(torch):
    return dict(omp=os.getenv('OMP_NUM_THREADS'), mkl=os.getenv('MKL_NUM_THREADS'),
                torch=torch.get_num_threads(), affinity_count=len(os.sched_getaffinity(0)))


@cache
def _loaded_cudart():
    # Use the runtime that Torch actually loaded (the wheel's library need not be on LD_LIBRARY_PATH).
    import ctypes
    paths = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
             if '/libcudart.so.' in line}
    require(len(paths) == 1, 'cannot identify the loaded CUDA runtime for calibration')
    lib = ctypes.CDLL(paths.pop())
    lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    return lib


@contextmanager
def calibration_stream(cuda, device):
    """Own a nonblocking stream outside the PyTorch pool, including on exceptional exits."""
    import ctypes
    with cuda.device(device):
        lib = _loaded_cudart()
        ptr = ctypes.c_void_p()
        rc = lib.cudaStreamCreateWithFlags(ctypes.byref(ptr), 1)  # cudaStreamNonBlocking
        require(rc == 0 and ptr.value, f'calibration stream creation failed: {rc}')
    try:
        yield cuda.ExternalStream(ptr.value, device=device)
    finally:
        with cuda.device(device):
            rc = lib.cudaStreamDestroy(ptr)
            require(rc == 0, f'calibration stream destruction failed: {rc}')


def raw_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def clock_marker(cuda, stream):
    # The caller owns this stream. No dependency on the model's three streams.
    lo = raw_ns()
    cuda._sleep(1)
    stream.synchronize()
    return [lo, raw_ns()]


def clock_stamp(nvtx, label, read_clock):
    # Keep formatting, context management and evidence writes outside the RAW bracket.
    if hasattr(nvtx, 'range_push') and hasattr(nvtx, 'range_pop'):
        pop = nvtx.range_pop
        nvtx.range_push(label)
        try:
            stamp = read_clock()
        finally:
            pop()
    else:
        with nvtx.range(label):
            stamp = read_clock()
    return stamp


@dataclass
class _ProbeSeries:
    block: dict
    index: int = 0
    finish: tuple | None = None  # (completion query or None, monotonic deadline)


class CalibrationSampler:
    """One marker issuer per rank; a new forward may start while an earlier tail is pending."""
    def __init__(self, plan, rank, cuda, evidence, stream):
        self.plan, self.rank, self.cuda, self.stream = plan, rank, cuda, stream
        self.device = cuda.current_device()
        self.blocks = evidence.setdefault('calibration', {})
        evidence['raw_resolution_ns'] = max(1, math.ceil(time.clock_getres(time.CLOCK_MONOTONIC_RAW)*1e9))
        self.changed = Condition()
        self.slots = {}
        self.closing = False
        self.error = None
        self.worker = Thread(target=self.collect, name='late-peer-clock')

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, typ, exc, tb):
        with self.changed:
            self.closing = True
            self.changed.notify_all()
        self.worker.join()
        if self.error is not None and exc is None:
            raise self.error

    def start(self, slot):
        with self.changed:
            require(str(slot) not in self.blocks, 'duplicate calibration slot')
            self.blocks[str(slot)] = block = {}
            self.slots[slot] = series = _ProbeSeries(block)
            self.changed.notify_all()
            self.changed.wait_for(lambda: series.index or self.error is not None)
            if self.error is not None:
                raise self.error

    def finish(self, slot, *, done=None, timeout_s=30.0):
        # The receiver only hands off a query. All polling and marker fences run on the sampler.
        with self.changed:
            self.slots[slot].finish = (done, time.monotonic() + timeout_s)
            self.changed.notify_all()

    def sample(self, slot, series, kind):
        name = f'{kind}{series.index}'
        label = f'{self.plan["purpose"]}|event=calibration|run={self.plan["run"]}|rank={self.rank}|slot={slot}|name={name}'
        if kind == 'anchor':
            series.block[name] = clock_stamp(self.cuda.nvtx, label, raw_ns)
        else:
            with self.cuda.nvtx.range(label):
                series.block[name] = clock_marker(self.cuda, self.stream)

    def collect(self):
        try:
            with self.cuda.device(self.device), self.cuda.stream(self.stream):
                while True:
                    with self.changed:
                        self.changed.wait_for(lambda: self.slots or self.closing)
                        if not self.slots:
                            return
                        shutting_down = self.closing
                        pending = [(slot, series, series.finish) for slot, series in self.slots.items()]
                    for slot, series, finish in pending:
                        # Completion must precede the final probes, even at sampler teardown.
                        closing = shutting_down and finish is None
                        if finish is not None:
                            done, deadline = finish
                            closing = done is None or done()
                            if not closing and time.monotonic() >= deadline:
                                raise TimeoutError(f'calibration slot {slot}: CUDA join did not finish')
                        for kind in ('anchor', 'train', 'held'):
                            self.sample(slot, series, kind)
                        with self.changed:
                            series.index += 1
                            self.changed.notify_all()
                        if closing:
                            self.sample(slot, series, 'train')
                            self.sample(slot, series, 'anchor')
                            with self.changed:
                                del self.slots[slot]
                    # Spacing is a collection target. The reader uses the observed SQL gaps.
                    with self.changed:
                        if self.slots:
                            self.changed.wait(0.00015)
        except BaseException as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()


@contextmanager
def local_calibration(plan, rank, slot, cuda, evidence, *, owned_stream=None):
    owner = calibration_stream(cuda, cuda.current_device()) if owned_stream is None else nullcontext(owned_stream)
    with owner as stream, CalibrationSampler(plan, rank, cuda, evidence, stream) as sampler:
        sampler.start(slot)
        try:
            yield
        finally:
            sampler.finish(slot)


@contextmanager
def observed(plan, rank, capture, torch, flags, evidence, te, model_report=None):
    case = verify_design(plan, allow_calibration=plan.get('purpose') == CALIBRATION_PURPOSE)
    wire = protocol(case)
    trials = {(t['step'], t['mb'], t['inv']): t for t in rank_trials(plan, rank)}
    require(capture.timing_mode == 'nvtx' and capture.cp_operands is None, 'needs NVTX only and native Work')
    fn = pinned_attention(te)
    cuda, dist = torch.cuda, torch.distributed
    active = ContextVar('late_peer_invocation', default=None)
    original, exchange = fn.forward, te.flash_attn_p2p_communicate
    group_end, drain, join = dist.ProcessGroup._end_coalescing, dist.Work.wait, cuda.Stream.wait_stream
    counts = Counter()
    seen = set()
    fingerprint = None
    sampler = None
    read_clock = raw_ns if plan.get('rule') else time.monotonic_ns
    clock_label = plan['purpose'] + '|event=clock'

    def region(event, **fields):
        label = '|'.join([plan['purpose'], 'event='+event, *(f'{k}={v}' for k,v in fields.items())])
        return cuda.nvtx.range(label)

    @wraps(original)
    def forward(*args, **kwargs):
        cmd = capture.active_command
        if not capture.current or not cmd or cmd.name_cmd != 'forward_step':
            return original(*args, **kwargs)
        step, mb = capture.current['ordinal'], capture.current['forward_count'] - 1
        inv = counts[step, mb]
        counts[step, mb] += 1
        trial = trials.get((step,mb,inv))
        if trial is None:
            return original(*args, **kwargs)
        require(fingerprint is not None and trial['slot'] not in seen, 'missing warmed regime or duplicate invocation')
        seen.add(trial['slot'])
        current = dict(trial=trial)
        token = active.set(current)
        slot = trial['slot']
        try:
            if sampler is not None:
                sampler.start(slot)
            done = None
            try:
                with region('invocation', run=plan['run'], rank=rank, trial=seal(trial), slot=slot,
                            settings=fingerprint, uid=cmd.cmd_uid, sample=step):
                    evidence['clock'][str(slot)] = clock_stamp(cuda.nvtx, clock_label, read_clock)
                    result = original(*args, **kwargs)
                if sampler is not None and current.get('join_stream') is not None and hasattr(cuda, 'Event'):
                    try:
                        event = cuda.Event()
                        event.record(current['join_stream'])
                        done = event.query
                    except Exception:
                        pass  # Without an event the reader still requires actual marker coverage.
                return result
            finally:
                if sampler is not None:
                    sampler.finish(slot, done=done, timeout_s=max(30.0, plan['spec']['signal_timeout_ns'] / 1e9))
        finally:
            active.reset(token)

    @wraps(exchange)
    def post(position, send, dst, recv, src, group, batched):
        nonlocal fingerprint, sampler
        layout = None
        if plan.get('rule') and capture.current is not None and sys._getframe(1).f_code is original.__code__:
            layout, _ = wire.layout_and_round('forward', sys._getframe(1).f_locals)
            wire.check_layout(rank, 'native forward dispatch', layout)
        if fingerprint is None and capture.current is not None:
            evidence['settings'] = regime(torch, group, plan['spec'])
            if plan.get('rule'):
                owned_stream = stack.enter_context(calibration_stream(cuda, cuda.current_device()))
                sampler = stack.enter_context(CalibrationSampler(plan, rank, cuda, evidence, owned_stream))
                from late_peer_plan import check_attention_path, decision_spec_sha256
                evidence['settings'].update(attention_setting=model_report['attention_setting'], dispatch=layout,
                                            spec_sha256=decision_spec_sha256(plan['spec']))
                check_attention_path(case, rank, evidence['settings'])
            fingerprint = seal(evidence['settings'])
        if layout is not None:
            require(layout == evidence['settings']['dispatch'], 'changed native attention dispatch')
        current = active.get()
        if current is None:
            return exchange(position, send, dst, recv, src, group, batched)
        trial = current['trial']
        other = trial['peer'] if rank == trial['receiver'] else trial['receiver']
        members = dist.get_process_group_ranks(group)
        require(batched and sys._getframe(1).f_locals['i'] == trial['block'] and members == trial['members']
                and members[position] == rank and dst == src == other and
                all(t.numel() == wire.elements and str(t.dtype) == 'torch.' + wire.dtype for t in (send,recv)),
                'wrong native batch, round, payload or peer')
        # Patch inside the designated TE call: this preserves CoarseCapture's active primitive wrapper.
        batch = dist.batch_isend_irecv
        def issue(ops):
            require(len(ops) == len(members) and all(op.group is group and op.peer == other for op in ops),
                    'mismatched native batched endpoints')
            signal_post(trial, rank, flags, plan['spec'], region)
            with region('post', block=trial['block'], peer=other):
                works = batch(ops)
            require(len(works) == 1 and current.get('work') is works[0], 'batch did not return its group-end Work')
            return works
        with patch.object(dist, 'batch_isend_irecv', issue):
            return exchange(position, send, dst, recv, src, group, batched)

    def end(group, *args, **kwargs):
        current = active.get()
        if current is None:
            return group_end(group,*args,**kwargs)
        with region('group_end'):
            work = group_end(group,*args,**kwargs)
        require('work' not in current, 'duplicate group end')
        current['work'] = work
        return work

    def wait(work, *args, **kwargs):
        current = active.get()
        if current is None:
            return drain(work,*args,**kwargs)
        require(current.get('work') is work and not args and not kwargs, 'unexpected Work or wait timeout')
        with region('drain', block=current['trial']['block']):
            return drain(work)

    def joined(stream, other):
        active.get()['join_stream'] = stream
        with region('join'):
            return join(stream, other)

    with ExitStack() as stack:
        stack.enter_context(forward_sites(cuda, original.__code__, active.get,
                            lambda i,s: region('lane', sweep=i, slot=s), joined))
        for obj, key, value in ((fn,'forward',staticmethod(forward)), (te,'flash_attn_p2p_communicate',post),
                                (dist.ProcessGroup,'_end_coalescing',end), (dist.Work,'wait',wait)):
            stack.enter_context(patch.object(obj,key,value))
        yield
    require(seen == {t['slot'] for t in trials.values()} and counts == {
        (s,m):wire.invocations for s in range(plan['steps']) for m in range(case.microbatches)},
        'incomplete native forward inventory')


@contextmanager
def installed(plan, rank, capture, torch, evidence, *, model_report=None):
    from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
    evidence.update(run=plan['run'], clock={})
    with Path(os.environ['LATE_PEER_SIGNALS']).open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as flags:
        with ExitStack() as stack:
            stack.enter_context(observed(plan, rank, capture, torch, flags, evidence, te, model_report))
            yield
