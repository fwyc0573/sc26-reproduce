"""Passive forward scopes on real TE/c10d. Only the designated peer can wait at the gate."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import mmap
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from late_peer_plan import ENV, PURPOSE, digest, protocol, rank_trials, require, seal, verify_design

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
    transport = {k:os.getenv(k) for k in ('NCCL_P2P_DISABLE','NCCL_P2P_LEVEL','NCCL_SHM_DISABLE','NCCL_IB_DISABLE',
                 'NCCL_NET','NCCL_PROTO','NCCL_ALGO','NCCL_DEBUG','NCCL_DEBUG_SUBSYS','TORCH_NCCL_HIGH_PRIORITY')}
    return dict(transport=transport,environment=env, blocking_wait=(env[ENV[1]] or env[ENV[2]] or '0') == '1',
                wait_timeout='kNoTimeout', group_timeout_s=backend.options._timeout.total_seconds(),
                high_priority=backend.options.is_high_priority_stream, nccl_options_blocking=backend.options.config.blocking,
                nccl_build=list(backend.get_build_nccl_version()), nccl_runtime=list(backend.get_runtime_nccl_version()),
                nccl_library=lib, nccl_sha256=digest(lib), cuda=torch.version.cuda, torch=str(torch.__version__),
                torch_commit=torch.version.git_version, te=te_version, device=props.name, uuid=str(props.uuid),
                capability=[props.major, props.minor], pid=os.getpid(), group=dist.get_process_group_ranks(group))


@contextmanager
def observed(plan, rank, capture, torch, flags, evidence, te):
    case = verify_design(plan)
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

    def region(event, **fields):
        label = '|'.join([PURPOSE, 'event='+event, *(f'{k}={v}' for k,v in fields.items())])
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
        token = active.set(dict(trial=trial))
        try:
            with region('invocation', run=plan['run'], rank=rank, trial=seal(trial), slot=trial['slot'],
                        settings=fingerprint, uid=cmd.cmd_uid, sample=step):
                with region('clock'):
                    evidence['clock'][str(trial['slot'])] = time.monotonic_ns()
                return original(*args, **kwargs)
        finally:
            active.reset(token)

    @wraps(exchange)
    def post(position, send, dst, recv, src, group, batched):
        nonlocal fingerprint
        if fingerprint is None and capture.current is not None:
            evidence['settings'] = regime(torch, group, plan['spec'])
            fingerprint = seal(evidence['settings'])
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
def installed(plan, rank, capture, torch, evidence):
    from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
    evidence.update(run=plan['run'], clock={})
    with Path(os.environ['LATE_PEER_SIGNALS']).open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as flags:
        with observed(plan, rank, capture, torch, flags, evidence, te):
            yield
