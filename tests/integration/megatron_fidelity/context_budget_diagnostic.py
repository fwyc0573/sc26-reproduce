"""Launch-thread landmarks for the separately requested, operand-qualified CP diagnostic."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch


PROTOCOL = 'cp-launch-budget-v1'


def label(event, **fields):
    return '|'.join([PROTOCOL, 'event=' + event, *(f'{k}={v}' for k, v in fields.items())])


@contextmanager
def causal_pair(te, cp, capture, cuda, completion_type, run):
    """Only installed for the diagnostic process. No hooks in the normal Work/timing path."""
    active = ContextVar('cp_diagnostic_invocation', default=None)
    function = te.AttnFuncWithCPAndKVP2P
    forward_code = function.forward.__code__
    region = lambda event, **fields: cuda.nvtx.range(label(event, **fields))

    def invocation(fn, phase):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not cp.active or cp.ordinal < capture.warmup_steps:
                return fn(*args, **kwargs)
            cmd = capture.active_command
            if cmd is None or cmd.name_cmd != phase + '_step' or cp.parent.phase != phase:
                raise ValueError(f'CP {phase} invocation without its active command')
            identity = dict(run=run, rank=cp.rank, step=cp.ordinal, phase=phase, mb=cp.microbatch,
                            inv=cp.parent.next_index, uid=cmd.cmd_uid)
            token = active.set(identity)
            try:
                with region('invocation', **identity):
                    return fn(*args, **kwargs)
            finally:
                active.reset(token)
        return staticmethod(wrapped)

    original_stream, original_post, original_wait = cuda.stream, te.flash_attn_p2p_communicate, completion_type.wait

    def stream(which):
        # TE:1927,2147. Only these direct contexts select the two forward lanes.
        ctx = original_stream(which)
        frame = sys._getframe(1)
        if not active.get() or frame.f_code is not forward_code:
            return ctx
        values = frame.f_locals
        slot = values['flash_attn_streams'].index(which)
        sweep = values['i']
        @contextmanager
        def lane():
            with ctx, region('lane', sweep=sweep, slot=slot):
                yield
        return lane()

    @wraps(original_post)
    def post(*args, **kwargs):
        identity = active.get()
        if identity is None:
            return original_post(*args, **kwargs)
        block = sys._getframe(1).f_locals['i']
        with region('post', block=block):
            works = original_post(*args, **kwargs)
        ep = works[0].completion.exchange
        if (ep['step'], ep['pass'], ep['microbatch'], ep['invocation'], ep['round']) != (
                identity['step'], identity['phase'], identity['mb'], identity['inv'], block):
            raise ValueError(f'Diagnostic invocation differs from qualified post: {ep}')
        return works

    def wait(completion, work, args, kwargs):
        if active.get() is None or getattr(completion, 'diagnostic_drained', False):
            return original_wait(completion, work, args, kwargs)
        # All Works of the batch share this object. Preserve every underlying wait.
        with region('drain', block=completion.exchange['round']):
            result = original_wait(completion, work, args, kwargs)
        completion.diagnostic_drained = True
        return result

    with ExitStack() as stack:
        for phase in ('forward', 'backward'):
            stack.enter_context(patch.object(function, phase, invocation(getattr(function, phase), phase)))
        stack.enter_context(patch.object(te, 'flash_attn_p2p_communicate', post))
        stack.enter_context(patch.object(cuda, 'stream', stream))
        stack.enter_context(patch.object(completion_type, 'wait', wait))
        yield


def installed(case, cp, capture, run):
    from context_budget import STRATEGIES
    import torch
    from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as te
    from context_operand_runtime import CopyCompletion
    if capture.timing_mode != 'nvtx' or cp.mode != 'timed' or cp.manifest is None:
        raise ValueError('Diagnostic needs NVTX-only replay with qualified operands')
    return STRATEGIES[case.context_operands].capture(te, cp, capture, torch.cuda, CopyCompletion, run)


def budget_source_paths(case, target, packages):
    from context_operands import source_paths
    from target_dense_timing_matrix import DEFAULT_MATRIX
    h = Path(__file__).resolve().parent
    reported = {Path(__file__), DEFAULT_MATRIX, h / 'context_budget_protocol.py', h / 'target_dense_timing_matrix.py', h / 'context_budget_analysis.py',
        h / 'analyze_nsys_launches.py', h / 'context_budget.py', h.parents[1] / 'performance/analyze_nsys_cmd_kernel_breakdown.py',
        h / 'simulate_trace_step.py', h / 'analyze_target_dense_q6.py', h / 'context_exchanges.py',
        *(h.parents[2] / 'megatron-sim-engine/src/core' / name for name in
          ('context_attention.py', 'context_trace.py', 'simu_engine.py'))}
    # These place the invocation, command/step and IO ranges, or issue/complete
    # the ordered operand copy. Rank captures must use the same instrument.
    instrument = {Path(__file__), h / 'context_operand_runtime.py', h / 'target_dense_fake_work.py',
                  h / 'target_dense_replay.py', h.parents[2] / 'megatron/profiler/cmd.py',
                  h.parents[2] / 'megatron/profiler/core020_capture.py',
                  h.parents[2] / 'megatron/profiler/cp_primitives.py'}
    return dict.fromkeys(reported, 'reported') | source_paths(case, target, packages) | dict.fromkeys(instrument, 'instrument')


def source_hashes(case, target, packages):
    paths = budget_source_paths(case, target, packages)
    return {str(p): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
