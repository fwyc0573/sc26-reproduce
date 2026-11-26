"""Dispatches in the qualified BF16 TE source; register CALL offsets, not source-line callbacks.

The separate context_budget_analysis ledger owns the device activities. A pybind call can
issue several of them. Its two stream events therefore bound (never identify) execution.
"""

import dis
from pathlib import Path
from hashlib import sha256

from attention_elapsed_plan import require

TE_SOURCE = '4e2b1d2fa2786d6527a0d1aeeec922fd5731b4c29d63e944fdb81d4513c421c5'
FUSED_SOURCE = 'b1433006551b58ee0ab1677209159fcb6573124e8c21ffc3d14be1c44e16aef3'

# role, which dispatch within that role. An interior submission needs only host clocks.
FORWARD = {
    1915: ('setup', 'only'),
    2167: ('correction', 'first'),
    2175: ('correction', 'last'),
    2178: ('correction', 'first'),
    2203: ('correction', 'first'),
    2179: ('correction', 'inside'),
    2222: ('correction', 'inside'),
    2183: ('correction', 'last'),
    2226: ('correction', 'last'),
    2245: ('signal', 'correction'),
    2145: ('wait', 'correction'),
    2247: ('wait', 'join'),
}
BACKWARD = {
    2517: ('setup', 'first'),
    2628: ('setup', 'last'),
    **dict.fromkeys((2902, 2905, 2909, 2912, 2924, 2926), ('partial', 'last')),
    **dict.fromkeys((2908, 2911), ('partial', 'inside')),
    **dict.fromkeys((2996, 3001, 3009, 3014, 3017, 3036), ('correction', 'first')),
    **dict.fromkeys((2997, 2998, 3002, 3003), ('correction', 'inside')),
    **dict.fromkeys((2999, 3004, 3010, 3015, 3018, 3037), ('correction', 'last')),
}


def sites(code, calls, prepare=None):
    """The outermost call on the named statement, and the very next instruction."""
    ops = list(dis.get_instructions(code))
    result = {}
    for line, (role, part) in calls.items():
        hits = [
            j
            for j, op in enumerate(ops)
            if op.opname in ('CALL', 'CALL_FUNCTION_EX') and op.positions.lineno == line
        ]
        require(hits, f'unregistered {code.co_name} call at {line}')
        j = hits[-1]
        for op, edge in ((ops[j], 'issue'), (ops[j + 1], 'return')):
            require(op.offset not in result, f'overlapping {code.co_name} dispatch at {line}')
            result[op.offset] = role, part, edge, line
    for role, line in (prepare or {}).items():
        op = next(x for x in ops if x.starts_line == line)
        require(op.offset not in result, 'preparation overlaps dispatch')
        result[op.offset] = role, 'prepare', 'entry', line
    return result


def registration(te, completion, cp_position):
    cls = te.AttnFuncWithCPAndKVP2P
    for fn, digest in ((cls.forward, TE_SOURCE), (te.fused_attn_fwd, FUSED_SOURCE)):
        require(
            sha256(Path(fn.__code__.co_filename).read_bytes()).hexdigest() == digest,
            'unregistered TE dispatch source',
        )
    bwd = BACKWARD.copy()
    # The pilot launch ledger has the second-half contiguous copy only at the first CP position.
    if cp_position:
        del bwd[2517]
        bwd[2628] = ('setup', 'only')
    code = completion.wait.__code__
    import inspect

    lines, start = inspect.getsourcelines(completion.wait)
    waits = {
        start + i: ('work', 'underlying') if 'work.wait(' in s else ('wait', 'peer')
        for i, s in enumerate(lines)
        if 'work.wait(' in s or 'consumer.wait_event(' in s
    }
    require(len(waits) == 2, 'unregistered operand wait sites')
    return {
        cls.forward.__code__: sites(cls.forward.__code__, FORWARD, {'partial': 1944, 'correction': 2148}),
        cls.backward.__code__: sites(cls.backward.__code__, bwd, {'partial': 2731, 'correction': 2957}),
        te.fused_attn_fwd.__code__: sites(te.fused_attn_fwd.__code__, {367: ('partial', 'only')}),
        te.fused_attn_bwd.__code__: sites(te.fused_attn_bwd.__code__, {618: ('partial', 'first')}),
        code: sites(code, waits),
    }
