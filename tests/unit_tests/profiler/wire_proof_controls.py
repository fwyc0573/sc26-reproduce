"""Replay content-addressed negative controls on a persisted CPU wire proof."""
from hashlib import sha256
from itertools import permutations
import json

import fit_wire_preparation as prep


def verify_controls(case, ready):
    prep.check_wire_proof(case, ready)
    gate = dict(ready['wire_gate'])
    old = prep.result_path(case, gate.pop('result_sha256'))
    sources = {p:v for p,v in ready['source_sha256'].items() if p != str(old)}

    def check(changes, error=None):
        result = gate | changes
        # Include non-finite inputs a foreign JSON writer could have supplied.
        raw = json.dumps(result).encode()
        digest = sha256(raw).hexdigest()
        path = prep.result_path(case, digest)
        path.write_bytes(raw)
        candidate = ready | dict(wire_gate=result | {'result_sha256':digest}, source_sha256=sources | {str(path):digest})
        try:
            prep.check_wire_proof(case, candidate)
        except ValueError as exc:
            if error is None or error not in str(exc):
                raise
        else:
            assert error is None, f'wire proof accepted a fault expecting {error}'

    reasons = gate['refusals']
    assert len(reasons) == 40
    for dest, src in permutations(reasons, 2):
        try:
            check({'refusals': reasons | {dest: reasons[src]}}, 'Incomplete scaled wire refusals')
        except AssertionError as exc:
            raise AssertionError(f'{src} substituted for {dest}') from exc
    error = 'Incomplete scaled wire refusals'
    check({'refusals': reasons | {'loss on non-last stage': 'Invalid returned loss dictionary for last_stage=True'}}, error)
    pair = ('round', 'destination_rank')
    combined = '\n'.join(reasons[key] for key in pair)
    # Even a distinct string in just one slot must not authenticate two faults.
    check({'refusals': reasons | {pair[0]: combined}}, error)
    check({'refusals': reasons | dict.fromkeys(pair, combined)}, error)
    cost = gate['timed_host_cost']
    field = 'in_clock_two_direct_wrappers_median_us'
    for value in (0.001, 0.0, -0.001):
        check({'timed_host_cost': cost | {field: value}})
    error = 'Incomplete scaled wire blocks or timed host costs'
    for value in (float('nan'), float('inf'), -float('inf'), True, None):
        check({'timed_host_cost': cost | {field:value}}, error)
    check({'timed_host_cost': {k:v for k,v in cost.items() if k != field}}, error)
    for field in ('pre_execute_median_us', 'post_execute_median_us', 'exchange_minus_execute_median_us', 'exchanges'):
        check({'timed_host_cost': cost | {field:0}}, error)
