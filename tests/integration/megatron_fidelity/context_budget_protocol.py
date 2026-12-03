"""Step windows and acceptance scale for a qualified attention diagnostic."""
from functools import cache
import json
import math

from target_dense_timing_matrix import DEFAULT_MATRIX


@cache
def timing_protocol():
    # The released Dense timing matrix is available before there is a CP timing submission.
    protocol = json.loads(DEFAULT_MATRIX.read_bytes()).get('protocol', {})
    for key, minimum in [('warmup_steps', 0), ('measured_steps', 1)]:
        if type(protocol.get(key)) is not int or protocol[key] < minimum:
            raise ValueError(f'{DEFAULT_MATRIX}: missing or invalid protocol.{key}')
    limit = protocol.get('compute_error_limit')
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or not 0 < limit < 1:
        raise ValueError(f'{DEFAULT_MATRIX}: missing or invalid protocol.compute_error_limit')
    return protocol


def measured_window(case):
    steps = getattr(case, 'steps', None)
    if type(steps) is not int or steps <= 0:
        raise ValueError(f'{case.name}: missing or invalid case.steps')
    if case.pilot_steps is not None:
        if steps != case.pilot_steps:
            raise ValueError(f'{case.name}: pilot_steps disagrees with case.steps')
        return range(steps - 1, steps)  # The short diagnostic observes the final pilot step.
    protocol = timing_protocol()
    warmup, measured = protocol['warmup_steps'], protocol['measured_steps']
    if warmup + measured != steps:
        raise ValueError(f'{case.name}: case.steps={steps} differs from protocol window {warmup}+{measured}')
    return range(warmup, steps)


def budget_windows(case):
    if case.pilot_steps is not None:
        raise ValueError(f'{case.name}: pilot diagnostics are report-only')
    window = measured_window(case)
    half = len(window) // 2
    if not half:
        raise ValueError(f'{case.name}: measured window needs both training and held-out steps')
    return window[:half], window[half:]


def validate_replay_mode(case, mode, warmup, diagnostic, attention=None, *, operand_pilot=False, screen_plan=None):
    if operand_pilot and screen_plan is not None:
        raise ValueError('Operand pilot and clean screen are separate replay purposes')
    if operand_pilot:
        from operand_pilot_protocol import pilot_case
        from target_dense_timing_matrix import MODES
        if (case.recording_marker is None or pilot_case(case.name, case.recording_marker) != case or diagnostic or attention is not None or
                not ((mode is None and warmup is None) or (mode in MODES and warmup == 1))):
            raise ValueError('Operand probe requires a deterministic two-step pilot and one timed warmup')
    elif screen_plan is not None:
        from regime_acquisition import declaration, ref
        plan = declaration(ref(screen_plan), case)
        if diagnostic or attention is not None or mode != 'nvtx' or warmup != plan['warmup_steps']:
            raise ValueError('Clean replay requires its predeclared NVTX window')
    elif attention is not None:
        from attention_elapsed_plan import PURPOSES, observer_rules
        registration = observer_rules(case)
        if (diagnostic or case.context_operands != registration['strategy']
                or mode != 'on' or attention not in PURPOSES or case.pilot_steps not in (None, registration['pilot_steps'])):
            raise ValueError('Attention observer requires the registered qualified CP on replay window')
        if warmup != measured_window(case).start:
            raise ValueError(f'{case.name}: attention replay requires --warmup-steps {measured_window(case).start}')
    elif diagnostic:
        if not case.context_operands or mode != 'nvtx':
            raise ValueError('Budget diagnostic requires the separate qualified CP nvtx replay')
        expected = measured_window(case).start
        if warmup != expected:
            raise ValueError(f'{case.name}: diagnostic requires --warmup-steps {expected}')
    elif case.pilot_steps is not None and mode is not None:
        raise ValueError('A pilot is for strict replay only unless a separate report-only attention replay is requested')
