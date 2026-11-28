"""Identity, frozen command and publication paths shared by the pilot submitter, worker and reader."""

from pathlib import Path

import target_dense_timing_matrix as timing
from target_dense_timing_matrix import PILOT_MODES, require
from target_timing_cases import RECORDING_CASES as CASES, get_case

MODES = ('strict', *PILOT_MODES)


def pilot_case(name, recording_marker):
    require(name in CASES, 'Operand pilot requires a registered deterministic PP4 case')
    require(recording_marker is not None, 'Operand measurement requires a recording marker')
    return get_case(name).operand_window(2, recording_marker=recording_marker)


def header(case):
    require(case.recording_marker is not None and case == pilot_case(case.name, case.recording_marker), 'Operand pilot cannot occupy a formal or different window')
    return dict(**case.recording_identity, case=case.name, pilot_steps=2, formal_eligible=False, environment=case.worker_environment)


def representative_ranks(case):
    return range(case.world)  # distinct stage and CP branch for every rank


def local_template(directory):
    return Path('$TMPDIR') / directory.name


def command(case, rank, slot, directory, *, live=None, task=None):
    header(case)
    require(type(rank) is int and rank in range(case.world) and slot in MODES, 'Invalid operand pilot slot')
    actual = PILOT_MODES.get(slot, slot)
    argv = [
        timing.PYTHON,
        '-B',
        '-u',
        str(Path(__file__).with_name('target_dense_fake_work.py')),
        '--operand-pilot',
        '--recording-marker',
        case.recording_marker,
        '--pilot-steps',
        '2',
        '--case',
        case.name,
        '--rank',
        str(rank),
        '--target-source',
        str(timing.TARGET),
        '--native-directory',
        str(case.native_directory()),
        '--qualification-report',
        str(case.evidence(task or timing.TASK)['qualification']),
        '--output-directory',
        str(directory / 'samples'),
    ]
    if slot != 'strict':
        argv += ['--timing-mode', actual, '--warmup-steps', '1']
    if actual in ('nvtx', 'on_nvtx'):
        argv = [
            'nsys',
            'profile',
            '--trace=cuda,nvtx',
            '--sample=none',
            '--cpuctxsw=none',
            '--output=' + str((live or local_template(directory)) / 'capture'),
            *argv,
        ]
    return argv


def artifact_paths(rank, slot, directory, *, live=None):
    samples = directory / 'samples'
    paths = dict(business=samples / 'business.json', log=(live or directory) / 'child.log')
    if slot == 'strict':
        paths['audit'] = samples / f'audit/rank{rank}.json'
    else:
        paths['trace'] = samples / f'rank{rank}.txt'
    if PILOT_MODES.get(slot) in ('nvtx', 'on_nvtx'):
        paths['profile'] = (live or directory) / 'capture.nsys-rep'
    return paths
