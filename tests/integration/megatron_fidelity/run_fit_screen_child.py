"""One cold native or singleton strict measurement under an existing GPU lifecycle owner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import UUID

from fit_screen_memory import require_window
from probe_target_model_constructors import expected_control, fit_argument_readback
from submit_target_native_timing import native_command
import target_dense_timing_matrix as timing
from target_timing_cases import FIT_REPETITIONS, fit_case, training_arguments


def selected(case):
    return (case.stage_ranks(0)[0], case.stage_ranks(case.pp - 1)[-1])


def slots(case):
    for mode in ('off', 'nvtx', 'strict'):
        for repetition in range(FIT_REPETITIONS):
            for rank in selected(case) if mode == 'strict' else (None,):
                yield mode, repetition, rank


def child(case, mode, repetition, rank):
    require_window(case)
    timing.require((mode, repetition, rank) in slots(case), 'Unregistered memory screen child')
    tag = f'{case.native_marker}_fit_{mode}_rep{repetition}' + ('' if rank is None else f'_rank{rank}')
    cloud = timing.CLOUD / f'{case.prefix}_{tag}'
    pilot = ['--case', case.name, '--pilot-steps', str(case.steps)]
    if mode == 'strict':
        samples = cloud / 'samples'
        command = [timing.PYTHON, '-B', str(Path(__file__).with_name('target_dense_fake_work.py')),
                   '--rank', str(rank), *pilot, '--fit-memory', '--target-source', str(timing.TARGET),
                   '--native-directory', str(case.native_directory()), '--qualification-report',
                   str(case.evidence()['qualification']), '--output-directory', str(samples)]
        profile = None
    else:
        row = native_command(case, training_arguments(case, None), cloud, mode, repetition,
                             entry=Path(__file__).with_name('capture_fit_native.py'), extra=pilot, warmup=case.steps - 1)
        samples, command, profile = Path(row['directory']), row['command'], row['profile']
    return dict(case=case.name, pilot_steps=case.pilot_steps, mode=mode, repetition=repetition, rank=rank,
                tag=tag, cloud_directory=str(cloud), directory=str(samples), command=command, profile=profile)


def check_device(case, rank, memory, devices):
    timing.require(memory.get('case') == case.name and memory.get('rank') == rank
                   and memory.get('pilot_steps') == case.pilot_steps, 'Foreign rank or pilot observation')
    uuid = 'GPU-' + str(UUID(memory['device_uuid'].removeprefix('GPU-')))
    timing.require(uuid in devices and 'H800' in memory['device_name'], 'Memory observed on a foreign device')
    timing.require(memory['configuration'] == expected_control(case), 'Runtime configuration differs from pilot')
    fit_argument_readback(case, SimpleNamespace(**{k[2:].replace('-', '_'): v for k, v in memory['arguments'].items()}))


def validate_child(case, row, code, devices):
    """Interpret only outputs of this cold child in its exclusive directory."""
    directory = Path(row['directory'])
    ranks = [row['rank']] if row['mode'] == 'strict' else range(case.world)
    result = dict(returncode=code, observations=[], sources={})

    def read(path):
        result['sources'][str(path)] = timing.sha256(path)
        return json.loads(path.read_bytes())

    if code:
        for rank in ranks:
            path = directory / f'fit-oom-rank{rank}.json'
            if path.is_file():
                observation = read(path)
                check_device(case, rank, observation, devices)
                timing.require((observation.get('boundary') == 'setup' and observation['ordinal'] is None
                                or observation.get('boundary') == 'train_step' and observation['ordinal'] in range(case.steps))
                               and 'cuda out of memory' in observation['cuda_oom'].lower(), 'Invalid CUDA OOM witness')
                result['observations'].append(observation)
        return dict(result, verdict='nonfit' if result['observations'] else 'unverified',
                    reason='Witnessed CUDA OOM in training' if result['observations'] else 'Workload failed without a CUDA OOM witness')

    if row['profile']:
        profile = Path(row['profile'])
        timing.require(profile.is_file() and profile.stat().st_size > 0, 'Missing Nsight CUDA/NVTX profile')
        result['sources'][str(profile)] = timing.sha256(profile)
    uuids = set()
    native_ranks = []
    for rank in ranks:
        strict = row['mode'] == 'strict'
        artifact = read(directory / ('business.json' if strict else f'rank{rank}.json'))
        timing.require(artifact.get('execution_completed') and artifact.get('pilot_steps') == case.steps
                       and artifact.get('case') == case.name and artifact.get('rank') == rank, 'Incomplete or foreign pilot child')
        if strict:
            timing.require(artifact['passed'] and artifact['case'] == case.name and artifact['comparison']['exact']
                           and artifact['recorded_state_steps'] == case.steps
                           and artifact['qualification_sha256'] == timing.sha256(case.evidence()['qualification']),
                           'Strict child did not complete exact replay of the qualified pilot')
            steps = read(directory / 'audit' / f'rank{rank}.json')['steps']
        else:
            timing.require(artifact['timing_mode'] == row['mode'] and artifact['arguments'] == training_arguments(case, None)
                           and artifact['warmup_steps'] == case.steps - 1
                           and artifact['backward_deterministic_steps'] == case.steps
                           and artifact['timing_deterministic_backward'] is case.deterministic_backward,
                           'Native mode, arguments or window differ')
            native_ranks.append(artifact)
        if strict:
            timing.require(len(steps) == case.steps and all(s['forward_count'] == s['backward_count'] == case.microbatches
                       and s['optimizer_count'] == 1 and s['optimizer']['update_successful'] and s['optimizer']['grad_norm_finite']
                       for s in steps), 'Incomplete optimizer iterations')
        if rank not in selected(case):
            continue
        m = artifact['fit_memory']
        check_device(case, rank, m, devices)
        timing.require(not m['errors'], f"Rank {rank} observer failed: {m['errors']}")
        timing.require(m['completed_steps'] == case.steps and m['ordinal'] == case.steps - 1
                       and m['board_samples'] > 0 and m['start_ns'] <= m['first_sample_ns'] <= m['last_sample_ns'] <= m['end_ns']
                       and m['device_uuid'] not in uuids, 'Missing second-iteration sample or duplicate device')
        uuids.add(m['device_uuid'])
        timing.require(all(type(m[key]) is int and m[key] > 0 for key in
                           ('allocated_peak_bytes', 'reserved_peak_bytes', 'board_peak_bytes', 'capacity_bytes'))
                       and m['allocated_peak_bytes'] <= m['reserved_peak_bytes'], 'Invalid memory counters')
        result['observations'].append(m)
    if native_ranks:
        from run_old_dense_native_controls import summarize_ranks
        summarize_ranks(native_ranks, case.steps - 1, 1, case.world, case.microbatches)
    fits = all(max(m['board_peak_bytes'], m['reserved_peak_bytes']) <= m['capacity_bytes'] for m in result['observations'])
    return dict(result, verdict='fit' if fits else 'nonfit')


def observe_child(case, row, code, devices):
    try:
        return validate_child(case, row, code, devices)
    except Exception as error:
        return dict(verdict='unverified', returncode=code, reason=f'{type(error).__name__}: {error}')


def isolated_verdict(command, timeout, code):
    # Only the validator has a deadline. A hang, signal, bad result or nonzero exit
    # can invalidate evidence but cannot stop this or a subsequent training child.
    try:
        out = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True, timeout=timeout)
        result = json.loads(out.stdout)
        timing.require(result['verdict'] in ('fit', 'nonfit', 'unverified') and result['returncode'] == code,
                       'Invalid validator output')
        if result['verdict'] != 'unverified':
            timing.require(bool(result.get('observations')) and bool(result.get('sources')) and
                           (result['verdict'] != 'fit' or code == 0), 'Validator verdict lacks workload evidence')
        # A malformed validator cannot replace identity/owner fields or abort collection.
        return {k: result[k] for k in ('verdict', 'returncode', 'reason', 'sources', 'observations') if k in result}
    except Exception as error:
        return dict(verdict='unverified', returncode=code, reason=f'{type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--validate-returncode', type=int)
    parser.add_argument('--devices', nargs='+')
    options = parser.parse_args()
    plan = json.loads(options.plan.read_bytes())
    if options.validate_returncode is not None:
        base, _ = fit_case(plan['case'])
        case = base.operand_window(plan['pilot_steps'])
        print(json.dumps(observe_child(case, plan['child'], options.validate_returncode, set(options.devices))))
        return
    owner = json.loads(Path(plan['receipt_path']).read_bytes())
    timing.require(timing.sha256(options.plan) == owner['matrix_sha256'] and all(timing.verify_hashes(plan['source_sha256']).values()),
                   'Fit plan or sources changed')
    base, _ = fit_case(plan['case'])
    case = base.operand_window(plan['pilot_steps'])
    row = child(case, plan['mode'], plan['repetition'], plan['rank'])
    timing.require(row == plan['child'], 'Fit child command or identity changed')
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).splitlines()
    timing.require(len(devices) == (1 if row['mode'] == 'strict' else case.world) and all('H800' in d for d in devices),
                   'Incorrect memory screen H800 allocation')
    node = os.environ.get('KUBEBRAIN_NODE_NAME')
    timing.require(node and node not in owner['excluded_nodes'], 'Fit worker node missing/excluded')
    cloud = Path(row['cloud_directory'])
    cloud.relative_to(timing.CLOUD)
    cloud.mkdir(parents=True, exist_ok=False)
    with (cloud / 'child.log').open('x') as log:
        code = subprocess.run(row['command'], cwd=timing.TARGET, stdout=log, stderr=subprocess.STDOUT).returncode
    verdict = isolated_verdict([timing.PYTHON, '-B', __file__, '--plan', str(options.plan),
                              '--validate-returncode', str(code), '--devices',
                              *(d.split(',')[-1].strip() for d in devices)], plan['validator_seconds'], code)
    report = dict(**row, **verdict, node=node, devices=devices, log=str(log.name),
                  plan_sha256=owner['matrix_sha256'], execution_completed=code == 0)
    timing.write_json(cloud / 'measurement.json', report, exclusive=True)
    timing.write_json(plan['local_report'], report, exclusive=True)
    # This is a measurement worker. Only the explicit child verdict (including its returncode)
    # can establish a fit. A failed observer does not terminate the next independent worker.


if __name__ == '__main__':
    main()
