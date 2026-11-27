"""One cold native or singleton strict measurement under an existing GPU lifecycle owner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import UUID

from fit_screen_memory import require_window
from memory_pilot import MODE, header, require_header, read_memory
from probe_target_model_constructors import expected_control, fit_argument_readback
from submit_target_native_timing import native_command
import target_dense_timing_matrix as timing
from target_timing_cases import FIT_REPETITIONS, fit_case, training_arguments


def selected(case):
    return case.strict_sample_ranks()


def slots(case):
    for mode in ('off', 'nvtx', MODE if case.is_memory_pilot else 'strict'):
        for repetition in range(FIT_REPETITIONS):
            for rank in selected(case) if mode in ('strict', MODE) else (None,):
                yield mode, repetition, rank


def child(case, mode, repetition, rank):
    require_window(case)
    timing.require((mode, repetition, rank) in slots(case), 'Unregistered memory screen child')
    tag = f'{case.native_marker}_fit_{mode}_rep{repetition}' + ('' if rank is None else f'_rank{rank}')
    cloud = timing.CLOUD / f'{case.prefix}_{tag}'
    pilot = ['--case', case.name, '--pilot-steps', str(case.steps)]
    if mode in ('strict', MODE):
        if mode == MODE:
            pilot += ['--memory-pilot', case.memory_marker]
        samples = cloud / 'samples'
        command = [timing.PYTHON, '-B', str(Path(__file__).with_name('target_dense_fake_work.py')),
                   '--rank', str(rank), *pilot, *(['--fit-memory'] if mode == 'strict' else []), '--target-source', str(timing.TARGET),
                   '--native-directory', str(case.native_directory()), '--qualification-report',
                   str(case.evidence()['qualification']), '--output-directory', str(samples)]
        profile = None
    else:
        if case.is_memory_pilot:
            pilot += ['--memory-marker', case.memory_marker]
        row = native_command(case, training_arguments(case, None), cloud, mode, repetition,
                             entry=Path(__file__).with_name('capture_fit_native.py'), extra=pilot, warmup=case.steps - 1)
        samples, command, profile = Path(row['directory']), row['command'], row['profile']
    return dict(case=case.name, pilot_steps=case.pilot_steps, mode=mode, repetition=repetition, rank=rank,
                tag=tag, **(header(case) if case.is_memory_pilot else {}), cloud_directory=str(cloud), directory=str(samples), command=command, profile=profile)


def check_device(case, rank, memory, devices):
    timing.require(memory.get('case') == case.name and memory.get('rank') == rank
                   and memory.get('pilot_steps') == case.pilot_steps, 'Foreign rank or pilot observation')
    if case.is_memory_pilot:
        require_header(case, memory)
        from probe_target_model_constructors import check_attention
        check_attention(case, memory['attention_setting'], modules=False)
    else:
        timing.require('purpose' not in memory and 'receipt_version' not in memory, 'Foreign memory observation')
    uuid = 'GPU-' + str(UUID(memory['device_uuid'].removeprefix('GPU-')))
    timing.require(uuid in devices and 'H800' in memory['device_name'], 'Memory observed on a foreign device')
    timing.require(memory['configuration'] == expected_control(case), 'Runtime configuration differs from pilot')
    fit_argument_readback(case, SimpleNamespace(**{k[2:].replace('-', '_'): v for k, v in memory['arguments'].items()}))


def validate_child(case, row, code, devices):
    """Interpret only outputs of this cold child in its exclusive directory."""
    if case.is_memory_pilot:
        require_header(case, row)
    else:
        timing.require('purpose' not in row and 'receipt_version' not in row, 'Foreign fit protocol')
    timing.require((row['mode'], row['repetition'], row['rank']) in slots(case), 'Foreign fit slot')
    directory = Path(row['directory'])
    ranks = [row['rank']] if row['mode'] in ('strict', MODE) else range(case.world)
    result = dict(returncode=code, observations=[], sources={})

    def read(path):
        result['sources'][str(path)] = timing.sha256(path)
        return json.loads(path.read_bytes())

    if code:
        diagnostics = []
        witnesses = {}
        for rank in ranks:
            path = directory / f'fit-oom-rank{rank}.json'
            if path.is_file():
                observation = read(path)
                witnesses[rank] = observation
                if observation.get('errors'):
                    diagnostics.append(f"Rank {rank} observer failed: {observation['errors']}")
            if case.is_memory_pilot:
                artifact = 'business.json' if row['mode'] == MODE else f'rank{rank}.json'
                for source in (directory / artifact, directory / 'audit' / f'rank{rank}.json'):
                    if source.is_file():
                        report = read(source)
                        for errors in (report.get('fit_memory', {}).get('errors'), report.get('observer_errors')):
                            if errors:
                                diagnostics.append(f'Rank {rank} observer failed: {errors}')
        result['observations'] = list(witnesses.values())
        if diagnostics:
            return dict(result, verdict='unverified', reason='; '.join(dict.fromkeys(diagnostics)))
        for rank, observation in witnesses.items():
            check_device(case, rank, observation, devices)
            timing.require((observation.get('boundary') == 'setup' and observation['ordinal'] is None
                            or observation.get('boundary') == 'train_step' and observation['ordinal'] in range(case.steps))
                           and 'cuda out of memory' in observation['cuda_oom'].lower(), 'Invalid CUDA OOM witness')
        return dict(result, verdict='nonfit' if result['observations'] else 'unverified',
                    reason='Witnessed CUDA OOM in training' if result['observations'] else 'Workload failed without a CUDA OOM witness')

    if row['profile']:
        profile = Path(row['profile'])
        timing.require(profile.is_file() and profile.stat().st_size > 0, 'Missing Nsight CUDA/NVTX profile')
        result['sources'][str(profile)] = timing.sha256(profile)
    uuids = set()
    native_ranks = []
    for rank in ranks:
        strict = row['mode'] in ('strict', MODE)
        artifact = read(directory / ('business.json' if strict else f'rank{rank}.json'))
        timing.require(artifact.get('execution_completed') and artifact.get('pilot_steps') == case.steps
                       and artifact.get('case') == case.name and artifact.get('rank') == rank, 'Incomplete or foreign pilot child')
        if case.is_memory_pilot:
            require_header(case, artifact)
        else:
            timing.require('purpose' not in artifact and 'receipt_version' not in artifact and
                           'memory_comparison' not in artifact, 'Foreign strict fit protocol')
        if row['mode'] == MODE:
            evidence = case.evidence()
            native = read(evidence['native_business'])
            source, = (s for s in native['ranks'] if s['rank'] == rank)
            path = Path(source['report'])
            path.resolve().relative_to(case.native_directory())
            reference = read(path)
            from context_operands import require_release
            qualification = read(evidence['qualification'])
            qualification_sha = result['sources'][str(evidence['qualification'])]
            owner = read(evidence['qualification_submission'])
            require_release(case, owner, qualification_sha, rank)
            from memory_pilot import check_native_release, check_operand_identity
            check_operand_identity(case, qualification)
            check_native_release(case, evidence, native, read(evidence['native_submission']), read(evidence['native_verified']), owner)
            timing.require(qualification['passed'] and qualification['execution_completed'] and
                           qualification['case'] == case.name and qualification['pilot_steps'] == case.steps and
                           qualification['native_directory'] == str(case.native_directory()) and
                           qualification['native_business_sha256'] == result['sources'][str(evidence['native_business'])],
                           'Foreign memory pilot qualification or native run')
            timing.require(timing.sha256(path) == source['report_sha256'] == artifact['source_sha256'][str(path)] and
                           native['case'] == case.name and native['pilot_steps'] == case.steps and
                           reference['logical_rank'] == rank and reference['case'] == case.name and
                           artifact['source_sha256'][str(evidence['qualification'])] == qualification_sha,
                           'Changed memory pilot sources')
            audit = read(directory / 'audit' / f'rank{rank}.json')
            if audit.get('observer_errors') or artifact['fit_memory']['errors']:
                errors = audit.get('observer_errors') or artifact['fit_memory']['errors']
                return dict(result, verdict='unverified', reason=f'Rank {rank} observer failed: {errors}')
            read_memory(case, rank, artifact, audit, reference, qualification, qualification_sha)
            steps = audit['steps']
        elif strict:
            timing.require(artifact['passed'] and artifact['case'] == case.name and artifact['comparison']['exact']
                           and artifact['recorded_state_steps'] == case.steps
                           and artifact['qualification_sha256'] == timing.sha256(case.evidence()['qualification']),
                           'Strict child did not complete exact replay of the qualified pilot')
            audit = read(directory / 'audit' / f'rank{rank}.json')
            if case.requires_attention_readback:
                from probe_target_model_constructors import check_attention_pair
                evidence = case.evidence()
                qualified = read(evidence['qualification'])
                native = read(evidence['native_business'])
                source, = (s for s in native['ranks'] if s['rank'] == rank)
                path = Path(source['report'])
                path.resolve().relative_to(case.native_directory())
                reference = read(path)
                timing.require(artifact['qualification_sha256'] == result['sources'][str(evidence['qualification'])] and
                               qualified['native_business_sha256'] == result['sources'][str(evidence['native_business'])] and
                               source['report_sha256'] == result['sources'][str(path)] and
                               reference['case'] == audit['case'] == qualified['case'] == case.name and
                               reference['logical_rank'] == audit['logical_rank'] == rank and
                               qualified['attention_settings'][rank] == reference['attention_setting'],
                               'Wrong qualified attention setting or native rank audit')
                check_attention_pair(case, reference, audit)
            steps = audit['steps']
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
        case = base.operand_window(plan['pilot_steps'], memory_marker=plan.get('memory_marker'))
        print(json.dumps(observe_child(case, plan['child'], options.validate_returncode, set(options.devices))))
        return
    owner = json.loads(Path(plan['receipt_path']).read_bytes())
    timing.require(timing.sha256(options.plan) == owner['matrix_sha256'] and all(timing.verify_hashes(plan['source_sha256']).values()),
                   'Fit plan or sources changed')
    base, _ = fit_case(plan['case'])
    case = base.operand_window(plan['pilot_steps'], memory_marker=plan.get('memory_marker'))
    row = child(case, plan['mode'], plan['repetition'], plan['rank'])
    timing.require(row == plan['child'], 'Fit child command or identity changed')
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).splitlines()
    timing.require(len(devices) == (1 if row['mode'] in ('strict', MODE) else case.world) and all('H800' in d for d in devices),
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
