"""Read the two registered historical Qwen operand sets and their independent CPU evidence."""

import hashlib
import json
from pathlib import Path
import re
import shlex

import target_dense_timing_matrix as timing
from dense_cpu_readiness import require_dense_readiness
from target_timing_cases import get_case, training_arguments


# Each immutable plan identifies its original native business, producer and archive proof.
PLAN_SHA256 = {
    ('expert_replicas', '20261117x', '20261208archive1'):
        'bf5d1b21401bad28e76381b33f36e6811131885e676d1da8e87ac53660161ef3',
    ('tensor_parallel', '20261118r', '20261208archive1'):
        '2784cb72e274c55fe1944e630b2785a1f341af0923fa6278e3c300e3ab26c2ba',
}
START = 'phase_m_qwen_archived_20261208_cpu_start.json'
START_SHA256 = 'ba17a8565055cc0dd9261d24f16e9b2e996777529a61229219fc9a3f87bbd985'
REPLAY_SHA256 = 'a418a75744040fae5b1e1d854285233a579fcbf045072c3cd8513064b289a013'


def registered(case):
    return (case.name, case.native_marker, case.operand_marker) in PLAN_SHA256


def read(path):
    return json.loads(Path(path).read_bytes())


def read_plan(case, task):
    key = (case.name, case.native_marker, case.operand_marker)
    path = task / f'{case.operand_stem}_qualification_plan_{case.operand_marker}.json'
    timing.require(key in PLAN_SHA256 and timing.sha256(path) == PLAN_SHA256[key],
                   f'{case.name}: unregistered historical operand plan')
    return path, read(path)


def replay_receipt(path):
    raw = Path(path).read_bytes()
    timing.require(hashlib.sha256(raw).hexdigest() == REPLAY_SHA256, 'Registered Qwen replay readiness bytes changed')
    return json.loads(raw)


def require_replay_readiness(ready, task):
    """Validate observed execution against this checkout, including the shared simulator suite."""
    require = timing.require
    dense = get_case('dense')
    shared = ready.get('shared_readiness', {})
    result = require_dense_readiness(dense, shared, dense.evidence(task)['native_submission'])
    require(ready.get('passed') is True and ready.get('execution_completed') is True
            and ready.get('target_commit') == shared['target_commit'] and ready.get('target_source') == str(timing.TARGET)
            and ready.get('dense_replay') == shared['probes']['dense_replay']['report'],
            'Qwen replay readiness does not bind its shared Dense replay')
    gloo, metadata = ready.get('parallel_replay', {}), ready.get('parallel_metadata', {})
    require(gloo.get('passed') is True and gloo.get('execution_completed') is True
            and (gloo.get('ranks'), gloo.get('steps_per_rank')) == (2, 2)
            and all(gloo.get(k) == 40 for k in ('original_gloo_collectives_exact', 'replayed_local_peer_boundaries_exact',
                    'timed_parallel_replay_boundaries_exact', 'timed_parallel_metadata_records'))
            and (gloo.get('actual_native_mapping_boundaries_exact'), gloo.get('actual_native_linear_boundaries_exact')) == (8, 12)
            and gloo.get('normal_and_exception_restoration') is True, 'Incomplete Qwen Gloo replay evidence')
    scenarios = {(rank, mode, phase, stage): (2, 2) if phase == 'get_batch' else (9, 8)
                 for rank in range(2) for mode in (False, True)
                 for phase, stage in (('forward_step', None), ('backward_step', None), ('get_batch', 0), ('get_batch', 1))}
    rows = metadata.get('cases', [])
    require(metadata.get('passed') is True and metadata.get('execution_completed') is True
            and metadata.get('native_sequence_parallel_autograd_exact') is True
            and metadata.get('normal_and_exception_restoration') is True
            and (metadata.get('native_calls'), metadata.get('captured_parallel_calls')) == (88, 80)
            and len(rows) == len(scenarios) and {(r['rank'], r['metadata_only'], r['phase'], r.get('stage')):
                (r['native_calls'], r['captured_parallel_calls']) for r in rows} == scenarios
            and all(r.get('native_batch_tensors_exact' if r['phase'] == 'get_batch' else 'exact_outputs_and_work_identity')
                    is True for r in rows), 'Incomplete Qwen parallel metadata evidence')
    for report, probe in ((gloo, 'probe_target_qwen_parallel_replay.py'), (metadata, 'probe_target_parallel_metadata.py')):
        pins = report['source_sha256']
        origins = [Path(p).parents[3] for p in pins if Path(p).name == probe]
        require(len(origins) == 1 and pins.items() <= ready['source_sha256'].items(), 'Unbound Qwen probe sources')
        for filename, digest in pins.items():
            source = Path(filename)
            if not source.is_relative_to(timing.TARGET):
                source = timing.ROOT / source.relative_to(origins[0])
            require(timing.sha256(source) == digest, f'Qwen replay probe source changed: {source}')
    return result


def require_native_archive(case, files, plan):
    """Validate original bytes, geometry and rank manifest without asserting a live native release."""
    require = timing.require
    provenance = plan['archived_native_provenance']
    record = Path(provenance['record'])
    require(timing.sha256(record) == timing.sha256(files['native_business'].parent / record.name)
            == provenance['record_sha256'] == plan['source_sha256'][str(record)], 'Qwen archive proof changed')
    proof = read(record)['cases'][case.name]
    owner, business = read(files['native_submission']), read(files['native_business'])
    for field, key in [('native_submission', 'historical_submission_sha256'), ('native_business', 'historical_business_sha256')]:
        require(timing.sha256(files[field]) == provenance[key] == plan['source_sha256'][plan[field]],
                f'Qwen archived {field} differs from the qualified input')
    require(provenance['live_native_release_asserted'] is False and proof['original_release_present'] is False
            and owner.get('source_release_evidence') is None
            and owner['name'] == proof['job'] == provenance['historical_job']
            and proof['job_uid_from_qualification'] == provenance['historical_uid']
            and owner['terminal']['phase'] == proof['terminal_phase'] == 'Succeeded'
            and owner['terminal']['replicas'][0]['name'] == proof['replica'] == provenance['historical_replica']
            and owner['image'] == timing.IMAGE and owner['freeze_released'] is True and owner['owner_exit_code'] == 0
            and owner['source_hashes_unchanged'] is True, 'Foreign or promoted historical Qwen owner')
    target = {p: digest for p, digest in owner['source_sha256'].items() if Path(p).is_relative_to(timing.TARGET)}
    require(target and len(target) == proof['all_target_sources_matched'] and target.items() <= plan['source_sha256'].items()
            and all(timing.verify_hashes(target).values()), 'Historical Qwen target changed')
    commands = [r for r in business['commands'] if r['case'] == case.name]
    require(len(commands) == 1, 'Expected one matching Qwen native command')
    cmd = commands[0]
    require(cmd['returncode'] == 0 and cmd['world_size'] == case.world and cmd['steps'] == case.steps
            and cmd['microbatches'] == case.microbatches and Path(cmd['directory']) == case.native_directory() / case.name
            and business['target_source'] == str(timing.TARGET) and business['qualified_native_operands'] is True
            and business['execution_completed'] is True and business['deterministic_backward'] is case.deterministic_backward
            and training_arguments(case, business) == proof['plan_only']['arguments']
            and timing.sha256(business['configuration_report']) == business['configuration_report_sha256']
            == proof['plan_only']['configuration_sha256'], 'Foreign Qwen native command or configuration')
    ranks = proof['cloud']['ranks']
    require([r['rank'] for r in ranks] == [r['rank'] for r in cmd['ranks']] == list(range(case.world)),
            'Incomplete Qwen native ranks')
    for row, evidence in zip(cmd['ranks'], ranks, strict=True):
        require((row['report'], row['report_sha256'], row['initial_state']['path'], row['initial_state']['bytes'])
                == (evidence['audit'], evidence['audit_sha256'], evidence['snapshot'], evidence['snapshot_bytes']),
                'Qwen native rank audit or snapshot differs from the archive')
    return proof


def selected_files(case, task):
    _, plan = read_plan(case, task)
    files = case.evidence(task)
    selected = getattr(case, 'qualification_report', None)
    timing.require(selected is None or Path(selected).resolve() == Path(plan['qualification_report']),
                   'Qwen archive requires the independently released qualification report')
    # The new owner writes once to its original checkout. Never substitute an earlier report.
    files.update(qualification_submission=Path(plan['qualification_submission']),
                 qualification=Path(plan['qualification_report']))
    return files


def source_paths(case, task, files):
    plan_path, plan = read_plan(case, task)
    ready = replay_receipt(files['readiness'])
    dense = get_case('dense')
    dense_owner = dense.evidence(task)['native_submission']
    shared_sources = timing.dense_readiness_sources(dense, ready['shared_readiness'], dense_owner)
    # The shared pytest suite has package imports. Its actual files are checked by the
    # suite receipt; only the replay entrypoints use the flat training-module walker.
    local = [Path(p) for p in ready['source_sha256'] if Path(p).is_relative_to(timing.ROOT) and p.endswith('.py')]
    return {Path(__file__), plan_path, Path(plan['plan_path']), task / START, task / Path(plan['archived_native_provenance']['record']).name,
            Path(case.residual_policies['native']), dense_owner, *shared_sources,
            *map(Path, plan['source_sha256']), *map(Path, ready['source_sha256']),
            *timing.task_module_sources(local)}


def require_qualification_owner(case, task, plan, owner):
    require = timing.require
    start_path = task / START
    require(timing.sha256(start_path) == START_SHA256, 'Qwen qualification launch identity changed')
    start, = (r for r in read(start_path)['observations'] if r['case'] == case.name)
    path = Path(plan['plan_path'])
    worker, = (p for p in plan['source_sha256'] if Path(p).name == 'run_target_dense_overlap_qualification.py')
    command = ['/bin/bash', '-c', plan['recipe'] + 'exec ' + shlex.join([timing.PYTHON, '-u', worker, '--plan', str(path)])]
    require(owner.get('command') == command and start['plan_sha256'] == timing.sha256(path) == owner.get('matrix_sha256')
            and owner.get('matrix') == str(path) and owner.get('name') == start['name']
            and all(owner.get(k) == v for k, v in plan.items() if k != 'command')
            and (plan['gpu'], plan['cpu'], plan['memory_gb'], plan['replicas']) == (0, 16, 64, 1),
            'Foreign Qwen CPU qualification plan or owner')
    release = owner.get('source_release_evidence') or {}
    require(owner.get('freeze_released') is True and owner.get('source_hashes_unchanged') is True
            and type(owner.get('owner_exit_code')) is int and owner['owner_exit_code'] == 0
            and owner.get('terminal', {}).get('phase') == release.get('live_phase') == 'Succeeded'
            and release.get('name') == start['name'] and release.get('uid') == start['uid']
            and release.get('source_count') == len(plan['source_sha256']) and release.get('owner_exit_code') == 0
            and release.get('source_mount_verified') is True and release.get('image_verified') is True
            and release.get('replica_exit_codes') == release.get('restart_counts') == [0],
            f'{case.name}: independent CPU qualification has no matching successful release')
    replica, = owner['terminal']['replicas']
    first, = start['replicas']
    container, = replica['status']['containerStatuses']
    require(replica['uid'] == first['uid'] and replica['name'] == first['name']
            and replica['status']['nodeName'] == first['node'] and replica['status']['phase'] == 'Succeeded'
            and container['restartCount'] == 0 and container['state']['terminated']['exitCode'] == 0
            and container['imageID'] == start['image'] and start['expected_nfs'] == owner['expected_nfs'],
            'Foreign, restarted or unsuccessful Qwen CPU replica')


def prerequisites(case, task, paths):
    require = timing.require
    _, plan = read_plan(case, task)
    files = selected_files(case, task)
    proof = require_native_archive(case, files, plan)
    owner = read(files['qualification_submission'])
    require_qualification_owner(case, task, plan, owner)
    report = read(files['qualification'])
    timing.require_qualification_release(case, files, owner, report, owner_report_path=Path(plan['qualification_report']),
                                        native_business_digest=plan['native_business_sha256'])
    inventory = plan['source_sha256']
    modules = {Path(k).name: v for k, v in report['source_sha256'].items()}
    require(modules == {name: timing.sha256(Path(__file__).with_name(name)) for name in (
        'qualify_target_qwen_operands.py', 'qualify_target_dense_operands.py', 'dense_reduction_replay.py',
        'parallel_collective_replay.py')}, 'Qwen qualification used different reconstruction sources')
    require(report['native_directory'] == plan['native_directory'] == str(case.native_directory())
            and report['case_directory'] == str(case.native_directory() / case.name)
            and owner['qualification_sha256'] == timing.sha256(files['qualification'])
            and report['source_sha256'] and report['source_sha256'].items() <= inventory.items()
            and all(timing.verify_hashes(inventory).values()), 'Stale Qwen qualification execution sources or output')
    _, qualification_drift = timing.require_current_execution_source_closure(inventory, paths, label='qualification owner')
    states = sorted(report['initial_states'], key=lambda r: r['rank'])
    require(len(states) == case.world, 'Incomplete Qwen qualified initial states')
    for state, rank in zip(states, proof['cloud']['ranks'], strict=True):
        require(state['model_optimizer_rng_scheduler_exact'] is True and re.fullmatch('[0-9a-f]{64}', state.get('sha256', ''))
                and (state['rank'], state['path'], state['bytes'], state['mtime_ns'])
                == (rank['rank'], rank['snapshot'], rank['snapshot_bytes'], rank['snapshot_mtime_ns']),
                'Qwen qualification does not identify the archived rank snapshot')
    ready = replay_receipt(files['readiness'])
    shared = require_replay_readiness(ready, task)
    readiness_drift = timing.readiness_source_drift(ready, paths)
    return {'operands_qualified_and_released': True, 'historical_native_release_asserted': False,
            'archived_native_provenance': plan['archived_native_provenance'], 'qualification_job_uid': owner['source_release_evidence']['uid'],
            'qualification_sha256': owner['qualification_sha256'], 'shared_cpu_replay': shared,
            'training_arguments': proof['plan_only']['arguments'], 'timing_deterministic_backward': case.deterministic_backward,
            'audit_deterministic_backward': proof['plan_only']['deterministic'], 'harness_source_drift': {'qualification': qualification_drift, 'readiness': readiness_drift},
            'routing_reference': 'qualified native per-step MoE snapshots and exact parallel replay checks'}


def native_timing_capture_sources(case, owner, task):
    """Compare the capture run by torchrun; keep the operand producer's own pins intact."""
    frozen = owner['source_sha256']
    if not registered(case):
        return timing.require_current_capture_sources(frozen)
    from submit_target_native_timing import native_command

    require = timing.require
    _, qualification = read_plan(case, task)
    commands = owner['commands']
    require([(row['mode'], row['repetition']) for row in commands]
            == [(mode, i) for mode in ('off', 'nvtx') for i in range(3)], 'Expected six Qwen native timing windows')
    roots = set()
    for row in commands:
        argv = row['command']
        entry = Path(argv[argv.index('--nproc-per-node') + 2])
        require(entry.is_absolute() and entry.resolve() == entry
                and entry.parts[-4:] == ('tests', 'integration', 'megatron_fidelity', 'capture_target_native_timing.py'),
                'Unexpected Qwen native timing entrypoint')
        root = entry.parents[3]
        expected = native_command(case, owner['configuration_matching']['training_arguments'], owner['cloud_directory'],
                                  row['mode'], row['repetition'], entry=entry)
        require(argv == expected['command'], 'Qwen native timing argv differs from its capture contract')
        roots.add(root)
    require(len(roots) == 1, 'Qwen native windows use different capture checkouts')
    root, = roots
    for name in ('capture_target_native_timing.py', 'capture_target_native.py'):
        path = root / 'tests/integration/megatron_fidelity' / name
        require(frozen.get(str(path)) == timing.sha256(path) == timing.sha256(Path(__file__).with_name(name)),
                f'Qwen native timing entrypoint not pinned to current code: {name}')
    profiler = root / 'megatron/profiler'
    archived = {p: h for p, h in qualification['source_sha256'].items() if '/megatron/profiler/' in p}
    require(archived.items() <= frozen.items() and all(timing.verify_hashes(archived).values()),
            'Qwen operand qualification profiler pins differ from original')
    executed = {p: h for p, h in frozen.items() if Path(p).is_relative_to(profiler)}
    require(all(p in executed or p in archived for p in frozen if '/megatron/profiler/' in p),
            'Unattributed Qwen native profiler source')
    require(all(str(profiler / name) in executed for name in (
        'cmd.py', 'core020_capture.py', 'cp_primitives.py', 'core020_process_groups.py')),
        'Missing Qwen native rank capture source')
    return timing.require_current_capture_sources(executed)


def require_matched_timing(case, receipts, evidence):
    """The native timing plan must have consumed the same independently qualified operands."""
    plan, owner, business = (receipts[k] for k in ('plan', 'submission', 'business'))
    matching = plan.get('configuration_matching', {})
    timing.require(plan.get('case') == business.get('case') == case.name and plan.get('marker') == owner['marker']
                   and plan.get('resource_stage') == 'native_timing' and owner.get('configuration_matching') == matching
                   and matching.get('historical_native_release_asserted') is False
                   and all(k in matching and matching[k] == evidence[k] for k in (
                       'qualification_job_uid', 'qualification_sha256', 'archived_native_provenance', 'training_arguments')),
                   'Native timing did not consume this Qwen CPU qualification and training configuration')
