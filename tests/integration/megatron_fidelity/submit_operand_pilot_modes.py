"""Preview pilot slots offline, or submit each as a separate one-H800 StepMind worker."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex

from operand_pilot_bounds import _recording_inputs, recorded_cuda_compat_digest, shared_pins, store_report
from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, CheckoutBinding, verify_cuda_compat_loader
from operand_pilot_protocol import CASES, MODES, command, header, pilot_case, representative_ranks
import target_dense_timing_matrix as timing
from target_timing_cases import ALLOCATION_POLICY, IMAGE, REGISTERED_OPERAND_RECORDING_OWNERS, worker_recipe


def design(case, marker, rank, slot, *, task=None):
    timing.require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', marker), 'Invalid pilot run marker')
    task = task or timing.TASK
    stem = f'{case.prefix}_operand_pilot2_{case.recording_marker}.{marker}_rank{rank}_{slot}'
    cloud = timing.CLOUD / stem
    return dict(
        **header(case),
        rank=rank,
        slot=slot,
        marker=marker,
        gpu=1,
        image=IMAGE,
        cpu=8,
        memory_gb=128,
        policy=ALLOCATION_POLICY,
        resources=timing.replay_resources(ALLOCATION_POLICY),
        cloud_directory=str(cloud),
        child=command(case, rank, slot, cloud, task=task),
        strict_owner=None if slot == 'strict' else str(task / (stem.removesuffix(slot) + 'strict_submission.json')),
        plan_path=str(task / (stem + '_plan.json')),
        receipt_path=str(task / (stem + '_submission.json')),
        local_report=str(task / (stem + '_measurement.json')),
    )


def pilot_sources(case):
    paths = timing.task_module_sources(
        [
            Path(__file__).with_name(f)
            for f in ('submit_operand_pilot_modes.py', 'run_operand_pilot_modes.py', 'target_dense_fake_work.py')
        ],
        include_operand_pilot=True,
    )
    profiler = timing.ROOT / 'megatron/profiler'
    required = (profiler / 'core020_capture.py', profiler / 'core020_process_groups.py', profiler / 'cmd.py',
                case.configuration, *(Path(__file__).with_name(name) for name in (
                    'report_attention_landmarks.py', 'operand_pilot_costs.py', 'operand_pilot_protocol.py',
                    'operand_pilot_bounds.py', 'operand_pilot_evidence.py', 'replay_costs.py', 'target_dataloader_flags.py')))
    paths.update(timing._checked_local_source(p) for p in set(required).union(profiler.glob('core020_*.py')))
    return paths


def freeze_inputs(case, task=None, require_producer=False):
    task = CheckoutBinding.task_directory(task or timing.TASK)
    checkout, (native, qualified, hashes, _), _ = _recording_inputs(case, task)
    if require_producer:
        timing.require(
            checkout.recorded_root == checkout.local_root and checkout.recorded_task == checkout.local_task,
            f'--execute requires the recorded producer checkout and task directory: '
            f'{checkout.recorded_task} (active: {checkout.local_task})',
        )
    store_report(case, native, qualified)  # refuse incomplete writer evidence before spending on mode workers
    files = case.evidence(task)
    raw = checkout.local_receipt(task, files['native_submission']).read_bytes()
    timing.require(
        hashlib.sha256(raw).hexdigest() == hashes['native_submission'], 'Recorder changed before freeze'
    )
    prior = json.loads(raw)
    config_key = checkout.recorded_source(case.configuration)
    historical = case.recording_marker == 'op1128a'
    cuda_digest = recorded_cuda_compat_digest(prior['source_sha256'], historical=historical)
    timing.require(cuda_digest is not None, 'Missing worker CUDA compatibility pin')
    verify_cuda_compat_loader()
    pins = shared_pins(prior['source_sha256'], include_cuda_compat=not historical)
    pins[str(CUDA_COMPAT_LIBRARY)] = cuda_digest
    timing.require(
        any(Path(p).is_relative_to(timing.TARGET) for p in pins)
        and any(Path(p).is_relative_to(Path(timing.PYTHON).parents[1]) for p in pins)
        and prior['source_sha256'].get(config_key) == timing.sha256(checkout.local_source(config_key))
        and all(timing.verify_hashes(pins).values()),
        'Changed pilot configuration or target/runtime pins',
    )
    paths = pilot_sources(case)
    sources = pins | {str(p): timing.sha256(p) for p in paths} | {str(files[k]): v for k, v in hashes.items()}
    return prior, hashes, sources


def prepare(case, plan, frozen):
    prior, hashes, sources = frozen
    timing.require(sources, 'Missing cold worker source freeze')
    for key in ('plan_path', 'receipt_path', 'local_report'):
        timing.require(not Path(plan[key]).exists(), 'Operand pilot marker already used: ' + plan[key])
    return dict(
        plan,
        inputs_sha256=hashes,
        source_sha256=sources,
        mounts=prior['mounts'],
        recipe=worker_recipe(prior, '/tmp/operand-pilot', plan['cloud_directory'], plan['cpu'], case=case)
        + 'export CUDA_DEVICE_MAX_CONNECTIONS=1\n'
        + f'export REPLAY_IMAGE={shlex.quote(IMAGE)}\n',
    )


def release(client, owner, code, reader):
    from release_target_dense_timing_matrix import verify_release

    from submit_target_dense_timing_matrix import verify_task

    job, replicas = reader(client, owner['name'], replicas=True)
    proof = verify_release(client, owner, code, lambda *a, **kw: (job, replicas))
    timing.require(code == 0 and proof['live_phase'] == 'Succeeded', 'Cold pilot worker failed')
    task = job['spec']['taskSpecs']['default']
    verify_task(task, owner, owner['excluded_nodes'])
    resources = task['template']['spec']['containers'][0]['resources']
    timing.require(
        replicas == owner['terminal']['replicas']
        and len(replicas) == 1
        and replicas[0]['status']['nodeName'] not in owner['excluded_nodes']
        and all(float(values.get('nvidia.com/gpu', 0)) == 1 for values in resources.values())
        and '/mnt/codesign-exp' in json.dumps(job['spec']),
        'Foreign cold pilot worker allocation',
    )
    # Validate the full measurement with the same reader as the estimator before release.
    released = dict(
        owner,
        source_release_evidence=proof,
        freeze_released=True,
        measurement_sha256=timing.sha256(owner['local_report']),
    )
    from operand_pilot_bounds import released_cost

    released_cost(pilot_case(owner['case'], owner['recording_marker']), released, owner['inputs_sha256'])
    owner.update(released)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--recording-marker', required=True, help='Released two-step operand measurement')
    parser.add_argument('--task-directory', type=Path, help='Offline preview of a local release directory')
    parser.add_argument('--marker', required=True, help='Fresh operand pilot run identifier')
    parser.add_argument('--ranks', nargs='+', type=int, help='Default: every stage and CP position')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--plan-only', action='store_true')
    action.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.task_directory and not args.plan_only:
        parser.error('--task-directory is for offline previews only')
    task = CheckoutBinding.task_directory(args.task_directory or timing.TASK)
    case = pilot_case(args.case, args.recording_marker)
    ranks = args.ranks or representative_ranks(case)
    timing.require(
        len(set(ranks)) == len(ranks) and len(set(args.modes)) == len(args.modes), 'Duplicate pilot slot'
    )
    modes = sorted(args.modes, key=lambda m: m != 'strict')
    plans = [design(case, args.marker, r, m, task=task) for r in ranks for m in modes]
    registered = (case.name, case.recording_marker) in REGISTERED_OPERAND_RECORDING_OWNERS
    try:
        frozen = freeze_inputs(case, task, args.execute)
    except (ValueError, FileNotFoundError) as exc:
        if not args.plan_only or registered:
            raise
        print(json.dumps(dict(preview=False, registered_recording_owner=False, workers=[], error=str(exc))))
        return 1
    if args.plan_only:
        # Preview the actual release and its five pins, without reserving any slot.
        print(json.dumps(dict(preview=True, registered_recording_owner=registered,
                              workers=[dict(p, inputs_sha256=frozen[1], source_sha256=frozen[2]) for p in plans]), indent=2, sort_keys=True))
        return
    plans = [prepare(case, p, frozen) for p in plans]
    if 'strict' not in modes:
        from run_operand_pilot_modes import released_strict_owner
        for plan in plans[::len(modes)]:  # one prerequisite per rank, before reserving any slot
            released_strict_owner(case, plan, plan['inputs_sha256'])
    for plan in plans:
        print(json.dumps(submit(plan)), flush=True)


def submit(plan):
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    from submit_target_native_timing import execute

    return execute(plan, False, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks, get_rjob_client(),
                   worker_entry='run_operand_pilot_modes.py', release=release)


if __name__ == '__main__':
    raise SystemExit(main())
