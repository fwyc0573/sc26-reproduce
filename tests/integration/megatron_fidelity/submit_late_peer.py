"""One fresh native diagnostic, using the registered StepMind admission and release."""
import argparse
import json
from pathlib import Path

from capture_target_native import rank_sources
from context_operands import source_paths
from late_peer_plan import DECISION_EXCLUDED_KEYS, INTERVAL_RULE, READER_HELPERS, reader_module_paths, design, digest, matches_registration, registration_spec_path, require, string_list, verify_design
from release_target_dense_timing_matrix import verify_release
from submit_target_dense_timing_matrix import inspect_job, receipt_roots
from submit_target_native_timing import execute
import target_dense_timing_matrix as timing
from target_timing_cases import get_case, IMAGE, worker_recipe


def structural_recipe(case, roots):
    name = f'{case.prefix}_exchanges_submission_{case.native_marker}.json'
    candidates = [root/name for root in roots if (root/name).is_file()]
    require(candidates and len({digest(p) for p in candidates}) == 1,
            'missing or conflicting released structural recipe for '+case.name)
    path = candidates[0]
    prior = json.loads(path.read_bytes())
    config = json.loads(case.configuration.read_bytes())
    require(prior['case'] == case.name and prior['marker'] == case.native_marker and
            prior['configuration_sha256'] == digest(case.configuration) and prior['gpu'] == case.world and
            prior['target_commit'] == config['target_commit'] and prior['image'] == IMAGE and
            prior.get('capture_exchanges') is True and prior.get('freeze_released') is True and
            prior.get('source_hashes_unchanged') is True and prior.get('owner_exit_code') == 0 and
            prior.get('source_release_evidence', {}).get('live_phase') == 'Succeeded' and
            (prior.get('attention_environment', None if case.attention_deterministic else '1') ==
             case.attention_environment), 'foreign or unreleased native CP recipe')
    return path, prior


def prepare(spec_path, marker, *, calibration_only=False):
    spec = json.loads(spec_path.read_bytes())
    require(isinstance(spec, dict), 'invalid trial spec')
    for key in DECISION_EXCLUDED_KEYS:
        string_list(spec.get(key), key)
    spec.setdefault('rule', INTERVAL_RULE)
    case = get_case(spec['case'])
    # Only the submission identities are admissible here. Never open matched timing samples.
    excluded = set(spec['excluded_runs']) | {case.marker}
    exclusions = {}
    roots = receipt_roots(timing.TASK)
    for root in roots:
        for path in root.glob(case.prefix+'_native_timing_submission_*.json'):
            acceptance = json.loads(path.read_bytes())
            require(acceptance['case'] == case.name, 'invalid acceptance submission identity')
            excluded.update(acceptance[k] for k in ('marker','name','run') if acceptance.get(k))
            exclusions[str(path)] = digest(path)
    spec['excluded_runs'] = sorted(excluded)
    plan = design(spec, marker, calibration_only=calibration_only)
    plan['excluded_submissions'] = dict(sorted(exclusions.items()))
    stem = case.prefix + '_late_peer'
    prior_path, prior = structural_recipe(case, roots)
    cloud = timing.CLOUD / f'{stem}_{marker}'
    paths = {str(p): digest(p) for p in timing.task_module_sources([Path(__file__),
        Path(__file__).with_name('run_late_peer.py'), Path(__file__).with_name('report_late_peer.py')])}
    for path in (set(rank_sources(timing.ROOT,timing.TARGET,case)) |
                 set(source_paths(case,timing.TARGET,Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages')) |
                 {spec_path.resolve(), prior_path, timing.DEFAULT_MATRIX} |
                 {timing.ROOT/path for path in READER_HELPERS.values()}):
        paths[str(path)] = digest(path)
    if matches_registration(spec):
        canonical = registration_spec_path(case.name).resolve()
        paths[str(canonical)] = digest(canonical)
    # Keep the released target and installed runtime pins, not the old checkout's instrumentation.
    pins = {k:v for k,v in prior['source_sha256'].items() if Path(k).is_relative_to(timing.TARGET) or
            Path(k).is_relative_to(Path(timing.PYTHON).parents[1])}
    require(pins and all(timing.verify_hashes(pins).values()), 'registered target/runtime changed')
    paths.update(pins)
    modules = reader_module_paths(Path(__file__).with_name('report_late_peer.py'), paths)
    require(all(path in paths for path in modules.values()), 'missing reader module source')
    temp = '/tmp/cp-'+plan['run'][:8]
    recipe = worker_recipe(prior, temp, temp, prior['cpu']//case.world, case=case)
    for key, value in (plan['spec']['environment'] | plan['attention_environment']).items():
        recipe += f'unset {key}\n' if value is None else f'export {key}={value}\n'
    plan.update(structural_receipt=dict(path=str(prior_path), sha256=digest(prior_path)), gpu=case.world, **{k:prior[k] for k in ('image','cpu','memory_gb','mounts','target_commit')},
                cloud_directory=str(cloud), reader_modules=modules, source_sha256=dict(sorted(paths.items())),
                recipe=recipe,
                plan_path=str(timing.TASK/f'{stem}_plan_{marker}.json'),
                receipt_path=str(timing.TASK/f'{stem}_submission_{marker}.json'),
                local_report=str(timing.TASK/f'{stem}_profiles_{marker}.json'))
    for key in ('plan_path','receipt_path','local_report'):
        require(not Path(plan[key]).exists(), 'native diagnostic marker already used: '+plan[key])
    return plan


def release(client, receipt, code, reader=inspect_job):
    proof = verify_release(client, receipt, code, reader)
    if code == 0:
        inventory = json.loads(Path(receipt['local_report']).read_bytes())
        require(inventory['run'] == receipt['run'] and inventory['plan_sha256'] == receipt['matrix_sha256']
                and set(inventory['ranks']) == {str(r) for r in range(receipt['gpu'])}, 'missing diagnostic rank')
        receipt['profiles_sha256'] = digest(receipt['local_report'])
    receipt.update(freeze_released=True, source_release_evidence=proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--marker', required=True)
    parser.add_argument('--calibration-only', action='store_true', help='collect clock evidence ineligible for policy')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = prepare(args.spec,args.marker,calibration_only=args.calibration_only)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return 0
    verify_design(plan, allow_calibration=args.calibration_only)
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    result = execute(plan,args.dry_run,ResourceConfig,RJob,Task,RJobWorkers,spawn_tasks,get_rjob_client(),
                     worker_entry='run_late_peer.py',release=release)
    print(json.dumps(result,indent=2))
    return 2 if result.get('gpu_admission',{}).get('blockers') else 0


if __name__ == '__main__':
    raise SystemExit(main())
