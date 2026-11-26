"""One fresh native diagnostic, using the existing four-rank StepMind admission and release."""
import argparse
import json
from pathlib import Path

from capture_target_native import rank_sources
from context_operands import source_paths
from late_peer_plan import design, digest, require
from release_target_dense_timing_matrix import verify_release
from submit_target_dense_timing_matrix import inspect_job, receipt_roots
from submit_target_native_timing import execute
import target_dense_timing_matrix as timing
from target_timing_cases import get_case, IMAGE, worker_recipe


def prepare(spec_path, marker):
    spec = json.loads(spec_path.read_bytes())
    case = get_case(spec['case'])
    # Only the submission identities are admissible here. Never open matched timing samples.
    excluded = set(spec['excluded_runs']) | {case.marker}
    exclusions = {}
    for root in receipt_roots(timing.TASK):
        for path in root.glob(case.prefix+'_native_timing_submission_*.json'):
            acceptance = json.loads(path.read_bytes())
            require(acceptance['case'] == case.name, 'invalid acceptance submission identity')
            excluded.update(acceptance[k] for k in ('marker','name','run') if acceptance.get(k))
            exclusions[str(path)] = digest(path)
    spec['excluded_runs'] = sorted(excluded)
    plan = design(spec, marker)
    plan['excluded_submissions'] = exclusions
    stem = case.prefix + '_late_peer'
    prior_path = timing.TASK / f'{case.prefix}_exchanges_submission_{case.native_marker}.json'
    prior = json.loads(prior_path.read_bytes())
    config = json.loads(case.configuration.read_bytes())
    require(prior['case'] == case.name and prior['target_commit'] == config['target_commit'] and
            prior['image'] == IMAGE and prior['freeze_released'] and prior['owner_exit_code'] == 0,
            'missing released native CP recipe')
    cloud = timing.CLOUD / f'{stem}_{marker}'
    paths = {str(p): digest(p) for p in timing.task_module_sources([Path(__file__),
        Path(__file__).with_name('run_late_peer.py'), Path(__file__).with_name('report_late_peer.py')])}
    for path in (set(rank_sources(timing.ROOT,timing.TARGET,case)) |
                 set(source_paths(case,timing.TARGET,Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages')) |
                 {spec_path.resolve(), prior_path, timing.DEFAULT_MATRIX, timing.ROOT/'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
                  timing.ROOT/'megatron-sim-engine/src/core/context_attention.py'}):
        paths[str(path)] = digest(path)
    # Keep the released target and installed runtime pins, not the old checkout's instrumentation.
    pins = {k:v for k,v in prior['source_sha256'].items() if Path(k).is_relative_to(timing.TARGET) or
            Path(k).is_relative_to(Path(timing.PYTHON).parents[1])}
    require(pins and all(timing.verify_hashes(pins).values()), 'registered target/runtime changed')
    paths.update(pins)
    plan.update(gpu=case.world, **{k:prior[k] for k in ('image','cpu','memory_gb','mounts','target_commit')},
                cloud_directory=str(cloud), source_sha256=paths,
                recipe=worker_recipe(prior, '/tmp/cp-'+plan['run'][:8], cloud, prior['cpu']//case.world),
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = prepare(args.spec,args.marker)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return 0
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
