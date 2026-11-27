"""Submit the four native backward observations consecutively on one H800."""
import argparse
import json
from pathlib import Path
import re

from probe_native_backward import SEQUENCES, STAGE, matrix
from release_target_dense_timing_matrix import verify_release
from submit_target_native_timing import execute
import target_dense_timing_matrix as timing
from target_timing_cases import FIT_STEPS, IMAGE, get_case, worker_recipe


def prepare(marker):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', marker):
        raise ValueError('Invalid probe marker')
    case = get_case(STAGE)
    # Reuse the released native environment, including its library search paths, image
    # and target/TE pins. Neither this diagnostic nor its verdict is a timing case.
    prior_path = case.operand_window(FIT_STEPS).evidence()['native_submission']
    prior = json.loads(prior_path.read_bytes())
    if not (prior['case'] == STAGE and prior['freeze_released'] and prior['owner_exit_code'] == 0
            and prior['target_commit'] == json.loads(case.configuration.read_bytes())['target_commit']
            and prior['image'] == IMAGE):
        raise ValueError('Missing released native worker recipe for ' + STAGE)
    cloud = timing.CLOUD / ('native_backward_' + marker)
    worker = Path(__file__).with_name('probe_native_backward.py')
    paths = timing.task_module_sources([Path(__file__), worker]) | {prior_path, *(get_case(s).configuration for s in SEQUENCES)}
    pins = {k: v for k, v in prior['source_sha256'].items() if Path(k).is_relative_to(timing.TARGET)
            or Path(k).is_relative_to(Path(timing.PYTHON).parents[1])}
    if not pins or not all(timing.verify_hashes(pins).values()):
        raise ValueError('Native target or runtime pins changed')
    sources = pins | {str(p): timing.sha256(p) for p in paths}
    timing.verify_readable(sources)
    stem = 'native_backward_'
    plan = dict(cells=matrix(), gpu=1, cpu=prior['cpu'] // prior['gpu'], memory_gb=prior['memory_gb'],
                image=prior['image'], mounts=prior['mounts'], cloud_directory=str(cloud),
                recipe=worker_recipe(prior, '/tmp/native-backward', cloud, prior['cpu'] // prior['gpu']),
                source_sha256=sources, plan_path=str(timing.TASK / f'{stem}plan_{marker}.json'),
                receipt_path=str(timing.TASK / f'{stem}submission_{marker}.json'),
                local_report=str(timing.TASK / f'{stem}observations_{marker}.json'))
    for key in ('plan_path', 'receipt_path', 'local_report'):
        if Path(plan[key]).exists():
            raise ValueError('Probe marker already used: ' + plan[key])
    return plan


def release(client, owner, code, reader):
    proof = verify_release(client, owner, code, reader)
    if code == 0:
        report = json.loads(Path(owner['local_report']).read_bytes())
        if (not report['execution_completed'] or report['plan_sha256'] != owner['matrix_sha256'] or
                [{k: r[k] for k in spec} for spec, r in zip(owner['cells'], report['cells'], strict=True)] != owner['cells']):
            raise ValueError('Incomplete or foreign native backward observations')
        owner['observations_sha256'] = timing.sha256(owner['local_report'])
    owner.update(freeze_released=True, source_release_evidence=proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marker', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only', action='store_true', help='Prepare and inspect locally without platform access')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = prepare(args.marker)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers

    print(json.dumps(execute(plan, False, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks,
                             get_rjob_client(), worker_entry='probe_native_backward.py', release=release), indent=2))


if __name__ == '__main__':
    main()
