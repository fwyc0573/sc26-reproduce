"""Optional upstream full structural capture and case-specific CPU wire qualification.

These are inputs to the CP2 recorder, with their ordinary identities. No screen child,
shortened operand or measurement enters the structural or CPU readiness slot.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from context_operands import source_paths
from prepare_target_dense_overlap_timing_cpu import source_manifest
from submit_target_native_timing import execute
from submit_target_overlap_operands import prepare_plan, release_operands, validate_control_readiness
import target_dense_timing_matrix as timing


def mirror_path(plan):
    return Path(plan['plan_path']).with_suffix('.structural')


def stage():
    # On the structural worker, publish only small, hash-checked sidecars to the shared host
    # checkout. The controller never accesses worker cloud paths or pre-releases a recorder.
    from run_target_overlap_operands import main
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    options = parser.parse_args()
    plan = json.loads(options.plan.read_bytes())
    timing.require(plan.get('capture_exchanges') and not plan.get('pilot_steps'), 'Expected full structural capture')
    main()
    report = json.loads(Path(plan['local_report']).read_bytes())
    dest = mirror_path(plan) / 'samples'
    dest.mkdir(parents=True, exist_ok=False)
    for rank in report['ranks']:
        for field in ('report', 'trace'):
            src = Path(rank[field])
            src.relative_to(plan['cloud_directory'])
            dst = dest / src.name
            shutil.copyfile(src, dst)
            timing.require(timing.sha256(dst) == rank[field + '_sha256'], 'Staged structural evidence changed')


def run_gate(case, directory, scratch):
    probe = Path(__file__).with_name('probe_context_operands.py')
    # Keep all fixture copies and caches off the cloud and out of the checkout.
    with TemporaryDirectory(dir=scratch, prefix='wire-') as tmp:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   CUDA_DEVICE_MAX_CONNECTIONS='1', TMPDIR=tmp, OMP_NUM_THREADS='1', MASTER_ADDR='127.0.0.1',
                   PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET, timing.ROOT / 'megatron-sim-engine'))))
        completed = subprocess.run([timing.PYTHON, '-B', str(probe), '--directory', str(Path(tmp) / 'blocks'),
                                    '--structural-directory', str(directory)], cwd=tmp, env=env, check=True,
                                   stdout=subprocess.PIPE, text=True)
        # Gloo and the negative controls can write progress on stdout before the final JSON.
        start = completed.stdout.rfind('\n{\n')
        gate = json.loads(completed.stdout[start + 1:])
    timing.require(gate['passed'] and gate['structural']['ranks'] == case.world and
                   all(gate[k] == case.steps * case.world for k in ('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps')),
                   'Incomplete structural or BF16 wire qualification')
    return gate


def prepare_wire(case, shape, platform, scratch):
    timing.require(case.context_operands and case.pilot_steps is None, 'Wire gates require the full registered CP case')
    scratch = Path(scratch).resolve()
    scratch.relative_to('/data/ycfeng/tmp')
    scratch.mkdir(parents=True, exist_ok=True)
    arg = Path(shape['cpu_arguments_path'])
    generic = Path(shape['cpu_readiness_path'])
    plan = prepare_plan(case, arg, exchanges=True)
    directory = mirror_path(plan)
    timing.require(not directory.exists(), f'Structural staging slot already occupied: {directory}')
    scripts = timing.task_module_sources([Path(__file__), Path(__file__).with_name('probe_context_operands.py'),
                                          Path(__file__).with_name('probe_context_copy.py')])
    paths = scripts | set(source_paths(case, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'))
    previous = dict(plan['source_sha256'])
    plan['source_sha256'] = source_manifest(paths | {generic}, [{'source_sha256': previous}])
    execute(plan, False, *platform, worker_entry=Path(__file__).name, release=release_operands)
    owner = json.loads(Path(plan['receipt_path']).read_bytes())
    verified = json.loads(Path(plan['verified_path']).read_bytes())
    timing.require(owner['freeze_released'] and owner['terminal']['phase'] == 'Succeeded' and owner['owner_exit_code'] == 0
                   and verified['passed'] and verified['business_sha256'] == timing.sha256(plan['local_report']),
                   'Missing released structural capture')
    gate = run_gate(case, directory, scratch)
    readiness = json.loads(generic.read_bytes())
    paths = [Path(plan[k]) for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')]
    readiness.update(context_operand_gates=case.context_operands, pilot_steps=None, wire_gate=gate,
                     source_sha256=source_manifest(paths + list((directory / 'samples').iterdir()), [readiness, plan]))
    validate_control_readiness(case, readiness, arg)
    timing.write_json(case.evidence()['readiness'], readiness, exclusive=True)


if __name__ == '__main__':
    stage()
