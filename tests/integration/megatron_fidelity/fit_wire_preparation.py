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


def run_gate(case, directory, scratch, business=None):
    probe = Path(__file__).with_name('probe_context_operands.py')
    # Keep all fixture copies and caches off the cloud and out of the checkout.
    with TemporaryDirectory(dir=scratch, prefix='wire-') as tmp:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   CUDA_DEVICE_MAX_CONNECTIONS='1', TMPDIR=tmp, OMP_NUM_THREADS='1', MASTER_ADDR='127.0.0.1',
                   PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET, timing.ROOT / 'megatron-sim-engine'))))
        completed = subprocess.run([timing.PYTHON, '-B', str(probe), '--directory', str(Path(tmp) / 'blocks'),
                                    '--structural-directory', str(directory),
                                    *(['--structural-business', str(business)] if business else [])], cwd=tmp, env=env, check=True,
                                   stdout=subprocess.PIPE, text=True)
        # Gloo and the negative controls can write progress on stdout before the final JSON.
        start = completed.stdout.rfind('\n{\n')
        gate = json.loads(completed.stdout[start + 1:])
    timing.require(gate['passed'] and gate['structural']['ranks'] == case.world and
                   all(gate[k] == case.steps * case.world for k in ('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps')),
                   'Incomplete structural or BF16 wire qualification')
    return gate


def released_structural_plan(case):
    """Use the released 15-step observation at its producer's host mirror, never a pilot store."""
    from submit_target_dense_timing_matrix import receipt_roots
    from submit_target_overlap_operands import TARGET_COMMIT
    local = timing.TASK / f'{case.prefix}_exchanges_{case.native_marker}_plan.json'
    plan = json.loads(local.read_bytes())
    producer = Path(plan['plan_path'])
    timing.require(producer.parent in receipt_roots(timing.TASK) and producer.name == local.name and
                   timing.sha256(producer) == timing.sha256(local) and plan['case'] == case.name and
                   plan['capture_exchanges'] and not plan.get('pilot_steps') and plan['marker'] == case.native_marker and
                   plan['configuration_sha256'] == timing.sha256(case.configuration) and
                   plan['target_source'] == str(timing.TARGET) and plan['target_commit'] == TARGET_COMMIT and
                   all(Path(plan[k]).parent == producer.parent for k in ('receipt_path', 'verified_path', 'local_report')),
                   'Missing or foreign full structural plan')
    return plan


def checked_structural_release(plan):
    owner = json.loads(Path(plan['receipt_path']).read_bytes())
    verified = json.loads(Path(plan['verified_path']).read_bytes())
    timing.require(all(owner[k] == plan[k] for k in ('case', 'marker', 'plan_path', 'receipt_path', 'local_report',
                                                     'verified_path', 'cloud_directory', 'configuration_sha256')) and
                   owner['matrix_sha256'] == timing.sha256(plan['plan_path']) and owner['freeze_released'] is True and
                   owner['terminal']['phase'] == 'Succeeded' and owner['owner_exit_code'] == 0 and
                   verified['passed'] is True and verified['release_evidence'] == owner['source_release_evidence'] and
                   verified['business_sha256'] == timing.sha256(plan['local_report']),
                   'Missing released structural capture')


def check_wire_proof(case, readiness):
    plan = released_structural_plan(case)
    checked_structural_release(plan)
    release = {k: plan[k] for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')}
    gate = readiness['wire_gate']
    business = json.loads(Path(plan['local_report']).read_bytes())
    structural = dict(business['exchanges'], ranks=case.world, endpoint_rows=2 * business['exchanges']['matched_transfers'])
    hashes = readiness['source_sha256']
    from target_timing_cases import FIT_STEPS
    from memory_pilot import digest
    timing.require(readiness.get('structural_release') == release and gate['passed'] is True and
                   gate['structural'] == structural and all(gate[k] == case.steps * case.world for k in
                   ('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps')) and
                   all(gate[k] == FIT_STEPS * case.world for k in ('pilot_native_steps', 'pilot_strict_steps')) and
                   digest(gate['qualification_sha256']) and gate['loss'] == dict(reduced_input_and_output_exact=True,
                       differentiated_loss_unchanged=True, only_failed_field='returned_loss', non_last_empty=True) and
                   all(hashes.get(path) == timing.sha256(path) for path in release.values()) and
                   all(hashes.get(str(mirror_path(plan) / 'samples' / Path(row[field]).name)) == row[field + '_sha256']
                       for row in business['ranks'] for field in ('report', 'trace')), 'Foreign full structural/wire proof')


def prepare_wire(case, shape, platform, scratch, *, window=None):
    timing.require(case.context_operands and case.pilot_steps is None, 'Wire gates require the full registered CP case')
    scratch = Path(scratch).resolve()
    scratch.relative_to('/data/ycfeng/tmp')
    scratch.mkdir(parents=True, exist_ok=True)
    arg = Path(shape['cpu_arguments_path'])
    generic = Path(shape['cpu_readiness_path'])
    scripts = timing.task_module_sources([Path(__file__), Path(__file__).with_name('probe_context_operands.py'),
                                          Path(__file__).with_name('probe_context_copy.py')], include_memory=True)
    packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    paths = scripts | set(source_paths(case, timing.TARGET, packages)) | {generic}
    if window and window.is_memory_pilot:
        plan = released_structural_plan(case)
        # Freeze the historical evidence bytes, the pinned target/runtime that produced
        # them, and the current gate code. Re-run the gate; do not relabel old readiness.
        historical = {p: d for p, d in plan['source_sha256'].items()
                      if Path(p).is_relative_to(timing.TARGET) or Path(p).is_relative_to(packages)}
        inputs = source_manifest(paths, [dict(source_sha256=historical)])
    else:
        plan = prepare_plan(case, arg, exchanges=True)
        directory = mirror_path(plan)
        timing.require(not directory.exists(), f'Structural staging slot already occupied: {directory}')
        plan['source_sha256'] = source_manifest(paths, [plan])
        execute(plan, False, *platform, worker_entry=Path(__file__).name, release=release_operands)
        inputs = plan['source_sha256']
    directory = mirror_path(plan)
    checked_structural_release(plan)
    readiness = json.loads(generic.read_bytes())
    paths = [Path(plan[k]) for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')]
    inputs = source_manifest(paths + list((directory / 'samples').iterdir()), [readiness, dict(source_sha256=inputs)])
    gate = run_gate(case, directory, scratch, plan['local_report'] if window and window.is_memory_pilot else None)
    readiness.update(context_operand_gates=case.context_operands, pilot_steps=window.steps if window and window.is_memory_pilot else None, wire_gate=gate,
                     source_sha256=inputs)
    if window and window.is_memory_pilot:
        readiness['structural_release'] = {k: plan[k] for k in ('plan_path','receipt_path','verified_path','local_report')}
    validate_control_readiness(case, readiness, arg, window=window if window and window.is_memory_pilot else None)
    timing.write_json((window or case).evidence()['readiness'], readiness, exclusive=True)


if __name__ == '__main__':
    stage()
