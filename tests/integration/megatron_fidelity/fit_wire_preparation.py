"""Optional upstream full structural capture and case-specific CPU wire qualification.

These are inputs to the CP2 recorder, with their ordinary identities. No screen child,
shortened operand or measurement enters the structural or CPU readiness slot.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from context_operands import protocol, seal, source_paths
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


def qualification_path(window, checksum):
    from memory_pilot import digest
    timing.require(digest(checksum), 'Invalid scaled qualification digest')
    return window.evidence(timing.TASK)['readiness'].with_suffix(f'.{checksum}.qualification.json')


def result_path(window, checksum):
    from memory_pilot import digest
    timing.require(digest(checksum), 'Invalid scaled result digest')
    return window.evidence(timing.TASK)['readiness'].with_suffix(f'.{checksum}.result.json')


def scaled_configuration(case):
    frozen = json.loads(case.configuration.read_bytes())
    frozen['case'] = 'cpu_pair'
    argv = frozen['arguments']
    for flag, value in {'--seq-length': 8, '--num-attention-heads': 1, '--hidden-size': 2,
                        '--micro-batch-size': 2, '--global-batch-size': 8}.items():
        argv[argv.index(flag) + 1] = str(value)
    return frozen


def wire_sources(case):
    packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    return source_paths(case, timing.TARGET, packages)


def wire_programs():
    return timing.task_module_sources([Path(__file__).with_name(name) for name in
        ('probe_context_operands.py', 'probe_context_copy.py', 'fit_wire_preparation.py')], include_memory=True)


def outcome_sources(case):
    return {str(p): timing.sha256(p) for p in sorted(wire_programs() | set(wire_sources(case)))}


def refusal_diagnostics(case):
    # Inventory of controls that must actually refuse before this proof can be released.
    diagnostics = {'defined bit': 'defined local send differs', 'short invocation': 'live round 0',
        'timed send inventory': 'rank inventory changed', 'swapped live rounds': 'live round 1',
        'pilot timed replay': 'pilot is for strict replay only', 'pilot qualification': 'qualification window mismatch',
        'pilot readiness': 'wrong pilot window in CPU readiness', 'unreleased qualification': 'qualification is not the released',
        'unresolved defined lanes': 'unsupported resolved layout', 'missing final gradient': 'missing endpoint: backward dkv irecv',
        'unused record': 'unexpected endpoint: extra record', 'file byte': 'changed wire bytes', 'unused wire byte': 'peer wire mismatch',
        'unreferenced stored block': 'unreferenced stored block', 'changed defined lanes': 'protocol or lane rule changed',
        'loss on non-last stage': 'Invalid returned loss dictionary for last_stage=False'}
    diagnostics.update({
        **{field: f'unexpected endpoint ({field});' for field in ('destination_rank', 'round', 'role')},
        'swapped equal-shape rounds': 'unexpected endpoint (role,round);',
        'pilot at formal qualification planner': 'pilot native receipt at formal qualification planner',
        'pilot at formal timing matrix': 'pilot native receipt at formal timing matrix',
        'ticket 02 receipt': 'structural exchange capture has no operand inventory',
        'missing manifest': 'missing wire manifest', 'wrong case': 'wrong case in wire qualification',
        'stale manifest': 'stale wire qualification business digest', 'changed protocol': 'wire manifest mismatch: protocol',
        'changed manifest lanes': 'wire manifest mismatch: partial_local_send', 'changed binding': 'wire manifest mismatch: ranks',
        'structural-only': 'native operands not qualified', 'pilot': 'native window mismatch',
    })
    for path, policy in wire_sources(case).items():
        if policy == 'gating':
            name = 'case.json' if path == case.configuration else path.name
            diagnostics['changed source ' + name] = f'missing or changed recorded source: {name} at '
    return diagnostics


def check_refusals(case, gate):
    required = refusal_diagnostics(case)
    refusals = gate.get('refusals')
    timing.require(isinstance(refusals, dict) and refusals.keys() == required.keys() and
                   all(isinstance(reason, str) and required[key] in reason and
                       sum(token in reason for token in required.values()) == 1 for key, reason in refusals.items()) and
                   len(set(refusals.values())) == len(required),
                   'Incomplete scaled wire refusals')


def check_outcome(case, gate, manifest, hashes):
    # Everything the reader needs from the ephemeral fixture is part of the final result.
    frozen = scaled_configuration(case)
    expected_sources = outcome_sources(case)
    scaled_sources = dict(manifest['sources'])
    config_path, = [p for p in scaled_sources if Path(p).name == 'fixture.json']
    config_sha = hashlib.sha256(json.dumps(frozen).encode()).hexdigest()
    timing.require(gate['scaled_configuration'] == frozen and scaled_sources.pop(config_path) == config_sha and
                   scaled_sources == {str(p): expected_sources[str(p)] for p in wire_sources(case) if p != case.configuration} and
                   gate['source_sha256'] == expected_sources and all(hashes.get(p) == v for p, v in expected_sources.items()),
                   'Foreign scaled configuration or wire sources')
    spec = protocol(case)
    per_step = case.world * case.microbatches * spec.invocations * sum(map(len, spec.rounds.values()))
    blocks = per_step * case.steps
    cost = gate['timed_host_cost']
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)
    timing.require(gate['blocks'] == blocks and cost.get('clock') == 'perf_counter_ns' and
                   cost.get('exchanges') == per_step * (case.steps - 5) and cost.get('fixture_payload_bytes') == 64 and
                   cost.get('timed_block_reads') == {'irecv': blocks} and all(
                       finite(cost.get(k)) and cost[k] > 0 for k in
                       ('pre_execute_median_us', 'post_execute_median_us', 'exchange_minus_execute_median_us')) and
                   finite(cost.get('in_clock_two_direct_wrappers_median_us')), 'Incomplete scaled wire blocks or timed host costs')



def run_gate(case, directory, scratch, business, window):
    probe = Path(__file__).with_name('probe_context_operands.py')
    # Keep all fixture copies and caches off the cloud and out of the checkout.
    with TemporaryDirectory(dir=scratch, prefix='wire-') as tmp:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   CUDA_DEVICE_MAX_CONNECTIONS='1', TMPDIR=tmp, OMP_NUM_THREADS='1', MASTER_ADDR='127.0.0.1',
                   PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET, timing.ROOT / 'megatron-sim-engine'))))
        env.update(window.worker_environment)
        completed = subprocess.run([timing.PYTHON, '-B', str(probe), '--directory', str(Path(tmp) / 'blocks'),
                                    '--structural-directory', str(directory), '--case', case.name,
                                    '--structural-business', str(business)], cwd=tmp, env=env, check=True,
                                   stdout=subprocess.PIPE, text=True)
        # Gloo and the negative controls can write progress on stdout before the final JSON.
        start = completed.stdout.rfind('\n{\n')
        gate = json.loads(completed.stdout[start + 1:])
        for kind, destination in [('qualification', qualification_path), ('result', result_path)]:
            digest = gate[kind + '_sha256']
            scaled = Path(tmp) / 'blocks' / (kind + '.json')
            raw = scaled.read_bytes()
            timing.require(hashlib.sha256(raw).hexdigest() == digest, 'Changed scaled wire ' + kind)
            path = destination(window, digest)
            if not path.exists():
                timing.write_json(path, json.loads(raw), exclusive=True)
            timing.require(timing.sha256(path) == digest, 'Changed persisted wire ' + kind)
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
                   (not case.attention_deterministic or plan.get('attention_environment') == case.attention_environment) and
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
    from probe_target_model_constructors import check_attention, check_recorded_attention
    from memory_pilot import digest
    from target_timing_cases import FIT_STEPS

    window = case.operand_window(readiness.get('pilot_steps'), memory_marker=readiness.get('memory_marker'),
                                 recording_marker=readiness.get('recording_marker'))
    # Only these two unmarked default receipts predate the durable wire qualification.
    historical = {'dense_te_cp2': '22bc0d218dcc6223b5cbba4a83dc567b3a00a973fa699e8a4b63e5fca28574ea',
                  'dense_te_cp2_s4096_pp4': 'f7adc0f0bca97bf4029d7be618fa67ad3eec2c074dcda175043428988a840f4c'}
    if 'structural_release' not in readiness and not window.requires_attention_readback:
        timing.require(historical.get(case.name) == seal(readiness), 'Foreign historical wire readiness')
        return
    gate = readiness['wire_gate']
    timing.require(readiness.get('case') == gate.get('case') == case.name and
                   gate.get('configuration_sha256') == timing.sha256(case.configuration), 'Foreign wire gate case/configuration')
    setting = gate.get('attention_setting')
    check_attention(window, setting, modules=False)
    timing.require(setting.get('dispatch_deterministic') is case.attention_deterministic, 'Foreign wire attention dispatch')
    plan = released_structural_plan(case)
    checked_structural_release(plan)
    release = {k: plan[k] for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')}
    business = json.loads(Path(plan['local_report']).read_bytes())
    structural = dict(business['exchanges'], ranks=case.world, endpoint_rows=2 * business['exchanges']['matched_transfers'])
    hashes = readiness['source_sha256']
    timing.require(gate.get('structural_business_sha256') == timing.sha256(plan['local_report']),
                   'Foreign structural business in wire gate')
    path = qualification_path(window, gate['qualification_sha256'])
    raw = path.read_bytes()
    timing.require(hashes.get(str(path)) == hashlib.sha256(raw).hexdigest() == gate['qualification_sha256'],
                   'Changed persisted wire qualification')
    qualified = json.loads(raw)
    manifest = qualified['context_manifest']
    origin = {k: gate[k] for k in ('case', 'configuration_sha256', 'structural_business_sha256', 'attention_setting')}
    spec = protocol(case)
    timing.require(qualified.get('wire_origin') == origin and qualified['passed'] is True and
                   qualified['execution_completed'] is True and qualified['case'] == manifest['case'] == 'cpu_pair' and
                   qualified['pilot_steps'] is manifest['pilot_steps'] is None and
                   digest(qualified['native_business_sha256']) and
                   qualified['native_business_sha256'] == manifest['native_business_sha256'] and
                   all(manifest.get(k) == v for k, v in spec.registration.items()) and
                   [r['rank'] for r in manifest['ranks']] == list(range(case.world)) and all(
                       r['group'] == spec.members(r['rank']) and digest(r['audit_sha256']) and
                       len(r['steps']) == case.steps and all(map(digest, r['steps'])) for r in manifest['ranks']),
                   'Foreign or incomplete scaled wire qualification')
    check_recorded_attention(case, business, modules=False)
    for row in business['ranks']:
        check_recorded_attention(case, row)
    timing.require(business['case'] == case.name and
                   readiness.get('structural_release') == release and gate['passed'] is True and
                   gate['structural'] == structural and all(gate[k] == case.steps * case.world for k in
                   ('native_steps', 'strict_steps', 'timed_steps', 'timing_off_steps')) and
                   all(gate[k] == FIT_STEPS * case.world for k in ('pilot_native_steps', 'pilot_strict_steps')) and
                   gate['loss'] == dict(reduced_input_and_output_exact=True,
                       differentiated_loss_unchanged=True, only_failed_field='returned_loss', non_last_empty=True) and
                   all(hashes.get(path) == timing.sha256(path) for path in release.values()) and
                   all(hashes.get(str(mirror_path(plan) / 'samples' / Path(row[field]).name)) == row[field + '_sha256']
                       for row in business['ranks'] for field in ('report', 'trace')), 'Foreign full structural/wire proof')

    path = result_path(window, gate['result_sha256'])
    raw = path.read_bytes()
    timing.require(hashes.get(str(path)) == hashlib.sha256(raw).hexdigest() == gate['result_sha256'] and
                   seal(json.loads(raw)) == seal({k: v for k, v in gate.items() if k != 'result_sha256'}),
                   'Changed persisted final wire result')
    check_refusals(case, gate)
    check_outcome(case, gate, manifest, hashes)


def prepare_wire(case, shape, platform, scratch, *, window=None):
    timing.require(case.context_operands and case.pilot_steps is None, 'Wire gates require the full registered CP case')
    scratch = Path(scratch).resolve()
    scratch.relative_to('/data/ycfeng/tmp')
    scratch.mkdir(parents=True, exist_ok=True)
    arg = Path(shape['cpu_arguments_path'])
    generic = Path(shape['cpu_readiness_path'])
    paths = wire_programs() | set(wire_sources(case)) | {generic}
    packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    marked = window is not None and window.operand_purpose is not None
    if window is not None:
        timing.require(window.name == case.name and window.attention_deterministic is case.attention_deterministic,
                       'Foreign wire preparation window')
    # A retry after the wire fixture failed can resume its own released structural capture.
    prior = timing.TASK / f'{case.prefix}_exchanges_{case.native_marker}_plan.json'
    if marked or (case.attention_deterministic and prior.exists()):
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
    gate = run_gate(case, directory, scratch, plan['local_report'], window or case)
    inputs[str(qualification_path(window or case, gate['qualification_sha256']))] = gate['qualification_sha256']
    inputs[str(result_path(window or case, gate['result_sha256']))] = gate['result_sha256']
    readiness.update(context_operand_gates=case.context_operands, pilot_steps=window.steps if marked else None, wire_gate=gate,
                     source_sha256=inputs)
    readiness['structural_release'] = {k: plan[k] for k in ('plan_path', 'receipt_path', 'verified_path', 'local_report')}
    validate_control_readiness(case, readiness, arg, window=window if marked else None)
    timing.write_json((window or case).evidence(timing.TASK)['readiness'], readiness, exclusive=True)


if __name__ == '__main__':
    stage()
