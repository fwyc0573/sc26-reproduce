"""Read the registered CPU preparation and size the long fit screen's inputs; no device or submission."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from context_operands import protocol
from probe_target_model_constructors import expected_control, fit_argument_readback, te_stage_matches
import target_dense_timing_matrix as timing
from target_timing_cases import FIT_LADDER, FIT_STEPS, fit_case, fit_cpu_paths, training_arguments


def bound_arguments(case, window, readiness, report):
    """Resolve the registered child and verify the bytes named by its aggregate, offline."""
    name = case.name
    from target_timing_cases import check_operand_identity
    timing.require(isinstance(report, dict), f'{name}: CPU preparation must be an object')
    check_operand_identity(window, report)
    timing.require(report.get('case') == name, f'{name}: foreign CPU preparation case')
    child = report.get('native_cpu_preparation')
    timing.require(isinstance(child, dict), f'{name}: native_cpu_preparation must be an object')
    timing.require(isinstance(child.get('report'), str) and child['report'].strip(),
                   f'{name}: native_cpu_preparation.report must be a nonempty path string')
    source = timing.execution_source_hashes(report.get('source_sha256'))
    timing.require(isinstance(source, dict), f'{name}: source_sha256 must be an object')
    # An exclusive publication may have retried its argument producer under a
    # new directory. Follow the aggregate's actual binding in this case's tree.
    location = Path(child['report'])
    if not window.is_memory_pilot:
        timing.require(location.is_relative_to(readiness.parent.resolve()),
                       f'{name}: missing or foreign worker-readable argument receipt: {location}')
    try:
        arguments = location.resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError(f'{name}: unreadable or looping worker-readable argument receipt: {location}') from exc
    if window.is_memory_pilot:
        from memory_pilot import check_argument_source
        check_argument_source(window, report, arguments)
    timing.require((window.is_memory_pilot or arguments.is_relative_to(readiness.parent.resolve())) and
                   arguments == case.evidence(arguments.parent)['cpu_qualification'] and arguments.is_file(),
                   f'{name}: missing or foreign worker-readable argument receipt: {arguments}')
    argument_report = json.loads(arguments.read_bytes())
    timing.require(isinstance(argument_report, dict), f'{name}: argument receipt must be an object')
    checksum = timing.sha256(arguments)
    timing.require(child.get('report') == str(arguments) and child.get('report_sha256') == checksum and
                   source.get(str(arguments)) == checksum and argument_report.get('case') == name,
                   f'{name}: foreign or changed CPU argument receipt')
    return arguments, checksum


def read_shape(name, *, memory_marker=None):
    case, depth = fit_case(name)
    _, readiness = fit_cpu_paths(name, memory_marker=memory_marker)
    timing.require(readiness.is_file(), f'{name}: missing worker-readable CPU preparation: {readiness}')
    report = json.loads(readiness.read_bytes())
    window = case.operand_window(FIT_STEPS, memory_marker=memory_marker)
    arguments, checksum = bound_arguments(case, window, readiness, report)
    source = timing.execution_source_hashes(report.get('source_sha256', {}))
    timing.verify_readable((arguments, readiness))
    timing.require(report.get('passed') is True and report.get('execution_completed') is True
                   and report.get('case') == name and report.get('target_source') == str(timing.TARGET)
                   and source.get(str(case.configuration)) == timing.sha256(case.configuration)
                   and all(timing.verify_hashes(source).values()),
                   f'{name}: CPU argument receipt, frozen configuration or readiness sources changed')
    argv = training_arguments(case, None)
    constructors = report.get('constructors', {})
    stages = constructors.get('stages', [])
    timing.require(constructors.get('case') == name and constructors.get('passed') is True
                   and constructors.get('execution_completed') is True and constructors.get('arguments') == argv
                   and constructors.get('resolved_configuration') == expected_control(case)
                   and [s.get('rank') for s in stages] == list(range(case.world))
                   and all(te_stage_matches(s, case, s['rank'], argv) and s['layers'] * case.pp == depth
                           and type(s.get('parameters')) is int and s['parameters'] > 0 for s in stages),
                   f'{name}: missing or inconsistent all-rank constructor readback at depth {depth}')
    values = constructors.get('resolved_fit_arguments', {})
    observed = fit_argument_readback(case, SimpleNamespace(**{
        flag.removeprefix('--').replace('-', '_'): value for flag, value in values.items()}))
    # Logical wire payload: count only sends on disk and only receives in device preload.
    cp_sends = cp_receives = 0
    if case.cp > 1:
        wire = protocol(case)
        for rank in range(case.world):
            sends = receives = 0
            for phase in wire.rounds:
                for mb in range(case.microbatches):
                    for ep in wire.expected(rank, 0, phase, mb):
                        if ep['comm_func'] == 'isend':
                            sends += ep['payload_bytes']
                        else:
                            receives += ep['payload_bytes']
            cp_sends += sends
            if rank:
                timing.require(receives == cp_receives, f'{name}: unequal CP receive payload per rank')
            cp_receives = receives
    selected = case.strict_sample_ranks()
    last = selected[-1]
    timing.require(last % 2 == 1, f'{name}: last pipeline stage does not end on an odd rank')
    return dict(case=name, layers=depth, selected_ranks=list(selected), constructors=stages,
                pipeline_receives_per_rank_step=[case.pipeline_receives_per_step(r) for r in range(case.world)],
                resolved_arguments=observed, cpu_arguments_path=str(arguments), cpu_arguments_sha256=checksum,
                cpu_readiness_path=str(readiness), cpu_readiness_sha256=timing.sha256(readiness),
                two_step_cp_store_bytes=FIT_STEPS * cp_sends, cp_receive_bytes_per_rank_step=cp_receives)


def check_pilot_operands(name, task=None, *, memory_marker=None, recording_marker=None):
    """Check the same local release that strict replay requires, without opening its cloud blocks."""
    from context_operands import admit, require_owner_release, require_release
    case, _ = fit_case(name)
    window = case.operand_window(FIT_STEPS, memory_marker=memory_marker, recording_marker=recording_marker)
    task = task or timing.TASK
    if recording_marker is not None:
        from operand_pilot_evidence import CheckoutBinding
        task = CheckoutBinding.task_directory(task)
    else:
        task = Path(task).absolute()
    evidence = window.evidence(task)
    if recording_marker is not None:
        for key in ('native_business', 'qualification', 'qualification_submission', 'native_submission', 'native_verified'):
            CheckoutBinding.local_receipt(task, evidence[key])
    for key in ('native_business', 'qualification', 'qualification_submission'):
        timing.require(evidence[key].is_file(), f'{name}: missing {key} for pilot{FIT_STEPS}: {evidence[key]}')
    business, qualification, owner = (evidence[key].read_bytes() for key in
                                        ('native_business', 'qualification', 'qualification_submission'))
    from target_timing_cases import check_operand_identity
    recorded, qualified, released = map(json.loads, (business, qualification, owner))
    check_operand_identity(window, recorded, qualified, released)
    digest = sha256(business).hexdigest()
    checkout = None
    if recording_marker is not None:
        producer = released.get('native_submission')
        timing.require(isinstance(producer, str), 'Missing recorded native submission')
        checkout = CheckoutBinding.for_task(Path(producer).parent, task)
        timing.require(checkout.recorded_receipt(evidence['native_submission']) == producer,
                       'Foreign recorded native submission')
        config_key = checkout.recorded_source(window.configuration)
        local_config = timing._checked_local_source(checkout.local_source(config_key))
    if window.context_operands:
        admit(window, recorded, qualified, digest, 'all', checkout=checkout)
    else:
        timing.require(all(r.get('case') == name and r.get('pilot_steps') == window.steps
                           and r.get('execution_completed') for r in (recorded, qualified))
                       and recorded.get('qualified_native_operands') and qualified.get('passed')
                       and qualified.get('native_directory') == str(window.native_directory())
                       and qualified.get('native_business_sha256') == digest
                       and qualified.get('total_rank_steps') == recorded.get('total_rank_steps') == window.world * window.steps,
                       f'{name}: missing or foreign pilot operand qualification')
    from probe_target_model_constructors import check_qualified_attention
    for key in ('native_submission', 'native_verified'):
        timing.require(evidence[key].is_file(), f'{name}: missing {key} for pilot{FIT_STEPS}')
    owner_bytes, verifier_bytes = (evidence[key].read_bytes() for key in ('native_submission', 'native_verified'))
    native_owner, native_verified = map(json.loads, (owner_bytes, verifier_bytes))
    timing.require(isinstance(native_owner, dict) and isinstance(native_verified, dict), 'Invalid native release receipts')
    check_operand_identity(window, native_owner, native_verified)
    if recording_marker is not None:
        message = f'{name}: frozen two-step configuration mismatch'
        timing.require(local_config.is_file(), message)
        config_sha = timing.sha256(local_config)
        pins = timing.execution_source_hashes(native_owner.get('source_sha256'))
        timing.require(recorded.get('configuration_sha256') == native_owner.get('configuration_sha256') == config_sha
                       and isinstance(pins, dict) and pins.get(config_key) == config_sha, message)
    if window.is_memory_pilot:
        from memory_pilot import check_native_release
        check_native_release(window, evidence, recorded, native_owner, native_verified, released)
    timing.check_frozen_native_inputs(window, evidence, native_owner, native_verified, released,
                                      owner_bytes=owner_bytes, business_digest=digest, verifier_bytes=verifier_bytes)
    check_qualified_attention(window, recorded, qualified, native_owner=native_owner,
                              native_verified=native_verified, submitted=released)
    checksums = {k: sha256(data).hexdigest() for k,data in (
        ('native_business', business), ('native_submission', owner_bytes), ('native_verified', verifier_bytes),
        ('qualification', qualification), ('qualification_submission', owner))}
    if window.context_operands:
        require_owner_release(window, released, 'all', native_business_sha=digest)
    else:
        require_release(window, released, checksums['qualification'], 'all')
    return ({'native_business': recorded, 'native_submission': native_owner, 'native_verified': native_verified,
             'qualification': qualified, 'qualification_submission': released}, checksums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', help='Default: inspect both members of each registered rung in ladder order')
    parser.add_argument('--check-pilot-operands', action='store_true', help='Also require the released two-step pilot')
    options = parser.parse_args()
    names = [options.case] if options.case else [name for _, pair in FIT_LADDER for name in pair]
    result = []
    for name in names:
        result.append(read_shape(name))
        if options.check_pilot_operands:
            check_pilot_operands(name)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
