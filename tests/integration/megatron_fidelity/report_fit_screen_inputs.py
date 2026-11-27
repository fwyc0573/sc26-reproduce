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


def read_shape(name, *, memory_marker=None):
    case, depth = fit_case(name)
    _, readiness = fit_cpu_paths(name, memory_marker=memory_marker)
    timing.require(readiness.is_file(), f'{name}: missing worker-readable CPU preparation: {readiness}')
    report = json.loads(readiness.read_bytes())
    from target_timing_cases import check_operand_identity
    window = case.operand_window(FIT_STEPS, memory_marker=memory_marker)
    check_operand_identity(window, report)
    source = report.get('source_sha256', {})
    child = report.get('native_cpu_preparation', {})
    # An exclusive publication may have retried its argument producer under a
    # new directory. Follow the aggregate's actual binding in this case's tree.
    arguments = Path(child.get('report', '')).resolve()
    if window.is_memory_pilot:
        from memory_pilot import check_argument_source
        check_argument_source(window, report, arguments)
    timing.require((window.is_memory_pilot or arguments.is_relative_to(readiness.parent.resolve())) and
                   arguments == case.evidence(arguments.parent)['cpu_qualification'] and arguments.is_file(),
                   f'{name}: missing or foreign worker-readable argument receipt: {arguments}')
    timing.verify_readable((arguments, readiness))
    checksum = timing.sha256(arguments)
    timing.require(report.get('passed') is True and report.get('execution_completed') is True
                   and report.get('case') == name and report.get('target_source') == str(timing.TARGET)
                   and child.get('report') == str(arguments) and child.get('report_sha256') == checksum
                   and source.get(str(arguments)) == checksum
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


def check_pilot_operands(name, task=timing.TASK, *, memory_marker=None):
    """Check the same local release that strict replay requires, without opening its cloud blocks."""
    from context_operands import admit, require_release
    case, _ = fit_case(name)
    window = case.operand_window(FIT_STEPS, memory_marker=memory_marker)
    evidence = window.evidence(task)
    for key in ('native_business', 'qualification', 'qualification_submission'):
        timing.require(evidence[key].is_file(), f'{name}: missing {key} for pilot{FIT_STEPS}: {evidence[key]}')
    business, qualification, owner = (evidence[key].read_bytes() for key in
                                        ('native_business', 'qualification', 'qualification_submission'))
    from target_timing_cases import check_operand_identity
    recorded, qualified, released = map(json.loads, (business, qualification, owner))
    check_operand_identity(window, recorded, qualified, released)
    if window.is_memory_pilot:
        from memory_pilot import check_native_release
        check_native_release(window, evidence, recorded, json.loads(evidence['native_submission'].read_bytes()),
                             json.loads(evidence['native_verified'].read_bytes()), released)
        from probe_target_model_constructors import check_attention
        check_attention(window, recorded['attention_setting'], modules=False)
        timing.require(len(qualified['attention_settings']) == window.world, 'Missing qualified rank attention setting')
        for setting in qualified['attention_settings']:
            check_attention(window, setting)
    digest = sha256(business).hexdigest()
    if window.context_operands:
        admit(window, json.loads(business), json.loads(qualification), digest, 'all')
    else:
        recorded, qualified = json.loads(business), json.loads(qualification)
        timing.require(all(r.get('case') == name and r.get('pilot_steps') == window.steps
                           and r.get('execution_completed') for r in (recorded, qualified))
                       and recorded.get('qualified_native_operands') and qualified.get('passed')
                       and qualified.get('native_directory') == str(window.native_directory())
                       and qualified.get('native_business_sha256') == digest
                       and qualified.get('total_rank_steps') == recorded.get('total_rank_steps') == window.world * window.steps,
                       f'{name}: missing or foreign pilot operand qualification')
    require_release(window, json.loads(owner), sha256(qualification).hexdigest(), 'all')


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
