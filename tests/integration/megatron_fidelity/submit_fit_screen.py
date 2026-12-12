"""Sequence the registered memory ladder. Without --execute, only inspect local CPU inputs."""
import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

from context_operands import require_owner_release, require_release
from release_target_dense_timing_matrix import verify_release
from report_fit_screen_inputs import bound_arguments, check_pilot_operands, read_shape
from run_fit_screen_child import child, slots
from memory_pilot import MODE, header, require_header
from submit_target_dense_overlap_qualification import prepare_plan as qualify_plan, execute as qualify
from submit_target_dense_timing_matrix import inspect_job
from submit_target_native_timing import execute
from submit_target_overlap_operands import prepare_plan as record_plan, release_operands
import target_dense_timing_matrix as timing
from target_timing_cases import FIT_LADDER, FIT_STEPS, fit_case, fit_cpu_paths, fit_ladder, worker_recipe


def window(name, memory_marker=None):
    case, _ = fit_case(name)
    return case.operand_window(FIT_STEPS, memory_marker=memory_marker)


def descriptor(case, slot):
    mode, rep, rank = slot
    return dict(case=case.name, pilot_steps=case.steps, mode=mode, repetition=rep, rank=rank,
                **(header(case) if case.is_memory_pilot else {}))


def case_receipt(case, rows, dependencies):
    """Aggregate released worker verdicts, preserving each repetition and its actual evidence."""
    modes = {}
    for slot, row in zip(slots(case), rows, strict=True):
        timing.require(all(row.get(k) == v for k, v in descriptor(case, slot).items()), 'Foreign or reordered fit child')
        if case.is_memory_pilot:
            require_header(case, row)
        else:
            timing.require('purpose' not in row and 'receipt_version' not in row, 'Foreign fit protocol')
        verdict = row['verdict']
        timing.require(verdict in ('fit', 'nonfit', 'unverified'), 'Unknown fit child verdict')
        modes.setdefault((row['mode'], row['rank']), []).append(verdict)
    verdicts = set(v for values in modes.values() for v in values)
    straddles = [dict(mode=mode, rank=rank) for (mode, rank), values in modes.items() if {'fit', 'nonfit'} <= set(values)]
    verdict = ('indeterminate' if straddles else 'nonfit' if 'nonfit' in verdicts else
               'fit' if verdicts == {'fit'} else 'unverified')
    if case.is_memory_pilot and straddles:
        verdict = 'unverified'
    scope = ('Two-step deterministic numerical fit screen (sampled strict ranks); not formal fifteen-step qualification'
             if case.attention_deterministic else 'Memory fit screen only')
    return dict(case=case.name, pilot_steps=case.steps, **(header(case) if case.is_memory_pilot else {}), scope=scope, verdict=verdict,
                execution_completed=all(row.get('execution_completed') for row in rows), qualified_native_operands=False,
                dependencies=dependencies, straddles=straddles, children=rows)


def publish_incomplete(case, rows, dependencies, error, publish):
    reason = f'{type(error).__name__}: {error}'
    missing = [dict(**descriptor(case, slot), returncode=None, verdict='unverified', reason='Not released or not run')
               for slot in list(slots(case))[len(rows):]]
    receipt = case_receipt(case, rows + missing, dependencies)
    publish(case, dict(receipt, lifecycle_error=reason))


def walk(runner, publish, *, ladder=FIT_LADDER, memory_marker=None):
    rungs = []
    for depth, pair in ladder:
        # Admit the pair before committing GPU time to its first member.
        preparations = {}
        for name in pair:
            case = window(name, memory_marker)
            try:
                preparations[name] = runner.prepare(case)
            except Exception as error:
                publish_incomplete(case, [], {}, error, publish)
                raise
        results = []
        straddled = False
        for name in pair:
            case = window(name, memory_marker)
            rows, dependencies = [], {}
            try:
                dependencies = runner.record_and_release(case, preparations[name])
                for slot in slots(case):
                    rows.append(runner.measure(case, slot, dependencies))
            except Exception as error:
                publish_incomplete(case, rows, dependencies, error, publish)
                raise  # never submit past an unknown platform state or an unreleased prerequisite
            receipt = case_receipt(case, rows, dependencies)
            straddled |= bool(receipt['straddles'])
            results.append(dict(case=name, verdict=receipt['verdict'], receipt=publish(case, receipt)))
        decisions = {r['verdict'] for r in results}
        verdict = ('indeterminate' if 'indeterminate' in decisions else 'nonfit' if 'nonfit' in decisions else
                   'fit' if decisions == {'fit'} else 'unverified')
        if case.is_memory_pilot and len(pair) == 1:
            return dict(pilot_steps=FIT_STEPS, **header(case), scope='Single case memory fit screen', **results[0])
        if case.is_memory_pilot and straddled:
            verdict = 'unverified'
        rungs.append(dict(depth=depth, cases=results, verdict=verdict))
        if verdict in ('fit', 'unverified'):
            break
    return dict(pilot_steps=FIT_STEPS, rungs=rungs, verdict=rungs[-1]['verdict'], **(header(case) if case.is_memory_pilot else {}))


def ref(path):
    return {'path': str(path), 'sha256': timing.sha256(path)}


def release_measurement(client, owner, code, reader=inspect_job):
    terminal = verify_release(client, owner, code, reader)
    if code == 0:
        # The workload verdict is independent of the platform's successful collection/publication.
        report = json.loads(Path(owner['local_report']).read_bytes())
        timing.require(report['plan_sha256'] == owner['matrix_sha256'] and
                       all(report.get(k) == v for k, v in owner['child'].items()), 'Foreign fit worker result')
        planned = owner['child']
        case = window(planned['case'], planned.get('memory_marker'))
        from probe_target_model_constructors import check_attention
        observed = report['observed_attention_setting']
        check_attention(case, observed, modules=False)
        if 'environment' in planned or case.attention_deterministic:
            timing.require(planned.get('environment') == {'NVTE_ALLOW_NONDETERMINISTIC_ALGO': observed['environment']},
                           'Measured attention environment differs from plan')
        owner['measurement'] = ref(owner['local_report'])
    owner.update(freeze_released=True, source_release_evidence=terminal)


class Workers:
    def __init__(self, platform, validator_seconds, wire_scratch=None):
        timing.require(math.isfinite(validator_seconds) and validator_seconds > 0, 'Invalid validator deadline')
        self.validator_seconds = validator_seconds
        self.platform = platform
        self.wire_scratch = wire_scratch

    def prepare(self, case):
        shape = read_shape(case.name, memory_marker=case.memory_marker)
        base, _ = fit_case(case.name)
        arguments = Path(shape['cpu_arguments_path'])
        if case.context_operands and not case.evidence()['readiness'].exists() and self.wire_scratch is not None:
            from fit_wire_preparation import prepare_wire
            prepare_wire(base, shape, self.platform, self.wire_scratch, window=case)
        plan = record_plan(base, arguments, pilot_steps=case.steps, memory_marker=case.memory_marker)
        return plan, shape

    def record_and_release(self, case, preparation):
        plan, shape = preparation
        execute(plan, False, *self.platform, worker_entry='run_target_overlap_operands.py', release=release_operands)
        qualification = qualify_plan(case.name, pilot_steps=case.steps, memory_marker=case.memory_marker)
        timing.write_json(qualification['plan_path'], qualification, exclusive=True)
        qualify(qualification, False, *self.platform)
        check_pilot_operands(case.name, memory_marker=case.memory_marker)
        e = case.evidence()
        return {k: ref(e[k]) for k in ('native_submission', 'native_verified', 'native_business', 'qualification',
                                      'qualification_submission')} | {'cpu_arguments': ref(shape['cpu_arguments_path']),
                                               'generic_readiness': ref(shape['cpu_readiness_path'])}

    def measure(self, case, slot, dependencies):
        row = child(case, *slot)
        e = case.evidence()
        prior = json.loads(e['native_submission'].read_bytes())
        timing.require(all(timing.sha256(x['path']) == x['sha256'] for x in dependencies.values()),
                       'Released fit dependencies changed')
        owner = json.loads(e['qualification_submission'].read_bytes())
        if case.context_operands:
            require_owner_release(case, owner, 'all', native_business_sha=dependencies['native_business']['sha256'])
        else:
            require_release(case, owner, dependencies['qualification']['sha256'], 'all')
        paths = timing.task_module_sources([Path(__file__), Path(__file__).with_name('capture_fit_native.py'),
                                            Path(__file__).with_name('target_dense_fake_work.py')], include_memory=True)
        from prepare_target_dense_overlap_timing_cpu import source_manifest
        sources = source_manifest(paths, [prior])
        sources.update({v['path']: v['sha256'] for v in dependencies.values()})
        stem = f"{case.prefix}_{row['tag']}"
        gpu = 1 if row['mode'] in ('strict', MODE) else case.world
        plan = dict(**descriptor(case, slot), child=row, validator_seconds=self.validator_seconds, image=prior['image'], gpu=gpu, cpu=8 * gpu,
                    memory_gb=prior['memory_gb'], mounts=prior['mounts'], cloud_directory=row['cloud_directory'],
                    recipe=worker_recipe(prior, '/tmp/fit', row['cloud_directory'], case=case), source_sha256=sources,
                    plan_path=str(timing.TASK / f'{stem}_plan.json'), receipt_path=str(timing.TASK / f'{stem}_submission.json'),
                    local_report=str(timing.TASK / f'{stem}_measurement.json'))
        execute(plan, False, *self.platform, worker_entry='run_fit_screen_child.py', release=release_measurement)
        owner = json.loads(Path(plan['receipt_path']).read_bytes())
        timing.require(owner['freeze_released'] and owner['terminal']['phase'] == 'Succeeded' and
                       owner['measurement'] == ref(plan['local_report']), 'Fit worker did not release these measurement bytes')
        return json.loads(Path(plan['local_report']).read_bytes()) | {'owner': ref(plan['receipt_path'])}


def publish(case, report, task=None):
    # A failed preflight is useful evidence, but must not occupy the later measured case slot.
    attempt = f'_incomplete_{uuid4().hex}' if 'lifecycle_error' in report else ''
    path = Path(task or timing.TASK) / f'{case.prefix}_fit_{case.native_marker}{attempt}.json'
    timing.write_json(path, report, exclusive=True)
    return ref(path)


def describe(ladder=FIT_LADDER, memory_marker=None):
    result = []
    for depth, pair in ladder:
        for name in pair:
            case = window(name, memory_marker)
            arguments, readiness = fit_cpu_paths(name, memory_marker=memory_marker)
            binding_error = {}
            if readiness.is_file() or readiness.is_symlink():
                try:
                    arguments, _ = bound_arguments(fit_case(name)[0], case, readiness, json.loads(readiness.read_bytes()))
                except (OSError, KeyError, ValueError) as error:
                    # A relocated aggregate cannot authorize staging from a foreign path.
                    arguments = None
                    detail = str(error).removeprefix(name + ': ').partition(': ')[0] if isinstance(error, ValueError) else type(error).__name__
                    binding_error = {'cpu_arguments_error': f'Unverified CPU argument binding in {readiness}: {detail}'}
            result.append(dict(depth=depth, case=name, cpu_arguments=str(arguments) if arguments else None, **binding_error,
                               **({'environment': case.worker_environment} if case.attention_deterministic else {}),
                               wire_readiness=str(case.evidence()['readiness']) if case.context_operands else None,
                               selected_ranks=list(case.strict_sample_ranks()), recorder=str(case.native_directory()),
                               children=[child(case, *slot) for slot in slots(case)]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--plan-only', action='store_true', help='Print children without a platform client')
    setting = parser.add_mutually_exclusive_group()
    setting.add_argument('--deterministic-attention', action='store_true', help='Strict numerical qualification on deterministic TE attention')
    setting.add_argument('--memory-pilot', metavar='MARKER', help='Fresh default-kernel memory protocol for the full-depth rung')
    parser.add_argument('--case', help='Select one deterministic case or one member of the marked memory rung')
    action.add_argument('--execute', action='store_true', help='Run the authorized ladder through terminal releases')
    parser.add_argument('--prepare-missing-wire', type=Path, metavar='HOST_SCRATCH',
                        help='Prepare the CP2 wire gate; the memory pilot reuses the released full structural mirror')
    parser.add_argument('--validator-seconds', type=float, help='Administrative deadline for the post-run reader only')
    args = parser.parse_args()
    try:
        ladder = fit_ladder(args.deterministic_attention)
        if args.memory_pilot is not None:
            ladder = FIT_LADDER[:1]
        if args.case is not None:
            base, depth = fit_case(args.case)
            if base.attention_deterministic and args.memory_pilot:
                parser.error('Memory pilot requires default attention')
            if not base.attention_deterministic and (args.deterministic_attention or not args.memory_pilot):
                parser.error('Select a deterministic attention case or a default case with --memory-pilot')
            ladder = [(depth, (args.case,))]
        for _, names in ladder:
            for name in names:
                window(name, args.memory_pilot)
    except ValueError as error:
        parser.error(str(error))
    if not args.execute:
        print(json.dumps(describe(ladder, args.memory_pilot), indent=2))
        return 0
    if args.validator_seconds is None:
        parser.error('--execute requires --validator-seconds; no deadline is imposed on training')
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    runner = Workers((ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks, get_rjob_client()), args.validator_seconds, args.prepare_missing_wire)
    report = walk(runner, publish, ladder=ladder, memory_marker=args.memory_pilot)
    suffix = (f"_memory_{args.memory_pilot}_{args.case or 'rung'}" if args.memory_pilot else '')
    if window(ladder[0][1][0]).attention_deterministic:
        suffix = '_det_' + (args.case or 'rung')
    timing.write_json(timing.TASK / f'long_fit_pilot{FIT_STEPS}{suffix}.json', report, exclusive=True)
    print(json.dumps(report, indent=2))
    return 0 if report['verdict'] == 'fit' else 1


if __name__ == '__main__':
    raise SystemExit(main())
