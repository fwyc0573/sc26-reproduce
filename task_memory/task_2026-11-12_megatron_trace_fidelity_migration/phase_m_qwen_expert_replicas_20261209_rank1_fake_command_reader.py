"""Compare explicit command timing on one original rank; never issue a Q6 verdict."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from statistics import median

from analyze_nsys_launches import analyze, step_ordinal
from analyze_old_dense_native_controls import summarize_steps
from target_dense_q6 import error
from target_timing_cases import get_case


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def active(sample, phase):
    return (sample['compute'] if phase == 'total' else sample['phases'][phase])['active_ms']


def main(directory, mode):
    assert mode in ('on_nvtx', 'nvtx')
    plan = read(directory / 'plan.json')
    task = Path(plan['plan_path']).parent
    prefix = 'phase_m_qwen_expert_replicas_20261209_'
    evidence = read(task / (prefix + 'rank1_fake_comparison_summary.json'))
    profile = evidence['profiles'][mode]
    counts_path = task / profile['comparison_file']
    assert digest(counts_path) == profile['sha256'] and profile['gpu_uuid_matches_worker']
    assert evidence['terminal'] == 'Succeeded' and evidence['verified_originals'] == 14
    counts = read(counts_path)
    assert counts['rank'] == plan['rank'] == 1 and counts['repetition'] == 0 and counts['uid'] == evidence['uid']
    assert counts['mode'] == mode and counts['prediction_matched'] and not counts['registered_policy']
    sqlite = directory / (mode + '.sqlite')
    assert digest(sqlite) == counts['sqlite_sha256'] and digest(directory / (mode + '.nsys-rep')) == counts['profile']['sha256']
    reference_path = task / (prefix + 'native_reference.json')
    native_path = task / (prefix + 'compute_rep0.json')
    reference, native = read(reference_path), read(native_path)
    native_summary = read(task / (prefix + 'compute_summary.json'))
    rep, = (x for x in native_summary['repetitions'] if x['repetition'] == 0)
    assert native_summary['reference_sha256'] == digest(reference_path) and digest(native_path) == rep['compute_report_sha256']
    assert native['uid'] == reference['uid'] == native_summary['uid'] and rep['profile_sha256'] == native['profile_sha256']
    assert native['complete_steps'] and native['qualified_compute'] and native['repetition'] == 0
    native_plan = Path(reference['native_reference']['plan'])
    assert digest(native_plan) == reference['native_receipt_sha256']['plan']
    actual_plan = read(native_plan)
    assert actual_plan['image'] == plan['image'] and actual_plan['case'] == plan['case'] == 'expert_replicas'
    for key in ('qualification_job_uid', 'qualification_sha256', 'training_arguments', 'timing_deterministic_backward'):
        assert actual_plan['configuration_matching'][key] == plan['configuration_matching'][key]
    assert reference['qualification_sha256'] == plan['configuration_matching']['qualification_sha256']
    with sqlite3.connect(sqlite.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        analysis = analyze(db, 'dense_native_sample', warmup_steps=5)
    assert not analysis['orphan_correlations'] and sorted(step_ordinal(s['label']) for s in analysis['steps']) == list(range(15))
    # Check the identities already counted before comparing the explicit command times.
    samples = {x['ordinal']: x for x in counts['samples']}
    for step in analysis['steps']:
        ordinal = step_ordinal(step['label'])
        assert step['label'] == f'dense_native_sample|rank=1|sample={ordinal}'
        if ordinal >= 5:
            sample = samples[ordinal]
            ids = sorted(tuple(x) for group in sample['groups'].values() for x in group['activities'])
            assert len(sample['groups']) == 18 and sample['matches_prediction'] and not sample['unassigned']
            assert ids == sorted((x['activity'], x['activity_id'], x['correlation_id']) for x in step['unknown_activities'])
    case = get_case(plan['case'])
    summary = summarize_steps(analysis, 5, 10, case.world, case=case.name)
    assert not summary['complete_steps'] and not summary['orphan_correlation_count']
    predicted, = (r['samples'] for r in summary['ranks'] if r['rank'] == 1)
    actual, = (r['samples'] for r in native['ranks'] if r['rank'] == 1)
    assert [v['ordinal'] for v in actual] == [v['ordinal'] for v in predicted] == list(range(5, 15))
    assert all(not v['unclassified_compute_count'] for v in actual + predicted)
    phases = {}
    for phase in ('total', 'forward', 'backward', 'optimizer'):
        a = [active(v, phase) for v in actual]
        p = [active(v, phase) for v in predicted]
        phases[phase] = {'median': error(median(a), median(p), 0.05), 'samples': [dict(ordinal=i, **error(x, y, 0.05)) for i, x, y in zip(range(5,15), a, p, strict=True)]}
    return dict(case=case.name, rank=1, repetition=0, mode=mode, fake_uid=evidence['uid'], native_uid=native['uid'], native_profile_sha256=native['profile_sha256'], fake_profile_sha256=counts['profile']['sha256'], counts_sha256=profile['sha256'], native_compute_sha256=digest(native_path), operand_qualification_sha256=reference['qualification_sha256'], phases=phases, scope='Explicit command active GPU time only; no residual policy registration, all-rank comparison, simulated step, or formal verdict.', formal_accuracy_passed=False)


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
