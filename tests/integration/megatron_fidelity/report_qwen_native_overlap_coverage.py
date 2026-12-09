"""Locate native D1 low-overlap samples and join available replay measurements by identity."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from target_timing_cases import get_case


def read(path, expected_sha=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Source digest changed: {path}")
    return json.loads(raw), digest


def measure(task, name):
    case = get_case(name)
    prefix = f"phase_m_qwen_{name}_20261209_"
    summary, summary_sha = read(task / (prefix + "compute_summary.json"))
    comparisons, comparison_sha = read(task / (prefix + "rank1_fake_command_compute.json"))
    assert summary['case'] == name and summary['actual_native_compute_qualified']
    assert sorted(row['repetition'] for row in summary['repetitions']) == [0, 1, 2]
    assert {row['mode'] for row in comparisons['modes']} == {'on_nvtx', 'nvtx'}
    assert len(comparisons['modes']) == 2
    rows = []
    for rep in summary['repetitions']:
        number = rep['repetition']
        native, digest = read(task / f'{prefix}compute_rep{number}.json', rep['compute_report_sha256'])
        assert native['uid'] == summary['uid'] and native['profile_sha256'] == rep['profile_sha256']
        assert native['repetition'] == number and native['complete_steps'] and native['qualified_compute']
        assert sorted(rank['rank'] for rank in native['ranks']) == list(range(case.world))
        for rank in native['ranks']:
            logical = rank['rank']
            stage, = [i for i in range(case.pp) if logical in case.stage_ranks(i)]
            assert [s['ordinal'] for s in rank['samples']] == list(range(5, 15))
            samples = []
            for source in rank['samples']:
                sample = source['ordinal']
                compute = source['compute']
                assert source['qualified'] and source['unclassified_compute_count'] == 0
                activity_ns = round(compute['gpu_activity_ms'] * 1e6)
                active_ns = round(compute['active_ms'] * 1e6)
                overlap = activity_ns - active_ns
                assert overlap >= 0
                row = dict(ordinal=sample, activity_ns=activity_ns, active_ns=active_ns,
                           overlap_ns=overlap, below_one_ms=overlap < 1_000_000)
                if (logical, number) == (1, 0):
                    row['paired_replay'] = {}
                    for mode in comparisons['modes']:
                        assert (mode['case'], mode['rank'], mode['repetition']) == (name, logical, number)
                        assert mode['native_uid'] == native['uid'] and mode['native_compute_sha256'] == digest
                        assert mode['native_profile_sha256'] == native['profile_sha256']
                        phases = {}
                        for phase, values in mode['phases'].items():
                            assert [v['ordinal'] for v in values['samples']] == list(range(5, 15))
                            value, = (v for v in values['samples'] if v['ordinal'] == sample)
                            actual = (compute if phase == 'total' else source['phases'][phase])['active_ms']
                            assert actual == value['actual_ms']
                            predicted = value['predicted_ms']
                            absolute = abs(predicted - actual)
                            relative = absolute / actual if actual else None
                            assert absolute == value['absolute_error_ms'] and relative == value['relative_error']
                            phases[phase] = dict(actual_ms=actual, predicted_ms=predicted, absolute_error_ms=absolute,
                                                 relative_error=relative, within_5pct=(relative <= .05 if relative is not None else None))
                        assert set(phases) == {'total','forward','backward','optimizer'}
                        row['paired_replay'][mode['mode']] = phases
                samples.append(row)
            rows.append(dict(repetition=number, rank=logical, stage=stage, samples=samples,
                             below_one_ms_ordinals=[s['ordinal'] for s in samples if s['below_one_ms']],
                             median_overlap_ns=median(s['overlap_ns'] for s in samples)))
    return dict(case=name, native_uid=summary['uid'], native_summary_sha256=summary_sha,
                comparison_sha256=comparison_sha, profiles=[r['profile_sha256'] for r in summary['repetitions']],
                replay_profiles={r['mode']:r['fake_profile_sha256'] for r in comparisons['modes']}, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(definition='Per measured ordinal: native total compute gpu_activity_ms minus active_ms, in ns. Strictly below 1 ms is a coverage label, not proof of no peer wait. No samples removed and no formal gate assessed.',
                          cases=[measure(args.task, k) for k in ('expert_replicas', 'tensor_parallel')]), indent=2, allow_nan=False))
