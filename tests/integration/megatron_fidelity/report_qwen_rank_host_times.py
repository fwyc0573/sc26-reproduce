"""Compare one released replay quartet with the same native rank and repetition."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shlex
from statistics import median
import subprocess

from target_timing_admission import canonical_sha256


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_report(fact, directory, reader):
    request = {'directory': directory, 'artifacts': {'rank_business': fact}}
    raw = subprocess.check_output(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'shai-ycfeng',
         shlex.join(['python3', '-', json.dumps(request)])], input=reader.read_bytes(), timeout=55,
    )
    result = json.loads(gzip.decompress(raw))
    assert result['originals']['rank_business'] == fact
    return result['rank_business']


def steps(report, rank, mode, identity, argument_key):
    assert report['execution_completed'] and report['rank'] == rank and report['timing_mode'] == mode
    assert report[argument_key] == identity['training_arguments']
    assert report['timing_deterministic_backward'] == identity['timing_deterministic_backward']
    assert report['warmup_steps'] == 5 and len(report['samples']) == 15
    rows = []
    for ordinal, s in enumerate(report['samples']):
        assert s['ordinal'] == s['iteration'] == ordinal and s['measured'] == (ordinal >= 5)
        if s['measured']:
            assert math.isfinite(s['wall_ms']) and s['wall_ms'] > 0
            rows.append({k: s[k] for k in ('ordinal', 'wall_ms', 'forward_count', 'backward_count', 'optimizer_count')})
    return rows


def native(directory, plan, reference):
    task = Path(plan['plan_path']).parent
    ref = read(reference)
    inv = read(task / f"phase_m_qwen_{plan['case']}_20261209_d1prefix_native_originals.json")
    paths = ref['reference']['native_timing_reference']
    for key, value in ref['receipt_sha256'].items():
        assert Path(paths[key]).parent == task and digest(paths[key]) == value
    owner, nplan, business = (read(paths[k]) for k in ('submission', 'plan', 'business'))
    assert ref['case'] == plan['case'] == nplan['case'] and canonical_sha256(nplan) == ref['plan']
    assert inv['passed'] and inv['uid'] == ref['uid'] == owner['uid'] and owner['freeze_released']
    assert owner['terminal']['phase'] == 'Succeeded' and owner['owner_exit_code'] == 0
    identity = plan['configuration_matching']
    for k in ('qualification_sha256', 'qualification_job_uid', 'timing_deterministic_backward', 'training_arguments'):
        assert identity[k] == nplan['configuration_matching'][k]
    assert plan['image'] == nplan['image'] and inv['cloud_directory'] == nplan['cloud_directory']
    out = {}
    for mode in ('off', 'nvtx'):
        cmd, = (c for c in business['commands'] if c['mode'] == mode and c['repetition'] == 0)
        assert cmd['tag'] == f'repetition0_{mode}' and cmd['returncode'] == 0 and cmd['results']['qualified_work']
        path = Path(cmd['directory']) / f"rank{plan['rank']}.json"
        fact = dict(path=str(path), **inv['originals']['files'][str(path.relative_to(inv['cloud_directory']))])
        assert fact['sha256'] == cmd['rank_report_sha256'][str(path)]
        report = rank_report(fact, inv['cloud_directory'], directory / 'originals.py')
        rows = steps(report, plan['rank'], mode, identity, 'arguments')
        assert all(s['wall_ms'] <= dist for s, dist in zip(rows, cmd['distributed_step_ms'], strict=True))
        out[mode] = dict(original=fact, steps=rows)
    return ref['uid'], out


def difference(actual, replay):
    absolute = abs(replay - actual)
    return dict(native_ms=actual, replay_ms=replay, signed_replay_minus_native_ms=replay-actual,
                absolute_difference_ms=absolute, relative_difference_percent=100*absolute/actual if actual else None)


def compare(directory, reference):
    plan = read(directory / 'plan.json')
    assert read(plan['plan_path']) == plan and plan['unit'] == 'rep0' and plan['protocol']['repetition'] == 0
    proof = read(plan['plan_path'].removesuffix('_plan.json') + '_verified.json')
    owner = read(plan['receipt_path'])
    assert proof['passed'] and proof['uid'] == owner['uid'] and proof['case'] == plan['case'] and proof['rank'] == plan['rank']
    assert proof['phase'] == owner['terminal']['phase'] == 'Succeeded' and owner['freeze_released'] and owner['owner_exit_code'] == 0
    assert proof['plan_sha256'] == canonical_sha256(plan) and owner['matrix_sha256'] == digest(plan['plan_path'])
    native_uid, controls = native(directory, plan, reference)
    assert native_uid != owner['uid']
    identity = plan['configuration_matching']
    pairs = {'off': 'off', 'on': 'off', 'nvtx': 'nvtx', 'on_nvtx': 'nvtx'}
    assert len(plan['commands']) == 4 and set(pairs) == {c['mode'] for c in plan['commands']}
    modes = {}
    for cmd in plan['commands']:
        mode = cmd['mode']; base = controls[pairs[mode]]
        fact = proof['artifacts'][mode]['rank_business']
        assert fact['path'] == cmd['rank_business']
        report = rank_report(fact, plan['cloud_directory'], directory / 'originals.py')
        assert report['passed'] and report['case'] == plan['case'] and report['recorded_steps'] == 15
        rows = steps(report, plan['rank'], mode, identity, 'training_arguments')
        matched = []
        for s, n in zip(rows, base['steps'], strict=True):
            for k in ('ordinal', 'forward_count', 'backward_count', 'optimizer_count'):
                assert s[k] == n[k]
            matched.append(dict(ordinal=s['ordinal'], **difference(n['wall_ms'], s['wall_ms'])))
        modes[mode] = dict(original=fact, native_mode=pairs[mode], samples=matched,
                           medians=difference(median(x['native_ms'] for x in matched), median(x['replay_ms'] for x in matched)))
    deltas = {}
    for on, off in [('on','off'), ('on_nvtx','nvtx')]:
        values = [dict(ordinal=a['ordinal'], ms=a['replay_ms']-b['replay_ms'])
                  for a,b in zip(modes[on]['samples'],modes[off]['samples'],strict=True)]
        deltas[f'{on}_minus_{off}'] = dict(samples=values, median_paired_ms=median(v['ms'] for v in values))
    return dict(case=plan['case'], rank=plan['rank'], uid=proof['uid'], native_uid=native_uid,
                repetition=0, native_reference_sha256=digest(reference), native_originals={k:v['original'] for k,v in controls.items()},
                source_sha256={p.name:digest(p) for p in (Path(__file__), directory/'originals.py')},
                modes=modes, replay_differences=deltas, formal_accuracy=False, simulated_step_ms=None,
                scope='Host wall_ms for corresponding rank/ordinal, measured in separate executions. Native has off and nvtx only.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path);parser.add_argument('native_reference',type=Path)
    args=parser.parse_args();print(json.dumps(compare(args.directory,args.native_reference),allow_nan=False))
