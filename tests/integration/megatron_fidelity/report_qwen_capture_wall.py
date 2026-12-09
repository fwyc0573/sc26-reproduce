"""Compare measured host step durations on original Qwen rank-one capture quartets."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
from statistics import median
import subprocess


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Read the published originals in place, returning only the quantities needed for comparison.
REMOTE = '''from collections import Counter
from pathlib import Path
import hashlib, json, math, os, pwd, sys
root = Path('/mnt/ws-jfs/ycfeng')
assert os.path.ismount(root.parent) and pwd.getpwuid(os.getuid()).pw_name == 'i-fengyicheng'
rows = {}
for key, request in json.load(sys.stdin).items():
    path = root / Path(request['path']).relative_to('/mnt/codesign-exp/ycfeng')
    assert path.resolve(strict=True) == path
    raw = path.read_bytes(); assert hashlib.sha256(raw).hexdigest() == request['sha256']
    b = json.loads(raw); assert b['passed'] and b['execution_completed'] and b['recorded_steps'] == 15
    assert (b['case'], b['rank'], b['timing_mode'], b['warmup_steps']) == (request['case'], 1, request['mode'], 5)
    assert [s['ordinal'] for s in b['samples']] == list(range(15))
    if 'entry' in request:
        assert b['source_sha256'][request['entry']] == request['entry_sha256']
    samples = []
    for s in b['samples']:
        assert s['measured'] == (s['ordinal'] >= 5) and s['iteration'] == s['ordinal']
        if not s['measured']: continue
        assert math.isfinite(s['wall_ms']) and s['wall_ms'] > 0
        counts = Counter(c['name'] for c in s['commands']); sources = Counter()
        for cmd in s['commands']:
            for sub in cmd['sub_operations']:
                fields = [x[len('trace_src_func='):] for x in sub.split(',') if x.startswith('trace_src_func=')]
                sources.update(fields if fields else ['unspecified'])
        assert sum(sources.values()) == sum(len(c['sub_operations']) for c in s['commands'])
        samples.append(dict(ordinal=s['ordinal'],wall_ms=s['wall_ms'],forward=s['forward_count'],backward=s['backward_count'],optimizer=s['optimizer_count'],commands=counts,sub_operations=sources))
    rows[key] = dict(samples=samples, python=b['python'],torch=b['torch'],training_arguments=b['training_arguments'],deterministic_backward=b['timing_deterministic_backward'],pipeline_receives=b['pipeline_receives'])
print(json.dumps(rows,allow_nan=False))'''


def compare(task, case):
    modes = ('on', 'off', 'nvtx', 'on_nvtx')
    prefix = f'target_qwen_{case}_timing_'
    old_owner = task / (prefix + 'submission_20261120qwenformal3_rank1.json')
    old_business = task / (prefix + 'business_20261120qwenformal3_rank1.json')
    old = read(old_owner)
    assert old['terminal']['phase'] == 'Succeeded' and old['freeze_released'] and old['owner_exit_code'] == 0
    historical = read(old_business)
    assert historical['passed'] and historical['execution_completed'] and digest(Path(historical['receipt'])) == digest(old_owner)
    current_path = task / f'phase_m_allocation_measurement_{case}_20261209qfake1_rank1_rep0_verified.json'
    new = read(current_path)
    assert new['passed'] and new['phase'] == 'Succeeded' and new['rank'] == 1 and new['case'] == case
    requests = {}
    for cmd in historical['commands']:
        if cmd['repetition'] != 0: continue
        assert cmd['rank'] == 1 and cmd['case'] == case and cmd['passed'] and cmd['returncode'] == 0
        requests['historical/'+cmd['mode']] = dict(mode=cmd['mode'],case=case,path=cmd['rank_business'],sha256=cmd['rank_business_sha256'])
    for mode, group in new['artifacts'].items():
        requests['current/'+mode] = dict(mode=mode,case=case,**group['rank_business'])
    assert set(requests) == {e+'/'+m for e in ('current','historical') for m in modes}
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','shai-ycfeng',shlex.join(['python3','-c',REMOTE])],input=json.dumps(requests),text=True,capture_output=True,timeout=55,check=True)
    originals = json.loads(result.stdout)
    assert set(originals) == set(requests)
    same_config = ('training_arguments','deterministic_backward','pipeline_receives')
    for row in originals.values():
        assert all(row[k] == originals['current/on'][k] for k in same_config)
        assert [x['ordinal'] for x in row['samples']] == list(range(5,15))
        assert [(s['forward'], s['backward'], s['optimizer']) for s in row['samples']] == [(s['forward'], s['backward'], s['optimizer']) for s in originals['current/on']['samples']]
    eras = {}
    for era in ('historical','current'):
        captured = {m:originals[era+'/'+m]['samples'] for m in modes}
        for batch in zip(*captured.values(), strict=True):
            assert len({(s['ordinal'],s['forward'],s['backward'],s['optimizer']) for s in batch}) == 1
        pairs = {}
        for on,off in [('on','off'),('on_nvtx','nvtx')]:
            delta = [a['wall_ms']-b['wall_ms'] for a,b in zip(captured[on],captured[off],strict=True)]
            pairs[on+' minus '+off] = dict(by_ordinal_ms=delta,median_paired_ms=median(delta),difference_of_medians_ms=median(s['wall_ms'] for s in captured[on])-median(s['wall_ms'] for s in captured[off]),positive_steps=sum(d>0 for d in delta))
        eras[era] = dict(modes=captured, contrasts=pairs, environments={m: {k: originals[era+'/'+m][k] for k in ('python','torch')} for m in modes})
    return dict(case=case,rank=1,repetition=0,current_uid=new['uid'],historical_uid=old['source_release_evidence']['uid'],historical_business_sha256=digest(old_business),current_verification_sha256=digest(current_path),originals=requests,comparisons=eras)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('task',type=Path);args=parser.parse_args()
    print(json.dumps(dict(scope='Measured wall_ms of each child step (5 warmups omitted by protocol, all ten measured ordinals kept). The commands are separate executions. No inference of individual hook cost, hardware speedup, or formal accuracy.',cases=[compare(args.task,c) for c in ('expert_replicas','tensor_parallel')]),indent=2,allow_nan=False))
