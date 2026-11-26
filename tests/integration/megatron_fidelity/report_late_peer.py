"""Extract categorical native ordering, or independently replay the rule on a saved witness."""
import argparse
import json
from pathlib import Path
import re

from late_peer_plan import ENV, PURPOSE, digest, require, seal, verify_design
from late_peer_profile import profile
from late_peer_rule import RULE, verdicts

READER = 'native-work-nsys-v2'
# The first capture froze these two offline modules along with the worker.
# Accept that reader revision as a pair, never a mixed or unknown source manifest.
V1_READER = {
    'report_late_peer.py': 'cf04750e8c969fc501eeb7c98cef040a7f49d6a60a2dca6dd04710c1706d678c',
    'late_peer_profile.py': '4eb71cf725f0d0df9c19262cda349e63326485ba77a3977e4d04b92e3db875db',
}


def load(path):
    return json.loads(Path(path).read_bytes())


def reader_sources(source):
    names = (*V1_READER, 'late_peer_rule.py', 'late_peer_plan.py', 'context_budget_analysis.py', 'analyze_nsys_launches.py')
    paths = [Path(__file__).with_name(name) for name in names]
    frozen = {p.name:source.get(str(p)) for p in paths}
    current = {p.name:digest(p) for p in paths}
    require(frozen in (current, current | V1_READER), 'changed reader source: unsupported source manifest')
    return current


def inspect_profiles(plan_path, directory=None, exclusions=None):
    plan = load(plan_path)
    case = verify_design(plan)
    receipt_path = Path(plan['receipt_path'])
    receipt = load(receipt_path)
    inventory_path = Path(plan['local_report'])
    inventory = load(inventory_path)
    require(receipt.get('freeze_released') and receipt.get('owner_exit_code')==0 and receipt.get('source_hashes_unchanged')
        and receipt.get('source_release_evidence',{}).get('live_phase')=='Succeeded' and receipt['run']==plan['run']
        and receipt['purpose']==PURPOSE and receipt['marker']==plan['marker'] and inventory['run']==plan['run']
        and inventory['plan_sha256']==digest(plan_path)==receipt['matrix_sha256']
        and digest(inventory_path)==receipt['profiles_sha256'], 'unbound diagnostic plan, receipt or inventory')
    denied = set(plan['spec']['excluded_runs']+plan['spec']['excluded_sha256'])
    if exclusions is not None:
        denied.update(exclusions['excluded_runs']+exclusions['excluded_sha256'])
    require(not denied.intersection([plan['run'],plan['marker'],receipt['name'],digest(plan_path),digest(inventory_path)]),
            'reused acceptance run identity')
    directory = Path(directory or plan['cloud_directory'])
    require(set(inventory['ranks'])=={str(r) for r in range(case.world)}, 'missing rank')
    source = plan['source_sha256']
    result = dict(reader=READER,reader_source_sha256=reader_sources(source),rule=RULE,plan=plan,
                  plan_sha256=digest(plan_path),profiles_sha256=digest(inventory_path),
                  receipt_sha256=digest(receipt_path), job=receipt['name'],node=inventory['node'],topology=inventory['topology'],
                  nsys=inventory['nsys'],profile_command=inventory['command'],cards=inventory['cards'],ranks={},excluded=sorted(denied))
    seen = set(); regimes = set(); uuids = set()
    for rank in range(case.world):
        stem = f'rank{rank}'
        rep,sql,report = directory/(stem+'.nsys-rep'),directory/(stem+'.sqlite'),directory/'samples'/(stem+'.json')
        hashes = inventory['ranks'][str(rank)]
        require(all(p.is_file() and p.name in hashes and digest(p)==hashes[p.name] for p in (rep,sql,report)),
                'missing rank or changed raw profile/sidecar: '+stem)
        require(not denied.intersection(hashes.values()) and not seen.intersection(hashes.values()), 'reused acceptance or duplicate raw profile')
        seen.update(hashes.values())
        r = load(report); n = r['late_peer']; settings = n['settings']
        logs = [name for name in hashes if re.fullmatch(r'nccl\.[^/]+\.'+str(settings['pid'])+r'\.log',name)]
        require(len(logs)==1 and digest(directory/logs[0])==hashes[logs[0]], 'changed NCCL transport log')
        require(r['execution_completed'] and r['timing_mode']=='nvtx' and r['case']==case.name and r['rank']==rank and
                r['arguments']==plan['arguments'] and n['run']==plan['run'] and 'audit' not in r and
                settings['group']==list(case.stage_ranks(rank//case.cp)), 'wrong run, peer group or case')
        require(r.get('source_sha256') and all(source.get(k)==v for k,v in r['source_sha256'].items()), 'changed native source')
        require(settings['environment']==plan['spec']['environment'] and settings['blocking_wait'] is
                ((settings['environment'][ENV[1]] or settings['environment'][ENV[2]] or '0')=='1') and
                settings['wait_timeout']=='kNoTimeout' and settings['group_timeout_s']>0, 'changed wait or connection setting')
        require(re.fullmatch('[a-f0-9]{64}',settings['nccl_sha256']) and settings['nccl_build'] and settings['nccl_runtime']
                and settings['te']==plan['spec']['te_version'] and plan['spec']['device'] in settings['device'] and
                any(settings['uuid'].removeprefix('GPU-').lower() in s.lower() for s in inventory['cards']), 'unbound device/build')
        regimes.add(seal({k:v for k,v in settings.items() if k not in ('group','pid','uuid')}))
        uuids.add(settings['uuid'])
        result['ranks'][str(rank)] = dict(settings=settings,raw_sha256=hashes,invocations=profile(sql,plan,rank,n))
    require(len(uuids)==case.world and len(regimes)==1,'duplicate device or inconsistent worker settings')
    # The release uses one pooled NCCL stream and two compute streams. Bind their effective priorities.
    priorities = set()
    for d in result['ranks'].values():
        for row in d['invocations']:
            if 'unresolved' not in row:
                priorities.add(tuple(row['priorities'][str(k['stream'])] for k in
                    (row['nccl'][0],row['roles']['partial.0'][0],row['roles']['partial.1'][0])))
    require(len(priorities)<=1,'changed stream priorities')
    result['witness_sha256'] = seal(result)
    result['verdicts'] = verdicts(result)
    return result


def replay(witness):
    require(witness['reader'] in (READER,'native-work-nsys-v1') and witness['rule']==RULE and witness['witness_sha256']==seal({k:v for k,v in
            witness.items() if k not in ('verdicts','witness_sha256')}), 'witness hash or rule changed')
    decisions = verdicts(witness)
    require(decisions==witness['verdicts'],'stored verdict differs from witness')
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan',type=Path)
    mode.add_argument('--recompute',type=Path)
    parser.add_argument('--profiles',type=Path,help='local copy of the native output directory')
    parser.add_argument('--exclude',type=Path,help='external inventory of forbidden run IDs and profile hashes')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.plan:
        require(args.output is not None, 'missing witness output')
        witness = inspect_profiles(args.plan,args.profiles,load(args.exclude) if args.exclude else None)
        with args.output.open('x') as stream:
            json.dump(witness,stream,indent=2,allow_nan=False)
    else:
        witness = load(args.recompute)
    print(json.dumps(replay(witness),indent=2))


if __name__ == '__main__':
    main()
