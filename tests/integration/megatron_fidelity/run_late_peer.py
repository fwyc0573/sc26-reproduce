"""One torchrun with a separate Nsight session and immutable export per rank."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from late_peer_plan import digest, require, verify_design
import target_dense_timing_matrix as timing


def command(plan, prefix, flags):
    return [timing.PYTHON, '-m', 'torch.distributed.run', '--standalone','--nproc-per-node',str(plan['gpu']),
        '--no-python','nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',*flags,
        '--output='+str(prefix)+'/rank%q{RANK}', timing.PYTHON,'-B',str(Path(__file__).with_name('capture_target_native.py')),
        '--target-source',str(timing.TARGET),'--output-directory',str(Path(plan['cloud_directory'])/'samples'),
        '--case',plan['case'],'--late-peer-plan',plan['plan_path'],'--timing-mode','nvtx',
        '--warmup-steps',str(plan['warmup_steps']),*plan['arguments']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    path = parser.parse_args().plan
    plan = json.loads(path.read_bytes())
    case = verify_design(plan)
    receipt = json.loads(Path(plan['receipt_path']).read_bytes())
    require(digest(path) == receipt['matrix_sha256'] and all(timing.verify_hashes(plan['source_sha256']).values()),
            'diagnostic plan/source freeze changed')
    node = os.environ['KUBEBRAIN_NODE_NAME']
    cards = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).splitlines()
    require(node not in receipt['excluded_nodes'] and len(cards) == case.world and
            all(plan['spec']['device'] in s for s in cards), 'incorrect native allocation')
    cloud = Path(plan['cloud_directory'])
    cloud.relative_to(timing.CLOUD)
    cloud.mkdir(exist_ok=False)
    info = dict(run=plan['run'],plan_sha256=digest(path),node=node,cards=cards,
                topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True),
                nsys=subprocess.check_output(['nsys','--version'],text=True).strip(),ranks={})
    help_text = subprocess.check_output(['nsys','profile','--help'],text=True)
    flags = [k+'=true' for k in ('--cuda-trace-all-apis','--cuda-event-trace') if k in help_text]
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temp:
        signals = Path(temp)/'signals'
        signals.write_bytes(bytes(len(plan['trials'])))
        info['command'] = command(plan,temp,flags)
        env = dict(os.environ, LATE_PEER_SIGNALS=str(signals), NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P')
        with (cloud/'native.log').open('x') as log:
            subprocess.run(info['command'],env=env,cwd=timing.TARGET,stdout=log,stderr=subprocess.STDOUT,check=True)
        for rank in range(case.world):
            stem = f'rank{rank}'
            rep = Path(temp)/(stem+'.nsys-rep')
            sql = Path(temp)/(stem+'.sqlite')
            subprocess.run(['nsys','export','--type=sqlite','--output='+str(sql),str(rep)],check=True)
            report = cloud/'samples'/(stem+'.json')
            r = json.loads(report.read_bytes())
            require(r['execution_completed'] and r['rank'] == rank and r['arguments'] == plan['arguments']
                and r['case'] == case.name and r['timing_mode'] == 'nvtx' and 'audit' not in r
                and r['context_attention']['cp_comm_type'] == 'p2p' and r['late_peer']['run'] == plan['run']
                and [(s['ordinal'],s['forward_count'],s['backward_count'],s['optimizer_count']) for s in r['samples']]
                == [(i,case.microbatches,case.microbatches,1) for i in range(plan['steps'])], 'incomplete native case')
            pid = r['late_peer']['settings']['pid']
            logs = list(cloud.glob(f'nccl.*.{pid}.log'))
            require(len(logs)==1, f'missing NCCL initialization/transport log for {stem}')
            for p in (rep,sql):
                shutil.copyfile(p,cloud/p.name)
            info['ranks'][str(rank)] = {p.name:digest(p) for p in (cloud/rep.name,cloud/sql.name,report,*logs)}
    require(all(timing.verify_hashes(plan['source_sha256']).values()), 'native worker sources changed')
    timing.write_json(cloud/'profiles.json',info,exclusive=True)
    timing.write_json(plan['local_report'],info,exclusive=True)


if __name__ == '__main__':
    main()
