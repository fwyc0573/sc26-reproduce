"""One torchrun with a separate Nsight session and immutable export per rank."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from late_peer_plan import CALIBRATION_PURPOSE, check_attention_path, digest, require, verify_design
import target_dense_timing_matrix as timing


def command(plan, prefix, flags):
    return [timing.PYTHON, '-m', 'torch.distributed.run', '--standalone','--nproc-per-node',str(plan['gpu']),
        '--no-python','nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',*flags,
        '--output='+str(prefix)+'/rank%q{RANK}', timing.PYTHON,'-B',str(Path(__file__).with_name('capture_target_native.py')),
        '--target-source',str(timing.TARGET),'--output-directory',str(Path(prefix)/'samples'),
        '--case',plan['case'],'--late-peer-plan',plan['plan_path'],'--timing-mode','nvtx',
        '--warmup-steps',str(plan['warmup_steps']),*plan['arguments']]


def publish(source, destination):
    checksum = digest(source)
    with source.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    require(digest(destination) == checksum, 'changed cloud copy: '+str(destination))
    return checksum


DIAGNOSTIC_BYTES = 1 << 20
DIAGNOSTIC_FILES_PER_KIND = 32


def preserve_failure_diagnostics(local, cloud, plan, node, exc):
    directory = cloud/'failed_diagnostics'
    directory.mkdir()
    files = {}
    for pattern in ('native.log', 'rank*.export.log', 'nccl.*.log', 'samples/*.json'):
        for path in sorted(local.glob(pattern))[:DIAGNOSTIC_FILES_PER_KIND] if local else ():
            name = path.relative_to(local)
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                dest = directory/name
                dest.parent.mkdir(exist_ok=True)
                with path.open('rb') as src, dest.open('xb') as dst:
                    size = os.fstat(src.fileno()).st_size
                    # Logs end with the failure; for a partial child JSON keep the beginning.
                    offset = max(0, size - DIAGNOSTIC_BYTES) if path.suffix == '.log' else 0
                    src.seek(offset)
                    copied = dst.write(src.read(DIAGNOSTIC_BYTES))
                files[str(name)] = dict(size=size, offset=offset, copied=copied)
            except OSError as error:
                files[str(name)] = dict(error=str(error)[:512])
    timing.write_json(directory/'failure.json', dict(partial=True, failed=True, run=plan['run'], node=node,
        exception=dict(type=type(exc).__name__, message=str(exc)[:4096], returncode=getattr(exc, 'returncode', None)),
        files=files), exclusive=True)


def verify_worker_environment(plan, environ):
    expected = plan['attention_environment'] | plan['spec']['environment']
    require(all(environ.get(k) == v for k, v in expected.items()),
            'inherited attention or connection settings differ from recipe')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    path = parser.parse_args().plan
    plan = json.loads(path.read_bytes())
    case = verify_design(plan, allow_calibration=plan.get('purpose') == CALIBRATION_PURPOSE)
    receipt = json.loads(Path(plan['receipt_path']).read_bytes())
    require(digest(path) == receipt['matrix_sha256'] and all(timing.verify_hashes(plan['source_sha256']).values()),
            'diagnostic plan/source freeze changed')
    verify_worker_environment(plan, os.environ)
    node = os.environ['KUBEBRAIN_NODE_NAME']
    cards = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,pci.device_id,driver_version','--format=csv,noheader'],text=True).splitlines()
    require(node not in receipt['excluded_nodes'] and len(cards) == case.world and
            all(plan['spec']['device'] in s for s in cards), 'incorrect native allocation')
    cloud = Path(plan['cloud_directory'])
    cloud.relative_to(timing.CLOUD)
    local = None
    with ExitStack() as stack:
        cloud.mkdir(exist_ok=False)
        try:
            info = dict(run=plan['run'],plan_sha256=digest(path),node=node,cards=cards,
                        topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True),
                        nsys=subprocess.check_output(['nsys','--version'],text=True).strip(),ranks={})
            help_text = subprocess.check_output(['nsys','profile','--help'],text=True)
            flags = [k+'=true' for k in ('--cuda-trace-all-apis','--cuda-event-trace') if k in help_text]
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']))
            local = Path(temp)
            signals = Path(temp)/'signals'
            signals.write_bytes(bytes(len(plan['trials'])))
            info['command'] = command(plan,temp,flags)
            env = dict(os.environ, LATE_PEER_SIGNALS=str(signals), NCCL_DEBUG_FILE=str(local/'nccl.%h.%p.log'), NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P')
            with (local/'native.log').open('x') as log:
                subprocess.run(info['command'],env=env,cwd=timing.TARGET,stdout=log,stderr=subprocess.STDOUT,check=True)
            (cloud/'samples').mkdir()
            info['native_log_sha256'] = publish(local/'native.log', cloud/'native.log')
            for rank in range(case.world):
                stem = f'rank{rank}'
                rep = Path(temp)/(stem+'.nsys-rep')
                sql = Path(temp)/(stem+'.sqlite')
                with (local/(stem+'.export.log')).open('x') as log:
                    subprocess.run(['nsys','export','--type=sqlite','--output='+str(sql),str(rep)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
                report = local/'samples'/(stem+'.json')
                r = json.loads(report.read_bytes())
                require(r['execution_completed'] and r['rank'] == rank and r['arguments'] == plan['arguments']
                    and r['case'] == case.name and r['timing_mode'] == 'nvtx' and 'audit' not in r
                    and r['context_attention']['cp_comm_type'] == 'p2p' and r['late_peer']['run'] == plan['run']
                    and [(s['ordinal'],s['forward_count'],s['backward_count'],s['optimizer_count']) for s in r['samples']]
                    == [(i,case.microbatches,case.microbatches,1) for i in range(plan['steps'])], 'incomplete native case')
                settings = r['late_peer']['settings']
                check_attention_path(case,rank,settings)
                require(settings['attention_setting'] == r.get('attention_setting'), 'changed model readback')
                pid = settings['pid']
                logs = list(local.glob(f'nccl.*.{pid}.log'))
                require(len(logs)==1, f'missing NCCL initialization/transport log for {stem}')
                trace = report.with_suffix('.txt')
                require(digest(trace) == r['trace_sha256'], 'changed native text trace')
                publish(trace, cloud/trace.relative_to(local))
                info['ranks'][str(rank)] = {p.name: publish(p, cloud/p.relative_to(local)) for p in (rep,sql,report,*logs)}
            require(all(timing.verify_hashes(plan['source_sha256']).values()), 'native worker sources changed')
            timing.write_json(cloud/'profiles.json',info,exclusive=True)
            try:
                timing.write_json(plan['local_report'],info,exclusive=True)
            except BaseException:
                # This attempt exclusively created the cloud inventory; both copies denote success.
                try:
                    (cloud/'profiles.json').unlink()
                except OSError:
                    pass
                raise
        except BaseException as exc:
            try:
                preserve_failure_diagnostics(local, cloud, plan, node, exc)
            except BaseException:
                pass  # A diagnostics failure must not replace the original worker failure.
            raise


if __name__ == '__main__':
    main()
