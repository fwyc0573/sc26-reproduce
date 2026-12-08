"""Capture one prepared CUDA sample and retain its original Nsight report."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def capture(plan):
    owner=json.loads(Path(plan['receipt_path']).read_bytes())
    name=os.environ['KUBEBRAIN_RJOB_NAME']
    assert owner['name']==name and owner['uid'] and owner['matrix_sha256']==hashlib.sha256(Path(plan['plan_path']).read_bytes()).hexdigest()
    output=Path(plan['cloud_directory']);output.mkdir(exist_ok=False)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).strip().splitlines()
    assert len(gpu)==1 and 'H800' in gpu[0]
    nsight=plan['nsight'];binary=plan['sample_binary'];version=subprocess.check_output([nsight,'--version'],text=True).strip()
    assert version==plan['nsight_version'] and hashlib.sha256(Path(binary).read_bytes()).hexdigest()==plan['source_sha256'][binary]
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
        raw=Path(tmp)/'event_sample';log=output/'capture.log'
        with log.open('x') as stdout:
            result=subprocess.run([nsight,'profile',*plan['protocol']['profile_flags'],'--output='+str(raw),binary],
                                  cwd=tmp,stdout=stdout,stderr=subprocess.STDOUT,timeout=plan['protocol']['child_seconds'])
        report=raw.with_suffix('.nsys-rep');copy=output/report.name
        if report.exists():
            with report.open('rb') as source,copy.open('xb') as dest:shutil.copyfileobj(source,dest)
        result.check_returncode()
        assert copy.is_file() and copy.stat().st_size>0 and 'eight device writes verified' in log.read_text()
    facts={path.name:dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (copy,log)}
    business=dict(name=name,uid=owner['uid'],replica=os.environ['KUBEBRAIN_REPLICA_NAME'],gpu=gpu[0],
                  version=version,artifacts=facts,execution_completed=True,device_edge_verified=False,formal_eligible=False)
    with Path(plan['local_report']).open('x') as out:json.dump(business,out,indent=2);out.write('\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    capture(json.loads(parser.parse_args().plan.read_bytes()))
