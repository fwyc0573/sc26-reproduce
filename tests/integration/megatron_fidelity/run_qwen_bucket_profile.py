"""Run the native prefix on every rank and collect the selected rank's CUDA profiler range."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def rank_command(plan, profile_prefix):
    capture = Path(__file__).with_name('capture_qwen_bucket_profile.py')
    native = [sys.executable, '-B', str(capture)]
    for option, value in plan['inputs'].items():
        for path in (value if isinstance(value, list) else [value]):
            native.extend(['--' + option, path])
    native.extend(['--output-directory', str(Path(plan['cloud_directory']) / 'ranks')])
    collector = [plan['nsight'], 'profile', *plan['protocol']['profile_flags'], '--output=' + str(profile_prefix)]
    rank = plan['protocol']['profile_rank']
    select = f'if [[ ${{RANK:?}} == {rank} ]]; then exec {shlex.join(collector)} "$@"; fi\nexec "$@"'
    return [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--max-restarts=0',
            '--nproc-per-node', str(plan['gpu']), '--no-python', '/bin/bash', '-ec', select, 'rank', *native]


def capture(path):
    plan = json.loads(path.read_bytes())
    receipt = json.loads(Path(plan['receipt_path']).read_bytes())
    if receipt['name'] != os.environ['KUBEBRAIN_RJOB_NAME'] or not receipt['uid'] or receipt['matrix_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Native profile receipt does not identify this worker and plan')
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).splitlines()
    if len(set(devices)) != plan['gpu'] or not all('NVIDIA H800, GPU-' in device for device in devices):
        raise ValueError('Native profile requires its complete H800 allocation')
    if subprocess.check_output([plan['nsight'], '--version'], text=True).strip() != plan['nsight_version']:
        raise ValueError('Native profile collector changed')
    out = Path(plan['cloud_directory'])
    out.relative_to('/mnt/codesign-exp/ycfeng'); out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as cache:
        prefix = Path(cache) / 'bucket'; profile = prefix.with_suffix('.nsys-rep')
        try:
            with (out / 'capture.log').open('xb') as log:
                subprocess.run(rank_command(plan, prefix), stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            if profile.is_file():
                with profile.open('rb') as src, (out / profile.name).open('xb') as dst:
                    shutil.copyfileobj(src, dst)
    reference = json.loads(Path(plan['inputs']['prefix']).read_bytes())
    rank_paths = [out / 'ranks' / f'rank{rank}.json' for rank in range(plan['gpu'])]
    for rank, source in enumerate(rank_paths):
        report = json.loads(source.read_bytes()); ref = reference['ranks'][str(rank)]
        if not (report['rank'] == rank and report['native_exit_after_prefix'] and not report['formal_eligible']
                and report['completed_iterations'] == list(range(reference['iteration'] + 1))
                and all(report[k] == ref[k] for k in ('initial', 'prefix'))):
            raise ValueError(f'Rank {rank} did not reproduce the native prefix')
    files = [*rank_paths, out / 'capture.log']
    # A missing recording is an observable collector result; the CPU reader must keep it unknown.
    if (out / 'bucket.nsys-rep').exists():
        files.append(out / 'bucket.nsys-rep')
    originals = {}
    for file in files:
        with file.open('rb') as stream:
            originals[str(file.relative_to(out))] = dict(path=str(file), bytes=file.stat().st_size,
                                                         sha256=hashlib.file_digest(stream, 'sha256').hexdigest())
    with Path(plan['local_report']).open('x') as result:
        json.dump(dict(job=receipt['name'], uid=receipt['uid'], devices=devices, originals=originals,
                       execution_completed=True, profile_present='bucket.nsys-rep' in originals,
                       formal_eligible=False), result, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    capture(parser.parse_args().plan)
