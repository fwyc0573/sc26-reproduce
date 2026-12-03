"""Acquire two independent torchruns on the allocated node; retain all original trace evidence."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

from cp_p2p_protocol import require
from submit_cp_p2p_benchmark import HERE, plan
import target_dense_timing_matrix as timing


def staging_parent(cloud):
    # The worker is Linux. A user-supplied TMPDIR may itself be a JuiceFS/FUSE
    # mount (including a different mount from cloud); resolve the actual mount.
    mounts = {}
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        entry, fs = line.split(' - ', 1)
        mounts[Path(entry.split()[4].replace(r'\040', ' '))] = fs.split()[0]
    for candidate in (os.getenv('TMPDIR'), '/tmp'):
        if not candidate:
            continue
        path = Path(candidate).resolve()
        if path.is_relative_to(cloud.resolve()) or not path.is_dir():
            continue
        fs = next((mounts[d] for d in (path, *path.parents) if d in mounts), None)
        if fs in ('tmpfs', 'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'overlay', 'zfs'):
            return path
    raise ValueError('no worker-local temporary filesystem for Nsight capture')


def run(path, checksum):
    p = json.loads(path.read_bytes())
    require(
        timing.sha256(path) == checksum and p == plan(p['marker']), 'registration or frozen sources changed'
    )
    out = Path(p['cloud_directory'])
    out.mkdir(exist_ok=False)
    stage = Path(tempfile.mkdtemp(prefix='t05-p2p-', dir=staging_parent(out)))
    try:
        acquire(p, path, checksum, stage, out)
    except Exception as exc:
        status = dict(plan_sha256=checksum, local_stage=str(stage), error=str(exc),
                      returncode=getattr(exc, 'returncode', None))
        if isinstance(exc, DiscoveryError):
            status.update(command=exc.cmd, log=str(exc.log), stdout_tail=exc.stdout_tail, stderr_tail=exc.stderr_tail)
        # Keep the originals even if the cloud mount itself is the source of the failure.
        try:
            timing.write_json(stage / 'failure.json', status)
            diagnostics = out / 'failure'
            diagnostics.mkdir()
            shutil.copyfile(stage / 'failure.json', diagnostics / 'failure.json')
            for log in stage.glob('*.log'):
                shutil.copyfile(log, diagnostics / log.name)
        except OSError as copy_error:
            print(f'Could not archive all diagnostics: {copy_error}; local stage: {stage}', file=sys.stderr)
        if isinstance(exc, (DiscoveryError, LoggedCommandError)):
            raise
        raise ValueError(f'{exc}; retained local stage: {stage}') from exc
    shutil.rmtree(stage)


class LoggedCommandError(subprocess.CalledProcessError):
    def __str__(self):
        return f'{super().__str__()}; diagnostic log: {self.log}\n{self.output}'


class DiscoveryError(ValueError):
    def __init__(self, cmd, log, code, stdout, stderr):
        self.cmd, self.log, self.returncode = cmd, log, code
        self.stdout_tail, self.stderr_tail = (data[-4096:].decode('utf-8', errors='replace')
                                             for data in (stdout, stderr))
        super().__init__(f'{cmd} returned {code}; diagnostic log: {log}\n'
                         f'stdout: {self.stdout_tail}\nstderr: {self.stderr_tail}')


def discover(log, *cmd):
    """Keep both diagnostic streams; only unmodified stdout is evidence for parsing."""
    try:
        result = subprocess.run(cmd, capture_output=True)
        stdout, stderr, code = result.stdout, result.stderr, result.returncode
    except OSError as exc:
        stdout, stderr, code = b'', str(exc).encode('utf-8'), None
    with log.open('xb') as stream:
        stream.writelines((b'stdout:\n', stdout, b'\nstderr:\n', stderr))
    if code != 0:
        raise DiscoveryError(cmd, log, code, stdout, stderr)
    return stdout.decode('utf-8')


def run_logged(cmd, log, env):
    try:
        with log.open('x') as stream:
            subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 4096))
            tail = stream.read().decode(errors='replace').rstrip()
        error = LoggedCommandError(exc.returncode, exc.cmd, output=tail)
        error.log = log
        raise error from exc


def verified_copy(src, dst, digest):
    with src.open('rb') as source, dst.open('xb') as destination:
        shutil.copyfileobj(source, destination, length=1024 * 1024)
    require(timing.sha256(dst) == digest, f'staging checksum mismatch: {src.name}')


def acquire(p, path, checksum, local, cloud):
    shutil.copyfile(path, local / 'plan.json')

    cards = discover(
        local / 'gpu-query.log', 'nvidia-smi', '--query-gpu=index,name,uuid,pci.device_id,driver_version', '--format=csv,noheader'
    ).splitlines()
    require(
        len(cards) == 8 and all('H800' in c and '0x232410DE' in c.upper().replace('0X', '0x') for c in cards),
        'not an eight-H800 SXM node',
    )
    info = dict(
        plan_sha256=checksum,
        cards=cards,
        topology=discover(local / 'topology.log', 'nvidia-smi', 'topo', '-m'),
        nsys=discover(local / 'nsys-version.log', 'nsys', '--version').strip(),
        node=os.environ['KUBEBRAIN_NODE_NAME'],
        commands={},
        files={},
    )
    help_text = discover(local / 'nsys-help.log', 'nsys', 'profile', '--help')
    flags = [f + '=true' for f in ('--cuda-event-trace', '--cuda-trace-all-apis') if f in help_text]
    for mode in p['modes']:
        cmd = [
            timing.PYTHON,
            '-m',
            'torch.distributed.run',
            '--standalone',
            '--nproc-per-node=8',
            '--no-python',
        ]
        if mode == 'profile':
            cmd += [
                'nsys',
                'profile',
                '--trace=cuda,nvtx',
                '--sample=none',
                '--cpuctxsw=none',
                *flags,
                '--output=' + str(local / 'rank%q{RANK}'),
            ]
        cmd += [timing.PYTHON, '-B', str(HERE / 'cp_p2p_benchmark.py'), str(local), mode, checksum]
        info['commands'][mode] = cmd
        run_logged(cmd, local / (mode + '.log'), dict(
            os.environ, TMPDIR=str(local), **p['transport_policy']['environment'],
            NCCL_DEBUG_FILE=str(local / (mode + '.nccl.%h.%p.log')),
        ))
    for rank in range(8):
        rep = local / f'rank{rank}.nsys-rep'
        sql = local / f'rank{rank}.sqlite'
        cmd = ['nsys', 'export', '--type=sqlite', '--output=' + str(sql), str(rep)]
        info['commands'][f'export-{rank}'] = cmd
        run_logged(cmd, local / f'export-{rank}.log', dict(os.environ, TMPDIR=str(local)))
        require(all(x.is_file() and x.stat().st_size for x in (rep, sql)), 'empty or missing Nsight artifact')
        require(
            not any(Path(str(sql) + suffix).exists() for suffix in ('-wal', '-journal')),
            'SQLite export still depends on journal files',
        )
        with closing(sqlite3.connect(sql.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            require(
                db.execute("select 1 from sqlite_master where type='table' limit 1").fetchone(),
                'SQLite export has no profiler tables',
            )
    for mode in p['modes']:
        for rank in range(8):
            r = json.loads((local / f'{mode}-{rank}.json').read_bytes())
            pid = r['settings']['pid']
            require(len(list(local.glob(f'{mode}.nccl.*.{pid}.log'))) == 1, 'missing NCCL route log')
    require(p == plan(p['marker']), 'worker sources changed during collection')
    # torchrun and all exporters have exited; all stdout handles are closed.
    # Publish only the declared originals, not transient Nsight scratch files.
    names = ['plan.json', *(f'rank{r}.{ext}' for r in range(8) for ext in ('sqlite', 'nsys-rep'))]
    for mode in p['modes']:
        names.extend(
            [
                f'{mode}.log',
                *(f'{mode}-{r}.json' for r in range(8)),
                *(f.name for f in local.glob(f'{mode}.nccl.*.log')),
            ]
        )
    hashes = {name: timing.sha256(local / name) for name in names}
    require(hashes['plan.json'] == checksum, 'staged registration changed')
    for name, digest in hashes.items():
        verified_copy(local / name, cloud / name, digest)
    info['files'] = hashes
    manifest = local / 'inventory.pending'
    timing.write_json(manifest, info, exclusive=True)
    pending = cloud / manifest.name
    verified_copy(manifest, pending, timing.sha256(manifest))
    pending.rename(cloud / 'inventory.json')



if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2])
