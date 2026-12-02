"""Read sealed cold-worker identities for allocation proposals and formal policy registration."""
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import NamedTuple

import target_dense_timing_matrix as timing
from target_dense_timing_matrix import component_inventory, require
from target_timing_cases import IMAGE


DEFAULT_TASK_REL = timing.TASK.relative_to(timing.ROOT)
CUDA_COMPAT_LIBRARY = Path('/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat/libcuda.so.580.178.04')
# Recorded provenance only. These exact identities are never read as active sources.
HISTORICAL_PROVENANCE = {
    '/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat/libcuda.so.1':
        'dcdf334aeb177c95b3385b797c9b871d03a287895713c6d107f79096b0985aa9',
    '/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat/libcuda.so.580.178.04':
        'dcdf334aeb177c95b3385b797c9b871d03a287895713c6d107f79096b0985aa9',
    str(timing.ORIGINAL / 'target_dense_operand_submission_1115fk.json'):
        'd54da1c4719805ff9434146a12695ca43983f4bb6bfacaefb8be64c7a327dc0d',
}


def verify_cuda_compat_loader(library=None):
    """Check the live loader name against the versioned pin without reading library bytes."""
    target = CUDA_COMPAT_LIBRARY if library is None else Path(library)
    alias = target.with_name('libcuda.so.1')
    try:
        require(stat.S_ISREG(target.lstat().st_mode), f'CUDA compatibility pin is not a regular file: {target}')
        require(alias.resolve(strict=True) == target.resolve(strict=True),
                f'CUDA loader {alias} does not resolve to {target}')
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'Cannot resolve CUDA loader {alias} to {target}') from exc


class CheckoutBinding(NamedTuple):
    """Historical receipt identities and the checkout whose bytes must satisfy them."""
    recorded_root: Path
    recorded_task: Path
    local_root: Path
    local_task: Path

    @staticmethod
    def task_directory(task):
        raw = Path(task)
        lexical = Path(os.path.normpath(os.path.abspath(raw)))
        try:
            resolved = raw.resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError(f'Unresolvable or looping task directory symlink: {raw}') from exc
        # A link followed by '..' can land back on the lexical path despite traversing the link.
        require(resolved == lexical and not ('..' in raw.parts and any(p.is_symlink() for p in raw.parents)),
                f'Symlink in local task directory: {raw}')
        return lexical

    @classmethod
    def for_task(cls, recorded_task, local_task):
        recorded, local = Path(recorded_task), cls.task_directory(local_task)
        require(recorded.is_absolute() and '..' not in recorded.parts, 'Invalid recorded task directory')
        root = timing.ROOT
        canonical_rel = timing.TASK.relative_to(root) if timing.TASK.is_relative_to(root) else DEFAULT_TASK_REL
        if canonical_rel.parts and recorded.parts[-len(canonical_rel.parts):] == canonical_rel.parts:
            relative = canonical_rel
        elif local == recorded:  # A recording produced in the explicitly selected directory.
            return cls(root, recorded, root, local)
        else:
            require(local.is_relative_to(root) and local != root, 'Foreign recorded task directory')
            relative = local.relative_to(root)
            require(relative.parts and recorded.parts[-len(relative.parts):] == relative.parts,
                    'Foreign recorded task directory')
        recorded_root = recorded.parents[len(relative.parts) - 1]
        require(recorded_root != Path(recorded.anchor), 'Invalid recorded checkout root')
        return cls(recorded_root, recorded, root, local)

    def recorded_source(self, local):
        path = Path(local)
        require(path.is_relative_to(self.local_root) and '..' not in path.parts, f'Invalid checkout source: {path}')
        return str(self.recorded_root / path.relative_to(self.local_root))

    def recorded_receipt(self, local):
        path = Path(local)
        require(path.parent == self.local_task and '..' not in path.parts, f'Invalid local receipt: {path}')
        return str(self.recorded_task / path.name)

    def command(self, argv, *, receipts=()):
        # Translate only whole path arguments of the expected command, never producer text.
        receipt_set = {Path(r) for r in receipts}
        return [self.recorded_receipt(arg) if Path(arg) in receipt_set else
                self.recorded_source(arg) if Path(arg).is_relative_to(self.local_root) else arg for arg in argv]

    @staticmethod
    def local_receipt(task, path):
        task = CheckoutBinding.task_directory(task)
        require(not path.is_symlink(), f'Pilot receipt is a symlink: {path}')
        require(path.parent == task and path.resolve().parent == task,
                f'Pilot receipt escapes local task directory: {path}')
        return path

    def receipt(self, recorded):
        path = Path(recorded)
        require(str(path) == str(recorded) and path.parent == self.recorded_task,
                f'Foreign pilot receipt: {recorded}')
        return self.local_receipt(self.local_task, self.local_task / path.name)

    def local_source(self, recorded, *, allow_cuda_compat=False):
        path = Path(recorded)
        require(str(path) == recorded and path.is_absolute() and '..' not in path.parts,
                f'Invalid frozen source path: {recorded}')
        if path.parent == self.recorded_task:
            return self.receipt(recorded)
        if path.is_relative_to(self.recorded_root):
            local = self.local_root / path.relative_to(self.recorded_root)
            require(local.resolve().is_relative_to(self.local_root), f'Source escapes local checkout: {local}')
            return local
        require((allow_cuda_compat and path == CUDA_COMPAT_LIBRARY) or
                any(path.is_relative_to(base) for base in (timing.TARGET, Path(timing.PYTHON).parents[1])),
                f'Unmapped frozen source: {recorded}')
        return path

    def local_sources(self, frozen, *, allow_historical=False, allow_cuda_compat=False):
        require(not (allow_historical and allow_cuda_compat), 'Conflicting runtime provenance policies')
        require(isinstance(frozen, dict) and frozen, 'Missing frozen source manifest')
        sources = {}
        for path, digest in frozen.items():
            require(isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest),
                    f'Invalid frozen source digest: {path}')
            if allow_historical and path in HISTORICAL_PROVENANCE:
                require(digest == HISTORICAL_PROVENANCE[path], f'Changed historical provenance digest: {path}')
            else:
                path = str(self.local_source(path, allow_cuda_compat=allow_cuda_compat))
            sources[path] = digest
        require(len(sources) == len(frozen), 'Conflicting frozen source paths')
        return sources


class SealedJSON(NamedTuple):
    value: dict
    digest: str
    size: int

    @classmethod
    def read(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw), hashlib.sha256(raw).hexdigest(), len(raw))


class SlotFiles(NamedTuple):
    owner: SealedJSON
    plan: SealedJSON
    measurement: SealedJSON

    @classmethod
    def read(cls, path, checkout):
        owner = SealedJSON.read(checkout.receipt(path))
        require(owner.value.get('receipt_path') == str(path), 'Wrong pilot owner path')
        return cls(owner, SealedJSON.read(checkout.receipt(owner.value['matrix'])),
                   SealedJSON.read(checkout.receipt(owner.value['local_report'])))


def release_times(case, owner, gpu):
    """Exclude queue time. Pod start through container exit includes image/recipe startup and final writes."""
    require(isinstance(owner, dict), 'Invalid pilot owner')
    proof, terminal = owner.get('source_release_evidence'), owner.get('terminal')
    require(
        isinstance(proof, dict) and isinstance(terminal, dict)
        and owner.get('case') == case.name
        and type(owner.get('pilot_steps')) is int
        and owner['pilot_steps'] == 2
        and type(owner.get('gpu')) is int
        and owner['gpu'] == gpu
        and owner.get('image') == IMAGE
        and owner.get('freeze_released') is True
        and owner.get('source_hashes_unchanged') is True
        and type(owner.get('owner_exit_code')) is int
        and owner['owner_exit_code'] == 0
        and not owner.get('release_error')
        and proof.get('name')
        and proof['name'] == owner.get('name')
        and proof.get('uid')
        and terminal.get('phase') == proof.get('live_phase') == 'Succeeded'
        and proof.get('owner_exit_code') == 0
        and proof.get('image_verified') is True
        and proof.get('source_mount_verified') is True
        and proof.get('replica_exit_codes') == terminal.get('replica_exit_codes') == [0]
        and proof.get('restart_counts') == terminal.get('restart_counts') == [0],
        f'{case.name}: missing verified {gpu}-GPU pilot owner',
    )
    def singleton(record, key):
        entries = record.get(key)
        require(isinstance(entries, list) and len(entries) == 1 and isinstance(entries[0], dict),
                f'Missing single pilot {key} entry')
        return entries[0]

    replica = singleton(terminal, 'replicas')
    status = replica.get('status')
    require(isinstance(status, dict) and isinstance(replica.get('name'), str) and replica['name']
            and isinstance(status.get('nodeName'), str) and status['nodeName'], 'Missing pilot replica status or identity')
    container = singleton(status, 'containerStatuses')
    state = container.get('state')
    terminated = state.get('terminated') if isinstance(state, dict) else None
    require(isinstance(terminated, dict) and type(terminated.get('exitCode')) is int and terminated['exitCode'] == 0
            and type(container.get('restartCount')) is int and container['restartCount'] == 0
            and container.get('imageID') == IMAGE, 'Wrong pilot image or container verdict')

    def date(record, key):
        stamp = record.get(key)
        require(isinstance(stamp, str), f'Missing pilot timestamp: {key}')
        try:
            value = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid pilot timestamp: {key}') from exc
        require(value.tzinfo is not None, 'Missing platform clock zone')
        return value

    pod, start, end = date(status, 'startTime'), date(terminated, 'startedAt'), date(terminated, 'finishedAt')
    require(pod <= start < end, 'Invalid pilot allocation clock')
    return dict(
        container_seconds=(end - start).total_seconds(),
        allocation_seconds=(end - pod).total_seconds(),
        node=status['nodeName'],
        replica=replica['name'],
    )


def measured_bound(case, rank, bound, modes, checked):
    """Resolve each component's evidence against the sealed owner and measurement once per read."""
    source = bound.get('source')
    require(isinstance(source, dict) and source.get('case') == case.name and source.get('rank') == rank
            and source.get('pilot_steps') == 2 and set(source.get('owners', {})) == set(modes),
            'Missing case/rank-bound released allocation source')
    from operand_pilot_protocol import pilot_case
    from target_timing_cases import check_operand_identity
    pilot = pilot_case(case.name, source.get('recording_marker'))
    check_operand_identity(pilot, source)
    parts = bound.get('components')
    require(isinstance(parts, list) and all(isinstance(p, dict) for p in parts) and
            Counter((p.get('mode'), p.get('component')) for p in parts) ==
            component_inventory(modes, measured=True), 'Incomplete measured component inventory')
    for mode, ref in source['owners'].items():
        path, digest, measurement = (ref[k] for k in ('path', 'sha256', 'measurement_sha256'))
        key = rank, mode, path, digest, measurement
        if (rank, mode) in checked:
            require(checked[rank, mode][0] == key, 'Conflicting cold measurements for one slot')
        else:
            checkout = CheckoutBinding.for_task(Path(path).parent, timing.TASK)
            files = SlotFiles.read(path, checkout)
            owner, plan, report = (record.value for record in files)
            check_operand_identity(pilot, owner, plan, report)
            times = release_times(case, owner, 1)
            require(all(owner.get(k) == v for k, v in plan.items()) and plan.get('source_sha256') and
                    plan.get('inputs_sha256') == report.get('inputs_sha256') and
                    files.owner.digest == digest and owner['receipt_path'] == path and
                    files.measurement.digest == owner['measurement_sha256'] == measurement and
                    report.get('case') == case.name and report.get('formal_eligible') is False and
                    report.get('pilot_steps') == 2 and report.get('execution_completed') is True and
                    report.get('CUDA_DEVICE_MAX_CONNECTIONS') == '1' and
                    owner['rank'] == report['rank'] == rank and owner['slot'] == report['slot'] == mode and
                    report['job'] == owner['name'] and report['replica'] == times['replica'] and
                    report['plan_sha256'] == owner['matrix_sha256'] == files.plan.digest,
                    'Foreign or unbound released worker evidence')
            identity = owner['name'], owner['source_release_evidence']['uid'], times['replica']
            run = pilot.recording_marker, plan['marker'], plan['inputs_sha256'], plan['source_sha256']
            require(all(identity) and all(other_run == run and all(a != b for a, b in zip(identity, other_id))
                    for _, other_id, other_run, _ in checked.values()), 'Reused cold allocation or mixed source freeze')
            checked[rank, mode] = key, identity, run, files
        require(all(p.get('evidence') == f'{path}#{digest} / measurement {measurement}'
                    for p in parts if p['mode'] == mode), 'Component refers to a different release')


# Cache only the digest of an internally computed proposal, never caller-owned mutable bounds.
# The key seals the complete slot set and the five recording/qualification receipts.
_projections = {}


def projection_digest(allocation):
    return hashlib.sha256(json.dumps(allocation, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).digest()


def remember_projection(case, observations, inputs_sha, blockers, allocation, checkout):
    slots = tuple(sorted((o['rank'], o['mode'], o['owner']['path'], o['owner']['sha256'],
                          o['owner']['measurement_sha256']) for o in observations))
    key = case.name, case.recording_marker, slots, tuple(sorted(inputs_sha.items())), checkout
    if len(_projections) >= 8:
        _projections.pop(next(iter(_projections)))
    _projections[key] = None if blockers or allocation is None else projection_digest(allocation)


def verify_projection(case, records, checked):
    from operand_pilot_bounds import _analyze, _recording_inputs, pilot_case, verify_worker_sources

    slots = tuple(sorted(key for key, _, _, _ in checked.values()))
    _, _, (marker, worker_marker, hashes, sources), _ = next(iter(checked.values()))
    pilot = pilot_case(case.name, marker)
    # Recheck active configuration, CP source gates and input bytes even on a cache hit.
    checkout, recording, native_pins = _recording_inputs(pilot, timing.TASK)
    require({Path(path).parent for _, _, path, _, _ in slots} == {checkout.recorded_task},
            'Mixed pilot receipt directories')
    require(recording[2] == hashes, 'Changed allocation input receipt')
    verify_worker_sources(pilot, sources, hashes, checkout, worker_marker=worker_marker, native_pins=native_pins,
                          sealed_only=True)
    key = case.name, marker, slots, tuple(sorted(hashes.items())), checkout
    if key not in _projections:
        # Compute with the same triplet bytes already charged to this registration pass.
        preloaded = {checkout.receipt(slot[2]): files for slot, _, _, files in checked.values()}
        _analyze(pilot, preloaded.keys(), checkout, recording, native_pins=native_pins,
                 sealed_only=True, preloaded=preloaded)
    require(key in _projections and _projections[key] is not None, 'Canonical analyzer blocked the allocation')
    require(projection_digest(records) == _projections[key], 'Allocation differs from canonical analyzer proposal')
