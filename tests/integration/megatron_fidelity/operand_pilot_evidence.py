"""Read sealed cold-worker identities for allocation proposals and formal policy registration."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from target_dense_timing_matrix import component_inventory, require, sha256
from target_timing_cases import IMAGE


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
    def read(cls, path):
        owner = SealedJSON.read(path)
        return cls(owner, SealedJSON.read(owner.value['matrix']), SealedJSON.read(owner.value['local_report']))


def release_times(case, owner, gpu):
    """Exclude queue time. Pod start through container exit includes image/recipe startup and final writes."""
    proof = owner.get('source_release_evidence') or {}
    terminal = owner.get('terminal') or {}
    require(
        owner.get('case') == case.name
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
    (replica,) = terminal['replicas']
    status = replica['status']
    (container,) = status['containerStatuses']
    exit = container['state']['terminated']
    require(
        exit['exitCode'] == container['restartCount'] == 0 and container['imageID'] == IMAGE,
        'Wrong pilot image or container verdict',
    )

    def date(stamp):
        value = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
        require(value.tzinfo is not None, 'Missing platform clock zone')
        return value

    pod, start, end = map(date, (status['startTime'], exit['startedAt'], exit['finishedAt']))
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
            files = SlotFiles.read(path)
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


def remember_projection(case, observations, inputs_sha, blockers, allocation):
    slots = tuple(sorted((o['rank'], o['mode'], o['owner']['path'], o['owner']['sha256'],
                          o['owner']['measurement_sha256']) for o in observations))
    key = case.name, case.recording_marker, slots, tuple(sorted(inputs_sha.items()))
    if len(_projections) >= 8:
        _projections.pop(next(iter(_projections)))
    _projections[key] = None if blockers or allocation is None else projection_digest(allocation)


def verify_projection(case, records, checked):
    from operand_pilot_bounds import analyze, pilot_case

    slots = tuple(sorted(key for key, _, _, _ in checked.values()))
    roots = {Path(path).parent for _, _, path, _, _ in slots}
    require(len(roots) == 1, 'Mixed pilot receipt directories')
    root, = roots
    _, _, (marker, _, hashes, _), _ = next(iter(checked.values()))
    pilot = pilot_case(case.name, marker)
    files = pilot.evidence(root)
    require(set(hashes) == {'native_submission', 'native_verified', 'qualification_submission',
                            'qualification', 'native_business'} and
            all(sha256(files[k]) == d for k, d in hashes.items()), 'Changed allocation input receipt')
    key = case.name, marker, slots, tuple(sorted(hashes.items()))
    if key not in _projections:
        # Reproduce the projection from the sealed JSONs without rereading mounted profiles.
        preloaded = {Path(slot[2]): files for slot, _, _, files in checked.values()}
        analyze(pilot, preloaded.keys(), root, sealed_only=True, preloaded=preloaded)
    require(key in _projections and _projections[key] is not None, 'Canonical analyzer blocked the allocation')
    require(projection_digest(records) == _projections[key], 'Allocation differs from canonical analyzer proposal')
