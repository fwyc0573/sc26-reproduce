"""CPU-only witnesses: sealed 2-step recording -> five independent cold owners -> allocation contract."""

from datetime import datetime, timedelta, timezone
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

H = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'
sys.path.insert(0, str(H))
import attention_elapsed_plan as attention
import context_operands as wire
import operand_pilot_bounds as pilot
import target_dense_timing_matrix as timing
from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, HISTORICAL_PROVENANCE
from operand_pilot_protocol import artifact_paths, command, representative_ranks
from run_target_overlap_operands import capture_command
from submit_operand_pilot_modes import pilot_sources
from target_timing_cases import training_arguments
from target_timing_cases import get_case
from target_timing_release import attempt_rows

M = 10**6
S = 10**9


def measurement_case(name):
    return pilot.pilot_case(name, 'test-recording')


@pytest.fixture(autouse=True)
def isolated_recording_owners():
    # Synthetic workers exercise the real owner check against a test-local trust anchor.
    from unittest.mock import patch
    with patch.dict(timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS):
        yield


def owner(case, gpu, name, seconds):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    proof = dict(
        name=name,
        uid='cpu-test-' + name,
        live_phase='Succeeded',
        owner_exit_code=0,
        image_verified=True,
        source_mount_verified=True,
        replica_exit_codes=[0],
        restart_counts=[0],
    )
    status = dict(
        startTime=(start - timedelta(seconds=3)).isoformat(),
        nodeName='fixture-node',
        containerStatuses=[
            dict(
                imageID=pilot.IMAGE,
                restartCount=0,
                state={
                    'terminated': dict(
                        exitCode=0,
                        startedAt=start.isoformat(),
                        finishedAt=(start + timedelta(seconds=math.ceil(seconds))).isoformat(),
                    )
                },
            )
        ],
    )
    return dict(
        **case.recording_identity, case=case.name,
        pilot_steps=2,
        name=name,
        image=pilot.IMAGE,
        gpu=gpu,
        source_release_evidence=proof,
        terminal=dict(
            phase='Succeeded',
            replicas=[dict(name=name + '-replica', status=status)],
            replica_exit_codes=[0],
            restart_counts=[0],
        ),
        source_hashes_unchanged=True,
        freeze_released=True,
        owner_exit_code=0,
    )


def capture_pins(case):
    library = CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1') if case.recording_marker == 'op1128a' else CUDA_COMPAT_LIBRARY
    return {str(p): timing.sha256(p) for p in
            (case.configuration, H / 'run_target_overlap_operands.py', H / 'capture_target_native.py', library)}


def recording(case, root, heavier_peer=None, padding=0, *, native_plan=None, prepare_qualification=None, register=True):
    e = case.evidence(root)
    startup = dict(environment='0', torch_deterministic=False)
    setting = dict(startup, modules=[True] * 8)
    native = dict(
        **case.recording_identity, case=case.name,
        pilot_steps=2,
        qualified_native_operands=True,
        execution_completed=True,
        source_hashes_unchanged=True,
        attention_setting=startup,
        total_rank_steps=2 * case.world,
        ranks=[],
        worker_h800=['Fixture H800'] * case.world,
        volume_snapshot=dict(
            path=str(pilot.VOLUME),
            measured_at='2026-01-01T00:00:00+00:00',
            total_bytes=10**13,
            free_bytes=10**12,
            available_bytes=10**11,
        ),
    )
    cmd = dict(case=case.name, steps=2, microbatches=case.microbatches, world_size=case.world,
               training_arguments=training_arguments(case, None), command=capture_command(case, timing.TARGET, case.native_directory()),
               directory=str(case.native_directory()))
    config_sha = timing.sha256(case.configuration)
    native.update(commands=[dict(cmd, returncode=0)], configuration_sha256=config_sha)
    reductions = []
    for rank in range(case.world):
        steps = []
        stage = rank // case.cp
        # CP2 archive extents include the serialization header on each boundary tensor.
        pp_extent = case.pipeline_receives_per_step(rank) * (2*2048*4096 + 1024) if case.cp == 2 else 10*M
        for i in range(2):
            sends = wire.expected_sends(wire.protocol(case), rank, i) if case.cp == 2 else []
            inventory = wire.send_inventory(sends)
            cp = inventory['bytes']
            red = (60 - 10 * i) * M
            steps.append(
                dict(
                    ordinal=i,
                    reductions=1,
                    reduction_operand_bytes=[red],
                    operand_file_bytes=dict(pipeline=pp_extent, cp=cp, reduction=red),
                    context_sha256='b' * 64,
                    context_writer=dict(
                        **inventory, write_seconds=cp / (40 * M), step_seconds=cp / (40 * M) + 2 + (rank == heavier_peer)
                    ),
                )
            )
            if rank == case.stage_ranks(stage)[0]:
                reductions.append(
                    dict(
                        step=i,
                        members=list(case.stage_ranks(stage)),
                        peer_ordinals=[0] * case.cp,
                        shape=[red // 4],
                        op='SUM',
                        dtype='torch.float32',
                        original_inputs_exact=True,
                        completed_outputs_exact=True,
                    )
                )
        writes = {
            k: dict(bytes=n * M, ns=n * S // 40)
            for k, n in [('initial', 2), ('reductions', 110)]
        }
        writes['pipeline'] = dict(bytes=2*pp_extent, ns=2*pp_extent*S//(40*M))
        native['ranks'].append(
            dict(
                rank=rank,
                steps=steps,
                report_sha256='a' * 64,
                report=str(case.native_directory() / f'samples/audit/rank{rank}.json'), audit_bytes=1024 + padding,
                initial_state=dict(bytes=2 * M),
                model_stage=dict(pp_rank=stage, layers=8),
                operand_writes=writes,
                attention_setting=setting,
            )
        )
    qualified = dict(
        **case.recording_identity, case=case.name,
        pilot_steps=2,
        passed=True,
        execution_completed=True,
        ranks=case.world,
        steps=2,
        total_rank_steps=case.world * 2,
        attention_settings=[setting] * case.world,
        reductions=reductions, fixture_padding=" " * padding,
        native_directory=str(case.native_directory()),
    )
    if case.cp == 2:
        sources = wire.source_paths(
            case, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
        )
        native.update(
            context_registration=wire.protocol(case).registration,
            context_source_sha256={str(p): timing.sha256(p) for p in sources},
        )
    timing.write_json(e['native_business'], native)
    checksum = qualified['native_business_sha256'] = timing.sha256(e['native_business'])
    if case.cp == 2:
        qualified['context_writer_inventory'] = [[wire.send_inventory(wire.expected_sends(wire.protocol(case), rank, i))
                                                  for i in range(2)] for rank in range(case.world)]
        qualified['context_manifest'], _ = wire.binding(case, native, checksum, 'all')
    recorder = owner(case, case.world, 'record', 60) | dict(
        marker=case.native_marker, mounts=[], command=['bash', '-c', 'exec native'],
        attention_environment='0', commands=[cmd], configuration_sha256=config_sha,
        source_sha256=capture_pins(case) | {str(p): timing.sha256(p) for p in (timing.TARGET/'pretrain_gpt.py',
            Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages/torch/version.py')},
        cloud_directory=str(case.native_directory()),
        receipt_path=str(e['native_submission']),
        local_report=str(e['native_business']),
        verified_path=str(e['native_verified']),
    )
    if native_plan:
        recorder.update(native_plan, command=['/bin/bash', '-c', native_plan['recipe'] + 'exec native'])
    timing.write_json(e['native_submission'], recorder)
    timing.write_json(
        e['native_verified'],
        dict(
            **case.recording_identity, pilot_steps=2,
            passed=True,
            business_sha256=checksum,
            release_evidence=recorder['source_release_evidence'],
        ),
    )
    cpu_plan = prepare_qualification() if prepare_qualification else {}
    if cpu_plan:
        timing.write_json(cpu_plan['plan_path'], cpu_plan, exclusive=True)
    timing.write_json(e['qualification'], qualified)
    keys = ('native_business', 'native_submission', 'native_verified')
    timing.write_json(
        e['qualification_submission'],
        cpu_plan | owner(case, 0, 'qualify', 125)
        | dict(
            marker=case.operand_marker, cloud_directory=str(case.qualification_directory()),
            native_directory=str(case.native_directory()),
            qualification_sha256=timing.sha256(e['qualification']),
            source_sha256=cpu_plan.get('source_sha256') or (recorder['source_sha256'] | {
                str(p): timing.sha256(p) for p in (H / 'run_target_dense_overlap_qualification.py',
                    H / 'qualify_target_dense_operands.py', *(e[k] for k in keys))}),
            **{k: str(e[k]) for k in keys},
        ),
    )
    hashes = {k: timing.sha256(e[k]) for k in (*keys, 'qualification', 'qualification_submission')}
    if register:
        assert case.recording_marker in ('test-recording', 'another-recording')
        timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS[case.name, case.recording_marker] = hashes['qualification_submission']
    return native, hashes


def reseal_native(case, root, native):
    files = case.evidence(root)
    timing.write_json(files['native_business'], native)
    q, v, cpu = (json.loads(files[k].read_bytes()) for k in ('qualification', 'native_verified', 'qualification_submission'))
    q['native_business_sha256'] = v['business_sha256'] = timing.sha256(files['native_business'])
    timing.write_json(files['native_verified'], v)
    timing.write_json(files['qualification'], q)
    cpu['qualification_sha256'] = timing.sha256(files['qualification'])
    for k in ('native_business', 'native_verified', 'native_submission'):
        cpu['source_sha256'][str(files[k])] = timing.sha256(files[k])
    timing.write_json(files['qualification_submission'], cpu)


def formal_cost_fixture(case, rank, mode, reductions, steps):
    strict = mode == 'strict'
    live = 'strict' if strict else 'warmup'
    amounts = {}
    for row in reductions:
        if rank in row['members']:
            section = live if strict or row['step'] == 0 else 'measured'
            n = math.prod(row['shape']) * 4  # recording() emits float32 groups
            counts = amounts.setdefault(section + '.reduction.inventory', dict.fromkeys(
                ('reference_input_payload', 'local_snapshot_payload', 'output_check_payload'), 0))
            counts['reference_input_payload'] += len(row['members']) * n
            counts['local_snapshot_payload'] += 2 * n
            counts['output_check_payload'] += n
    for section in set((live, 'strict' if strict else 'measured')):
        section_steps = 2 if strict else 1
        recv = section_steps * 3 * 1024**3
        wire_bytes = recv * (1 + strict)
        amounts[section + '.cp.read_check_stage'] = dict(wire_read=wire_bytes, wire_sha=wire_bytes, stage_payload=recv)
        boundary = section_steps * case.pipeline_receives_per_step(rank) * 2 * 2048 * 4096
        amounts[section + '.pp.inventory'] = dict.fromkeys(('reference_payload', 'identity_payload', 'copy_payload'), boundary)
    for op in ('identity', 'copy'):
        amounts[f'{live}.pp.{op}'] = dict(tensor_payload=amounts[f'{live}.pp.inventory'][op + '_payload'])
    amounts[f'{live}.pp.load'] = dict(file_extent=sum(s['read_bytes']['pipeline'] for s in steps[:2 if strict else 1]))
    return dict(**case.recording_identity, schema='dense-replay-cost-v1', case=case.name, mode=mode, rank=rank,
                warmups=int(not strict), measured_steps=int(not strict), bytes=amounts,
                warmup_or_strict_stream_elapsed_ms={live + '.' + op: 2. for op in ('pp.copy', 'reduction.to_device',
                    'reduction.reconstruction_snapshot', 'reduction.check_snapshot', 'cp.read_check_stage.stage')},
                cp_worker_overlap=[dict(ordinal=i, section=live, active_union_ns=dict(read=6, wire_sha=2, stage=4),
                                        any_active_ns=10) for i in range(2 if strict else 1)])


def mode_receipts(case, root, *, rate=None, heavier_peer=None, ranks=None, padding=0, gap_ns=S, formal_override=None):
    native, hashes = recording(case, root, heavier_peer, padding)
    files = case.evidence(root)
    sources = {str(p): timing.sha256(p) for p in pilot_sources(case)}
    recorder = json.loads(files['native_submission'].read_bytes())
    sources.update(pilot.shared_pins(recorder['source_sha256'], include_cuda_compat=True))
    sources.update({str(files[k]): v for k, v in hashes.items()})
    return write_mode_receipts(case, root, native, hashes, sources, 'fixture', rate=rate, ranks=ranks,
                               padding=padding, gap_ns=gap_ns, formal_override=formal_override)


def write_mode_receipts(case, root, native, hashes, sources, worker_marker, *, rate=None, ranks=None, padding=0,
                        gap_ns=S, formal_override=None):
    from replay_costs import CHILD
    rate = rate or (100 if case.cp == 2 else 10)
    files = case.evidence(root)
    reductions = json.loads(files['qualification'].read_bytes())['reductions']
    owners = []
    for r in (representative_ranks(case) if ranks is None else ranks):
        for slot in pilot.MODES:
            actual = pilot.PILOT_MODES.get(slot, slot)
            profile = actual in ('nvtx', 'on_nvtx')
            h = pilot.header(case)
            tags = dict(h, rank=r, mode=actual)
            setting = native['ranks'][r]['attention_setting']
            steps = []
            for i, s in enumerate(native['ranks'][r]['steps']):
                n = dict(s['operand_file_bytes'], initial=2 * M if i == 0 else 0)
                n['reduction'] *= case.cp
                n['cp'] *= 1 + (slot == 'strict')
                steps.append(
                    dict(
                        ordinal=i,
                        compute_ns=S,
                        read_bytes=n,
                        read_ns={k: round(b * 1000 / rate) for k, b in n.items()},
                    )
                )
            now = 42 + 2*S
            for i, step in enumerate(steps):
                step['start_monotonic_ns'] = now
                now += S + sum(step['read_ns'].values())
                step['end_monotonic_ns'] = now
                if not i:
                    now += gap_ns
            total = now - 42 + S
            metadata = {str(files['qualification']): files['qualification'].stat().st_size,
                        str(case.native_directory() / 'business.json'): files['native_business'].stat().st_size,
                        native['ranks'][r]['report']: native['ranks'][r]['audit_bytes']}
            cw = {k: sum(s['read_ns'][k] for s in steps) for k in pilot.STORE}
            child = dict(
                tags,
                schema='dense-replay-cost-v1',
                start_monotonic_ns=42,
                end_monotonic_ns=42 + total,
                bytes={k: {'bytes': sum(s['read_bytes'][k] for s in steps)} for k in pilot.STORE},
                elapsed_ns=total,
                exclusive_wall_ns=dict(cw, step_other=2 * S) | {'source.verify': 1000},
                residual_ns=3*S + gap_ns - 1000, interstep_transition_ns=gap_ns, post_final_step_ns=S,
                metadata_ns=1000, metadata_files=metadata | {str(files['qualification_submission']):
                                                             files['qualification_submission'].stat().st_size},
                json_verification={p: dict(bytes=n, sha256=d, elapsed_ns=100) for (p, n), d in zip(metadata.items(),
                    (hashes['qualification'], hashes['native_business'], native['ranks'][r]['report_sha256']))},
                formal_instrumentation=(None if case.cp == 1 else formal_override if formal_override and
                    (r, actual) == (formal_override['rank'], formal_override['mode']) else
                    formal_cost_fixture(case, r, actual, reductions, steps)),
                step_costs=steps,
                setup_ns=2 * S,
                attention_setting=setting,
                warmups=int(slot != 'strict'),
                measured_steps=int(slot != 'strict'),
            )
            raw = json.dumps(child)
            wall = dict(
                worker_setup=S,
                process_launch=S,
                child=total,
                process_exit_and_profile_flush=S,
                worker_artifact_validation=S,
                worker_publication=S,
            )
            worker = dict(
                tags,
                schema='dense-replay-worker-cost-v1',
                elapsed_ns=sum(wall.values()),
                exclusive_wall_ns=wall,
                published_bytes=512,
                child_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                artifact_file_bytes={'profile': M} if profile else {},
            )
            tag = f'rank{r}_{slot}'
            cloud = timing.CLOUD / tag
            artifacts = {k: dict(path=str(p), sha256='d' * 64) for k, p in artifact_paths(r, slot, cloud).items()}
            worker['artifact_file_bytes'].update({k: 1024 for k in artifacts if k != 'profile'})
            path = root / (tag + '.json')
            matrix = root / (tag + '_plan.json')
            receipt_path = root / (tag + '_submission.json')
            strict_path = root / f'rank{r}_strict_submission.json'
            worker['child_path'] = str(cloud / 'samples' / CHILD)
            worker['artifact_file_bytes']['business'] += padding
            if slot == 'strict':
                worker['artifact_file_bytes']['audit'] += padding
            plan = h | dict(
                source_sha256=sources, marker=worker_marker, local_report=str(path), plan_path=str(matrix),
                receipt_path=str(receipt_path), strict_owner=None if slot == 'strict' else str(strict_path),
                rank=r,
                slot=slot,
                inputs_sha256=hashes,
                policy=pilot.ALLOCATION_POLICY,
                resources=timing.replay_resources(pilot.ALLOCATION_POLICY),
                cloud_directory=str(cloud),
                child=command(case, r, slot, cloud, task=root),
            )
            matrix = root / (tag + '_plan.json')
            timing.write_json(matrix, plan)
            work = (
                owner(case, 1, tag, sum(wall.values()) / S)
                | plan
                | dict(matrix=str(matrix), matrix_sha256=timing.sha256(matrix))
            )
            report = h | dict(
                rank=r,
                slot=slot,
                inputs_sha256=hashes,
                plan_sha256=work['matrix_sha256'],
                node='fixture-node',
                CUDA_DEVICE_MAX_CONNECTIONS='1', input_verification_ns=2000,
                strict_dependency=None if slot == 'strict' else dict(owner=str(strict_path), owner_sha256=timing.sha256(strict_path),
                    measurement_sha256=timing.sha256(root / f'rank{r}_strict.json'), initial_sha256='a'*64,
                    file_bytes={'business': 1024+padding, 'audit': 1024+padding, 'log': 1024}, elapsed_ns=3000),
                placement=dict(
                    node='fixture-node',
                    runtime=plan['policy']['runtime'],
                    pci_device_id=plan['policy']['pci_device_id'],
                    uuid='GPU-12345678-1111-2222-3333-444444444444',
                ),
                job=tag,
                replica=tag + '-replica',
                execution_completed=True,
                child_cost_json=raw,
                initial_sha256='a' * 64,
                artifacts=artifacts,
                worker_cost=worker,
                attention_setting=setting,
                qualification_sha256=hashes['qualification'],
            )
            path = root / (tag + '.json')
            timing.write_json(path, report)
            work.update(local_report=str(path), measurement_sha256=timing.sha256(path))
            owners.append(root / (tag + '_submission.json'))
            timing.write_json(owners[-1], work)
    return owners


@pytest.mark.parametrize('cp', [1, 2])
def test_released_two_step_analysis(tmp_path, monkeypatch, cp):
    case = measurement_case(pilot.CASES[cp - 1])
    formal = get_case(case.name)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    registry = timing.registered_policy('allocation-v1')[1]
    monkeypatch.delitem(registry, case.name)  # Start this synthetic recording without a registered bound.
    receipts = mode_receipts(case, tmp_path)
    result = pilot.analyze(case, receipts, tmp_path)
    assert result['formal_eligible'] is False and result['pilot_steps'] == 2
    assert result['qualification']['container_seconds'] == 125
    rate = 100 if cp == 2 else 10
    assert result['slowest_reader_MBps'] == pytest.approx(rate) and all(
        s['reader_MBps'] == pytest.approx(rate) for o in result['workers'] for s in o['step_costs']
    )
    store = result['store']
    cp_bytes = 3221225472 * (cp == 2)
    pp_bytes = sum(case.pipeline_receives_per_step(r) * (2*2048*4096 + 1024) if cp == 2 else 10*M for r in range(case.world))
    assert store['writer_MBps'] == pytest.approx(40)
    assert store['pilot']['bytes'] == (112*M + 2*cp_bytes) * case.world + 2*pp_bytes
    assert store['projected']['sequence_independent_bytes'] == (2 + 60 + 14 * 50) * M * case.world
    assert store['projected']['sequence_dependent_bytes'] == 15 * (pp_bytes + cp_bytes * case.world)
    assert (
        store['capacity']['available_bytes'] < store['capacity']['free_bytes'] < store['capacity']['total_bytes']
    )
    units = result['allocation_v1']
    assert len(units) == case.world * 4 and not result['blockers'] and not result['split_proposals']
    parts = units['rank0/strict']['components']
    assert next(c['minutes'] for c in parts if c['component'] == 'reduction_read') == pytest.approx(cp * 760 / (60 * rate))
    assert [v['representative'] for v in result['role_equivalence'].values()] == list(range(case.world))
    if cp == 2:
        roles = result['role_equivalence']
        assert roles['6']['defined_send_bytes_per_step'] - roles['7']['defined_send_bytes_per_step'] == 536870912
    with pytest.raises(ValueError, match='no registered'):
        timing.unit_contract(formal)
    monkeypatch.setitem(registry, case.name, units)
    assert len(timing.unit_contract(formal)) == len(units)
    with pytest.raises(ValueError, match='pilot'):
        timing.ordinary_capture(result)
    with pytest.raises(ValueError, match='formal'):
        pilot.analyze(formal, receipts, tmp_path)
    # Two individually valid releases of the same geometry cannot share cold evidence or a policy.
    other = pilot.pilot_case(case.name, 'another-recording')
    recording(other, tmp_path)
    with pytest.raises(ValueError, match='foreign cold singleton plan'):
        pilot.analyze(other, receipts, tmp_path)
    units['rank0/strict']['source']['recording_marker'] = other.recording_marker
    with pytest.raises(ValueError, match='recording purpose or marker'):
        timing.unit_contract(formal)


@pytest.fixture
def split(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    case = measurement_case(pilot.CASES[0])
    owners = mode_receipts(case, tmp_path, rate=0.5)
    return case, pilot.analyze(case, owners, tmp_path)


def test_evidence_split_reaches_attempt_commands(split, monkeypatch, tmp_path):
    case, report = split
    key = 'rank0/rep0'
    records = report['allocation_v1']
    assert (
        report['unsplit_bounds'][key]['upper_elapsed_minutes'] > 105 and len(report['split_proposals'][key]) == 2
    )
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], case.name, records)
    units = timing.unit_contract(get_case(case.name))
    plan = dict(units=units, commands=timing.rank_commands(tmp_path, 0, case.name), cloud_directory=str(tmp_path))
    modes = []
    for i in range(2):
        unit = f'rep0_part{i}'
        k = 'rank0/' + unit
        assert units[k]['dependency'] == 'rank0/strict' and units[k]['minutes'] <= 105
        assert records[k]['split_reason']['slowest_reader_MBps'] == 0.5
        directory, rows = attempt_rows(plan, 0, unit, 1)
        assert all(directory in Path(r['directory']).parents for r in rows)
        modes += [r['mode'] for r in rows]
    assert modes == list(timing.MODES)


@pytest.mark.parametrize(
    'fault',
    [
        'overlap',
        'incomplete',
        'no_reason',
        'unmeasured',
        'no_flush',
        'not_over',
        'over_cap',
        'missing_component',
        'unsplit_also',
        'foreign',
    ],
)
def test_refuse_invalid_part(split, monkeypatch, fault):
    case, result = split
    records = result['allocation_v1']
    a, b = [records['rank0/rep0_part' + str(i)] for i in (0, 1)]
    if fault == 'overlap':
        b['members'].append(a['members'][0])
    if fault == 'incomplete':
        a['members'].pop()
    if fault == 'no_reason':
        del b['split_reason']
    if fault == 'unmeasured':
        a['split_reason']['slowest_reader_MBps'] = 0
    if fault == 'no_flush':
        del a['split_reason']['profile_flush_MBps']
    if fault == 'not_over':
        a['split_reason']['unsplit_upper_elapsed_minutes'] = 105
    if fault == 'over_cap':
        b['components'][0]['minutes'] += 106
        b['upper_elapsed_minutes'] = sum(p['minutes'] for p in b['components'])
    if fault == 'missing_component':
        del a['components']
    if fault == 'unsplit_also':
        records['rank0/rep0'] = result['unsplit_bounds']['rank0/rep0']
    if fault == 'foreign':
        a['case'] = case.name.removesuffix('_det')
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], case.name, records)
    with pytest.raises(ValueError):
        timing.unit_contract(get_case(case.name))


@pytest.mark.parametrize(
    'fault',
    [
        'default_case',
        'formal',
        'no_env',
        'wrong_cpu',
        'unreleased',
        'partial_modes',
        'cross_stage',
        'swapped_child',
        'cost_drift',
        'single_over_cap',
        'changed_plan',
        'bracket_drift',
    ],
)
def test_refuse_foreign_or_incomplete_source(tmp_path, fault):
    case = measurement_case(pilot.CASES[0])
    owners = mode_receipts(case, tmp_path, rate=0.01 if fault == 'single_over_cap' else 10)
    files = case.evidence(tmp_path)
    if fault == 'single_over_cap':
        result = pilot.analyze(case, owners, tmp_path)
        assert result['blockers'] and result['allocation_v1'] is None
        return
    if fault == 'default_case':
        with pytest.raises(ValueError, match='deterministic'):
            measurement_case(case.name.removesuffix('_det'))
        return
    if fault == 'formal':
        case = get_case(case.name)
    if fault == 'no_env':
        p = files['native_business']
        d = json.loads(p.read_bytes())
        del d['attention_setting']['environment']
        timing.write_json(p, d)
        # Re-seal the chain to exercise the attention check, rather than an earlier hash guard.
        q = json.loads(files['qualification'].read_bytes())
        v = json.loads(files['native_verified'].read_bytes())
        cpu = json.loads(files['qualification_submission'].read_bytes())
        q['native_business_sha256'] = v['business_sha256'] = cpu['source_sha256'][str(p)] = timing.sha256(p)
        timing.write_json(files['qualification'], q)
        timing.write_json(files['native_verified'], v)
        cpu['source_sha256'][str(files['native_verified'])] = timing.sha256(files['native_verified'])
        cpu['qualification_sha256'] = timing.sha256(files['qualification'])
        timing.write_json(files['qualification_submission'], cpu)
    if fault == 'wrong_cpu':
        p = files['qualification_submission']
        d = json.loads(p.read_bytes())
        d['gpu'] = 1
        timing.write_json(p, d)
    if fault == 'partial_modes':
        owners.pop()
    if fault == 'cross_stage':
        owners = owners[5:]
    if fault == 'unreleased':
        p = owners[0]
        d = json.loads(p.read_bytes())
        d['freeze_released'] = False
        timing.write_json(p, d)
    if fault == 'changed_plan':
        plan = Path(json.loads(owners[0].read_bytes())['matrix'])
        d = json.loads(plan.read_bytes())
        d['child'].remove('--operand-pilot')
        timing.write_json(plan, d)
    if fault in ('swapped_child', 'cost_drift', 'bracket_drift'):
        p = owners[0]
        o = json.loads(p.read_bytes())
        w = Path(o['local_report'])
        d = json.loads(w.read_bytes())
        c = json.loads(d['child_cost_json'])
        if fault == 'swapped_child':
            c['case'] = case.name.removesuffix('_det')
        elif fault == 'cost_drift':
            c['step_costs'][0]['read_bytes']['reduction'] -= 42
        else:
            c['step_costs'][0]['read_ns']['reduction'] -= 42
        d['child_cost_json'] = json.dumps(c)
        d['worker_cost']['child_sha256'] = hashlib.sha256(d['child_cost_json'].encode()).hexdigest()
        timing.write_json(w, d)
        o['measurement_sha256'] = timing.sha256(w)
        timing.write_json(p, o)
    with pytest.raises(ValueError):
        pilot.analyze(case, owners, tmp_path)


def test_peer_with_heavier_native_work_needs_own_probe(tmp_path):
    case = measurement_case(pilot.CASES[1])
    owners = mode_receipts(case, tmp_path, ranks=[0, 2, 4, 7])
    # All other ranks present isolates the rank-7-for-rank-6 refusal.
    with pytest.raises(ValueError, match='measure a matching'):
        pilot.analyze(case, owners, tmp_path)
    owners = mode_receipts(case, tmp_path, ranks=[0, 1, 2, 3, 4, 5, 7])
    with pytest.raises(ValueError, match='rank 6: measure a matching'):
        pilot.analyze(case, owners, tmp_path)


def test_recording_selector(monkeypatch, capsys):
    import report_context_io_intervals as report

    short = get_case('dense_te_cp2')
    report.report_recording()
    a = capsys.readouterr().out
    assert (
        subprocess.check_output(
            [sys.executable, '-B', str(H / 'report_context_io_intervals.py'), '--recording'], text=True
        )
        == a
    )
    report.report_recording(short.name)
    assert capsys.readouterr().out == a and len(a.splitlines()) == 15 * short.world
    name = pilot.CASES[-1]
    proc = subprocess.run(
        [sys.executable, '-B', str(H / 'report_context_io_intervals.py'), '--recording', '--case', name],
        capture_output=True,
        text=True,
    )
    assert proc.returncode and str(get_case(name).evidence()['native_business']) in proc.stderr and not proc.stdout


def test_case_bound_observer_rules(tmp_path, monkeypatch):
    case = get_case(pilot.CASES[-1])
    base = attention.rules()
    rules = tmp_path / 'attention_elapsed_rules.json'
    monkeypatch.setattr(attention, 'RULES', rules)
    timing.write_json(rules, base)
    assert attention.observer_rules(get_case('dense_te_cp2')) == base
    with pytest.raises(ValueError, match=case.name + ': missing case-bound attention observer evidence'):
        attention.observer_rules(case)
    path = rules.with_name('attention_elapsed_rules_' + case.name + '.json')
    fixture = dict(base, case=case.name, attention_setting=dict(environment='0', torch_deterministic=False))
    timing.write_json(path, fixture)
    with pytest.raises(ValueError, match="modules"):
        attention.observer_rules(case)
    for d in (
        dict(fixture, case='dense_te_cp2'),
        dict(fixture, attention_setting=dict(environment='1', torch_deterministic=False)),
    ):
        timing.write_json(path, d)
        with pytest.raises(ValueError):
            attention.observer_rules(case)


DESTINATION = '7db1f72bffe8ed4247d147afc4c02e922a2f4aa9'


def test_recording_marker_separates_purposes_and_windows():
    from target_timing_cases import check_operand_identity
    base = get_case(pilot.CASES[0])
    case = measurement_case(base.name)
    for marker in ('../fit', '', 'a.b', 'a' * 65):
        with pytest.raises(ValueError):
            base.operand_window(2, recording_marker=marker)
    for steps, memory in ((None, None), (15, None), (2, 'memory')):
        with pytest.raises(ValueError):
            base.operand_window(steps, recording_marker='record', memory_marker=memory)
    with pytest.raises(ValueError):
        get_case('dense_te_cp1_s4096_pp4').operand_window(2, recording_marker='record')
    for other in (base, base.operand_window(2), base.operand_window(2, recording_marker='other')):
        with pytest.raises(ValueError):
            check_operand_identity(other, case.recording_identity)
    with pytest.raises(ValueError):
        check_operand_identity(case, dict(case.recording_identity, memory_marker='foreign'))


def destination_blob(path):
    return subprocess.check_output(['git', '-C', str(timing.ROOT), 'show',
                                    f'{DESTINATION}:{path.relative_to(timing.ROOT)}'])


def occupy_fit_release(fit, task):
    keys = ('native_submission', 'native_business', 'native_verified', 'qualification_submission', 'qualification')
    paths = {k: fit.evidence(task)[k] for k in keys}
    for k in keys:
        paths[k].write_bytes(destination_blob(timing.TASK / paths[k].name))
    owners = [json.loads(paths[k].read_bytes()) for k in ('native_submission', 'qualification_submission')]
    for key, owner in zip(('native_plan', 'qualification_plan'), owners):
        p = paths[key] = task / Path(owner['plan_path']).name
        p.write_bytes(destination_blob(timing.TASK / p.name))
        assert timing.sha256(p) == owner['matrix_sha256']
    hashes = {p: timing.sha256(p) for p in paths.values()}
    assert len(hashes) == 7 and hashes[paths['qualification']] == {
        1: '1fbb8efe6ab923853dbd9a2e491305fc95c624c25198313449e494b505c456c1',
        2: 'd50e525406b380a484ccf8dae5d8662663db88722fe4e414cbaf1dd0d3d5bc4e',
    }[fit.cp]
    clouds = {o['cloud_directory'] for o in owners}
    assert clouds == {str(fit.native_directory()), str(fit.qualification_directory())}
    return paths, hashes, clouds


def measurement_planners(case, task, monkeypatch):
    """Plan with fixture CPU readbacks, a CP2 wire-proof stub and a simulated native release."""
    import fit_wire_preparation as wire_gate
    import submit_target_overlap_operands as recorder
    import submit_target_dense_overlap_qualification as qualifier
    import target_timing_cases as registry
    base = get_case(case.name)
    args, generic = (json.loads(p.read_bytes()) for p in registry.fit_cpu_paths(base.name))
    # Refresh the local CPU fixture sources while retaining its measured rank and target inventories.
    capture, = (Path(p) for p in args['source_sha256'] if Path(p).name == 'capture_target_native.py')
    producer_root = capture.parents[3]
    for receipt in (args, *args['prepared_ranks']):
        pins = receipt['source_sha256']
        for path in tuple(map(Path, pins)):
            if path.is_relative_to(producer_root):
                local = timing.ROOT / path.relative_to(producer_root)
                del pins[str(path)]
                pins[str(local)] = timing.sha256(local)
    # This synthetic release is outside a checkout; keep its preparation receipts in the selected task.
    fit_paths = registry.fit_cpu_paths
    def local_fit_paths(name, **markers):
        return tuple(task / '_'.join(p.relative_to(registry.FIT_CPU_DIRECTORY).parts) for p in fit_paths(name, **markers))
    monkeypatch.setattr(registry, 'fit_cpu_paths', local_fit_paths)
    args_path, ready_path = local_fit_paths(base.name, recording_marker=case.recording_marker)
    if case.context_operands:
        ready_path = case.evidence(task)['readiness']
    args.update(case.recording_identity)
    timing.write_json(args_path, args, exclusive=True)
    sources = [args_path, base.configuration, H / 'probe_target_model_constructors.py', timing.TARGET / 'pretrain_gpt.py',
               timing.TARGET / 'megatron/core/extensions/transformer_engine.py']
    if case.context_operands:
        sources.extend(wire_gate.wire_sources(base))
        generic['context_operand_gates'] = case.context_operands
        # This fixture tests recipe and source binding; it does not test structural or BF16 wire preparation.
        monkeypatch.setattr(wire_gate, 'check_wire_proof', lambda c, r: registry.check_operand_identity(case, r))
    generic.update(case.recording_identity, pilot_steps=2, source_sha256={str(p): timing.sha256(p) for p in sources})
    generic['native_cpu_preparation'].update(report=str(args_path), report_sha256=timing.sha256(args_path))
    timing.write_json(ready_path, generic, exclusive=True)
    # pytest's private temporary directory cannot be traversed by workers. Keep checking all real sources.
    check = timing.verify_traversable
    monkeypatch.setattr(timing, 'verify_traversable', lambda p: None if Path(p).is_relative_to(task) else check(p))
    options = dict(pilot_steps=2, recording_marker=case.recording_marker)
    native_plan = recorder.prepare_plan(base, args_path, task, **options)
    assert native_plan['readiness_sha256'] == timing.sha256(ready_path) and native_plan['formal_eligible'] is False
    assert native_plan['commands'][0]['command'] == capture_command(case, timing.TARGET, case.native_directory())
    timing.write_json(native_plan['plan_path'], native_plan, exclusive=True)
    return native_plan, lambda: qualifier.prepare_plan(base, task, **options)


def test_cp2_recording_requires_original_structural_mirror(tmp_path, monkeypatch):
    from submit_target_overlap_operands import validate_control_readiness

    case = get_case('dense_te_cp2_s4096_pp4_det')
    fresh = measurement_case(case.name)
    ready = json.loads(case.evidence(timing.TASK)['readiness'].read_bytes())
    ready.update(fresh.recording_identity, pilot_steps=fresh.steps)
    plan = Path(ready['structural_release']['plan_path'])
    # Even a byte-identical local plan cannot stand in for the recorded producer's mirror.
    shutil.copyfile(timing.TASK / plan.name, tmp_path / plan.name)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    with pytest.raises(ValueError, match='Missing or foreign full structural plan'):
        validate_control_readiness(case, ready, Path(ready['native_cpu_preparation']['report']), window=fresh)


@pytest.mark.parametrize(('fault', 'error'), [
    ('capture_digest', 'changed native capture program'), ('missing_capture', 'changed native capture program'),
    ('configuration', 'configuration differs'), ('missing_cuda', 'Missing native CUDA'),
    ('missing_target', 'target/runtime pins'), ('missing_runtime', 'target/runtime pins'),
])
def test_qualification_refuses_changed_native_freeze(tmp_path, monkeypatch, fault, error):
    case = measurement_case(pilot.CASES[0])
    plan, qualify = measurement_planners(case, tmp_path, monkeypatch)
    pins = plan['source_sha256']
    if fault == 'capture_digest':
        pins[str(H / 'run_target_overlap_operands.py')] = '0' * 64
    elif fault == 'missing_capture':
        del pins[str(H / 'capture_target_native.py')]
    elif fault == 'configuration':
        plan['configuration_sha256'] = '0' * 64
    elif fault == 'missing_cuda':
        del pins[str(CUDA_COMPAT_LIBRARY)]
    else:
        root = timing.TARGET if fault == 'missing_target' else Path(timing.PYTHON).parents[1]
        plan['source_sha256'] = {p: d for p, d in pins.items() if not Path(p).is_relative_to(root)}
    with pytest.raises(ValueError, match=error):
        recording(case, tmp_path, native_plan=plan, prepare_qualification=qualify)
    assert not case.evidence(tmp_path)['qualification_submission'].exists()


@pytest.mark.parametrize('name', pilot.CASES)
def test_offline_plans_match_stepmind(name, tmp_path, monkeypatch):
    stepmind = Path('/data/ycfeng/tmp/stepmind-env/bin/python')
    if not stepmind.is_file():
        pytest.skip('StepMind 3.10 unavailable')
    case = measurement_case(name)
    import submit_operand_pilot_modes as submit
    old, occupied, fit_clouds = occupy_fit_release(get_case(name).operand_window(2), tmp_path)
    native, qual = [json.loads(old[k].read_bytes()) for k in ('native_business', 'qualification')]
    assert 'volume_snapshot' not in native and all('operand_writes' not in r for r in native['ranks'])
    if case.cp == 2:
        assert 'context_writer_inventory' not in qual
    with pytest.raises(ValueError, match='missing measured'):
        pilot.store_report(case, native, qual)
    selected = case.evidence(tmp_path)
    impostor = tmp_path / 'renamed-fit'
    impostor.mkdir()
    for k in ('native_submission', 'native_business', 'native_verified', 'qualification_submission', 'qualification'):
        case.evidence(impostor)[k].write_bytes(old[k].read_bytes())
    with pytest.raises(ValueError, match='recording purpose or marker'):
        submit.freeze_inputs(case, impostor)
    native_plan, qualify = measurement_planners(case, tmp_path, monkeypatch)
    _, hashes = recording(case, tmp_path, native_plan=native_plan, prepare_qualification=qualify)
    cpu = json.loads(selected['qualification_submission'].read_bytes())
    frozen = submit.freeze_inputs(case, tmp_path)
    worker = submit.prepare(case, submit.design(case, 'unit', 0, 'strict', task=tmp_path), frozen)
    for plan in (native_plan, cpu, worker):
        assert f'export LD_LIBRARY_PATH={CUDA_COMPAT_LIBRARY.parent}:' in plan['recipe']
        assert f'export TRITON_LIBCUDA_PATH={CUDA_COMPAT_LIBRARY.parent}\n' in plan['recipe']
    shared = pilot.shared_pins(native_plan['source_sha256'], include_cuda_compat=True)
    assert shared[str(CUDA_COMPAT_LIBRARY)] == timing.sha256(CUDA_COMPAT_LIBRARY)
    assert str(H / 'operand_pilot_costs.py') in native_plan['source_sha256']
    assert str(get_case('dense_te_cp1').evidence(timing.TASK)['native_submission']) not in native_plan['source_sha256']
    for manifest in (native_plan['source_sha256'], cpu['source_sha256'], frozen[2]):
        assert set(manifest).intersection(HISTORICAL_PROVENANCE) == {str(CUDA_COMPAT_LIBRARY)}
        assert pilot.shared_pins(manifest, include_cuda_compat=True) == shared
    fresh = {Path(native_plan[k]) for k in ('plan_path', 'receipt_path', 'local_report', 'verified_path')}
    fresh.update(Path(cpu[k]) for k in ('plan_path', 'qualification_submission', 'qualification_report'))
    assert len(fresh) == 7 and fresh.isdisjoint(occupied) and all(p.parent == tmp_path and p.is_file() for p in fresh)
    assert {native_plan['cloud_directory'], cpu['cloud_directory']}.isdisjoint(fit_clouds)
    assert cpu['native_directory'] == native_plan['cloud_directory'] and cpu['native_business_sha256'] == hashes['native_business']
    assert cpu['command'][cpu['command'].index('--recording-marker') + 1] == case.recording_marker
    assert all(timing.sha256(p) == digest for p, digest in occupied.items())
    # Give each fresh interpreter the same explicit fixture registration as this test process.
    bootstrap = ("import sys; from target_timing_cases import REGISTERED_OPERAND_RECORDING_OWNERS as owners; "
                 "name, marker, digest = sys.argv[1:4]; del sys.argv[1:4]; owners[name, marker] = digest; "
                 "from submit_operand_pilot_modes import main; sys.exit(main())")
    args = ['-B', '-c', bootstrap, name, case.recording_marker, hashes['qualification_submission'],
            '--plan-only', '--case', name, '--marker', 'unit',
            '--recording-marker', case.recording_marker, '--task-directory', str(tmp_path)]
    a, b = [subprocess.check_output([interpreter, *args]) for interpreter in (timing.PYTHON, stepmind)]
    assert a == b
    assert json.loads(a)['registered_recording_owner'] is True
    plans = json.loads(a)['workers']
    assert [(p['rank'], p['slot']) for p in plans] == [
        (r, m) for r in representative_ranks(case) for m in pilot.MODES
    ]
    for p in plans:
        assert (
            p['gpu'] == 1
            and p['pilot_steps'] == 2
            and p['formal_eligible'] is False
            and p['environment'] == case.worker_environment
        )
        assert p['inputs_sha256'] == hashes and p['recording_marker'] == case.recording_marker
        assert p['child'][p['child'].index('--recording-marker')+1] == case.recording_marker
        assert str(case.evidence(tmp_path)['qualification']) in p['child']
        assert '--operand-pilot' in p['child'] and str(case.native_directory()) in p['child']
        assert (p['child'][0] == 'nsys') == (p['slot'] in ('on_nvtx', 'on_nsys'))


def test_reader_writer_brackets_measure_actual_cpu_archives(tmp_path, monkeypatch):
    import torch
    import dense_reduction_replay as red
    import target_dense_replay as pp
    import megatron.training.training as training
    from operand_pilot_costs import PilotCosts, native_writes

    case = measurement_case(pilot.CASES[0])
    writes = {}
    files = {}
    with native_writes(tmp_path, writes):
        for folder in ('reductions', 'initial', 'pipeline'):
            path = tmp_path / folder / 'a.pt'
            path.parent.mkdir()
            with path.open('xb') as stream:
                torch.save(torch.arange(12), stream)
            files[folder] = path
            assert writes[folder]['bytes'] == path.stat().st_size and writes[folder]['ns'] > 0

    costs = PilotCosts(0, 'on', 1, case=case)
    monkeypatch.setattr(pp, 'restore_initial_state', lambda *args: torch.load(args[3], weights_only=True))

    def inner(ordinal):
        if ordinal == 0:
            pp.restore_initial_state(None, None, None, files['initial'], None)
        assert torch.equal(red.load_operand(files['reductions']), pp.load_pipeline(files['pipeline']))
        costs.reductions_finished(ordinal, [])

    monkeypatch.setattr(training, 'train_step', inner)
    with costs.installed(None, None):
        for ordinal in range(2):
            training.train_step(ordinal)
    costs.inventory({'steps': [{}, {}]})
    receipt = costs.receipt([{'measured': False}, {'measured': True}])
    assert receipt['measured_steps'] == 1 and receipt['setup_ns'] > 0 and receipt['formal_eligible'] is False
    for k, folder in [('initial', 'initial'), ('pipeline', 'pipeline'), ('reduction', 'reductions')]:
        assert receipt['bytes'][k]['bytes'] == writes[folder]['bytes'] * (1 if k == 'initial' else 2)
        assert sum(s['read_ns'][k] for s in receipt['step_costs']) == receipt['exclusive_wall_ns'][k] > 0
    assert sum(receipt['exclusive_wall_ns'].values()) + receipt['residual_ns'] == receipt['elapsed_ns']


def test_release_uses_live_singleton_spec_and_frozen_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    import submit_operand_pilot_modes as submit

    case = measurement_case(pilot.CASES[0])
    path = mode_receipts(case, tmp_path)[0]
    owner = json.loads(path.read_bytes())
    owner.update(
        expected_nfs='fixture-source:/data/ycfeng',
        excluded_nodes=[],
        freeze_released=False,
    )
    owner.pop('source_release_evidence')
    owner.pop('measurement_sha256')
    limits = {'nvidia.com/gpu': 1, 'cpu': 8, 'memory': '128000Mi'}
    spec = dict(
        replicas=1,
        positiveTags=['H800'],
        template={'spec': {'containers': [dict(image=owner['image'], resources=dict(limits=limits))]}},
    )
    job = dict(
        metadata=dict(uid='pilot-owner-uid'),
        status=dict(phase='Succeeded'),
        spec=dict(taskSpecs={'default': spec}, mounts=[owner['expected_nfs'], '/mnt/codesign-exp']),
    )

    def live(client, name, replicas):
        assert name == owner['name'] and replicas
        return job, owner['terminal']['replicas']

    for field, wrong, right in [('nvidia.com/gpu', 2, 1), ('cpu', 4, 8)]:
        limits[field] = wrong
        with pytest.raises(ValueError, match='allocation differs'):
            submit.release(None, owner, 0, live)
        assert not owner['freeze_released']
        limits[field] = right
    submit.release(None, owner, 0, live)
    assert owner['measurement_sha256'] == timing.sha256(owner['local_report']) and owner['freeze_released']
    assert owner['source_release_evidence']['uid'] == 'pilot-owner-uid'
    result = json.loads(Path(owner['local_report']).read_bytes())
    result['placement']['pci_device_id'] = 'wrong-board'
    timing.write_json(owner['local_report'], result)
    with pytest.raises(ValueError, match='changed after release'):
        pilot.released_cost(case, owner, owner['inputs_sha256'])
    with pytest.raises(ValueError, match='outside frozen class'):
        submit.release(None, owner, 0, live)


def test_submission_pins_released_inputs_and_detects_runtime_drift(tmp_path, monkeypatch):
    import submit_operand_pilot_modes as submit

    case = measurement_case(pilot.CASES[0])
    files = case.evidence(tmp_path)
    recording(case, tmp_path)
    target, runtime = tmp_path / 'target', tmp_path / 'runtime'
    target.mkdir()
    runtime.mkdir()
    pins = [target / 'entry.py', runtime / 'reader.py']
    for path in pins:
        path.write_text('frozen\n')
    recorder = json.loads(files['native_submission'].read_bytes())
    recorder.update(
        source_sha256=capture_pins(case) | {str(p): timing.sha256(p) for p in pins},
        mounts=['fixture cloud'],
        command=['bash', '-c', 'set -e\nexec frozen'],
    )
    timing.write_json(files['native_submission'], recorder)
    cpu = json.loads(files['qualification_submission'].read_bytes())
    for path in pilot.shared_pins(cpu['source_sha256']):
        del cpu['source_sha256'][path]
    cpu['source_sha256'].update({str(p): timing.sha256(p) for p in pins})
    cpu['source_sha256'][str(files['native_submission'])] = timing.sha256(files['native_submission'])
    timing.write_json(files['qualification_submission'], cpu)
    original = type(case).evidence
    monkeypatch.setattr(type(case), 'evidence', lambda self, task=tmp_path: original(self, task))
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    monkeypatch.setattr(timing, 'TARGET', target)
    monkeypatch.setattr(timing, 'PYTHON', str(runtime / 'bin/python'))
    rows = json.loads(files['native_business'].read_bytes())
    cmd = capture_command(case, timing.TARGET, case.native_directory())
    rows['commands'][0]['command'] = recorder['commands'][0]['command'] = cmd
    timing.write_json(files['native_submission'], recorder)
    reseal_native(case, tmp_path, rows)
    monkeypatch.setitem(timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS, (case.name, case.recording_marker),
                        timing.sha256(files['qualification_submission']))
    frozen = submit.freeze_inputs(case)
    plan = submit.prepare(case, submit.design(case, 'cpu', 0, 'strict'), frozen)
    assert all(timing.verify_hashes(plan['source_sha256']).values())
    assert all(str(files[k]) in plan['source_sha256'] for k in plan['inputs_sha256'])
    assert 'umask 022\n' in plan['recipe'] and 'export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0\n' in plan['recipe']
    assert 'export REPLAY_IMAGE=' in plan['recipe']
    for path in (H / 'run_operand_pilot_modes.py', timing.TRACE_PARSER,
                 timing.ROOT / 'tests/performance/analyze_nsys_cmd_kernel_breakdown.py'):
        assert str(path) in plan['source_sha256']
    from shutil import copyfile
    # A copied harness outside the active checkout cannot become part of its worker freeze.
    harness = tmp_path / 'harness'; harness.mkdir()
    for p in plan['source_sha256']:
        if Path(p).parent == H:
            copyfile(p, harness / Path(p).name)
    monkeypatch.setattr(submit, '__file__', str(harness / 'submit_operand_pilot_modes.py'))
    monkeypatch.setattr(timing, '__file__', str(harness / 'target_dense_timing_matrix.py'))
    with pytest.raises(ValueError, match='escapes local checkout'):
        submit.freeze_inputs(case)
    pins[-1].write_text('changed\n')
    with pytest.raises(ValueError, match='target/runtime pins'):
        submit.freeze_inputs(case)


def test_observed_volume_and_separate_timed_pilot_window(monkeypatch):
    from types import SimpleNamespace
    from context_budget_protocol import validate_replay_mode

    def filesystem(path):
        assert str(path) == '/mnt/codesign-exp/ycfeng'
        return SimpleNamespace(f_blocks=100, f_bfree=80, f_bavail=73, f_frsize=4096)

    monkeypatch.setattr(pilot.os, 'statvfs', filesystem)
    measured = pilot.volume_snapshot()
    assert [measured[k] for k in ('total_bytes', 'free_bytes', 'available_bytes')] == [409600, 327680, 299008]
    for name in pilot.CASES:
        case = measurement_case(name)
        validate_replay_mode(case, None, None, False, operand_pilot=True)
        for actual in timing.MODES:
            validate_replay_mode(case, actual, 1, False, operand_pilot=True)
            with pytest.raises(ValueError, match='strict replay only'):
                validate_replay_mode(case, actual, 1, False)
        for other in (get_case(name), get_case(name.removesuffix('_det')).operand_window(2)):
            with pytest.raises(ValueError):
                validate_replay_mode(other, 'off', 1, False, operand_pilot=True)


@pytest.mark.parametrize('default', [False, True])
def test_recording_reports_own_formal_cp_geometry(tmp_path, monkeypatch, capsys, default):
    import report_context_io_intervals as report

    # Independent full-window fixture: never use the two-step pilot builder for a formal slot.
    case = get_case('dense_te_cp2_s4096_pp4' if default else 'dense_te_cp2_s4096_pp4_det')
    files = case.evidence(tmp_path)
    original = type(case).evidence
    monkeypatch.setattr(type(case), 'evidence', lambda self, task=tmp_path: original(self, task))
    spec = wire.protocol(case)
    sources = wire.source_paths(
        case, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    )
    setting = dict(environment='0', torch_deterministic=False)
    module_setting = dict(setting, modules=[True] * 8)
    ranks = []
    for rank in range(case.world):
        rows = []
        for ordinal in range(case.steps):
            sends = [
                e['payload_bytes']
                for phase in spec.rounds
                for mb in range(case.microbatches)
                for e in spec.expected(rank, ordinal, phase, mb)
                if e['comm_func'] == 'isend'
            ]
            rows.append(
                dict(
                    ordinal=ordinal,
                    context_sha256='a' * 64,
                    operand_file_bytes=dict(cp=sum(sends)),
                    context_writer=dict(
                        batch_handle_counts={'1': len(sends)}, bytes=sum(sends), write_seconds=1, step_seconds=8
                    ),
                )
            )
        ranks.append(dict(rank=rank, report_sha256='b' * 64, attention_setting=module_setting, steps=rows))
    native = dict(
        **case.recording_identity, case=case.name,
        ranks=ranks,
        execution_completed=True,
        qualified_native_operands=True,
        source_hashes_unchanged=True,
        total_rank_steps=case.world * case.steps,
        attention_setting=setting,
        context_registration=spec.registration,
        context_source_sha256={str(p): timing.sha256(p) for p in sources},
        commands=[
            dict(
                case=case.name,
                world_size=case.world,
                steps=case.steps,
                microbatches=case.microbatches,
                returncode=0,
                command=['fixture', '--timing-mode', 'off', '--audit-work'],
            )
        ],
    )
    timing.write_json(files['native_business'], native)
    business_sha = timing.sha256(files['native_business'])
    manifest, _ = wire.binding(case, native, business_sha, 'all')
    timing.write_json(
        files['qualification'],
        dict(
            case=case.name,
            passed=True,
            execution_completed=True,
            context_manifest=manifest,
            native_business_sha256=business_sha,
            attention_settings=[module_setting] * case.world,
        ),
    )
    producer = dict(
        case=case.name,
        freeze_released=True,
        owner_exit_code=0,
        terminal={'phase': 'Succeeded'},
        source_release_evidence=dict(name='formal-cpu-test'),
        receipt_path=str(files['native_submission']),
        local_report=str(files['native_business']),
        verified_path=str(files['native_verified']),
    )
    timing.write_json(files['native_submission'], producer)
    timing.write_json(
        files['native_verified'],
        dict(passed=True, business_sha256=business_sha, release_evidence=producer['source_release_evidence']),
    )
    keys = ('native_submission', 'native_business', 'native_verified')
    timing.write_json(
        files['qualification_submission'],
        dict(
            case=case.name,
            freeze_released=True,
            terminal={'phase': 'Succeeded'},
            owner_exit_code=0,
            qualification_sha256=timing.sha256(files['qualification']),
            source_sha256={str(files[k]): timing.sha256(files[k]) for k in keys},
            **{k: str(files[k]) for k in keys},
        ),
    )
    if default:
        with pytest.raises(ValueError, match='Attention environment'):
            report.report_recording(case.name)
        assert not capsys.readouterr().out
        return
    report.report_recording(case.name)
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [(int(r), int(i), int(n)) for r, i, _, _, n in lines] == [
        (r['rank'], s['ordinal'], s['operand_file_bytes']['cp']) for r in ranks for s in r['steps']
    ]


def test_450_second_recurring_gap_blocks_strict(tmp_path):
    case = measurement_case(pilot.CASES[0])
    owners = mode_receipts(case, tmp_path, gap_ns=450*S)
    report = pilot.analyze(case, owners, tmp_path)
    unit = report['unsplit_bounds']['rank0/strict']
    assert next(p['minutes'] for p in unit['components'] if p['component'] == 'interstep_transitions') == 105
    assert unit['upper_elapsed_minutes'] > 105 and report['allocation_v1'] is None
    assert 'rank0/strict' in report['blockers']


def test_growing_verified_metadata_and_reopened_strict_cost(tmp_path):
    case = measurement_case(pilot.CASES[0])
    costs = []
    for n in (0, 100000):
        root = tmp_path / str(n)
        root.mkdir()
        owners = mode_receipts(case, root, padding=n)
        report = pilot.analyze(case, owners, root)
        parts = report['unsplit_bounds']['rank0/rep0']['components']
        costs.append({p['component']: p for p in parts if p['mode'] == 'on'})
    for component in ('metadata_verification', 'strict_dependency'):
        assert costs[1][component]['projected_bytes'] > costs[0][component]['projected_bytes']
        assert costs[1][component]['minutes'] > costs[0][component]['minutes']
    # Formal reader hashes log, audit and business; it reopens the latter two to validate JSON.
    assert costs[1]['strict_dependency']['projected_bytes'] == 15 * (1024 + 4*(1024+100000))


def test_reused_cold_identity_despite_rehashed_reports(tmp_path):
    case = measurement_case(pilot.CASES[1])
    owners = mode_receipts(case, tmp_path, ranks=[0, 2, 4, 7])
    first = json.loads(owners[0].read_bytes())
    for path in owners:
        o = json.loads(path.read_bytes()); report = Path(o['local_report'])
        result = json.loads(report.read_bytes())
        for k in ('name', 'terminal', 'source_release_evidence'):
            o[k] = first[k]
        result.update(job=first['name'], replica=first['terminal']['replicas'][0]['name'])
        timing.write_json(report, result)
        timing.write_json(path, dict(o, measurement_sha256=timing.sha256(report)))
    with pytest.raises(ValueError, match='Reused cold worker identity'):
        pilot.analyze(case, owners, tmp_path)


@pytest.mark.parametrize('name', pilot.CASES)
@pytest.mark.parametrize('legacy', (False, True))
def test_unsplit_registration_needs_real_mode_evidence(name, legacy, monkeypatch):
    from target_timing_cases import _cp1_bound
    c = get_case(name)
    records = {f'rank{r}/{unit}': dict(_cp1_bound(unit) if legacy else dict(source='x', upper_elapsed_minutes=1,
               components=[dict(minutes=1, evidence='x')]), case=name) for r in range(c.world)
               for unit in ('strict', 'rep0', 'rep1', 'rep2')}
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], name, records)
    with pytest.raises(ValueError, match='released allocation source'):
        timing.unit_contract(c)


@pytest.mark.parametrize('missing', [True, False])
def test_resealed_wrong_or_missing_recording_command(tmp_path, missing):
    case = measurement_case(pilot.CASES[0]); native, _ = recording(case, tmp_path)
    if missing:
        native.pop('commands')
    else:
        row, = native['commands']
        row.update(steps=15, command=capture_command(get_case(case.name), timing.TARGET, case.native_directory()),
                   training_arguments=training_arguments(get_case(case.name), None))
    reseal_native(case, tmp_path, native)
    with pytest.raises(ValueError, match='command'):
        pilot.inputs(case, tmp_path)


@pytest.mark.parametrize('fault', ['copied_bytes', 'no_handles', 'qualified'])
def test_cp_protocol_store_disagrees(tmp_path, fault):
    case = measurement_case(pilot.CASES[-1]); native, _ = recording(case, tmp_path)
    qualified = json.loads(case.evidence(tmp_path)['qualification'].read_bytes())
    step = native['ranks'][0]['steps'][1]
    if fault == 'copied_bytes':
        step['context_writer']['bytes'] = step['operand_file_bytes']['cp'] = 20000000
    elif fault == 'no_handles':
        del step['context_writer']['batch_handle_counts']
    else:
        qualified['context_writer_inventory'][0][1]['bytes'] -= 1
    with pytest.raises(ValueError, match='store/writer'):
        pilot.store_report(case, native, qualified)


def test_connections_and_local_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    import run_operand_pilot_modes as worker
    import submit_operand_pilot_modes as submit
    case = measurement_case(pilot.CASES[0]); slot = 'on_nsys'
    plan = submit.design(case, 'unit', 0, slot)
    prior = dict(command=['/bin/bash', '-c', 'export CUDA_DEVICE_MAX_CONNECTIONS=8\nexec old'], mounts=[])
    sources = {str(case.configuration): timing.sha256(case.configuration)}
    prepared = submit.prepare(case, plan, (prior, {}, sources))
    exports = '\n'.join(l for l in prepared['recipe'].splitlines() if l.startswith('export CUDA_DEVICE_MAX_CONNECTIONS='))
    assert subprocess.check_output(['bash', '-c', exports+'\necho "$CUDA_DEVICE_MAX_CONNECTIONS"'], text=True) == '1\n'
    owners = mode_receipts(case, tmp_path)
    owner = json.loads(owners[0].read_bytes()); report = Path(owner['local_report']); result = json.loads(report.read_bytes())
    for value in (None, '8'):
        if value is None:
            monkeypatch.delenv('CUDA_DEVICE_MAX_CONNECTIONS', raising=False); result.pop('CUDA_DEVICE_MAX_CONNECTIONS')
        else:
            monkeypatch.setenv('CUDA_DEVICE_MAX_CONNECTIONS', value); result['CUDA_DEVICE_MAX_CONNECTIONS'] = value
        with pytest.raises(ValueError, match='MAX_CONNECTIONS'):
            worker.connections()
        timing.write_json(report, result); owner['measurement_sha256'] = timing.sha256(report)
        with pytest.raises(ValueError, match='Cold worker does not match'):
            pilot.released_cost(case, owner, owner['inputs_sha256'])
    monkeypatch.setenv('TMPDIR', str(tmp_path)); cloud = tmp_path/'cloud'/'job'; cloud.mkdir(parents=True)
    live = worker.live_directory(cloud)
    paths = artifact_paths(0, slot, cloud, live=live); dest = artifact_paths(0, slot, cloud)
    assert live.parent == tmp_path and not live.is_relative_to(cloud)
    assert '--output='+str(live/'capture') in command(case, 0, slot, cloud, live=live)
    assert paths['log'].parent == paths['profile'].parent == live
    local = {'profile': paths['profile'], 'log': paths['log']}
    for k,p in local.items(): p.write_bytes(k.encode())
    digests = {k: timing.sha256(p) for k,p in local.items()}
    assert worker.publish_files(local, {k: dest[k] for k in local}, digests)['log']['sha256'] == timing.sha256(dest['log'])
    monkeypatch.setattr(worker.shutil, 'copyfileobj', lambda src, dst: dst.write(b'INVALID'))
    with pytest.raises(ValueError, match='Published artifact differs'):
        worker.publish_files(local, {'profile': cloud/'corrupt'}, digests)


@pytest.mark.parametrize('slot', ['off', 'on', 'on_nvtx', 'on_nsys'])
def test_pilot_timed_child_raw_membership(tmp_path, slot, case_name=pilot.CASES[0]):
    from replay_costs import CHILD
    from run_operand_pilot_modes import validate_child
    case = measurement_case(case_name); rank=0
    native, hashes = recording(case, tmp_path)
    qual = json.loads(case.evidence(tmp_path)['qualification'].read_bytes())
    directory = tmp_path/'worker'; (directory/'samples').mkdir(parents=True)
    paths = artifact_paths(rank, slot, directory)
    mode = pilot.PILOT_MODES[slot]; counts = timing.expected_counts(rank, mode, case, native)
    from test_target_dense_timing_matrix import fixture_line, pp_trace
    lines = [fixture_line(dict(rank=rank, expected=counts), name, i)
             for name, n in counts['coarse_per_measured_step'].items() for i in range(n)]
    cmds = [dict(trace=line, name=line.split(':')[-1].split('(')[0], duration_ms=1.) for line in lines]
    pp = [pp_trace(case, rank, name, i) for name, n in counts['pp_per_measured_step'].items() for i in range(n)]
    sample = dict(forward_count=case.microbatches, backward_count=case.microbatches, optimizer_count=1)
    b = dict(**case.recording_identity, operand_pilot=True, formal_eligible=False, pilot_steps=2, passed=True, execution_completed=True,
             case=case.name, rank=rank, qualification_sha256=hashes['qualification'], replay_cost_receipt=CHILD,
             pipeline_receives=2*case.pipeline_receives_per_step(rank), attention_setting=qual['attention_settings'][rank],
             timing_mode=mode, warmup_steps=1, recorded_steps=2, samples=[dict(sample, ordinal=i, measured=bool(i),
             commands=cmds if i else []) for i in range(2)], reductions=[dict(ordinal=i,
             collectives=[dict(output_exact=True, local_input_exact=True)]) for i in range(2)])
    if 'profile' in paths: paths['profile'].write_bytes(b'closed')
    paths['trace'].write_text('\n'.join(lines+pp)+'\n')
    if case.context_operands:
        binding = wire.rank_witness(case, rank, qual, hashes['qualification'], native['ranks'][rank])
        b.update(timing.context_completion(binding), trace_sha256=timing.sha256(paths['trace']))
        for step, groups in zip(b['reductions'], binding['reductions']):
            step['collectives'] = [dict(row, output_exact=True, local_input_exact=True) for row in groups]
    timing.write_json(paths['business'], b)
    validate_child(case, rank, slot, directory, native, qual, hashes)
    if lines:
        for c in cmds: c['duration_ms'] = -1
        timing.write_json(paths['business'], b)
        paths['trace'].write_bytes(b'\n')
        with pytest.raises(ValueError, match='duration'): validate_child(case, rank, slot, directory, native, qual, hashes)
        for c in cmds: c['duration_ms'] = 1.
        timing.write_json(paths['business'], b); paths['trace'].write_text('\n'.join(lines)+'\n')
    else:
        paths['trace'].write_text('rank:0:get_batch(duration=1.0)\n')
    with pytest.raises(ValueError, match='trace counts'): validate_child(case, rank, slot, directory, native, qual, hashes)

    paths['trace'].write_text('\n'.join(lines+pp)+'\n')
    if case.context_operands:
        for field, wrong in [('endpoints_consumed', 0), ('endpoints_consumed', True),
                             ('endpoints_consumed', float(b['context_steps'][0]['endpoints_consumed'])),
                             ('step_ordinal', False), ('step_ordinal', 0.), ('ordinal', 99), ('ordinal', False),
                             ('ordinal', 0.), ('op', 'BAD'), ('members', [999]), ('members', [False, True]),
                             ('members', [0., 1.])]:
            broken = copy.deepcopy(b)
            row = broken['context_steps'][0] if field in ('endpoints_consumed', 'step_ordinal') else broken['reductions'][0]['collectives'][0]
            row['ordinal' if field == 'step_ordinal' else field] = wrong
            timing.write_json(paths['business'], broken)
            with pytest.raises(ValueError, match='CP step inventory|reduction order'):
                validate_child(case, rank, slot, directory, native, qual, hashes)
    if pp:
        for bad in (pp[0].replace('stage_id=0', 'stage_id=99,stage_id=0'),
                    pp[0].replace('duration=0.0', 'duration=-1.0,duration=0.0'),
                    pp[0].replace('batch_id=0', 'batch_id=1'), pp[0].replace(',cmd_uid=cmd-000000000000', ''),
                    pp[0].replace('duration=0.0', "description='missing,duration=0.0,only text'"),
                    pp[0].replace('stage_id=0', 'stage_id=1'), pp[0].replace('group_kind=pp', 'group_kind=dp')):
            paths['trace'].write_text('\n'.join(lines+[bad]+pp[1:])+'\n')
            if case.context_operands:
                b['trace_sha256'] = timing.sha256(paths['trace'])
            timing.write_json(paths['business'], b)
            with pytest.raises(ValueError, match='pipeline CMD'):
                validate_child(case, rank, slot, directory, native, qual, hashes)

    if case.context_operands:
        from test_target_dense_timing_matrix import colliding_pp_traces, producer_capture
        b['samples'], trace = producer_capture(case, mode, 1)
        def admit(raw):
            paths['trace'].write_text('\n'.join(raw))
            b['trace_sha256'] = timing.sha256(paths['trace'])
            timing.write_json(paths['business'], b)
            return validate_child(case, rank, slot, directory, native, qual, hashes)
        admit(trace)
        if trace:
            for collision in colliding_pp_traces(trace):
                with pytest.raises(ValueError, match='Duplicate command UID'):
                    admit(collision)


@pytest.mark.parametrize('slot', ['off', 'on', 'on_nvtx', 'on_nsys'])
def test_qualified_cp2_child_membership(tmp_path, slot):
    test_pilot_timed_child_raw_membership(tmp_path, slot, pilot.CASES[1])


def observer_fixture(tmp_path, monkeypatch):
    case = get_case(pilot.CASES[-1]); window = case.operand_window(2)
    native, hashes = recording(window, tmp_path, register=False)
    cert = json.loads(window.evidence(tmp_path)['qualification'].read_bytes())
    base = attention.rules(); setting = cert['attention_settings'][0]
    monkeypatch.setattr(attention, 'TASK', tmp_path)
    monkeypatch.setattr(attention, 'RULES', tmp_path/'attention_elapsed_rules.json')
    path = tmp_path/f'attention_elapsed_rules_{case.name}.json'
    ranks = [0, 7]; ledgers = {}; business = {}; spec = wire.protocol(case)
    for rank in ranks:
        run = f'{rank:032x}'
        p = tmp_path/f'observation_{rank}.json'
        timing.write_json(p, dict(case=case.name, rank=rank, pilot_steps=2, passed=True, execution_completed=True,
            timing_mode='nvtx', warmup_steps=1, recorded_steps=2, attention_setting=setting, budget_diagnostic=dict(
            protocol='cp-launch-budget-v1', run=run, CUDA_DEVICE_MAX_CONNECTIONS='1', layout=base['layout'],
            manifest=wire.seal(cert['context_manifest']), qualification_sha256=hashes['qualification'])))
        business[str(rank)] = [p.name, timing.sha256(p)]
        producer = dict(case=case.name, run=run, business_sha256=timing.sha256(p),
                        manifest=wire.seal(cert['context_manifest']), qualification_sha256=hashes['qualification'])
        ledger = tmp_path/f'ledger_{rank}.jsonl'
        rows = []
        for phase in spec.rounds:
            for mb in range(case.microbatches):
                for i in range(spec.invocations):
                    signatures = base['activities'][str(rank % case.cp)][phase]
                    order = signatures if phase == 'forward' else ('setup', 'partial.0', 'correction.0', 'partial.1', 'correction.1')
                    for role in order:
                        activities = signatures[role]
                        for activity in activities:
                            n = len(rows) + 1
                            rows.append(dict(activity=activity, activity_id=n, launch_tid=12, correlation_id=n,
                                stream=int(phase == 'forward' and role.endswith('.1')), launch_ns=4*n,
                                start_ns=4*n+1, end_ns=4*n+2, budget_owner=dict(step=1, rank=rank, phase=phase,
                                mb=mb, invocation=i, role=role, producer=producer,
                                cmd_uid=f"cmd-{mb + 100*(phase == 'forward'):012x}")))
        ledger.write_text('\n'.join(map(json.dumps, rows)))
        ledgers[str(rank)] = [ledger.name, timing.sha256(ledger)]
    release = dict(case=case.name, freeze_released=True, pilot_steps=2, world=case.world, ranks=ranks, measured=[1],
        ledgers=ledgers, business=business, manifest=wire.seal(cert['context_manifest']), qualification_sha256=hashes['qualification'],
        layout=base['layout'], CUDA_DEVICE_MAX_CONNECTIONS='1', attention_setting=setting)
    release_path = tmp_path/f'{case.prefix}_attention_diagnostic_pilot2_release.json'
    timing.write_json(release_path, release)
    gate = dict(base, case=case.name, pilot_ranks=ranks, pilot_ledgers=ledgers, attention_setting=setting,
                diagnostic_release_sha256=timing.sha256(release_path))
    timing.write_json(path, gate)
    evidence = type(case).evidence
    monkeypatch.setattr(type(case), 'evidence', lambda self, task=tmp_path: evidence(self, task))
    return case, gate, path, release, release_path


def test_independently_bound_observer_release(tmp_path, monkeypatch):
    from report_attention_landmarks import read_ledger
    case, gate, path, release, release_path = observer_fixture(tmp_path, monkeypatch)
    business, ledgers, ranks = (release[k] for k in ('business', 'ledgers', 'ranks'))
    assert attention.observer_rules(case) == attention.observer_rules(case.operand_window(2)) == gate
    plan = attention.create_plan('pilot', case_name=case.name)
    assert plan['launches'] and all(read_ledger(plan, rank) for rank in ranks)
    ledger = tmp_path / ledgers['0'][0]
    original_ledger = ledger.read_bytes()
    saved = tmp_path/'plan.json'
    timing.write_json(saved, plan)
    assert attention.read_plan(saved)[0]['launches'] == plan['launches']
    substitute = tmp_path/'substitute.jsonl'
    substitute.write_bytes(original_ledger.splitlines()[0])
    bad = copy.deepcopy(plan)
    bad['ledgers']['0'] = [str(substitute), timing.sha256(substitute)]
    timing.write_json(saved, bad)
    with pytest.raises(ValueError, match='foreign pilot ledger'):
        attention.read_plan(saved)
    setups = [json.loads(line)['budget_owner'] for line in original_ledger.splitlines()]
    ledger.write_text('\n'.join(json.dumps(dict(budget_owner=o)) for o in setups if o['role'] == 'setup'))
    ledgers['0'][1] = plan['ledgers']['0'][1] = timing.sha256(ledger)
    timing.write_json(release_path, release); gate['diagnostic_release_sha256'] = timing.sha256(release_path)
    timing.write_json(path, gate)
    for check in (lambda: attention.observer_rules(case), lambda: attention.create_plan('pilot', case_name=case.name),
                  lambda: read_ledger(plan, 0)):
        with pytest.raises(ValueError, match='launch row'):
            check()
    ledger.write_bytes(original_ledger); ledgers['0'][1] = timing.sha256(ledger)
    # A different diagnostic business from the same case and identical geometry cannot claim the ledger.
    p = tmp_path / business['0'][0]
    original = p.read_bytes()
    replay = json.loads(original); replay['budget_diagnostic']['run'] = 'f' * 32
    timing.write_json(p, replay); business['0'][1] = timing.sha256(p)
    timing.write_json(release_path, release); gate['diagnostic_release_sha256'] = timing.sha256(release_path)
    timing.write_json(path, gate)
    with pytest.raises(ValueError, match='ledger producer'):
        attention.observer_rules(case)
    p.write_bytes(original); business['0'][1] = timing.sha256(p)
    # Even a newly linked copy of an authentic short ledger cannot satisfy this case's geometry.
    name, digest = json.loads((H/'attention_elapsed_rules.json').read_bytes())['pilot_ledgers']['0']
    ledgers['0'] = [str(timing.TASK/name), digest]
    timing.write_json(release_path, release); gate['diagnostic_release_sha256'] = timing.sha256(release_path)
    timing.write_json(path, gate)
    with pytest.raises(ValueError, match='ledger producer|geometry'):
        attention.observer_rules(case)


def test_archived_short_observer_ledgers():
    from report_attention_landmarks import read_ledger
    plan = attention.create_plan('pilot')
    assert {r: len(read_ledger(plan, r)) for r in plan['ranks']} == {0: 776, 3: 776}


@pytest.mark.parametrize('fault', ['ancestry', 'ordinal', 'missing', 'invented_op'])
def test_archived_exclusions_require_the_witness(fault):
    import gzip
    case = get_case('dense_te_cp2').operand_window(2)
    gate = attention.rules()
    rows = list(map(json.loads, gzip.decompress((attention.TASK/gate['pilot_ledgers']['0'][0]).read_bytes()).splitlines()))
    bookkeeping = next(r for r in rows if r['budget_owner']['role'] == 'step_bookkeeping')
    if fault == 'ancestry':
        bookkeeping['budget_owner']['ancestry'].pop()
    elif fault == 'ordinal':
        bookkeeping['budget_owner']['position']['ordinal'] += 1
    elif fault == 'missing':
        rows.remove(bookkeeping)
    else:
        outside = next(r['budget_owner'] for r in rows if r['budget_owner']['role'] == 'outside_parent')
        outside['op'] = outside['provenance'] = 'invented_op'
    with pytest.raises(ValueError, match='bookkeeping|outside_parent provenance'):
        attention.launch_groups(b'\n'.join(json.dumps(r).encode() for r in rows), 'control.jsonl', case, 0, '', '', gate)


def test_historical_plan_from_another_worktree(tmp_path, monkeypatch):
    import gzip
    from report_attention_landmarks import read_ledger
    raw = gzip.decompress((Path(__file__).parent/'fixtures/cp2_attention_elapsed_pilot_plan.json.gz').read_bytes())
    saved = tmp_path/'archived-plan.json'
    saved.write_bytes(raw)
    monkeypatch.setattr(attention, 'TASK', tmp_path/'another-checkout/task_memory'/timing.TASK.name)
    plan, digest = attention.read_plan(saved)
    assert digest == 'cb2632e0eb1f00d77c6a5abf1c1fdf41d122a67c8976df4f27f47a25856571e2'
    assert len(plan['launches']) == 58 and {r: len(read_ledger(plan, r)) for r in plan['ranks']} == {0: 776, 3: 776}
    # A byte-identical ledger at an unregistered location still cannot be substituted.
    ref = plan['ledgers']['0']
    substitute = tmp_path/Path(ref[0]).name
    substitute.write_bytes(Path(ref[0]).read_bytes())
    ref[0] = str(substitute)
    timing.write_json(saved, plan)
    for read in (lambda: attention.read_plan(saved), lambda: read_ledger(plan, 0)):
        with pytest.raises(ValueError, match='foreign pilot ledger'):
            read()


@pytest.mark.parametrize('fault', ['duplicate', 'misplaced_after', 'third_lane', 'backward_order', 'communication',
    'conflicting_correlation', 'shared_launch', 'foreign_tid', 'parent_lane', 'relabel_io', 'another_process',
    'null_communication', 'foreign_issuer', 'unknown_parent', 'borrow_uid', 'move_process', 'no_uid',
    'outside_parent', 'step_bookkeeping', 'malformed_uid', 'conflicting_op', 'native_marker', 'alias_parent'])
def test_observer_dispatch_contract(tmp_path, monkeypatch, fault):
    from report_attention_landmarks import read_ledger
    case, gate, gate_path, release, release_path = observer_fixture(tmp_path, monkeypatch)
    window = case.operand_window(2)
    plan = attention.create_plan('pilot', case_name=case.name)
    ledger = tmp_path/release['ledgers']['0'][0]
    rows = list(map(json.loads, ledger.read_bytes().splitlines()))
    def group(phase, role):
        return [r for r in rows if all(r['budget_owner'][k] == v for k, v in
                dict(phase=phase, role=role, invocation=0, mb=0).items())]
    setup, = group('forward', 'setup')
    if fault == 'duplicate':
        a, b = group('forward', 'correction.0'); b.update(a)
    elif fault in ('conflicting_correlation', 'shared_launch', 'foreign_tid'):
        a, b = group('backward', 'correction.0')
        if fault == 'foreign_tid':
            b['launch_tid'] += 1
        else:
            b['correlation_id'] = a['correlation_id']
            if fault == 'shared_launch':
                b['launch_ns'] = a['launch_ns']  # distinct device activity, same host launch
    elif fault == 'another_process':
        # Process-local correlation and stream numbers need not be unique in the capture.
        a, _ = group('backward', 'correction.0')
        shifted = [r for r in rows if (r['budget_owner']['phase'], r['budget_owner']['mb']) == ('backward', 1)]
        for r in shifted:
            r['launch_tid'] += 1 << 24
            # Keep the original stream number: stream IDs are process-local too.
        shifted[0]['correlation_id'] = a['correlation_id']
    elif fault == 'no_uid':
        del setup['budget_owner']['cmd_uid']
    elif fault in ('parent_lane', 'borrow_uid', 'alias_parent', 'move_process'):
        for row in rows:
            owner = row['budget_owner']
            if (owner['phase'], owner['mb']) == ('backward', 0) and (owner['invocation'] == 1 or fault == 'alias_parent'):
                if fault in ('borrow_uid', 'alias_parent'):
                    owner['cmd_uid'] = 'cmd-000000000001'
                else:
                    row['stream'] += 99
                    if fault == 'move_process':
                        row['launch_tid'] += 1 << 24
    elif fault in ('misplaced_after', 'third_lane', 'relabel_io', 'outside_parent', 'step_bookkeeping'):
        gap = copy.deepcopy(setup)
        gap.update(activity_id=999999, correlation_id=999999, launch_ns=0, start_ns=1, end_ns=2)
        gap['budget_owner']['role'] = 'after' if fault == 'misplaced_after' else 'before'
        if fault == 'relabel_io':
            gap['budget_owner']['role'] = 'replay_io'
        if fault in ('outside_parent', 'step_bookkeeping'):
            gap['budget_owner']['role'] = fault
        rows.append(gap)
        if fault == 'third_lane': setup['stream'] = gap['stream'] = 99
    elif fault == 'backward_order':
        a, b = group('backward', 'correction.0'), group('backward', 'partial.1')
        clocks = [(r['launch_ns'], r['start_ns'], r['end_ns']) for r in a+b]
        for r, clock in zip(b+a, clocks): r['launch_ns'], r['start_ns'], r['end_ns'] = clock
    else:
        rows.append(dict(activity='kernel', activity_id=999999, correlation_id=999999, launch_tid=1, stream=17,
            launch_ns=340, start_ns=10000178000, end_ns=10000179000, budget_owner=dict(role='communication',
            rank=0, step=1, op='dp_allreduce', provenance='dp_allreduce', cmd_uid='cmd-000000000148',
            issuer=dict(op='dp_allreduce', cmd_uid='cmd-000000000148'), collective=dict(op='broadcast',
            cmd_uid='cmd-000000000152'), producer=setup['budget_owner']['producer'])))
        owner = rows[-1]['budget_owner']
        if fault == 'native_marker':
            owner.update(op='finalize_model_grads', provenance='finalize_model_grads', cmd_uid=None)
            del owner['issuer'], owner['collective']
        elif fault == 'malformed_uid':
            owner['cmd_uid'] = owner['issuer']['cmd_uid'] = 'cmd-not-an-id'
        elif fault == 'conflicting_op':
            other = copy.deepcopy(rows[-1]); other.update(activity_id=1000000, correlation_id=1000000)
            o = other['budget_owner']; o['op'] = o['provenance'] = o['issuer']['op'] = 'optimizer_step'
            o['collective']['cmd_uid'] = 'cmd-000000000153'
            rows.append(other)
        elif fault == 'null_communication':
            del owner['op']
            owner['provenance'] = None
        elif fault == 'foreign_issuer':
            owner['issuer']['cmd_uid'] = 'cmd-000000000123'
        elif fault == 'unknown_parent':
            owner['op'] = owner['provenance'] = owner['issuer']['op'] = 'forward_step'
    ledger.write_text('\n'.join(map(json.dumps, rows)))
    release['ledgers']['0'][1] = timing.sha256(ledger)
    timing.write_json(release_path, release)
    gate['diagnostic_release_sha256'] = timing.sha256(release_path); timing.write_json(gate_path, gate)
    def shared():
        return attention.launch_groups(ledger.read_bytes(), ledger, window, 0, release['manifest'],
                                       release['qualification_sha256'], gate)
    plan.update(gate=gate, ledgers=attention.pilot_ledgers(gate, tmp_path))
    if fault in ('communication', 'shared_launch', 'another_process', 'native_marker'):
        assert attention.observer_rules(case) == gate
        plan = attention.create_plan('pilot', case_name=case.name)
        assert len(read_ledger(plan, 0)) == len(shared()) == 2*case.microbatches*wire.protocol(case).invocations*5
    else:
        for check in (shared, lambda: attention.observer_rules(case), lambda: read_ledger(plan, 0)):
            with pytest.raises(ValueError, match='activity|gap|stream|order|correlation|issuer|provenance|parent'): check()


def full_ledger_input(case, root, rank, operands, template):
    """Run the producer's window binding on independent per-step CMDs before serializing a test ledger."""
    import gzip
    from context_budget import bind_window
    from context_budget_diagnostic import PROTOCOL
    from context_budget_protocol import measured_window
    run = f'{rank + 1:032x}'
    business = root/f'full-business{rank}.json'
    timing.write_json(business, dict(case=case.name, rank=rank, timing_mode='nvtx', recorded_steps=case.steps,
        warmup_steps=5, execution_completed=True, passed=True,
        budget_diagnostic=dict(protocol=PROTOCOL, run=run, CUDA_DEVICE_MAX_CONNECTIONS='1', **operands)))
    receipt = dict(kind=PROTOCOL, rank=rank, run=run, business=str(business), business_sha256=timing.sha256(business),
                   sqlite_sha256=wire.seal(['capture', rank]), **operands)
    steps = []
    for step in measured_window(case):
        rows = copy.deepcopy(template)
        # Each measured step contains fresh command UIDs, including nested collective issuers.
        uids = {}
        for row in rows:
            for key in ('activity_id', 'correlation_id', 'launch_ns', 'start_ns', 'end_ns'):
                row[key] += step * 10**13
            owner = row['budget_owner']; owner.update(step=step, rank=rank)
            for ref in (owner, owner.get('issuer'), owner.get('collective')):
                if ref and ref.get('cmd_uid'):
                    ref['cmd_uid'] = uids.setdefault(ref['cmd_uid'], f'cmd-{step:02x}{len(uids):010x}')
        steps.append(dict(budget=dict(step=step, rank=rank), activities=rows))
    bind_window(case, receipt, None, steps)
    samples = [s['budget'] for s in steps]
    ledger = root/f'full-{rank}.jsonl.gz'
    with gzip.open(ledger, 'wt', compresslevel=1) as out:
        for s in steps:
            for row in s['activities']:
                print(json.dumps(row), file=out)
    receipt.update(ledger=str(ledger), ledger_sha256=timing.sha256(ledger), samples_sha256=wire.seal(samples))
    return receipt, samples


def test_full_diagnostic_receipt_binds_creation_preflight_and_report(tmp_path, monkeypatch):
    from report_attention_landmarks import read_ledger
    case, gate, _, release, _ = observer_fixture(tmp_path, monkeypatch)
    files = case.evidence()
    manifest = dict(case=case.name, steps=case.steps)
    timing.write_json(files['qualification'], dict(context_manifest=manifest, case=case.name, passed=True,
                                                   pilot_steps=None, execution_completed=True))
    operands = dict(manifest=wire.seal(manifest), qualification_sha256=timing.sha256(files['qualification']))
    timing.write_json(files['qualification_submission'], owner(case, 0, 'qualify', 120) | dict(pilot_steps=None, **operands))
    budget = dict(case=case.name, synthetic_fixture=False, inputs=[], samples=[], **operands)
    for rank in range(case.world):
        rows = list(map(json.loads, (tmp_path/release['ledgers'][str(7 if rank % 2 else 0)][0]).read_bytes().splitlines()))
        item, samples = full_ledger_input(case, tmp_path, rank, operands, rows)
        budget['inputs'].append(item); budget['samples'].extend(samples)
    receipt = tmp_path/'full.json'; timing.write_json(receipt, budget)
    plan = attention.create_plan('full', receipt, case.name)
    saved = tmp_path/'plan.json'; timing.write_json(saved, plan)
    assert len(attention.read_plan(saved)[0]['launches']) == 232 and len(read_ledger(plan, 0)) == 3200
    for field in ('run', 'business_sha256'):
        bad = copy.deepcopy(budget); bad['inputs'][0][field] = 'f' * len(bad['inputs'][0][field])
        timing.write_json(receipt, bad)
        with pytest.raises(ValueError, match='diagnostic producer'): attention.create_plan('full', receipt, case.name)
        with pytest.raises(ValueError, match='receipt changed'): attention.read_plan(saved)
        with pytest.raises(ValueError, match='receipt changed'): read_ledger(plan, 0)


@pytest.fixture(scope='module')
def stamped_full_plan(tmp_path_factory):
    import gzip
    case = get_case('dense_te_cp2')
    root = tmp_path_factory.mktemp('full-observer')
    cert = case.evidence()['qualification']
    operands = dict(qualification_sha256=timing.sha256(cert), manifest=wire.seal(json.loads(cert.read_bytes())['context_manifest']))
    budget = dict(case=case.name, synthetic_fixture=False, inputs=[], samples=[], **operands)
    for rank in range(case.world):
        archive = attention.rules()['pilot_ledgers']['3' if rank % 2 else '0'][0]
        rows = list(map(json.loads, gzip.decompress((attention.TASK/archive).read_bytes()).splitlines()))
        if rank not in (0, 3):
            rows = [r for r in rows if r['budget_owner']['role'] != 'step_bookkeeping']
        item, samples = full_ledger_input(case, root, rank, operands, rows)
        budget['inputs'].append(item); budget['samples'].extend(samples)
    receipt = root/'full.json'; timing.write_json(receipt, budget)
    saved = root/'plan.json'; timing.write_json(saved, attention.create_plan('full', receipt))
    return saved, receipt


@pytest.fixture(scope='module')
def diagnostic_sqlite(tmp_path_factory):
    from unittest.mock import patch
    import analyze_nsys_launches as nsys
    from probe_context_budget_controls import training_launch_controls
    root = tmp_path_factory.mktemp('diagnostic-sqlite')
    collectives = []
    analyze = nsys.analyze
    class Collected(Exception):
        pass
    def collect(*args, **kwargs):
        step, = analyze(*args, **kwargs)['steps']
        assert step['qualified']
        collectives.extend(r for r in step['activities'] if 'collective' in r['budget_owner'])
        raise Collected
    with patch.object(nsys, 'analyze', collect), pytest.raises(Collected):
        training_launch_controls(get_case('dense_te_cp2'), root, 0, None)
    return root/'training-rank0.sqlite', collectives


def test_archived_ledger_exclusions_from_sqlite(diagnostic_sqlite):
    import gzip
    case = get_case('dense_te_cp2').operand_window(2); gate = attention.rules()
    raw = gzip.decompress((attention.TASK/gate['pilot_ledgers']['0'][0]).read_bytes())
    _, rows = diagnostic_sqlite
    assert {(r['budget_owner']['role'], r['budget_owner']['collective']['op']) for r in rows} == {
        ('communication', 'broadcast'), ('replay_io', 'all_reduce')}
    for r in rows:
        extra = dict(r, activity_id=r['activity_id'] + 10**7, correlation_id=r['correlation_id'] + 10**7)
        groups = attention.launch_groups(raw.rstrip() + b'\n' + json.dumps(extra).encode(), 'control.jsonl', case, 0, '', '', gate)
        assert (len(groups), sum(map(len, groups.values()))) == (776, 5292)


@pytest.mark.parametrize('fault', ['unstamped', 'ledger', 'business', 'sqlite', 'sample_seal'])
def test_full_capture_substitutions(tmp_path, stamped_full_plan, diagnostic_sqlite, fault):
    import gzip
    import sqlite3
    from context_budget import replay_identity
    from report_attention_landmarks import read_ledger
    saved, receipt = stamped_full_plan
    plan = json.loads(saved.read_bytes()); budget = json.loads(receipt.read_bytes())
    item = budget['inputs'][0]
    samples = [s for s in budget['samples'] if s['rank'] == 0]
    if fault in ('unstamped', 'ledger'):
        path = tmp_path/'substitute.gz'
        with gzip.open(item['ledger'], 'rt') as src, gzip.open(path, 'wt', compresslevel=1) as dst:
            for line in src:
                row = json.loads(line)
                if fault == 'unstamped':
                    del row['budget_owner']['producer']
                else:
                    row['budget_owner']['producer']['sqlite_sha256'] = 'e' * 64
                    for key in ('launch_ns', 'start_ns', 'end_ns'):
                        row[key] += 4 * 10**13
                print(json.dumps(row), file=dst)
        item.update(ledger=str(path), ledger_sha256=timing.sha256(path))
    else:
        other = json.loads(Path(item['business']).read_bytes())
        other['budget_diagnostic']['run'] = 'f' * 32
        assert replay_identity(other, get_case(plan['case']))['run'] == 'f' * 32
        path = tmp_path/'another-business.json'; timing.write_json(path, other)
        item.update(business=str(path), business_sha256=timing.sha256(path), run='f' * 32)
        if fault == 'sqlite':
            db, _ = diagnostic_sqlite
            with sqlite3.connect(db.as_uri()+'?mode=ro', uri=True) as conn:
                def markers(run):
                    return conn.execute('SELECT count(*) FROM NVTX_EVENTS WHERE text LIKE ?', ('%run='+run+'%',)).fetchone()[0]
                assert markers(f'{1:032x}') == 8 and markers(item['run']) == 0
            item.update(sqlite=str(db), sqlite_sha256=timing.sha256(db))
        for sample in samples:
            sample['lane_capture'] = dict(run=item['run'], sqlite_sha256=item['sqlite_sha256'])
        if fault != 'sample_seal':
            item['samples_sha256'] = wire.seal(samples)
    changed = tmp_path/'receipt.json'; timing.write_json(changed, budget)
    plan['ledgers']['0'] = [item['ledger'], item['ledger_sha256']]
    plan['producers']['0'] = [item[k] for k in ('run', 'business_sha256', 'sqlite_sha256', 'samples_sha256')]
    plan['diagnostic_receipt'] = [str(changed), timing.sha256(changed)]
    saved = tmp_path/'nominated.json'; timing.write_json(saved, plan)
    for check in (lambda: attention.create_plan('full', changed), lambda: attention.read_plan(saved), lambda: read_ledger(plan, 0)):
        with pytest.raises(ValueError, match='sample seal' if fault == 'sample_seal' else 'ledger producer'):
            check()


def test_full_observer_business_uses_running_producer_batches(tmp_path, monkeypatch, stamped_full_plan):
    from dataclasses import replace
    from probe_target_model_constructors import expected_control
    import report_attention_landmarks as reader
    from test_target_dense_timing_matrix import producer_capture
    saved, _ = stamped_full_plan
    plan, digest = attention.read_plan(saved)
    from report_attention_landmarks import read_ledger
    assert len(plan['launches']) == 116 and len(read_ledger(plan, 0)) == 7760
    case = get_case(plan['case'])
    slot = next(s for s in plan['launches'] if s['rank'] == 0 and s['purpose'] == 'marker-free')
    gate = plan['gate']
    # Use the frozen configuration at the path named by the released qualification.
    manifest = json.loads(case.evidence()['qualification'].read_bytes())['context_manifest']
    config = next(Path(k) for k in manifest['sources'] if k.endswith('/frozen_cases/dense_te_cp2.json'))
    case = replace(case, configuration=config)
    monkeypatch.setattr(reader, 'get_case', lambda name: case)
    sources = reader.source_policies(case, timing.TARGET, Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages')
    ident = dict(**slot, case=case.name, pilot_steps=None, stage=0, cp_position=0, protocol=attention.PROTOCOL,
        report_only=True, run=slot['slot'], plan_sha256=digest, manifest=plan['manifest'], qualification_sha256=plan['qualification_sha256'],
        hardware=dict(uuid='cpu-test', capability=[9, 0], name=gate['hardware']),
        runtime=dict(driver='cpu-test', cuda='cpu-test', torch='cpu-test', python='cpu-test', transformer_engine=gate['transformer_engine']),
        CUDA_DEVICE_MAX_CONNECTIONS=gate['connections'], placement=dict(host='cpu', boot='test', affinity=[0],
        omp=gate['cpu_threads'], mkl=gate['cpu_threads']), sources={str(p): dict(policy=t, sha256=timing.sha256(p)) for p,t in sources.items()})
    spec = wire.protocol(case)
    samples, lines = producer_capture(case, 'on', 5)
    trace = tmp_path / 'rank0.txt'
    trace.write_text('\n'.join(lines) + '\n')
    business = dict(case=case.name, pilot_steps=None, rank=0, timing_mode='on', passed=True, execution_completed=True,
        samples=samples, trace_sha256=timing.sha256(trace), recorded_steps=15, warmup_steps=5, attention_replay=ident, qualification_sha256=plan['qualification_sha256'],
        arguments=plan['arguments'], resolved_configuration=expected_control(case), native_nan_check=True, restored_nan_check=True,
        context_attention=dict(cp_comm_type=gate['cp_comm_type'], num_query_groups=spec.heads, kv_channels=spec.channels),
        launch_start_ns=1, launch_stop_ns=2)
    path = tmp_path/'business.json'
    timing.write_json(path, business)
    cells = reader.read_business(path, plan, digest, slot)[2]
    assert set(cells) == {(s, p, mb) for s in range(5, 15) for p in spec.rounds for mb in range(4)}
    first = [next(c for c in s['commands'] if c['name'] == 'forward_step') for s in samples[5:]]
    assert [timing.trace_parser()(c['trace'])[2]['batch_id'] for c in first] == list(range(0, 40, 4))
    original = first[1]['trace']
    for replacement, error in [('batch_id=0,', 'microbatch'), ('batch_id=4,batch_id=0,', 'duplicate command field batch_id')]:
        first[1]['trace'] = original.replace('batch_id=4,', replacement)
        timing.write_json(path, business)
        with pytest.raises(ValueError, match=error):
            reader.read_business(path, plan, digest, slot)


@pytest.mark.parametrize('copies', [1, 4])
def test_cp2_costs_run_formal_instrument_and_finalize_events(tmp_path, monkeypatch, copies):
    from types import SimpleNamespace
    import torch
    import megatron.training.training as training
    from operand_pilot_costs import PilotCosts
    events = []
    class Event:
        def __init__(self, enable_timing): assert enable_timing
        def record(self, stream): events.append(('record', stream))
        def synchronize(self): events.append(('sync', None))
        def elapsed_time(self, other): return 2.
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda d: 8)
    import dense_reduction_replay as red
    import target_dense_replay as pp
    case = measurement_case(pilot.CASES[1]); costs = PilotCosts(0, 'strict', 0, case=case)
    cp = SimpleNamespace(ordinal=0, stage=lambda x: x, device=torch.device('cuda'))
    spec = wire.protocol(case)
    boundary = dict(shape=[2048, 1, 4096], dtype='torch.bfloat16')
    reference = {'steps': [dict(context_exchanges=[{'endpoint': ep} for phase in spec.rounds
        for mb in range(case.microbatches) for ep in spec.expected(0, i, phase, mb)],
        pipeline=[dict(input=None, output_gradient=boundary) for _ in range(case.microbatches)]) for i in range(2)]}
    # A size token stands in for the large wire buffer; visit each qualified endpoint.
    monkeypatch.setattr(wire, 'read_payload', lambda _, ep, rank: ep['payload_bytes'])
    monkeypatch.setattr(wire, 'check_payload', lambda size, ep, rank: size == ep['payload_bytes'])
    def load(wanted):
        for row in wanted:
            ep = row['endpoint']
            data = wire.read_payload(None, ep, 0)
            assert wire.check_payload(data, ep, 0)
            if ep['comm_func'] == 'irecv':
                cp.stage(data)
    cp.preload = load
    # CUDA copies are CPU doubles; the real installed caller wrappers allocate/record/finalize all events.
    for module, name in ((pp, 'copy_pipeline'), (red, 'local_snapshot'), (red, 'reconstruction_snapshot'), (red, 'to_replay_device')):
        monkeypatch.setattr(module, name, lambda value, *args: value)
    pp_tensor = SimpleNamespace(device=cp.device, nbytes=math.prod(boundary['shape'])*2)
    archive = tmp_path/'boundary.pt'
    with archive.open('wb') as f: f.truncate(pp_tensor.nbytes + 1024)  # sparse stand-in with archive overhead
    monkeypatch.setattr(pp, 'load_pipeline', lambda path: pp_tensor)
    monkeypatch.setattr(pp, 'check_pipeline', lambda native, expected, dst: None)
    def inner():
        n = (60 - 10*cp.ordinal) * M
        tensor = SimpleNamespace(device=cp.device, nbytes=n)
        step = reference['steps'][cp.ordinal]
        cp.preload(step['context_exchanges'])
        for i, _ in enumerate(step['pipeline']):
            native = pp.load_pipeline(archive)
            pp.check_pipeline(native, boundary, pp_tensor)
            if i < copies:
                pp.copy_pipeline(pp_tensor, native)
        red.local_snapshot(tensor); red.reconstruction_snapshot(tensor); red.to_replay_device(tensor, cp.device)
        costs.reductions_finished(cp.ordinal, [dict(members=[0,1], input_identity={'shape': [n//4], 'dtype': 'torch.float32'})])
        cp.ordinal += 1
    monkeypatch.setattr(training, 'train_step', inner)
    with costs.installed(cp, None):
        training.train_step(); training.train_step()
    costs.inventory(reference)
    r = costs.receipt(); f = r['formal_instrumentation']
    nevents = 2 * (96 + copies + 3)  # receives staged, PP copies, and reduction calls
    assert events == [('record', 8)]*(2*nevents) + [('sync', None)]*nevents
    assert all(row['read_bytes']['pipeline'] == case.microbatches * archive.stat().st_size for row in r['step_costs'])
    assert f['bytes']['strict.pp.copy']['tensor_payload'] == 2 * copies * pp_tensor.nbytes
    assert [row['read_bytes']['cp'] for row in r['step_costs']] == [6 * 1024**3]*2
    assert f['warmup_or_strict_stream_elapsed_ms']['strict.cp.read_check_stage.stage'] == 2*96*2.
    assert f['bytes']['strict.reduction.inventory']['reference_input_payload'] == 220*M
    owners = mode_receipts(case, tmp_path, formal_override=f)
    if copies == case.microbatches:
        assert pilot.analyze(case, owners, tmp_path)['allocation_v1']
    else:
        with pytest.raises(ValueError, match='strict.pp.copy tensor_payload bytes'):
            pilot.analyze(case, owners, tmp_path)
    assert sum(row['end_monotonic_ns']-row['start_monotonic_ns'] for row in r['step_costs']) + sum(
        r[k] for k in ('setup_ns','interstep_transition_ns','post_final_step_ns')) == r['elapsed_ns']


def test_mounted_strict_dependency_reopens_and_validates_producer_bytes(tmp_path, monkeypatch):
    """Use real JSON files and the worker's strict comparison, including a changed audit on the mounted store."""
    from replay_costs import CHILD
    from run_operand_pilot_modes import strict_dependency
    from target_dense_fake_work import comparison_fields, compare_work
    case = measurement_case(pilot.CASES[0]); cloud = tmp_path/'mounted'; cloud.mkdir()
    monkeypatch.setattr(timing, 'CLOUD', cloud)
    monkeypatch.setattr(type(case), 'native_directory', lambda self: cloud/'native')
    evidence = type(case).evidence
    monkeypatch.setattr(type(case), 'evidence', lambda self, task=tmp_path: evidence(self, task))
    original = recording
    def with_rank_audit(c, root, heavier_peer=None, padding=0):
        native, hashes = original(c, root, heavier_peer, padding)
        row = native['ranks'][0]; path = Path(row['report']); path.parent.mkdir(parents=True)
        initial, fields = comparison_fields(c)
        audit = dict.fromkeys(initial, 'exact')
        audit.update(case=c.name, logical_rank=0, attention_setting=row['attention_setting'], execution_completed=True,
                     steps=[dict(dict.fromkeys(fields, 'exact'), iteration=i) for i in range(2)])
        timing.write_json(path, audit)
        row.update(report_sha256=timing.sha256(path), audit_bytes=path.stat().st_size)
        reseal_native(c, root, native)
        return native, {k: timing.sha256(c.evidence(root)[k]) for k in hashes}
    monkeypatch.setitem(mode_receipts.__globals__, 'recording', with_rank_audit)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    strict_path, timed_path, *_ = mode_receipts(case, tmp_path, ranks=[0])
    read = lambda p: json.loads(Path(p).read_bytes())
    owner, plan = read(strict_path), read(timed_path)
    hashes = owner['inputs_sha256']; files = case.evidence(); native, qualified = (read(files[k]) for k in ('native_business','qualification'))
    audit_path = Path(native['ranks'][0]['report']); audit = read(audit_path)
    strict = Path(owner['cloud_directory']); paths = artifact_paths(0, 'strict', strict)
    paths['audit'].parent.mkdir(parents=True)
    timing.write_json(paths['audit'], audit)
    paths['log'].write_text('completed\n')
    business = dict(**case.recording_identity, case=case.name, operand_pilot=True, formal_eligible=False, pilot_steps=2, passed=True,
        rank=0, qualification_sha256=hashes['qualification'], execution_completed=True, replay_cost_receipt=CHILD,
        pipeline_receives=2*case.pipeline_receives_per_step(0), attention_setting=audit['attention_setting'],
        recorded_state_steps=2, comparison=compare_work(audit, audit, case), source_sha256={
        str(audit_path): timing.sha256(audit_path), str(files['qualification']): hashes['qualification']})
    timing.write_json(paths['business'], business)
    local = Path(owner['local_report']); report = read(local); cost = report['worker_cost']
    cost['artifact_file_bytes'] = {k: p.stat().st_size for k,p in paths.items()}
    report['artifacts'] = {k: dict(path=str(p), sha256=timing.sha256(p)) for k,p in paths.items()}
    (strict/'samples'/CHILD).write_text(report['child_cost_json'])
    publication = {k:v for k,v in report.items() if k not in ('worker_cost', 'child_cost_json')}
    timing.write_json(strict/'business.json', publication)
    cost['published_bytes'] = (strict/'business.json').stat().st_size
    timing.write_json(strict/'worker-replay-cost.json', cost)
    timing.write_json(local, report); timing.write_json(strict_path, dict(owner, measurement_sha256=timing.sha256(local)))
    dep = strict_dependency(case, plan, native, qualified, hashes)
    assert dep['owner_sha256'] == timing.sha256(strict_path) and dep['elapsed_ns'] > 0
    assert dep['file_bytes'] == cost['artifact_file_bytes']
    paths['audit'].write_bytes(b'{}')
    with pytest.raises(ValueError, match='changed pilot artifact'):
        strict_dependency(case, plan, native, qualified, hashes)
    paths['audit'].unlink()
    with pytest.raises(ValueError, match='Missing or changed pilot artifact'):
        strict_dependency(case, plan, native, qualified, hashes)


PROJECTIONS = {
    'dense_te_cp1_s4096_pp4_det': (16, 'ef287b405e3ce865df0cba0aad865a2480b17e22277bc4192c85497c192af4d2'),
    'dense_te_cp2_s4096_pp4_det': (56, '050c7fbfcc0fc74258288a9da966299e0aabdec721fda0d2ccd0e0399e9cd264'),
}


@pytest.mark.parametrize('empty', [False, True])
def test_short_contracts_and_producer_help_never_open_long_bounds(tmp_path, empty):
    import textwrap
    harness = tmp_path / H.relative_to(timing.ROOT)
    harness.mkdir(parents=True)
    for path in H.glob('*.py'):
        shutil.copy2(path, harness)
    task = tmp_path / timing.TASK.relative_to(timing.ROOT)
    task.mkdir(parents=True)
    if empty:
        for name in PROJECTIONS:
            (task / f'target_{name}_operand_pilot2_op1128a_cold2_bounds.json').touch()
    code = """
        import copy, runpy, sys
        from pathlib import Path
        from unittest.mock import patch
        def guard(event, args):
            if event == 'open' and str(args[0]).endswith('_cold2_bounds.json'):
                raise AssertionError(f'unrequested long-case read: {args[0]}')
        sys.addaudithook(guard)
        import target_dense_timing_matrix as timing
        assert timing.ROOT == Path.cwd()
        policies = timing.registry.REPLAY_POLICIES
        bounds = policies['allocation-v1'][1]
        assert copy.deepcopy(policies) == policies and copy.deepcopy(bounds) == bounds
        name = 'dense_te_cp2_s4096_pp4_det'
        assert name in bounds and name in list(bounds)
        with patch.dict(bounds):
            del bounds[name]
            bounds[name] = {}
        for version in ('schema-2', 'allocation-v1'):
            assert len(timing.unit_contract(timing.get_case('dense_te_cp1'), version)) == 8
        sys.argv = ['operand_pilot_bounds.py', '--help']
        runpy.run_module('operand_pilot_bounds', run_name='__main__')
    """
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (timing.TARGET, tmp_path, harness))))
    result = subprocess.run([sys.executable, '-B', '-c', textwrap.dedent(code)], cwd=tmp_path,
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '--recording-marker' in result.stdout


@pytest.mark.parametrize('bad_bytes', [None, b'', b'{invalid', b'{}'])
def test_requested_long_contract_reopens_report_and_fails_closed(tmp_path, monkeypatch, bad_bytes):
    name = pilot.CASES[0]
    entry = timing.registered_policy('allocation-v1')[1][name]
    path = tmp_path / f'target_{name}_operand_pilot2_op1128a_cold2_bounds.json'
    shutil.copy2(timing.TASK / path.name, path)
    monkeypatch.setattr(timing.registry, 'TASK', tmp_path)
    assert len(timing.registry.resolve_allocation_bounds(entry)) == 16
    if bad_bytes is None:
        path.unlink()
        with pytest.raises(FileNotFoundError):
            timing.unit_contract(get_case(name))
    else:
        path.write_bytes(bad_bytes)
        with pytest.raises(ValueError, match='SHA-256 mismatch'):
            timing.unit_contract(get_case(name))
    # A failed lookup cannot poison future reads.
    shutil.copy2(timing.TASK / path.name, path)
    assert len(timing.unit_contract(get_case(name))) == 16


@pytest.fixture(scope='module')
def copied_checkout(tmp_path_factory):
    root = tmp_path_factory.mktemp('relocated')
    paths = set(H.glob('*.py'))
    for name in PROJECTIONS:
        case = pilot.pilot_case(name, 'op1128a')
        paths.update(pilot_sources(case))
        paths.update(timing.TASK.glob(f'target_{name}_operand_pilot2_op1128a.cold2_rank*.json'))
        paths.add(timing.TASK / f'target_{name}_operand_pilot2_op1128a_cold2_bounds.json')
        files = case.evidence(timing.TASK)
        paths.update(files[k] for k in ('native_business', 'native_submission', 'native_verified',
                                         'qualification', 'qualification_submission'))
    for path in paths:
        dest = root / path.relative_to(timing.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    return root


@pytest.fixture
def relocated(copied_checkout, monkeypatch):
    # Import the actual checkout, including __file__-relative command generators and source walk.
    import importlib
    from unittest.mock import patch
    harness = copied_checkout / H.relative_to(timing.ROOT)
    monkeypatch.syspath_prepend(str(harness))
    with patch.dict(sys.modules):
        for path in harness.glob('*.py'):
            sys.modules.pop(path.stem, None)
        local = importlib.import_module('target_dense_timing_matrix')
        assert local.ROOT == copied_checkout
        yield local


@pytest.mark.parametrize('name', PROJECTIONS)
def test_relocated_signed_projection_without_access_to_producer(relocated, monkeypatch, name):
    from operand_pilot_evidence import projection_digest
    entry = relocated.registered_policy('allocation-v1')[1][name]
    records = relocated.registry.resolve_allocation_bounds(entry)
    owner = records['rank0/strict']['source']['owners']['strict']['path']
    producer = Path(owner).parents[2]
    def forbid_original(operation):
        def guarded(path, *args, **kwargs):
            assert not path.is_relative_to(producer), f'historical path accessed: {path}'
            return operation(path, *args, **kwargs)
        return guarded
    for op in ('open', 'stat'):
        monkeypatch.setattr(Path, op, forbid_original(getattr(Path, op)))
    units = relocated.unit_contract(relocated.get_case(name))
    count, digest = PROJECTIONS[name]
    assert len(units) == count and max(u['minutes'] for u in units.values()) <= 105
    assert projection_digest({k: u['elapsed_bound'] for k, u in units.items()}).hex() == digest


def test_relocated_warm_contract_rejects_changed_local_files(relocated):
    case = relocated.get_case(pilot.CASES[1])
    relocated.unit_contract(case)  # Warm the canonical projection while the original tree remains visible.
    files = case.operand_window(2, recording_marker='op1128a').evidence(relocated.TASK)
    stem = f'{case.prefix}_operand_pilot2_op1128a.cold2_rank0_strict'
    paths = [relocated.TASK / f'{stem}_{kind}.json' for kind in ('submission', 'plan', 'measurement')]
    paths += [files[key] for key in ('native_submission', 'native_business', 'native_verified',
                                     'qualification_submission', 'qualification', 'configuration')]
    for path in paths:
        raw = path.read_bytes()
        try:
            path.write_bytes(raw + b' ')
            with pytest.raises(ValueError):
                relocated.unit_contract(case)
        finally:
            path.write_bytes(raw)


@pytest.mark.parametrize('fault', ['source_symlink', 'function_import', 'import_to_producer', 'import_dangling'])
def test_warm_contract_rechecks_active_worker_sources(relocated, monkeypatch, fault):
    import operand_pilot_evidence as evidence
    case = relocated.get_case(pilot.CASES[0])
    assert len(relocated.unit_contract(case)) == 16 and evidence._projections
    if fault == 'source_symlink':
        rel = Path('megatron/profiler/core020_process_groups.py')
        error = 'Source escapes local checkout'
    else:
        rel = H.relative_to(timing.ROOT) / 'run_operand_pilot_modes.py'
        error = 'Incomplete or changed cold worker source freeze'
    path = relocated.ROOT / rel
    raw = path.read_bytes()
    try:
        if fault == 'source_symlink':
            path.unlink()
            path.symlink_to(timing.ROOT / rel)
        elif fault.startswith('import_'):
            path.write_bytes(raw + b'\ndef extra_dependency():\n    import report_late_peer\n')
            extra = path.with_name('report_late_peer.py')
            original = extra.read_bytes()
            extra.unlink()
            producer = H / extra.name if fault == 'import_to_producer' else H / 'missing-report.py'
            extra.symlink_to(producer)
            opened = Path.open
            def guard(p, *args, **kwargs):
                assert not p.resolve().is_relative_to(timing.ROOT), f'opened producer: {p}'
                return opened(p, *args, **kwargs)
            monkeypatch.setattr(Path, 'open', guard)
            error = 'Local source is a symlink: .*report_late_peer'
        else:
            path.write_bytes(raw + b'\ndef extra_dependency():\n    import analyze_dense_cmd_rank\n')
        with pytest.raises(ValueError, match=error):
            relocated.unit_contract(case)
        evidence._projections.clear()
        with pytest.raises(ValueError, match=error):
            relocated.unit_contract(case)
    finally:
        if fault.startswith('import_'):
            extra.unlink()
            extra.write_bytes(original)
        path.unlink()
        path.write_bytes(raw)


@pytest.mark.parametrize('filename,fault', [('operand_pilot_costs', 'missing'), ('operand_pilot_costs', 'package'),
                                            ('target_dataloader_flags', 'missing')])
def test_required_worker_module(relocated, filename, fault):
    from operand_pilot_evidence import _projections
    from submit_operand_pilot_modes import freeze_inputs
    case = relocated.get_case(pilot.CASES[0])
    window = case.operand_window(2, recording_marker='op1128a')
    relocated.unit_contract(case)
    assert _projections
    module = Path(relocated.__file__).with_name(filename + '.py')
    package = module.with_suffix('')
    if fault == 'missing':
        saved = module.rename(module.with_suffix('.saved'))
        error = 'Missing regular file.*' + filename
    else:
        package.mkdir()
        (package / '__init__.py').touch()
        error = 'Unsupported local package module.*' + filename
    try:
        if fault == 'package':
            with pytest.raises(ValueError, match=error):
                relocated.task_module_sources([module.with_name('target_dense_fake_work.py')], include_operand_pilot=True)
        with pytest.raises(ValueError, match=error):
            freeze_inputs(window, relocated.TASK)
        with pytest.raises(ValueError, match=error):
            relocated.unit_contract(case)
        _projections.clear()
        with pytest.raises(ValueError, match=error):
            relocated.unit_contract(case)
    finally:
        if fault == 'missing':
            saved.rename(module)
        else:
            (package / '__init__.py').unlink()
            package.rmdir()


@pytest.mark.parametrize('name', pilot.CASES)
def test_flat_worker_shadow(relocated, name, tmp_path, monkeypatch, capsys):
    import py_compile
    import runpy
    import submit_operand_pilot_modes as submit
    from operand_pilot_protocol import pilot_case

    # Make the fresh fixture record the same checkout paths as the worker under test.
    helper = relocated.ROOT / Path(__file__).relative_to(timing.ROOT)
    helper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, helper)
    fresh = pilot_case(name, 'test-recording')
    runpy.run_path(str(helper))['recording'](fresh, tmp_path)
    harness = Path(relocated.__file__).parent
    flags = harness / 'target_dataloader_flags.py'
    entry = harness / 'target_dense_fake_work.py'
    package = flags.with_suffix('')
    def preview(case, task):
        monkeypatch.setattr(sys, 'argv', ['submit', '--plan-only', '--case', name, '--marker', 'flat-source',
                                          '--recording-marker', case.recording_marker, '--task-directory', str(task)])
        return submit.main()
    windows = [(fresh, tmp_path), (pilot_case(name, 'op1128a'), relocated.TASK)]
    for artifact in (package / '__init__.pyc', package / '__init__.py', flags.with_suffix('.pyc'), flags.with_suffix('.so')):
        artifact.parent.mkdir(exist_ok=True)
        if artifact.suffix == '.pyc':
            source = tmp_path / 'shadow.py'
            source.write_text('shadow = True\n')
            py_compile.compile(str(source), cfile=str(artifact), doraise=True)
        else:
            artifact.touch()
        error = ('Unsupported local package module' if artifact.parent == package else 'Unsupported competing module artifact')
        try:
            with pytest.raises(ValueError, match=error + '.*target_dataloader_flags'):
                relocated.task_module_sources([entry], include_operand_pilot=True)
            for case, task in windows:
                with pytest.raises(ValueError, match=error + '.*target_dataloader_flags'):
                    submit.pilot_sources(case)
                with pytest.raises(ValueError, match=error + '.*target_dataloader_flags'):
                    preview(case, task)
                assert not capsys.readouterr().out
        finally:
            artifact.unlink()
            if artifact.parent == package:
                package.rmdir()
    for case, task in windows:
        assert preview(case, task) is None
        result = json.loads(capsys.readouterr().out)
        assert result['preview'] and len(result['workers']) == 5 * case.world
        assert all(str(flags) in worker['source_sha256'] for worker in result['workers'])


def test_unmarked_qualification_without_pilot_evidence(relocated, tmp_path, monkeypatch):
    import submit_operand_pilot_modes as submit
    import submit_target_dense_overlap_qualification as qualify

    base = get_case('dense_overlap')
    case = relocated.get_case(base.name)
    case.configuration.parent.mkdir(exist_ok=True)
    shutil.copy2(base.configuration, case.configuration)
    # Use the tracked unmarked release with fixture source pins in this private checkout.
    original = base.evidence(timing.TASK)
    files = case.evidence(tmp_path)
    for key in ('native_business', 'native_verified'):
        shutil.copy2(original[key], files[key])
    for key in ('native_submission', 'cpu_qualification'):
        doc = json.loads(original[key].read_bytes())
        doc['source_sha256'] = {str(case.configuration): relocated.sha256(case.configuration)}
        relocated.write_json(files[key], doc)
    check = relocated.verify_traversable
    monkeypatch.setattr(relocated, 'verify_traversable', lambda p: None if Path(p).is_relative_to(tmp_path.parent) else check(p))
    module = Path(qualify.__file__).with_name('operand_pilot_evidence.py')
    saved = module.rename(module.with_suffix('.saved'))
    try:
        assert module not in relocated.task_module_sources([Path(qualify.__file__)], include_operand_pilot=False)
        plan = qualify.prepare_plan(case.name, tmp_path)
        assert plan['gpu'] == 0 and str(module) not in plan['source_sha256']
        with pytest.raises(ValueError, match='Missing regular file.*operand_pilot_evidence'):
            relocated.task_module_sources([Path(qualify.__file__)], include_operand_pilot=True)
        with pytest.raises(ValueError, match='Missing regular file.*operand_pilot_evidence'):
            submit.freeze_inputs(relocated.get_case(pilot.CASES[0]).operand_window(2, recording_marker='op1128a'))
    finally:
        saved.rename(module)


def test_task_module_sources_requires_absolute_local_imports(tmp_path, monkeypatch):
    entry = tmp_path / 'entry.py'
    monkeypatch.setattr(timing, 'ROOT', tmp_path)
    monkeypatch.setattr(timing, '__file__', str(tmp_path / 'target_dense_timing_matrix.py'))
    entry.write_text('import json, torch.distributed, first\n')
    first = tmp_path / 'first.py'
    first.write_text('from tests.integration.megatron_fidelity import second as dep\n')
    second = tmp_path / 'second.py'
    second.write_text('import tests.integration.megatron_fidelity.third\n')
    third = tmp_path / 'third.py'
    third.write_text('from megatron_fidelity.fourth import value\n')
    fourth = tmp_path / 'fourth.py'
    fourth.write_text('from unknown_worker_helper import value\n')
    with pytest.raises(ValueError, match='Missing regular file.*unknown_worker_helper'):
        timing.task_module_sources([entry])
    fourth.write_text('value = 1\n')
    assert timing.task_module_sources([entry]) == {entry, first, second, third, fourth}
    first.unlink()
    with pytest.raises(ValueError, match='Missing regular file.*first'):
        timing.task_module_sources([entry])


def test_relative_import_refuses_package(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, 'ROOT', tmp_path)
    entry = tmp_path / '__init__.py'
    entry.write_text('from . import measurement\n')
    package = tmp_path / 'measurement'
    package.mkdir()
    (package / '__init__.py').touch()
    with pytest.raises(ValueError, match='Unsupported local package module.*measurement'):
        timing.task_module_sources([entry])
    entry.write_text('from .measurement.unit import read\n')
    (package / 'unit.py').touch()
    with pytest.raises(ValueError, match='Unsupported local package module.*measurement'):
        timing.task_module_sources([entry])
    (package / '__init__.py').unlink()
    entry.write_text('from . import measurement\n')
    with pytest.raises(ValueError, match='Missing relative module file.*measurement'):
        timing.task_module_sources([entry])


def test_task_module_sources_follows_relative_imports(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    pkg = root / 'pkg'
    sub = pkg / 'sub'
    sub.mkdir(parents=True)
    monkeypatch.setattr(timing, 'ROOT', root)
    entry, peer, other, parent = sub/'entry.py', sub/'peer.py', sub/'other.py', pkg/'parent.py'
    entry.write_text('from . import peer as p, other\n')
    peer.write_text('from .. import parent\n')
    other.touch(); parent.touch()
    assert timing.task_module_sources([entry]) == {entry, peer, other, parent}
    # An existing entry is an import candidate even when it isn't a readable .py file.
    parent.unlink(); parent.mkdir()
    with pytest.raises(ValueError, match='not a regular file'):
        timing.task_module_sources([entry])
    outside = tmp_path / 'external.py'
    outside.touch()
    with pytest.raises(ValueError, match='escapes local checkout'):
        timing.task_module_sources([outside])
    with pytest.raises(ValueError, match='Missing regular file'):
        timing.task_module_sources([sub/'missing.py'])
    entry.write_text('from .... import outside\n')
    with pytest.raises(ValueError, match='Relative import escapes local checkout'):
        timing.task_module_sources([entry])


@pytest.mark.parametrize('name', ['megatron_trace.py', 'analyze_nsys_cmd_kernel_breakdown.py'])
def test_task_module_sources_checks_path_loaded_modules(tmp_path, monkeypatch, name):
    monkeypatch.setattr(timing, 'ROOT', tmp_path)
    entry = tmp_path / 'target_dense_timing_matrix.py'
    monkeypatch.setattr(timing, '__file__', str(entry))
    if name == 'megatron_trace.py':
        target = tmp_path / name
        monkeypatch.setattr(timing, 'TRACE_PARSER', target)
    else:
        entry = tmp_path / 'analyze_nsys_launches.py'
        target = tmp_path / 'tests/performance' / name
        target.parent.mkdir(parents=True)
    entry.touch()
    target.symlink_to('missing.py')
    with pytest.raises(ValueError, match='Local source is a symlink'):
        timing.task_module_sources([entry])


@pytest.mark.parametrize('name', ['core020_capture.py', 'core020_process_groups.py', 'core020_new.py', 'cmd.py',
                                  'report_attention_landmarks.py', 'target_dataloader_flags.py', 'configuration.json'])
def test_pilot_sources_validates_explicit_inventory(tmp_path, monkeypatch, name):
    from types import SimpleNamespace
    import submit_operand_pilot_modes as submit
    root = tmp_path / 'checkout'
    profiler = root / 'megatron/profiler'
    profiler.mkdir(parents=True)
    monkeypatch.setattr(timing, 'ROOT', root)
    monkeypatch.setattr(submit, '__file__', str(root/'submit_operand_pilot_modes.py'))
    for filename in ('submit_operand_pilot_modes.py', 'run_operand_pilot_modes.py', 'target_dense_fake_work.py',
                     'report_attention_landmarks.py', 'configuration.json', 'operand_pilot_protocol.py',
                     'operand_pilot_evidence.py', 'operand_pilot_costs.py', 'operand_pilot_bounds.py', 'replay_costs.py',
                     'target_dataloader_flags.py'):
        (root/filename).touch()
    for filename in ('core020_capture.py', 'core020_process_groups.py', 'core020_new.py', 'cmd.py'):
        (profiler/filename).touch()
    case = SimpleNamespace(configuration=root/'configuration.json')
    path = (profiler if (profiler/name).exists() else root) / name
    assert path in submit.pilot_sources(case)
    path.unlink()
    outside = tmp_path / 'outside'
    path.symlink_to(outside)
    for visible in (False, True):
        if visible:
            outside.touch()
        with pytest.raises(ValueError, match='Local source is a symlink'):
            submit.pilot_sources(case)
    case.configuration = outside
    path.unlink(); path.touch()
    with pytest.raises(ValueError, match='escapes local checkout'):
        submit.pilot_sources(case)


@pytest.mark.parametrize('fault', ['producer_symlink', 'invalid_json'])
def test_recording_rejects_configuration_before_parsing(relocated, monkeypatch, fault):
    import builtins
    import io
    from report_fit_screen_inputs import check_pilot_operands
    case = relocated.get_case(pilot.CASES[0])
    path = case.configuration
    producer = timing.ROOT / path.relative_to(relocated.ROOT)
    original = path.read_bytes()
    producer_opens = []

    def count_open(op):
        def opened(file, *args, **kwargs):
            if not isinstance(file, int) and Path(file).resolve() == producer:
                producer_opens.append(file)
            return op(file, *args, **kwargs)
        return opened

    monkeypatch.setattr(builtins, 'open', count_open(builtins.open))
    monkeypatch.setattr(io, 'open', count_open(io.open))
    try:
        if fault == 'producer_symlink':
            path.unlink()
            path.symlink_to(producer)
            error = 'Source escapes local checkout'
        else:
            path.write_bytes(b'{invalid')
            error = 'frozen two-step configuration mismatch'
        with pytest.raises(ValueError, match=error):
            check_pilot_operands(case.name, relocated.TASK, recording_marker='op1128a')
        with pytest.raises(ValueError, match=error):
            relocated.unit_contract(case)
        assert not producer_opens
    finally:
        path.unlink()
        path.write_bytes(original)


def test_relocated_live_sources_hash_the_active_checkout(tmp_path, relocated, monkeypatch):
    import operand_pilot_bounds as local_pilot
    # Produce a small, current-source freeze. The real op1128a worker pins an older harness.
    producer = tmp_path / 'producer'
    shutil.copytree(relocated.ROOT, producer, ignore=shutil.ignore_patterns('task_memory', '__pycache__'))
    helper = producer / Path(__file__).resolve().relative_to(timing.ROOT)
    helper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, helper)
    task = producer / 'live-recording'
    task.mkdir()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (
        relocated.TARGET, producer, producer / H.relative_to(timing.ROOT), Path(pytest.__file__).resolve().parents[1]))))
    subprocess.run([sys.executable, '-B', '-c',
                    "import runpy, sys; from pathlib import Path; h = runpy.run_path(sys.argv[1]); "
                    "h['mode_receipts'](h['measurement_case'](sys.argv[2]), Path(sys.argv[3]))",
                    str(helper), pilot.CASES[0], str(task)], cwd=producer, env=env, check=True)
    local_task = relocated.ROOT / task.name
    shutil.copytree(task, local_task)
    case = local_pilot.pilot_case(pilot.CASES[0], 'test-recording')
    owner = case.evidence(task)['qualification_submission']
    monkeypatch.setitem(relocated.registry.REGISTERED_OPERAND_RECORDING_OWNERS,
                        (case.name, case.recording_marker), relocated.sha256(owner))
    owners = sorted(local_task.glob('rank*_submission.json'))
    assert len(local_pilot.analyze(case, owners, local_task)['allocation_v1']) == 16
    source = relocated.ROOT / 'megatron/profiler/cmd.py'
    raw = source.read_bytes()
    try:
        source.write_bytes(raw + b'\n')
        assert (producer / source.relative_to(relocated.ROOT)).read_bytes() == raw
        with pytest.raises(ValueError, match='changed cold worker source freeze'):
            local_pilot.analyze(case, owners, local_task)
    finally:
        source.write_bytes(raw)


@pytest.fixture
def edit_local_json(relocated):
    originals = {}
    def write(path, value):
        assert path.is_relative_to(relocated.ROOT)
        originals.setdefault(path, path.read_bytes())
        path.write_text(json.dumps(value))
    yield write
    for path, raw in originals.items():
        path.write_bytes(raw)


@pytest.mark.parametrize('fault', ['recorder_command', 'configuration', 'context_manifest'])
def test_relocated_recording_identity(relocated, edit_local_json, fault):
    import operand_pilot_bounds as local_pilot
    case = local_pilot.pilot_case(pilot.CASES[1], 'op1128a')
    files = case.evidence(relocated.TASK)
    recorder, native, verified, qualified, cpu = (json.loads(files[k].read_bytes()) for k in
        ('native_submission', 'native_business', 'native_verified', 'qualification', 'qualification_submission'))
    if fault == 'context_manifest':
        qualified['context_manifest']['sources'] = {}
        error = 'wrong wire manifest identity or sources'
    else:
        if fault == 'recorder_command':
            for doc in (native, recorder):
                doc['commands'][0]['command'][7] = '/foreign/capture_target_native.py'
        else:
            sources = recorder['source_sha256']
            original, = [path for path in sources if Path(path).name == case.configuration.name]
            sources['/foreign/' + case.configuration.name] = sources.pop(original)
        # Reseal the outer chain so the validator has to check the historical command/config key.
        edit_local_json(files['native_submission'], recorder)
        edit_local_json(files['native_business'], native)
        digest = relocated.sha256(files['native_business'])
        qualified['native_business_sha256'] = qualified['context_manifest']['native_business_sha256'] = digest
        verified['business_sha256'] = digest
        edit_local_json(files['native_verified'], verified)
        for key in ('native_business', 'native_submission', 'native_verified'):
            cpu['source_sha256'][cpu[key]] = relocated.sha256(files[key])
        error = 'Recording command' if fault == 'recorder_command' else 'frozen two-step configuration mismatch'
    edit_local_json(files['qualification'], qualified)
    cpu['qualification_sha256'] = relocated.sha256(files['qualification'])
    edit_local_json(files['qualification_submission'], cpu)
    with pytest.raises(ValueError, match=error):
        local_pilot.inputs(case, relocated.TASK)


@pytest.mark.parametrize('name', PROJECTIONS)
@pytest.mark.parametrize('manifest', ['native_submission', 'qualification_submission'])
@pytest.mark.parametrize('fault', ['foreign_capture', 'renamed_capture', 'extra_external', *HISTORICAL_PROVENANCE, 'bad_hex'],
                         ids=lambda value: Path(value).name)
def test_recording_source_manifests(relocated, edit_local_json, name, manifest, fault):
    from operand_pilot_bounds import inputs, pilot_case
    from submit_operand_pilot_modes import freeze_inputs
    case = pilot_case(name, 'op1128a')
    files = case.evidence(relocated.TASK)
    submission = json.loads(files[manifest].read_bytes())
    pins = submission['source_sha256']
    capture, = (p for p in pins if Path(p).name == 'capture_target_native.py')
    error = 'Unmapped frozen source'
    if fault == 'foreign_capture':
        pins['/foreign/capture_target_native.py'] = pins.pop(capture)
    elif fault == 'renamed_capture':
        pins[str(Path(capture).with_name('other_capture.py'))] = pins.pop(capture)
        error = 'source freeze'
    elif fault == 'extra_external':
        pins['/foreign/extra.py'] = '0' * 64
    elif fault in HISTORICAL_PROVENANCE:
        pins[fault] = '0' * 64
        error = 'Changed historical provenance digest'
    else:
        pins[capture] = 'A' * 64
        error = 'Invalid frozen source digest'
    edit_local_json(files[manifest], submission)
    if manifest == 'native_submission':
        cpu = json.loads(files['qualification_submission'].read_bytes())
        cpu['source_sha256'][cpu['native_submission']] = relocated.sha256(files[manifest])
        edit_local_json(files['qualification_submission'], cpu)
    for verify in (inputs, freeze_inputs):
        with pytest.raises(ValueError, match=error):
            verify(case, relocated.TASK)


@pytest.mark.parametrize('name', PROJECTIONS)
@pytest.mark.parametrize('fault', ['qualifier', 'target_digest', 'missing_runtime', 'uid', 'newline'])
def test_qualification_owner_and_pins(tmp_path, name, fault):
    from submit_operand_pilot_modes import freeze_inputs
    case = pilot.pilot_case(name, 'op1128a')
    files = case.evidence(timing.TASK)
    for key in ('native_submission', 'native_business', 'native_verified', 'qualification', 'qualification_submission'):
        shutil.copy2(files[key], tmp_path)
    owner = case.evidence(tmp_path)['qualification_submission']
    data = json.loads(owner.read_bytes())
    pins = data['source_sha256']
    error = 'qualification_submission SHA-256 differs from registered owner'
    if fault == 'qualifier':
        checkout = pilot.CheckoutBinding.for_task(Path(data['native_submission']).parent, tmp_path)
        del pins[checkout.recorded_source(H / 'qualify_target_dense_operands.py')]
        error = 'Missing qualification program.*qualify_target_dense_operands.py'
    elif fault == 'target_digest':
        pins[str(timing.TARGET / 'pretrain_gpt.py')] = '0' * 64
        error = 'Qualification target/runtime pins differ'
    elif fault == 'missing_runtime':
        for p in pilot.shared_pins(pins):
            del pins[p]
        error = 'Qualification target/runtime pins differ'
    elif fault == 'uid':
        data['source_release_evidence']['uid'] += '-forged'
    owner.write_bytes(owner.read_bytes() + b'\n' if fault == 'newline' else json.dumps(data).encode())
    for verify in (pilot.inputs, freeze_inputs):
        with pytest.raises(ValueError, match=error):
            verify(case, tmp_path)


def preview_slot(case, directory, *, harness=H, cwd=None, env=None):
    return subprocess.run([sys.executable, '-B', str(harness / 'submit_operand_pilot_modes.py'), '--plan-only',
                           '--case', case.name, '--marker', 'preview', '--recording-marker', case.recording_marker,
                           '--task-directory', str(directory), '--ranks', '0', '--modes', 'strict'],
                          cwd=cwd, env=env, capture_output=True, text=True)


@pytest.mark.parametrize('fault', ['digest', 'link', 'recipe', 'unknown_runtime', 'missing'])
def test_fresh_runtime_provenance(tmp_path, fault):
    from submit_operand_pilot_modes import freeze_inputs
    case = measurement_case(pilot.CASES[0])
    recording(case, tmp_path)
    path = case.evidence(tmp_path)['qualification_submission']
    owner = json.loads(path.read_bytes())
    pins = owner['source_sha256']
    library = str(CUDA_COMPAT_LIBRARY)
    if fault == 'digest':
        pins[library] = '0' * 64
    elif fault == 'missing':
        del pins[library]
    else:
        extra = {'link': CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1'),
                 'recipe': timing.ORIGINAL / 'target_dense_operand_submission_1115fk.json',
                 'unknown_runtime': Path('/data/ycfeng/envs/other/libcuda.so')}[fault]
        pins[str(extra)] = pins[library]
    timing.write_json(path, owner)
    error = 'Qualification target/runtime pins differ' if fault in ('digest', 'missing') else 'Unmapped frozen source'
    for verify in (pilot.inputs, freeze_inputs):
        with pytest.raises(ValueError, match=error):
            verify(case, tmp_path)
    result = preview_slot(case, tmp_path)
    assert result.returncode == 1 and error in json.loads(result.stdout)['error']


def replace_loader_alias(monkeypatch, tmp_path, fault):
    """Use a private loader name; leave the versioned file and its digest intact."""
    alias = CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1')
    local = tmp_path / alias.name
    if fault == 'redirected':
        other = tmp_path / 'other.so'
        other.touch()
        local.symlink_to(other)
    resolve = Path.resolve
    monkeypatch.setattr(Path, 'resolve', lambda path, *a, **kw: resolve(local if path == alias else path, *a, **kw))


def guard_sealed_cuda(monkeypatch, tmp_path, fault):
    import builtins
    import io

    replace_loader_alias(monkeypatch, tmp_path, fault)
    if fault == 'missing':
        stat = Path.stat
        monkeypatch.setattr(Path, 'stat', lambda path, *a, **kw:
                            stat(tmp_path / path.name if path == CUDA_COMPAT_LIBRARY else path, *a, **kw))
    def guard(open_file):
        def checked(path, *args, **kwargs):
            assert 'libcuda.so' not in str(path), f'sealed read opened CUDA: {path}'
            return open_file(path, *args, **kwargs)
        return checked
    for module in (builtins, io, os):
        monkeypatch.setattr(module, 'open', guard(module.open))


@pytest.mark.parametrize('name', pilot.CASES)
def test_op1128a_fresh_producer_freeze(name, tmp_path, monkeypatch):
    import submit_operand_pilot_modes as submit

    case = pilot.pilot_case(name, 'op1128a')
    checkout, (_, _, hashes, _), native_pins = pilot._recording_inputs(case, timing.TASK)
    if checkout.local_root != checkout.recorded_root or checkout.local_task != checkout.recorded_task:
        with pytest.raises(ValueError, match='--execute requires the recorded producer checkout'):
            submit.freeze_inputs(case, require_producer=True)
        return
    frozen = submit.freeze_inputs(case, require_producer=True)
    plan = submit.prepare(case, submit.design(case, 'fresh-batch', 0, 'strict'), frozen)
    alias = str(CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1'))
    assert plan['inputs_sha256'] == hashes and alias not in plan['source_sha256']
    assert plan['source_sha256'][str(CUDA_COMPAT_LIBRARY)] == native_pins[alias] == HISTORICAL_PROVENANCE[alias]
    guard_sealed_cuda(monkeypatch, tmp_path, 'missing')
    pilot.verify_worker_sources(case, plan['source_sha256'], hashes, checkout, worker_marker=plan['marker'],
                                sealed_only=True)


@pytest.mark.parametrize('name', pilot.CASES)
@pytest.mark.parametrize('fault, error', [
    (None, None), ('missing', 'Missing worker CUDA compatibility pin'),
    ('changed', 'Incomplete or changed cold worker source freeze'), ('alias', 'Unmapped frozen source'),
    ('spoof_cold2', 'Missing worker CUDA compatibility pin'),
])
def test_op1128a_fresh_worker_registration(name, fault, error, tmp_path, monkeypatch):
    import operand_pilot_evidence as evidence
    from submit_operand_pilot_modes import freeze_inputs

    case = pilot.pilot_case(name, 'op1128a')
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    monkeypatch.setattr(evidence, '_projections', {})
    native, hashes = recording(case, tmp_path, register=False)
    monkeypatch.setitem(timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS,
                        (name, case.recording_marker), hashes['qualification_submission'])
    prior, frozen_hashes, sources = freeze_inputs(case, tmp_path, require_producer=True)
    pin, alias = str(CUDA_COMPAT_LIBRARY), str(CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1'))
    assert hashes == frozen_hashes and pin not in prior['source_sha256'] and alias not in sources
    assert sources[pin] == prior['source_sha256'][alias] == HISTORICAL_PROVENANCE[alias]
    if fault in ('missing', 'spoof_cold2'):
        del sources[pin]
    elif fault == 'changed':
        sources[pin] = '0' * 64
    elif fault == 'alias':
        sources[alias] = sources.pop(pin)
    marker = 'cold2' if fault == 'spoof_cold2' else 'cold3'
    owners = write_mode_receipts(case, tmp_path, native, hashes, sources, marker)
    if fault:
        with pytest.raises(ValueError, match=error):
            pilot.analyze(case, owners)
    with monkeypatch.context() as mp:
        if fault:
            # Build a candidate with matching receipt hashes and a warm cache, as though a
            # previous analyzer had accepted the bad freeze. Registration must check it again.
            mp.setattr(pilot, 'verify_worker_sources', lambda *a, **kw: None)
        report = pilot.analyze(case, owners)
    units = report['allocation_v1']
    assert not report['blockers'] and len(units) == case.world * 4 and len(owners) == case.world * 5
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], name, units)

    for cache, loader in [('warm', 'missing'), ('cold', 'redirected')]:
        if cache == 'cold':
            evidence._projections.clear()
        assert bool(evidence._projections) == (cache == 'warm')
        with monkeypatch.context() as mp:
            guard_sealed_cuda(mp, tmp_path, loader)
            if fault:
                with pytest.raises(ValueError, match=error):
                    timing.unit_contract(get_case(name))
            else:
                assert timing.unit_contract(get_case(name)).keys() == units.keys()
                assert list(evidence._projections.values()) == [evidence.projection_digest(units)]


@pytest.mark.parametrize('name', pilot.CASES)
@pytest.mark.parametrize('replacement', ['cold3', 'same-units'])
def test_historical_cold2_cli_after_policy_replacement(name, replacement, tmp_path, monkeypatch, capsysbinary):
    import operand_pilot_evidence as evidence
    from submit_operand_pilot_modes import freeze_inputs

    case = pilot.pilot_case(name, 'op1128a')
    expected = (timing.TASK / f'{case.prefix}_operand_pilot2_op1128a_cold2_bounds.json').read_bytes()
    owners = sorted(timing.TASK.glob(f'{case.prefix}_operand_pilot2_op1128a.cold2_rank*_submission.json'))
    registry = timing.registered_policy('allocation-v1')[1]
    monkeypatch.setattr(evidence, '_projections', {})
    # Restore the archived input directory and qualification owner after admitting the replacement.
    with monkeypatch.context() as fresh:
        if replacement == 'cold3':
            fresh.setattr(timing, 'TASK', tmp_path)
            native, hashes = recording(case, tmp_path, register=False)
            fresh.setitem(timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS,
                          (name, case.recording_marker), hashes['qualification_submission'])
            _, _, sources = freeze_inputs(case, tmp_path, require_producer=True)
            batch = write_mode_receipts(case, tmp_path, native, hashes, sources, 'cold3')
            report = pilot.analyze(case, batch)
            assert not report['blockers']
            units = report['allocation_v1']
        else:
            units = json.loads(expected)['allocation_v1']
        monkeypatch.setitem(registry, name, units)
        guard_sealed_cuda(monkeypatch, tmp_path, 'missing')
        assert not CUDA_COMPAT_LIBRARY.exists()
        evidence._projections.clear()
        cold = timing.unit_contract(get_case(name))
        assert cold.keys() == units.keys() and evidence._projections
        assert timing.unit_contract(get_case(name)) == cold

    monkeypatch.setattr(sys, 'argv', ['bounds', '--case', name, '--recording-marker', 'op1128a', *map(str, owners)])
    assert registry[name] is units
    assert pilot.main() == 0
    assert capsysbinary.readouterr().out == expected

    # Change only a report field, so every archived receipt and the active policy are still valid.
    store_report = pilot.store_report
    monkeypatch.setattr(pilot, 'store_report', lambda *args: store_report(*args) | {'basis': 'tampered'})
    with pytest.raises(ValueError, match='Reconstructed cold2 report differs from its registered SHA-256'):
        pilot.main()
    assert capsysbinary.readouterr().out == b''
    assert registry[name] is units


def run_historical_cold2_cli(case, encoding, *, tamper=False, stdout=subprocess.PIPE, file_limit=None):
    cli = Path(pilot.__file__)
    owners = sorted(timing.TASK.glob(f'{case.prefix}_operand_pilot2_op1128a.cold2_rank*_submission.json'))
    entrypoint = [str(cli)]
    if tamper:
        entrypoint = ['-c', "import operand_pilot_bounds as pilot\n"
                      "original = pilot.store_report\n"
                      "pilot.store_report = lambda *args: original(*args) | {'basis': 'tampered'}\n"
                      "raise SystemExit(pilot.main())"]
    set_limit = None
    if file_limit is not None:
        import resource

        def set_limit():
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))

        entrypoint.insert(0, '-u')
    pythonpath = os.pathsep.join(filter(None, (str(cli.parent), os.environ.get('PYTHONPATH'))))
    return subprocess.run([sys.executable, '-B', *entrypoint, '--case', case.name, '--recording-marker',
                           case.recording_marker, *map(str, owners)], stdout=stdout, stderr=subprocess.PIPE,
                          preexec_fn=set_limit,
                          env=dict(os.environ, PYTHONPATH=pythonpath, PYTHONIOENCODING=encoding))


@pytest.mark.parametrize('name', pilot.CASES)
@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
def test_historical_cold2_cli_subprocess_stdout_encoding(name, encoding):
    case = pilot.pilot_case(name, 'op1128a')
    expected = (timing.TASK / f'{case.prefix}_operand_pilot2_op1128a_cold2_bounds.json').read_bytes()
    result = run_historical_cold2_cli(case, encoding)
    assert result.returncode == 0, result.stderr
    assert result.stderr == b''
    assert not result.stdout.startswith(b'\xef\xbb\xbf')
    assert len(result.stdout) == len(expected)
    assert result.stdout == expected
    expected_sha256 = pilot.historical_cold2_report_sha256(name, case.recording_marker)
    assert hashlib.sha256(result.stdout).hexdigest() == expected_sha256


@pytest.mark.parametrize('name', pilot.CASES)
@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
@pytest.mark.parametrize('truncated', [True, False], ids=['truncated', 'complete'])
def test_historical_cold2_cli_subprocess_unbuffered_file(name, encoding, truncated, tmp_path):
    case = pilot.pilot_case(name, 'op1128a')
    expected = (timing.TASK / f'{case.prefix}_operand_pilot2_op1128a_cold2_bounds.json').read_bytes()
    limit = 65536 if truncated else len(expected)
    output = tmp_path / 'stdout.json'
    with output.open('wb') as stdout:
        result = run_historical_cold2_cli(case, encoding, stdout=stdout, file_limit=limit)
    data = output.read_bytes()
    assert data == expected[:limit]
    if truncated:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
        assert result.stderr == b''
        assert not data.startswith(b'\xef\xbb\xbf')
        assert hashlib.sha256(data).hexdigest() == pilot.historical_cold2_report_sha256(name, case.recording_marker)


@pytest.mark.parametrize('name', pilot.CASES)
def test_historical_cold2_cli_subprocess_refuses_tampered_report(name):
    result = run_historical_cold2_cli(pilot.pilot_case(name, 'op1128a'), 'utf-8-sig', tamper=True)
    assert result.returncode != 0
    assert b'Reconstructed cold2 report differs from its registered SHA-256' in result.stderr
    assert result.stdout == b''


@pytest.mark.parametrize('name', pilot.CASES)
def test_relocated_submit_requires_recording_producer(relocated, name, monkeypatch, capsys):
    import submit_operand_pilot_modes as submit

    case = submit.pilot_case(name, 'op1128a')
    files = case.evidence(relocated.TASK)
    producer = Path(json.loads(files['native_submission'].read_bytes())['receipt_path']).parent
    assert producer != relocated.TASK
    owner_sha = submit.REGISTERED_OPERAND_RECORDING_OWNERS[name, case.recording_marker]
    assert relocated.sha256(files['qualification_submission']) == owner_sha
    sent = []
    monkeypatch.setattr(submit, 'submit', sent.append)
    monkeypatch.setattr(submit, 'prepare', lambda *a: pytest.fail('prepared a relocated worker'))
    argv = ['submit', '--case', name, '--recording-marker', case.recording_marker, '--marker', 'relocated',
            '--ranks', '0', '--modes', 'on']

    def task_files():
        return {p: p.stat().st_mtime_ns for p in relocated.TASK.iterdir()}

    before = task_files()
    monkeypatch.setattr(sys, 'argv', [*argv, '--execute'])
    with pytest.raises(ValueError, match='--execute requires the recorded producer checkout'):
        submit.main()
    assert not capsys.readouterr().out and sent == [] and task_files() == before

    for directory in ([], ['--task-directory', str(relocated.TASK)]):
        monkeypatch.setattr(sys, 'argv', [*argv, '--plan-only', *directory])
        assert submit.main() is None
        preview = json.loads(capsys.readouterr().out)
        worker, = preview['workers']
        assert preview['preview'] and preview['registered_recording_owner']
        assert worker['inputs_sha256']['qualification_submission'] == owner_sha
        assert Path(worker['plan_path']).parent == relocated.TASK
        assert sent == [] and task_files() == before


@pytest.mark.parametrize('marker', ['op1128a', 'test-recording'])
@pytest.mark.parametrize('name', pilot.CASES)
def test_live_cold_loader(name, marker, tmp_path, monkeypatch, capsys):
    import submit_operand_pilot_modes as submit
    case = pilot.pilot_case(name, marker)
    if marker != 'op1128a':
        recording(case, tmp_path)
        monkeypatch.setattr(timing, 'TASK', tmp_path)
    sent = []
    monkeypatch.setattr(submit, 'submit', sent.append)
    argv = ['submit', '--case', name, '--recording-marker', marker, '--marker', 'loader-test',
            '--ranks', '0', '--modes', 'strict']
    recorder = json.loads(case.evidence(timing.TASK)['native_submission'].read_bytes())
    digest = timing.sha256(CUDA_COMPAT_LIBRARY)
    for action in ('--plan-only', '--execute'):
        monkeypatch.setattr(sys, 'argv', [*argv, action])
        if action == '--execute' and Path(recorder['receipt_path']).parent != timing.TASK:
            # The archived recording can also be previewed from a copy of this suite.
            with pytest.raises(ValueError, match='--execute requires the recorded producer checkout'):
                submit.main()
            assert not capsys.readouterr().out and not sent
            continue
        assert submit.main() is None
        output = json.loads(capsys.readouterr().out)
        if action == '--plan-only':
            plan, = output['workers']
            assert output['preview'] and not sent
        else:
            plan, = sent
        assert plan['source_sha256'][str(CUDA_COMPAT_LIBRARY)] == digest
        assert str(CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1')) not in plan['source_sha256']
        before = len(sent)
        for fault, error in [('missing', 'Cannot resolve CUDA loader'), ('redirected', 'does not resolve')]:
            with monkeypatch.context() as mp:
                replace_loader_alias(mp, tmp_path, fault)
                with pytest.raises(ValueError, match=error):
                    submit.main()
            assert not capsys.readouterr().out and len(sent) == before
            (tmp_path / 'libcuda.so.1').unlink(missing_ok=True)


@pytest.mark.parametrize('fault', ['intact', 'missing', 'redirected', 'missing_pin'])
def test_marked_worker_loader(tmp_path, monkeypatch, fault):
    import builtins
    import run_operand_pilot_modes as cold
    import run_target_overlap_operands as native
    import run_target_dense_timing_matrix as matrix
    import submit_operand_pilot_modes as submit

    case = measurement_case(pilot.CASES[0])
    recording(case, tmp_path)
    evidence = type(case).evidence
    monkeypatch.setattr(type(case), 'evidence', lambda self, task=tmp_path: evidence(self, task))
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    cold_plan = submit.prepare(case, submit.design(case, 'worker-loader', 0, 'strict'), submit.freeze_inputs(case))
    native_plan = json.loads(case.evidence()['native_submission'].read_bytes())
    native_plan.update(plan_path=str(tmp_path / 'native-plan.json'), receipt_path=str(tmp_path / 'native-owner.json'))
    for plan in (native_plan, cold_plan):
        if fault == 'missing_pin':
            del plan['source_sha256'][str(CUDA_COMPAT_LIBRARY)]
        timing.write_json(plan['plan_path'], plan)
        timing.write_json(plan['receipt_path'], dict(plan, matrix_sha256=timing.sha256(plan['plan_path']), excluded_nodes=[]))
    if fault in ('missing', 'redirected'):
        replace_loader_alias(monkeypatch, tmp_path, fault)
    monkeypatch.setenv('CUDA_DEVICE_MAX_CONNECTIONS', '1')
    monkeypatch.setenv('KUBEBRAIN_NODE_NAME', 'cpu-test')
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    class DeviceBoundary(Exception):
        pass
    real_import = builtins.__import__
    def stop_torch(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'torch' and globals is native.__dict__:
            raise DeviceBoundary('torch')
        return real_import(name, globals, locals, fromlist, level)
    def stop_placement(plan):
        raise DeviceBoundary('placement')
    monkeypatch.setattr(builtins, '__import__', stop_torch)
    monkeypatch.setattr(matrix, 'placement', stop_placement)
    monkeypatch.setattr(sys, 'argv', ['recorder', '--plan', native_plan['plan_path']])
    errors = {'missing': 'Cannot resolve CUDA loader', 'redirected': 'does not resolve',
              'missing_pin': 'Missing worker CUDA compatibility pin'}
    for run, boundary in [(native.main, 'torch'), (lambda: cold.run(Path(cold_plan['plan_path'])), 'placement')]:
        with pytest.raises(DeviceBoundary if fault == 'intact' else ValueError, match=errors.get(fault, boundary)):
            run()


def audit_sealed_loader_readback(tmp_path):
    import io
    from unittest.mock import patch

    opens = []
    def audit(event, args):
        if event == 'open' and 'libcuda.so' in str(args[0]):
            opens.append(args[0])
    sys.addaudithook(audit)
    for fault in ('missing', 'redirected'):
        with pytest.MonkeyPatch.context() as mp:
            replace_loader_alias(mp, tmp_path, fault)
            for name, (count, _) in PROJECTIONS.items():
                case = pilot.pilot_case(name, 'op1128a')
                _, _, hashes, _ = pilot.inputs(case)
                owners = sorted(timing.TASK.glob(f'{case.prefix}_operand_pilot2_op1128a.cold2_rank*_submission.json'))
                owner = json.loads(owners[0].read_bytes())
                checkout = pilot.CheckoutBinding.for_task(Path(owner['receipt_path']).parent, timing.TASK)
                pilot.verify_worker_sources(case, owner['source_sha256'], hashes, checkout, worker_marker=owner['marker'],
                                            sealed_only=True)
                with pytest.raises(ValueError, match='Missing worker CUDA compatibility pin'):
                    pilot.verify_worker_sources(case, owner['source_sha256'], hashes, checkout, worker_marker='cold3',
                                                sealed_only=True)
                assert len(timing.unit_contract(get_case(name))) == count
                argv = ['bounds', '--case', name, '--recording-marker', case.recording_marker, *map(str, reversed(owners))]
                entry = timing.registered_policy('allocation-v1')[1][name]
                raw_buf = io.BytesIO()
                with io.TextIOWrapper(raw_buf, encoding='utf-8-sig') as stdout:
                    with patch.multiple(sys, argv=argv, stdout=stdout):
                        assert pilot.main() == 0
                    stdout.flush()
                    assert hashlib.sha256(raw_buf.getvalue()).hexdigest() == entry.expected_sha256
            assert not opens, opens


def test_sealed_loader_readback(tmp_path):
    # Audit hooks cannot be removed; install this one in a private interpreter.
    subprocess.run([sys.executable, '-B', '-c', 'import runpy, sys; from pathlib import Path; '
                    "runpy.run_path(sys.argv[1])['audit_sealed_loader_readback'](Path(sys.argv[2]))",
                    __file__, str(tmp_path)], check=True)


def test_cuda_loader_must_resolve_to_the_regular_pin(tmp_path, monkeypatch):
    import operand_pilot_evidence as evidence

    target = tmp_path / CUDA_COMPAT_LIBRARY.name
    alias = target.with_name('libcuda.so.1')
    target.touch()
    monkeypatch.setattr(evidence, 'CUDA_COMPAT_LIBRARY', target)
    with pytest.raises(ValueError, match='Cannot resolve CUDA loader'):
        evidence.verify_cuda_compat_loader()
    alias.symlink_to(target.name)
    evidence.verify_cuda_compat_loader()
    other = tmp_path / 'other.so'
    other.touch()
    alias.unlink()
    alias.symlink_to(other.name)
    with pytest.raises(ValueError, match='does not resolve'):
        evidence.verify_cuda_compat_loader()
    target.unlink()
    target.symlink_to(other.name)
    with pytest.raises(ValueError, match='not a regular file'):
        evidence.verify_cuda_compat_loader()


def test_resealed_cuda_digest_requires_owner_and_disk(tmp_path, monkeypatch):
    from submit_operand_pilot_modes import freeze_inputs
    case = measurement_case(pilot.CASES[0])
    recording(case, tmp_path)
    files = case.evidence(tmp_path)
    for key in ('native_submission', 'qualification_submission'):
        path = files[key]
        owner = json.loads(path.read_bytes())
        owner['source_sha256'][str(CUDA_COMPAT_LIBRARY)] = '0' * 64
        if key == 'qualification_submission':
            owner['source_sha256'][str(files['native_submission'])] = timing.sha256(files['native_submission'])
        timing.write_json(path, owner)
    for verify in (pilot.inputs, freeze_inputs):
        with pytest.raises(ValueError, match='SHA-256 differs from registered owner'):
            verify(case, tmp_path)
    # Even a trusted owner cannot authorize a worker with the wrong library on disk.
    monkeypatch.setitem(timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS, (case.name, case.recording_marker),
                        timing.sha256(files['qualification_submission']))
    with pytest.raises(ValueError, match='target/runtime pins'):
        freeze_inputs(case, tmp_path)


def test_malformed_recording_clocks_and_writer_indices(tmp_path):
    case = measurement_case(pilot.CASES[1])
    native, _ = recording(case, tmp_path)
    qualified = json.loads(case.evidence(tmp_path)['qualification'].read_bytes())
    for entry, key, error in [(native['ranks'][0], 'rank', 'store ranks'),
                              (native['ranks'][0]['steps'][0], 'ordinal', 'writer window')]:
        entry[key] = 0.0
        with pytest.raises(ValueError, match=error):
            pilot.store_report(case, native, qualified)
        entry[key] = 0
    cpu = owner(case, 0, 'qualify', 125)
    replica, = cpu['terminal']['replicas']
    status = replica['status']
    container, = status['containerStatuses']
    state = container['state']
    terminated = state['terminated']
    for record, key in [(cpu['terminal'], 'replicas'), (replica, 'status'), (replica, 'name'),
                        (status, 'containerStatuses'), (status, 'nodeName'), (status, 'startTime'),
                        (container, 'imageID'), (container, 'restartCount'), (container, 'state'),
                        (state, 'terminated'), (terminated, 'exitCode'), (terminated, 'startedAt'),
                        (terminated, 'finishedAt')]:
        value = record.pop(key)
        with pytest.raises(ValueError):
            pilot.release_times(case, cpu, 0)
        record[key] = value
    terminated['finishedAt'] = 'invalid'
    with pytest.raises(ValueError, match='Invalid pilot timestamp: finishedAt'):
        pilot.release_times(case, cpu, 0)


@pytest.mark.parametrize('incomplete', [False, True])
def test_unregistered_recording_does_not_preview_or_freeze(tmp_path, incomplete):
    from submit_operand_pilot_modes import freeze_inputs
    case = pilot.pilot_case(pilot.CASES[0], 'op1128x')
    recording(case, tmp_path, register=False)
    error = 'Unregistered operand recording owner'
    if incomplete:
        path = case.evidence(tmp_path)['qualification_submission']
        cpu = json.loads(path.read_bytes())
        del cpu['terminal']['replicas']
        timing.write_json(path, cpu)
        error = 'Missing single pilot replicas entry'
    for verify in (pilot.inputs, freeze_inputs):
        with pytest.raises(ValueError, match=error):
            verify(case, tmp_path)
    result = preview_slot(case, tmp_path)
    refusal = json.loads(result.stdout)
    assert result.returncode == 1 and refusal['registered_recording_owner'] is False
    assert refusal['preview'] is False and refusal['workers'] == [] and error in refusal['error']


def test_report_checks_task_before_selecting_evidence(tmp_path, monkeypatch):
    from report_fit_screen_inputs import check_pilot_operands
    case = pilot.pilot_case(pilot.CASES[0], 'op1128a')
    task = tmp_path / 'task'
    task.mkdir()
    for key in ('native_submission', 'native_business', 'native_verified', 'qualification', 'qualification_submission'):
        shutil.copy2(case.evidence(timing.TASK)[key], task)
    monkeypatch.chdir(task)
    _, hashes = check_pilot_operands(case.name, Path('../task'), recording_marker=case.recording_marker)
    assert hashes['qualification_submission'] == timing.registry.REGISTERED_OPERAND_RECORDING_OWNERS[case.name, case.recording_marker]
    alias = tmp_path / 'alias'
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink in local task directory'):
        check_pilot_operands(case.name, alias/'task', recording_marker=case.recording_marker)
    sibling_link = tmp_path / 'sibling-link'
    sibling_link.symlink_to(task, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink in local task directory'):
        check_pilot_operands(case.name, sibling_link/'..'/'task', recording_marker=case.recording_marker)
    receipt = case.evidence(task)['native_verified']
    sibling = receipt.rename(task/'sibling.json')
    receipt.symlink_to(sibling.name)
    with pytest.raises(ValueError, match='Pilot receipt is a symlink'):
        check_pilot_operands(case.name, task, recording_marker=case.recording_marker)


@pytest.mark.parametrize('name', PROJECTIONS)
@pytest.mark.parametrize('location', ['task_name', 'tests', 'root', 'internal', 'relative', 'absolute'])
def test_preview_uses_only_selected_release_directory(tmp_path, relocated, name, location):
    from operand_pilot_evidence import CheckoutBinding
    root = relocated.ROOT
    harness = Path(relocated.__file__).parent
    case = relocated.get_case(name).operand_window(2, recording_marker='op1128a')
    task = {'task_name': root / relocated.TASK.name, 'tests': root / 'tests', 'root': root,
            'internal': root / tmp_path.name}.get(location, tmp_path / 'loose-inputs')
    task.mkdir(exist_ok=True)
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    directory = Path('../loose-inputs') if location == 'relative' else task
    files = case.evidence(relocated.TASK)
    hashes = {k: timing.sha256(shutil.copy2(files[k], task)) for k in
              ('native_submission', 'native_business', 'native_verified', 'qualification', 'qualification_submission')}
    producer = Path(json.loads(files['native_submission'].read_bytes())['receipt_path']).parent
    binding = CheckoutBinding.for_task(producer, task)
    assert binding.recorded_source(case.configuration) == str(producer.parents[1] / case.configuration.relative_to(root))
    assert binding.recorded_receipt(task / files['qualification'].name) == str(producer / files['qualification'].name)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (relocated.TARGET, harness, root / 'megatron-sim-engine'))))
    def preview(path):
        return preview_slot(case, path, harness=harness, cwd=cwd, env=env)
    result = preview(directory)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    worker, = plan['workers']
    assert plan['preview'] is True and worker['inputs_sha256'] == hashes
    assert plan['registered_recording_owner'] is True and str(task / files['qualification'].name) in worker['child']
    if location in ('internal', 'relative'):
        linked_task = tmp_path / 'linked-task'
        linked_task.symlink_to(task, target_is_directory=True)
        result = preview(linked_task)
        assert result.returncode != 0 and 'Symlink in local task directory' in result.stderr
        local = task / files['native_verified'].name
        local.write_bytes(local.read_bytes() + b' ')
        result = preview(task)
        assert result.returncode != 0 and 'Unbound native business or verifier' in result.stderr
        local.unlink()
        local.symlink_to(files['native_verified'])
        result = preview(task)
        assert result.returncode != 0 and 'Pilot receipt is a symlink' in result.stderr


@pytest.mark.parametrize('fault', ['source_pin', 'child_command', 'foreign_source', 'missing_local', 'metadata_size'])
def test_relocated_resealed_worker(relocated, edit_local_json, fault):
    import operand_pilot_bounds as local_pilot
    case = local_pilot.pilot_case(pilot.CASES[0], 'op1128a')
    owners = sorted(relocated.TASK.glob(f'{case.prefix}_operand_pilot2_op1128a.cold2_rank*_submission.json'))
    # Visit the changed slot first so its own source/command validator sees it.
    path, = [p for p in owners if p.name.endswith('rank0_on_submission.json')]
    owner = json.loads(path.read_bytes())
    plan_path = path.with_name(Path(owner['matrix']).name)
    measurement_path = path.with_name(Path(owner['local_report']).name)
    plan, result = (json.loads(p.read_bytes()) for p in (plan_path, measurement_path))
    if fault == 'metadata_size':
        child = json.loads(result['child_cost_json'])
        child['metadata_files'][plan['child'][plan['child'].index('--qualification-report') + 1]] += 1
        result['child_cost_json'] = json.dumps(child)
        result['worker_cost']['child_sha256'] = hashlib.sha256(result['child_cost_json'].encode()).hexdigest()
        error = 'verification bytes'
    else:
        if fault == 'source_pin':
            plan['source_sha256'][str(relocated.TARGET / 'pretrain_gpt.py')] = '0' * 64
            error = 'source freeze'
        elif fault == 'missing_local':
            local = Path(plan['child'][3]).with_name('recorded_only.py')
            plan['source_sha256'][str(local)] = '0' * 64
            error = 'Missing regular file.*recorded_only'
        elif fault == 'child_command':
            plan['child'][3] = '/foreign/target_dense_fake_work.py'
            error = 'foreign cold singleton plan'
        else:
            plan['source_sha256']['/foreign/extra.py'] = '0' * 64
            error = 'Unmapped frozen source'
        edit_local_json(plan_path, plan)
        owner.update(plan, matrix_sha256=relocated.sha256(plan_path))
        result['plan_sha256'] = owner['matrix_sha256']
    edit_local_json(measurement_path, result)
    owner['measurement_sha256'] = relocated.sha256(measurement_path)
    edit_local_json(path, owner)
    with pytest.raises(ValueError, match=error):
        local_pilot.analyze(case, [path, *(p for p in owners if p != path)], sealed_only=True)


@pytest.mark.parametrize('name, count', [('dense_te_cp1_s4096_pp4_det', 16), ('dense_te_cp2_s4096_pp4_det', 56)])
def test_registered_cold2_allocation(name, count, monkeypatch):
    import operand_pilot_evidence as evidence
    monkeypatch.setattr(evidence, '_projections', {})
    registered = timing.registry.resolve_allocation_bounds(timing.registered_policy('allocation-v1')[1][name])
    units = timing.unit_contract(get_case(name))
    assert len(units) == count and units.keys() == registered.keys()
    assert all(0 < unit['minutes'] <= 105 for unit in units.values())
    # An empty cache must be filled by the canonical analyzer from the sealed owner receipts.
    (key, digest), = evidence._projections.items()
    assert key[:2] == (name, 'op1128a') and digest == evidence.projection_digest(registered)


@pytest.mark.parametrize('name', ['dense_te_cp2', 'dense_te_cp1_s4096_pp4', 'dense_te_cp2_s4096_pp4',
                                  'dense_te_cp1_s4096_pp4_l28', 'dense_te_cp2_s4096_pp4_l28'])
def test_cold2_bounds_do_not_authorize_other_cases(name):
    assert name not in timing.registered_policy('allocation-v1')[1]
    with pytest.raises(ValueError, match='no registered per-rank/unit elapsed bound'):
        timing.prepare_matrix(name, 'unbound')


@pytest.mark.parametrize('fault, error', [('digest', 'SHA-256 mismatch'), ('symlink', 'report is a symlink'), ('json', 'Expecting'),
                                          ('case', 'case or recording marker'),
                                          ('recording_marker', 'case or recording marker'), ('blockers', 'unblocked'),
                                          ('allocation_v1', 'non-empty')])
def test_cold2_registration_rejects_invalid_report(tmp_path, monkeypatch, fault, error):
    import target_timing_cases as registry
    name = 'dense_te_cp1_s4096_pp4_det'
    path = tmp_path / f'target_{name}_operand_pilot2_op1128a_cold2_bounds.json'
    report = dict(case=name, recording_marker='op1128a', blockers={}, allocation_v1={'rank0/strict': {}})
    if fault != 'digest':
        report[fault] = {} if fault == 'allocation_v1' else 'invalid'
    path.write_text('{' if fault == 'json' else json.dumps(report))
    digest = timing.sha256(path)
    if fault == 'digest':
        path.write_bytes(path.read_bytes() + b'\n')
    if fault == 'symlink':
        sibling = path.rename(tmp_path/'valid.json')
        path.symlink_to(sibling.name)
    monkeypatch.setattr(registry, 'TASK', tmp_path)
    with pytest.raises(ValueError, match=error):
        registry._cold_allocation_bounds(name, digest)


@pytest.mark.parametrize('cp', [1, 2])
def test_registration_compares_entire_canonical_projection(cp, tmp_path, monkeypatch):
    import operand_pilot_evidence as evidence
    case = measurement_case(pilot.CASES[cp - 1]); formal = get_case(case.name)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    owners = mode_receipts(case, tmp_path, rate=20, gap_ns=(450 if cp == 1 else 1)*S)
    report = pilot.analyze(case, owners, tmp_path)
    monkeypatch.setattr(evidence, '_projections', {})  # first policy read in a different process
    # A released JSON policy has independent component records for each repetition.
    policy = json.loads(json.dumps(report['allocation_v1'] or report['unsplit_bounds']))
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], case.name, policy)
    if cp == 1:
        assert report['blockers'] and report['allocation_v1'] is None
        for unit in policy.values():
            for i, component in enumerate(unit['components']):
                component['minutes'] = float(not i)
            unit['upper_elapsed_minutes'] = 1.
        with pytest.raises(ValueError, match='analyzer blocked'):
            timing.unit_contract(formal)
    else:
        units = timing.unit_contract(formal)
        for unit in units.values():
            waits = [v['minutes'] for v in unit['elapsed_bound']['components'] if v['component'] == 'replica_identity_wait']
            assert waits == [timing.REPLICA_IDENTITY_WAIT_SECONDS / 60]
        part = policy['rank0/rep0_part0']
        src, dest = [next(v for v in part['components'] if v['component'] == k) for k in ('cp_read', 'strict_dependency')]
        assert round(src['minutes'], 2) == 40.27
        dest['minutes'] += src['minutes']; src['minutes'] = 0.
        part['upper_elapsed_minutes'] = math.fsum(v['minutes'] for v in part['components'])
        with pytest.raises(ValueError, match='canonical analyzer'):
            timing.unit_contract(formal)


def test_cold_registration_reads_exactly_the_charged_pass_at_cap(tmp_path, monkeypatch):
    from collections import Counter
    from contextlib import contextmanager
    from unittest.mock import Mock
    import operand_pilot_evidence as evidence
    case = measurement_case(pilot.CASES[0])
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    gap = 420.5
    # Place a singleton within half a registration pass of the cap using its actual serialized sizes.
    for _ in range(10):
        owners = mode_receipts(case, tmp_path, rate=10, gap_ns=round(gap*S))
        report = pilot.analyze(case, owners, tmp_path)
        bound = report['unsplit_bounds']['rank3/rep0']
        parts = [p for p in bound['components'] if p['mode'] in ('unit', 'on_nvtx')]
        metadata = next(p for p in parts if p['component'] == 'metadata_verification')
        charged = metadata['registration_bytes']
        pass_seconds = charged / (M * metadata['reader_MBps'])
        minutes = sum(p['minutes'] for p in parts)
        if report['allocation_v1'] and minutes <= 105 < minutes + pass_seconds/60:
            break
        gap += ((105-minutes)*60 - pass_seconds/2)/13
    else:
        pytest.fail('failed to construct a cap-straddling singleton')
    tracked = set(owners)
    for owner in owners:
        data = json.loads(owner.read_bytes())
        tracked.update(Path(data[k]) for k in ('local_report', 'matrix'))
    counts, sizes = Counter(), Counter()
    original = Path.open
    @contextmanager
    def counted_open(path, *args, **kwargs):
        with original(path, *args, **kwargs) as f:
            if path not in tracked:
                yield f
                return
            counts[path] += 1
            def read(*args):
                data = f.read(*args)
                sizes[path] += len(data)
                return data
            yield Mock(wraps=f, read=read)
    monkeypatch.setattr(Path, 'open', counted_open)
    monkeypatch.setattr(evidence, '_projections', {})
    monkeypatch.setitem(timing.registered_policy('allocation-v1')[1], case.name, report['allocation_v1'])
    units = timing.unit_contract(get_case(case.name))
    assert all(u['minutes'] <= 105 for u in units.values())
    assert counts == dict.fromkeys(tracked, 1) and len(counts) == 60 and sum(sizes.values()) == charged


@pytest.mark.parametrize('name', pilot.CASES)
def test_pilot_frozen_sources_readable(name):
    sources = pilot_sources(measurement_case(name))
    assert timing.TRACE_PARSER in sources and timing.TRACE_PARSER.name == 'megatron_trace.py'
    timing.verify_readable(sources)
    assert all(p.stat().st_mode & 0o7777 == 0o644 for p in sources)


def test_replica_identity_wait_blocks_marginal_strict(tmp_path, monkeypatch):
    import run_target_dense_timing_matrix as worker
    from types import SimpleNamespace
    ticks = [0]
    path = tmp_path / 'delayed_owner.json'
    class Identified(Exception): pass
    def publish(s):
        ticks[0] += s
        if ticks[0] == 110:
            timing.write_json(path, {'replica_uid': 'published'})
    def check(owner, *args):
        assert owner['replica_uid'] == 'published' and ticks == [110]
        raise Identified
    timing.write_json(path, {})
    with monkeypatch.context() as m:
        m.setattr(worker, 'MatrixRelease', lambda *a, **kw: SimpleNamespace(plan={}, case=SimpleNamespace(
            context_operands=False), file=lambda *a: path, read=lambda p: json.loads(p.read_bytes()), identified=check))
        m.setattr(worker, 'attempt_rows', lambda *args: (tmp_path, []))
        m.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: ticks[0], sleep=publish))
        m.setattr(sys, 'argv', ['worker', '--matrix', 'fixture', '--matrix-sha256', 'digest', '--rank', '0',
                               '--unit', 'strict', '--attempt', '0'])
        with pytest.raises(Identified): worker.main()
    case = measurement_case(pilot.CASES[0]); owners = mode_receipts(case, tmp_path, gap_ns=436*S)
    report = pilot.analyze(case, owners, tmp_path)
    bound = report['unsplit_bounds']['rank0/strict']; minutes = bound['upper_elapsed_minutes']
    assert minutes - timing.REPLICA_IDENTITY_WAIT_SECONDS / 60 < 105 < minutes
    assert 'rank0/strict' in report['blockers'] and report['allocation_v1'] is None


def test_submit_strict_first_or_verify_continuation(tmp_path, monkeypatch, capsys):
    import submit_operand_pilot_modes as submit
    case = measurement_case(pilot.CASES[0]); monkeypatch.setattr(timing, 'TASK', tmp_path)
    strict, *rest = mode_receipts(case, tmp_path, ranks=[0]); owner = json.loads(strict.read_bytes())
    frozen = ({'mounts': [], 'command': ['bash', '-c', 'exec worker']}, owner['inputs_sha256'], owner['source_sha256'])
    monkeypatch.setattr(submit, 'freeze_inputs', lambda *a: frozen)
    sent = []
    monkeypatch.setattr(submit, 'submit', lambda plan: sent.append(plan['slot']))
    def run(modes, action='--execute'):
        monkeypatch.setattr(sys, 'argv', ['submit', '--case', case.name, '--recording-marker', case.recording_marker, '--marker', 'fixture', '--ranks', '0', '--modes', *modes, action])
        submit.main()
    before = set(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError): run(['on'])
    assert sent == [] and set(tmp_path.iterdir()) == before
    run(['on', 'strict'], '--plan-only')
    assert [p['slot'] for p in json.loads(capsys.readouterr().out)['workers']] == ['strict', 'on']
    run(['on', 'strict']); assert sent == ['strict', 'on']
    # Publish the valid fixture owner at the exact path used by this marker and rank.
    path = Path(submit.design(case, 'fixture', 0, 'on')['strict_owner'])
    plan_path = Path(owner['matrix']); plan = json.loads(plan_path.read_bytes()); plan['receipt_path'] = str(path)
    timing.write_json(plan_path, plan); owner.update(plan, matrix_sha256=timing.sha256(plan_path))
    result_path = Path(owner['local_report']); result = json.loads(result_path.read_bytes()); result['plan_sha256'] = owner['matrix_sha256']
    timing.write_json(result_path, result); owner['measurement_sha256'] = timing.sha256(result_path); timing.write_json(path, owner)
    run(['on']); assert sent == ['strict', 'on', 'on']


@pytest.mark.parametrize('field', ['unknown_stream', 'nan', 'empty_overlap', 'wrong_step', 'impossible_union', 'negative_bytes', 'wrong_positive_bytes',
                                  'missing_cp', 'tiny_cp', 'wrong_sha', 'wrong_stage', 'missing_pp', 'empty_pp', 'wrong_pp', 'live_identity', 'live_load', 'live_copy'])
def test_analyzer_refuses_resealed_cp_instrument(tmp_path, field):
    case = measurement_case(pilot.CASES[1]); owners = mode_receipts(case, tmp_path)
    path = next(p for p in owners if p.name == 'rank0_on_submission.json'); owner = json.loads(path.read_bytes())
    result_path = Path(owner['local_report']); result = json.loads(result_path.read_bytes()); child = json.loads(result['child_cost_json'])
    formal = child['formal_instrumentation']; intervals = formal['warmup_or_strict_stream_elapsed_ms']
    if field == 'unknown_stream': formal['warmup_or_strict_stream_elapsed_ms'] = {'unregistered': -99}
    if field == 'nan': intervals['warmup.pp.copy'] = float('nan')
    if field == 'empty_overlap': formal['cp_worker_overlap'] = [{}]
    if field == 'wrong_step': formal['cp_worker_overlap'][0]['ordinal'] = 1
    if field == 'impossible_union': formal['cp_worker_overlap'][0]['any_active_ns'] = 0
    if field in ('negative_bytes', 'wrong_positive_bytes'):
        formal['bytes']['measured.reduction.inventory']['reference_input_payload'] = -1 if field == 'negative_bytes' else 1
    amounts = formal['bytes']
    if field == 'missing_cp': del amounts['measured.cp.read_check_stage']
    if field == 'tiny_cp': amounts['warmup.cp.read_check_stage'] = dict(wire_read=20, wire_sha=20, stage_payload=20)
    if field == 'wrong_sha': amounts['measured.cp.read_check_stage']['wire_sha'] -= 1
    if field == 'wrong_stage': amounts['measured.cp.read_check_stage']['stage_payload'] -= 1
    if field == 'missing_pp': del amounts['warmup.pp.inventory']
    if field == 'empty_pp': amounts['measured.pp.inventory'] = {}
    if field == 'wrong_pp': amounts['warmup.pp.inventory']['copy_payload'] -= 1
    if field.startswith('live_'):
        op = field.removeprefix('live_')
        amounts['warmup.pp.' + op]['file_extent' if op == 'load' else 'tensor_payload'] -= 1
    result['child_cost_json'] = json.dumps(child); result['worker_cost']['child_sha256'] = hashlib.sha256(result['child_cost_json'].encode()).hexdigest()
    timing.write_json(result_path, result); timing.write_json(path, dict(owner, measurement_sha256=timing.sha256(result_path)))
    with pytest.raises(ValueError, match='stream intervals|overlap|payload bytes|file_extent bytes'):
        pilot.analyze(case, owners, tmp_path)
