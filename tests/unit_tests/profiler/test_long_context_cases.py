"""CPU contracts for new training shapes: no timing sample, device or worker volume."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # local unit fixture helpers
sys.path.insert(0, str(ROOT / 'tests/integration/megatron_fidelity'))
import context_operands as wire
from context_budget_protocol import validate_replay_mode
from context_replay_completion import ReplayOperands
from probe_context_operands import match_structural_rows
from report_context_io_intervals import _report_recording
from run_target_overlap_operands import capture_command
from submit_target_dense_overlap_qualification import prepare_plan as qualify_plan
from submit_target_native_timing import native_commands, prepare_plan as native_timing_plan
from submit_target_overlap_operands import prepare_plan as operand_plan, validate_control_readiness
import target_dense_timing_matrix as timing
from target_timing_cases import CASES, get_case, training_arguments
from test_context_operand_refusals import small_world_qualification


def value(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize('cp', [1, 2])
def test_frozen_shape_and_command_paths(cp, tmp_path):
    short = get_case(f'dense_te_cp{cp}')
    case = get_case(short.name + '_s4096')
    assert (case.world, case.tp, case.pp, case.ep, case.cp, case.microbatches, case.global_batch) == (2*cp, 1, 2, 1, cp, 4, 4)
    assert case.steps == 15 and case.dense_te and case.released_timing_marker is None
    old, new = training_arguments(short, None), training_arguments(case, None)
    changes = {old[i-1]: (a, b) for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b}
    assert changes == {'--seq-length': ('256', '4096'), '--max-position-embeddings': ('2048', '4096'),
                       '--data-cache-path': (value(old, '--data-cache-path'), value(new, '--data-cache-path'))}
    timing.verify_readable([case.configuration])
    parent = json.loads(case.configuration.read_bytes())['provenance']
    assert case.configuration.with_name(parent['base']) == short.configuration
    assert parent['base_sha256'] == timing.sha256(short.configuration)
    for other in CASES.values():
        if case == other:
            continue
        assert set(case.evidence().values()).isdisjoint(other.evidence().values())
        assert {case.native_marker, case.operand_marker, case.marker}.isdisjoint(
            {other.native_marker, other.operand_marker, other.marker, other.native_timing_marker})
        assert case.native_directory() != other.native_directory() and case.qualification_directory() != other.qualification_directory()
        if other.configuration:
            assert value(new, '--data-cache-path') not in training_arguments(other, None)
    assert capture_command(case, timing.TARGET, tmp_path)[-len(new):] == new
    for command in native_commands(case, None, tmp_path):
        assert command['case'] == case.name and command['command'][-len(new):] == new
    for rank in range(case.world):
        rows = timing.rank_commands(tmp_path, rank, case)
        assert len(rows) == 12
        for row in rows:
            cmd = row['command']
            assert row['case'] == value(cmd, '--case') == case.name
            assert value(cmd, '--qualification-report') == str(case.evidence()['qualification'])
            assert value(cmd, '--native-directory') == str(case.native_directory())
            assert row['expected'] == timing.expected_counts(rank, row['mode'], short)
            on = row['mode'] in ('on', 'on_nvtx')
            assert row['expected']['coarse_records'] == ((140, 180)[rank // cp] if on else 0)
            assert row['expected']['pp_records'] == (80 if on else 0)


@pytest.mark.parametrize('long', [False, True])
def test_exchange_geometry(long):
    case = get_case('dense_te_cp2' + ('_s4096' if long else ''))
    args = training_arguments(case, None)
    spec = wire.protocol(case)
    local_seq = int(value(args, '--seq-length')) // int(value(args, '--context-parallel-size'))
    layers = int(value(args, '--num-layers')) // case.pp
    mbs = int(value(args, '--global-batch-size')) // int(value(args, '--micro-batch-size'))  # DP1
    expected_bytes = 2 * local_seq * int(value(args, '--micro-batch-size')) * int(value(args, '--hidden-size')) * 2
    assert expected_bytes == (32 if long else 2) * 2**20
    for rank in range(case.world):
        rows = [ep for phase in spec.rounds for mb in range(mbs) for ep in spec.expected(rank, 0, phase, mb)]
        assert {ep['payload_bytes'] for ep in rows} == {expected_bytes}
        assert Counter(ep['comm_func'] for ep in rows) == {'isend': mbs*layers*3, 'irecv': mbs*layers*3}
        assert mbs*layers*3 == 192


def test_scaled_qualification_and_long_runtime(small_world_qualification):
    small, blocks, business, qualified, digest, audits = small_world_qualification
    for rank, audit in audits.items():
        live = ReplayOperands.replay(small, blocks, business, qualified, digest, rank, audit, timed=True, device='cpu')
        eps = [row['endpoint'] for row in audit['steps'][0]['context_exchanges']]
        assert live.spec.invocations == 1 and Counter(e['comm_func'] for e in eps) == {'isend': 3, 'irecv': 3}
        assert {ep['payload_bytes'] for ep in eps} == {32}
        assert all((blocks / wire.block_name(e)).stat().st_size == 32 for e in eps if e['comm_func'] == 'isend')
        with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
            ReplayOperands.replay(get_case('dense_te_cp2_s4096'), blocks, business, qualified, digest, rank, audit,
                                  timed=True, device='cpu')


@pytest.mark.parametrize('cp', [1, 2])
def test_short_released_operands_refuse_long(cp, tmp_path):
    from archived_operands import archived_sources
    short = get_case(f'dense_te_cp{cp}')
    case = get_case(short.name + '_s4096')
    task = timing.TASK
    src, dst = short.evidence(task), case.evidence(tmp_path)
    with archived_sources(short):
        assert timing.prerequisites([], short, task)['cpu_replay_readiness']
    # Present the real releases at the new filenames; the name on a slot grants no authority.
    for key, path in src.items():
        if key != 'configuration':
            dst[key].symlink_to(path)
    native = json.loads(src['native_business'].read_bytes())
    qualified = json.loads(src['qualification'].read_bytes())
    short_cpu = json.loads(src['readiness'].read_bytes())
    with pytest.raises(ValueError, match='CPU qualification differs'):
        operand_plan(case, src['cpu_qualification'], tmp_path)
    with pytest.raises(ValueError, match='Foreign CPU readiness case'):
        validate_control_readiness(case, short_cpu, src['cpu_qualification'])
    reason = 'wrong case or pilot native receipt' if cp == 2 else 'foreign .*release owner'
    with pytest.raises(ValueError, match=reason):
        qualify_plan(case, tmp_path)
    with pytest.raises(ValueError, match=reason):
        timing.prerequisites([], case, tmp_path)
    if cp == 2:
        owner = json.loads(src['qualification_submission'].read_bytes())
        with pytest.raises(ValueError, match='missing or changed recorded source: .*dense_te_cp2.json'):
            with archived_sources(case=short):
                foreign = replace(short, configuration=tmp_path / short.configuration.name)
                wire.admit(foreign, native, qualified, timing.sha256(src['native_business']), 0)
        for rank in range(case.world):
            with pytest.raises(ValueError, match='not the released CPU wire report'):
                wire.require_release(case, owner, timing.sha256(src['qualification']), rank)
            with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
                ReplayOperands.replay(case, tmp_path, native, qualified, timing.sha256(src['native_business']), rank,
                                      {}, timed=True, device='cpu')


@pytest.mark.parametrize('cp', [1, 2])
def test_unmeasured_paths_refuse(cp, tmp_path):
    from attention_elapsed_plan import read_plan, rules
    from context_budget import read_profile
    case = get_case(f'dense_te_cp{cp}_s4096')
    with pytest.raises((ValueError, FileNotFoundError), match=case.name + ': missing released native operand capture owner'):
        native_timing_plan(case, case.native_timing_marker, tmp_path)
    with pytest.raises(ValueError, match=case.name + ' rank0/strict: .*measured pilot'):
        timing.prepare_matrix(case, 'long-test')
    with pytest.raises(ValueError, match=case.name + '.*released native off/NVTX timing reference'):
        timing._matrix_prerequisites(case, [])
    with pytest.raises(ValueError, match=case.name + '.*all-rank CPU argument qualification'):
        operand_plan(case, tmp_path / 'no-arguments.json', tmp_path)
    with pytest.raises(ValueError, match=case.name + '.*missing native operand'):
        qualify_plan(case, tmp_path)
    # No short writer data can be selected by the case-aware reader.
    with pytest.raises(ValueError, match=('missing timing-off native operand writer inventory' if cp == 2 else 'No context operand registration')):
        _report_recording(case)
    with pytest.raises(ValueError, match=('missing measured structural capture' if cp == 2 else 'No context operand registration')):
        match_structural_rows(tmp_path, case)
    observer_reason = 'diagnostic launch ledgers' if cp == 2 else 'requires a registered CP operand protocol'
    with pytest.raises(ValueError, match=observer_reason):
        validate_replay_mode(case, 'on', 5, False, 'marker-free')
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'gate': rules(), 'case': case.name, 'pilot_steps': 2}))
    with pytest.raises(ValueError, match=observer_reason):
        read_plan(plan)
    for rank in range(case.world):
        reason = (f'rank {rank}: missing measured diagnostic bookkeeping witness' if cp == 2
                  else 'diagnostic bookkeeping requires a registered CP operand protocol')
        with pytest.raises(ValueError, match=case.name + '.*' + reason):
            read_profile(case, {'rank': rank, 'synthetic_fixture': False})
    if cp == 1:
        with pytest.raises(ValueError, match='shortened operand windows require a registered fit case'):
            case.operand_window(2)
        with pytest.raises(ValueError, match='shortened operand windows require a registered fit case'):
            operand_plan(case, tmp_path / 'no-arguments.json', tmp_path, pilot_steps=2)
    else:
        with pytest.raises(ValueError, match='case-bound structural capture and BF16 wire qualification/replay checks'):
            validate_control_readiness(case, {}, case.evidence()['cpu_qualification'])
        pilot = case.operand_window(2)
        assert value(training_arguments(pilot, None), '--train-iters') == '2'
        assert pilot.evidence()['cpu_qualification'] == case.evidence()['cpu_qualification']
        assert pilot.evidence()['readiness'] == case.evidence()['readiness']
        for key in ('native_business', 'native_submission', 'native_verified', 'qualification', 'qualification_submission'):
            assert pilot.evidence()[key] != case.evidence()[key]
        with pytest.raises(ValueError, match='pilot is for strict replay only'):
            validate_replay_mode(pilot, 'on', 1, False)
