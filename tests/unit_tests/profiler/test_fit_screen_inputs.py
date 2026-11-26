"""Fit input preparation; no timings, CUDA context or access to operand storage."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/integration/megatron_fidelity'))
import analyze_target_dense_q6 as analysis
import context_budget as price
import context_operands as wire
from prepare_target_dense_overlap_timing_cpu import prepare
from probe_target_model_constructors import fit_argument_readback
from report_fit_screen_inputs import check_pilot_operands, read_shape
from submit_target_dense_overlap_qualification import prepare_plan as qualify_plan
import target_dense_timing_matrix as timing
from target_timing_cases import CASES, FIT_LADDER, FIT_STEPS, fit_case, fit_cpu_paths, get_case, training_arguments


@pytest.mark.parametrize('cp', [1, 2])
def test_depth_only_and_disjoint_evidence(cp):
    assert tuple(d for d, _ in FIT_LADDER) == (32, 28)
    old, new = (get_case(pair[cp-1]) for _, pair in FIT_LADDER)
    base = json.loads(new.configuration.read_bytes())['provenance']
    assert new.configuration.with_name(base['base']) == old.configuration
    assert base['base_sha256'] == timing.sha256(old.configuration)
    argv = training_arguments(old, None)
    expected = argv.copy()
    expected[expected.index('--num-layers') + 1] = '28'
    cache = expected.index('--data-cache-path') + 1
    expected[cache] = expected[cache].removesuffix('-cache') + '-l28-cache'
    assert training_arguments(new, None) == expected
    assert all(expected[cache] not in training_arguments(other, None) for other in CASES.values()
               if other != new and other.configuration)
    for other in CASES.values():
        if other != new:
            assert set(new.evidence().values()).isdisjoint(other.evidence().values())
            assert new.native_directory() != other.native_directory()
            assert new.qualification_directory() != other.qualification_directory()
            assert new.native_timing_marker != other.native_timing_marker


@pytest.mark.parametrize(('depth', 'name'), [(d, n) for d, pair in FIT_LADDER for n in pair])
def test_worker_readback_and_geometry(depth, name):
    case = get_case(name)
    data = read_shape(name)
    _, published = fit_cpu_paths(name)
    assert Path(data['cpu_readiness_path']) == published
    receipt = json.loads(published.read_bytes())
    child = receipt['native_cpu_preparation']
    assert (data['cpu_arguments_path'], data['cpu_arguments_sha256']) == (child['report'], child['report_sha256'])
    args = data['resolved_arguments']
    h, f, v, positions = (args[k] for k in ('--hidden-size', '--ffn-hidden-size', '--vocab-size', '--max-position-embeddings'))
    per_layer = 4*h*h + 2*h*f + 9*h + f  # QKV/out, MLP, biases and two affine norms
    assert args['--num-layers'] == depth
    assert case.pp == args['--pipeline-model-parallel-size'] == 4
    assert case.world == case.cp * case.pp
    for r, stage in enumerate(data['constructors']):
        prev_rank, next_rank = case.pipeline_neighbors(r)
        embedding = (h*(v+positions) if prev_rank is None else 0) + (h*v + 2*h if next_rank is None else 0)
        assert stage['parameters'] == per_layer*(depth//case.pp) + embedding
        assert stage['layers'] == depth//case.pp
    selected = data['selected_ranks']
    assert selected == list(case.strict_sample_ranks())
    assert [data['constructors'][r]['pp_rank'] for r in selected] == list(range(case.pp))
    assert selected[-1] == case.world - 1
    pp_receives = data['pipeline_receives_per_rank_step']
    assert pp_receives == [case.microbatches * (1 if s['pp_rank'] in (0, case.pp - 1) else 2)
                           for s in data['constructors']]
    assert receipt['replay']['pipeline_receives_by_stage'] == [FIT_STEPS * pp_receives[r] for r in selected]
    local = args['--seq-length']//case.cp
    block = 2 * args['--micro-batch-size'] * local * h * 2  # K,V in BF16
    # Each local layer exchanges one forward block and two backward blocks per microbatch.
    per_layer_bytes = 3 * case.microbatches * block if case.cp > 1 else 0
    rank_bytes = [s['layers'] * per_layer_bytes for s in data['constructors']]
    assert rank_bytes == [data['cp_receive_bytes_per_rank_step']] * case.world
    assert data['two_step_cp_store_bytes'] == FIT_STEPS * sum(rank_bytes)


@pytest.mark.parametrize('cp', [1, 2])
@pytest.mark.parametrize('suffix', ['', '_l28'])
def test_two_stage_cases_stay_registered_outside_ladder(cp, suffix):
    name = f'dense_te_cp{cp}_s4096{suffix}'
    assert get_case(name).pp == 2
    with pytest.raises(ValueError, match='not a registered memory fit rung'):
        fit_case(name)


def test_unknown_unregistered_and_missing_readback():
    with pytest.raises(ValueError, match='Unregistered target timing case'):
        read_shape('not_registered')
    with pytest.raises(ValueError, match='not a registered memory fit rung'):
        read_shape('dense_te_cp1')
    case = get_case(FIT_LADDER[0][1][0])
    observed = read_shape(case.name)['resolved_arguments']
    args = SimpleNamespace(**{k[2:].replace('-', '_'): v for k, v in observed.items()})
    args.num_layers -= 1
    with pytest.raises(ValueError, match='resolved --num-layers=.* differs from frozen'):
        fit_argument_readback(case, args)
    del args.num_layers
    with pytest.raises(ValueError, match='cannot read back frozen argument --num-layers'):
        fit_argument_readback(case, args)
    with pytest.raises(ValueError, match='missing native_business for pilot2'):
        check_pilot_operands(case.name)


def test_private_output_refuses_before_any_probe(tmp_path):
    private = tmp_path / 'private'
    private.mkdir(mode=0o700)
    case = FIT_LADDER[0][1][0]
    with pytest.raises(ValueError, match='Worker source has a non-traversable parent'):
        prepare(case, timing.TARGET, tmp_path/'prep', private/'args.json', private/'ready.json', fit_preparation=True)
    assert not (tmp_path/'prep').exists()


@pytest.fixture(scope='module')
def released_windows():
    # The existing CP2 pilot is the real certificate available for these negative
    # controls. Never present it as a new long-case screen or open its cloud files.
    root = ROOT.parent / 'trace-fidelity-cp2-simulator'
    task = root / timing.TASK.relative_to(ROOT)
    case = get_case('dense_te_cp2')
    case = replace(case, configuration=root / case.configuration.relative_to(ROOT))
    pilot = case.operand_window(FIT_STEPS)
    for window in (case, pilot):
        e = window.evidence(task)
        b, q, owner = (json.loads(e[k].read_bytes()) for k in ('native_business', 'qualification', 'qualification_submission'))
        wire.admit(window, b, q, timing.sha256(e['native_business']), 'all')
        wire.require_release(window, owner, timing.sha256(e['qualification']), 'all')
    return case, case.evidence(task), pilot.evidence(task)


def test_window_identity_in_both_directions(released_windows, tmp_path):
    case, formal, pilot = released_windows
    for window, wrong in ((case, pilot), (case.operand_window(FIT_STEPS), formal)):
        with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
            wire.binding(window, json.loads(wrong['native_business'].read_bytes()), timing.sha256(wrong['native_business']), 'all')
    with pytest.raises(ValueError, match='missing or stale wire qualification'):
        wire.admit(case, json.loads(formal['native_business'].read_bytes()), json.loads(pilot['qualification'].read_bytes()),
                   timing.sha256(formal['native_business']), 'all')
    name = FIT_LADDER[0][1][1]
    slots = get_case(name).operand_window(FIT_STEPS).evidence(tmp_path)
    for key in ('native_business', 'qualification', 'qualification_submission'):
        slots[key].symlink_to(formal[key])
    with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
        check_pilot_operands(name, tmp_path)


@pytest.mark.parametrize('consumer', ['qualifier', 'matrix', 'matrix_capture', 'price_producer', 'price_reader'])
def test_refuse_real_pilot_in_formal_consumers(released_windows, tmp_path, consumer):
    case, _, pilot = released_windows
    inputs = case.evidence(tmp_path)
    for key, path in inputs.items():
        if key != 'configuration':
            path.symlink_to(pilot[key])
    business = inputs['native_business']
    if consumer in ('qualifier', 'matrix'):
        with pytest.raises(ValueError, match='wrong case or pilot native receipt'):
            if consumer == 'qualifier':
                qualify_plan(case, tmp_path)
            else:
                timing.prerequisites([], case, tmp_path)
    elif consumer == 'matrix_capture':
        with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
            timing.validate_capture(json.loads(business.read_bytes()), {}, [])
    elif consumer == 'price_producer':
        with pytest.raises(ValueError, match='pilot diagnostics are report-only'):
            price.freeze(case, [(business, tmp_path/'absent.sqlite')], tmp_path/'never.json')
        assert not (tmp_path/'never.json').exists()
    else:
        with pytest.raises(ValueError, match='pilot cannot supply a formal CP price'):
            analysis.read_formal_budget(case, business, timing.sha256(business), timing.sha256(inputs['qualification']))


@pytest.mark.parametrize('slot', ['plan', 'submission', 'verified', 'business'])
def test_pilot_receipt_in_each_native_timing_reference_slot(released_windows, monkeypatch, tmp_path, slot):
    case, _, pilot = released_windows
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    for key in ('plan', 'submission', 'verified', 'business'):
        dest = tmp_path / f'{case.prefix}_native_timing_{key}_{case.native_timing_marker}.json'
        if key == slot:
            dest.symlink_to(pilot['native_business'])
        else:
            dest.write_text('{}')  # no acceptance data needed to reject this pilot
    with pytest.raises(ValueError, match='pilot is not full-window timing evidence'):
        timing.released_native_reference(case, [])
