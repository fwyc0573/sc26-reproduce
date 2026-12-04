"""Fit input preparation; no timings, CUDA context or access to operand storage."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # local unit fixture helpers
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


def test_unknown_unregistered_and_missing_readback(tmp_path):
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
        check_pilot_operands(case.name, task=tmp_path)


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
    task = timing.TASK
    case = get_case('dense_te_cp2')
    from archived_operands import archived_sources
    with archived_sources(case):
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
    with pytest.raises(ValueError, match='qualification window mismatch'):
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


@pytest.mark.parametrize('cp', [1, 2])
def test_attention_sibling_operand_file_swaps(cp, tmp_path):
    windows = [get_case(f'dense_te_cp{cp}_s4096_pp4'+suffix).operand_window(2) for suffix in ('','_det')]
    keys = ('native_business','native_submission','native_verified','qualification','qualification_submission')
    for case in windows:
        e = case.evidence(tmp_path)
        startup = dict(environment='0' if case.attention_deterministic else None, torch_deterministic=False)
        stages = [startup | {'modules':[case.attention_deterministic]*8} for _ in range(case.world)]
        common = dict(case=case.name, pilot_steps=2, execution_completed=True, total_rank_steps=2*case.world)
        business = common | dict(qualified_native_operands=True, source_hashes_unchanged=True, attention_setting=startup,
            ranks=[dict(rank=i, report_sha256='a'*64, attention_setting=s, steps=[dict(ordinal=j, context_sha256='b'*64)
                        for j in range(2)]) for i, s in enumerate(stages)])
        if cp == 2:
            sources = wire.source_paths(case, timing.TARGET, Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages')
            business.update(context_source_sha256={str(p):timing.sha256(p) for p in sources}, context_registration=wire.protocol(case).registration)
        timing.write_json(e['native_business'], business)
        checksum = timing.sha256(e['native_business'])
        producer = {k: str(e[k]) for k in ('native_submission', 'native_business', 'native_verified')}
        released = dict(terminal={'phase':'Succeeded'}, freeze_released=True, owner_exit_code=0)
        timing.write_json(e['native_submission'], dict(case=case.name, pilot_steps=2, cloud_directory=str(case.native_directory()),
            receipt_path=producer['native_submission'], local_report=producer['native_business'],
            verified_path=producer['native_verified'], source_release_evidence={'job': case.name}, **released))
        timing.write_json(e['native_verified'], dict(case=case.name, pilot_steps=2, passed=True,
            business_sha256=checksum, release_evidence={'job': case.name}))
        q = common | dict(passed=True, native_directory=str(case.native_directory()), native_business_sha256=checksum, attention_settings=stages)
        if cp == 2:
            q['context_manifest'], _ = wire.binding(case, business, checksum, 'all')
        timing.write_json(e['qualification'], q)
        timing.write_json(e['qualification_submission'], dict(case=case.name, pilot_steps=2, **released, **producer,
            qualification_sha256=timing.sha256(e['qualification']), source_sha256={p: timing.sha256(p) for p in producer.values()}))
        check_pilot_operands(case.name, tmp_path)
        if not case.attention_deterministic:
            # A partial readback is not a legacy receipt: do not silently discard a rank's setting.
            from probe_target_model_constructors import check_qualified_attention
            partial = dict(ranks=[dict(rank=0, attention_setting=startup | {'modules':[True]*8})])
            with pytest.raises(ValueError, match='Missing qualified rank attention settings'):
                check_qualified_attention(case, partial, {})
    for target, other in (windows, reversed(windows)):
        for key in keys:
            dest = target.evidence(tmp_path)[key]
            original = dest.read_bytes()
            try:
                dest.write_bytes(other.evidence(tmp_path)[key].read_bytes())
                with pytest.raises(ValueError, match='Attention environment|released CPU|wrong case|Wrong qualified|foreign pilot|stale wire|Unbound'):
                    check_pilot_operands(target.name, tmp_path)
            finally:
                dest.write_bytes(original)


@pytest.mark.parametrize('cp', [1, 2])
def test_archived_pilot_binds_verified_native_business(cp, tmp_path):
    from archived_operands import archived_sources
    case = get_case(f'dense_te_cp{cp}_s4096_pp4').operand_window(2)
    original, e = case.evidence(), case.evidence(tmp_path)
    for key in ('native_submission', 'native_verified', 'native_business', 'qualification', 'qualification_submission'):
        e[key].write_bytes(original[key].read_bytes())
    with archived_sources(case):
        check_pilot_operands(case.name, tmp_path)
        b, q, owner, verified = (json.loads(e[k].read_bytes()) for k in
                                 ('native_business', 'qualification', 'qualification_submission', 'native_verified'))
        # An optional verifier source pin does not make the verifier itself optional.
        frozen = owner['source_sha256'].pop(owner['native_verified'])
        timing.write_json(e['qualification_submission'], owner)
        check_pilot_operands(case.name, tmp_path)
        e['native_verified'].unlink()
        with pytest.raises(ValueError, match='missing native_verified'):
            check_pilot_operands(case.name, tmp_path)
        timing.write_json(e['native_verified'], None)
        with pytest.raises(ValueError, match='Invalid native release receipts'):
            check_pilot_operands(case.name, tmp_path)
        e['native_verified'].write_bytes(original['native_verified'].read_bytes())
        owner['source_sha256'][owner['native_verified']] = frozen
        # Both copies of the rank summary and every downstream qualification seal agree.
        for row in (b['ranks'][0], b['commands'][0]['ranks'][0]):
            row['report_sha256'] = 'f' * 64
        timing.write_json(e['native_business'], b)
        digest = q['native_business_sha256'] = timing.sha256(e['native_business'])
        assert digest != verified['business_sha256'] == owner['source_sha256'][owner['native_business']]
        if cp == 2:
            q['context_manifest'], _ = wire.binding(case, b, digest, 'all')
        timing.write_json(e['qualification'], q)
        owner['qualification_sha256'] = timing.sha256(e['qualification'])
        timing.write_json(e['qualification_submission'], owner)
        with pytest.raises(ValueError, match='Unbound.*native business'):
            check_pilot_operands(case.name, tmp_path)
        # Adding fabricated readbacks at all three levels must not bypass the native release check.
        hdr = {'environment': '1', 'torch_deterministic': False}
        setting = hdr | {'modules': [False] * 8}
        b['attention_setting'] = hdr
        for rows in (b['ranks'], b['commands'][0]['ranks']):
            for row in rows:
                row['attention_setting'] = setting
        timing.write_json(e['native_business'], b)
        rb_digest = q['native_business_sha256'] = timing.sha256(e['native_business'])
        q['attention_settings'] = [setting for _ in b['ranks']]
        if cp == 2:
            q['context_manifest'], _ = wire.binding(case, b, rb_digest, 'all')
        timing.write_json(e['qualification'], q)
        owner['qualification_sha256'] = timing.sha256(e['qualification'])
        timing.write_json(e['qualification_submission'], owner)
        with pytest.raises(ValueError, match='Unbound.*native business|verified native business'):
            check_pilot_operands(case.name, tmp_path)
        # Even refreezing the bad business cannot override the original native verifier.
        owner['source_sha256'][owner['native_business']] = rb_digest
        timing.write_json(e['qualification_submission'], owner)
        with pytest.raises(ValueError, match='verified native business'):
            check_pilot_operands(case.name, tmp_path)


def test_qualified_readbacks_are_all_rank_or_historical():
    from probe_target_model_constructors import check_qualified_attention
    case = get_case('dense_te_cp1_s4096_pp4')
    startup = dict(environment=None, torch_deterministic=False)
    setting = startup | {'modules': [False]*8}
    rows = [dict(rank=i) for i in range(case.world)]
    q = {'attention_settings': [setting] * case.world}
    with pytest.raises(ValueError, match='authenticated pre-readback recorder'):
        check_qualified_attention(case, {'ranks': rows}, {}, native_owner={})
    with pytest.raises(ValueError, match='Wrong qualified'):
        check_qualified_attention(case, {'ranks': rows}, q)
    modern = dict(attention_setting=startup, ranks=[r | {'attention_setting': setting} for r in rows])
    check_qualified_attention(case, modern, q)
    del modern['ranks'][1]['attention_setting']
    with pytest.raises(ValueError, match='Wrong qualified attention setting'):
        check_qualified_attention(case, modern, q)
    det = get_case(case.name + '_det')
    startup = dict(environment='0', torch_deterministic=False)
    with pytest.raises(ValueError, match='Missing recorded rank attention'):
        check_qualified_attention(det, {'attention_setting': startup},
                                  {'attention_settings': [startup | {'modules': [True]*8}] * det.world})


@pytest.mark.parametrize('cp', [1, 2])
def test_released_marked_v1_rank_readbacks(cp, tmp_path):
    from memory_pilot import operand_identity
    from probe_target_model_constructors import MARKED_V1_RECORDER_SHA256
    name = f'dense_te_cp{cp}_s4096_pp4'
    case = get_case(name).operand_window(2, memory_marker='mp1128a')
    identity = operand_identity(case)
    startup = dict(environment='1', torch_deterministic=False)
    settings = [startup | {'modules': [False]*8} for _ in range(case.world)]
    recorder = str(Path(wire.__file__).with_name('run_target_overlap_operands.py'))
    common = identity | dict(execution_completed=True, total_rank_steps=case.world*case.steps)
    native = common | dict(attention_setting=startup, qualified_native_operands=True, source_hashes_unchanged=True,
        ranks=[dict(rank=i, report=str(case.native_directory()/'samples/audit'/f'rank{i}.json'), report_sha256=wire.seal(i),
                    steps=[dict(ordinal=j, context_sha256=wire.seal([i,j])) for j in range(case.steps)]) for i in range(case.world)])
    if cp == 2:
        packages = Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages'
        sources = {str(p): timing.sha256(p) for p in wire.source_paths(case, timing.TARGET, packages)}
        native.update(context_source_sha256=sources | {recorder: MARKED_V1_RECORDER_SHA256}, context_registration=wire.protocol(case).registration)
    released = dict(freeze_released=True, owner_exit_code=0, terminal={'phase':'Succeeded'})
    for fault in (None, 'recorder', 'startup', 'settings'):
        # Keep the positive release immutable and bind each fault to its own fresh files.
        directory = tmp_path / (fault or 'control')
        directory.mkdir()
        e = case.evidence(directory)
        business = native.copy()
        if fault == 'startup': del business['attention_setting']
        timing.write_json(e['native_business'], business)
        checksum = timing.sha256(e['native_business'])
        q = common | dict(passed=True, attention_settings=settings, native_business_sha256=checksum)
        if cp == 2: q['context_manifest'], _ = wire.binding(case, business, checksum, 'all')
        if fault == 'settings': del q['attention_settings']
        timing.write_json(e['qualification'], q)
        producer = {k:str(e[k]) for k in ('native_submission', 'native_business', 'native_verified')}
        timing.write_json(e['native_submission'], identity | released | dict(marker=case.native_marker, source_release_evidence='fixture',
            receipt_path=producer['native_submission'], verified_path=producer['native_verified'], local_report=producer['native_business'],
            cloud_directory=str(case.native_directory()), source_sha256={recorder: timing.sha256(recorder) if fault=='recorder' else MARKED_V1_RECORDER_SHA256}))
        timing.write_json(e['native_verified'], identity | dict(passed=True, release_evidence='fixture', business_sha256=checksum))
        timing.write_json(e['qualification_submission'], identity | producer | released | dict(marker=case.operand_marker,
            qualification_report=str(e['qualification']), qualification_submission=str(e['qualification_submission']),
            qualification_sha256=timing.sha256(e['qualification']), source_sha256={p: timing.sha256(p) for p in producer.values()}))
        if fault:
            with pytest.raises(ValueError, match='Foreign historical|Attention environment|Missing qualified rank'):
                check_pilot_operands(name, directory, memory_marker='mp1128a')
        else:
            check_pilot_operands(name, directory, memory_marker='mp1128a')
