"""CPU release admission regressions. Synthetic reports never certify formal timing."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/integration/megatron_fidelity'))

import context_operands as wire
from target_timing_cases import get_case


def write(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def write_operand_release_fixture(case, evidence):
    """Write private CPU release-contract reports and return fit dependencies.

    Existing native bytes are retained. The synthetic reports exercise admission
    and plan serialization only; they contain no measured tensors or formal proof.
    This function does not patch evidence paths or relax a production verifier.
    """
    scope = dict(synthetic=True, formal_timing_fidelity=False, formal_eligible=False,
                 scope='Synthetic CPU release contract only; no formal timing evidence')
    identity = dict(case=case.name, pilot_steps=case.pilot_steps,
                    native_directory=str(case.native_directory()), **case.recording_identity)
    if case.is_memory_pilot:
        from memory_pilot import operand_identity
        identity.update(operand_identity(case))
    source = Path(__file__).resolve()
    sources = {str(source): sha256(source.read_bytes()).hexdigest()}
    native_path = Path(evidence['native_business'])
    if not native_path.exists():
        native = dict(identity, **scope, execution_completed=True, qualified_native_operands=True,
                      total_rank_steps=case.world * case.steps,
                      ranks=[dict(rank=rank, report_sha256=wire.seal(['synthetic audit', rank]),
                                  steps=[dict(ordinal=step, context_sha256=wire.seal(['synthetic step', rank, step]))
                                         for step in range(case.steps)]) for rank in range(case.world)])
        if case.context_operands:
            native.update(context_registration=wire.protocol(case).registration, context_source_sha256=sources)
        write(native_path, native)
    native = json.loads(native_path.read_bytes())
    native_sha = sha256(native_path.read_bytes()).hexdigest()
    report = dict(identity, **scope, passed=True, execution_completed=True,
                  native_business_sha256=native_sha, ranks=case.world, steps=case.steps,
                  total_rank_steps=case.world * case.steps,
                  initial_states=[dict(rank=rank) for rank in range(case.world)], source_sha256=sources)
    if case.context_operands:
        sources.update(native['context_source_sha256'])
        report['context_manifest'] = dict(
            **identity, protocol=case.context_operands, native_business_sha256=native_sha, sources=dict(sources),
            ranks=[dict(rank=row['rank'], group=list(case.stage_ranks(row['rank'] // case.cp)),
                        audit_sha256=row['report_sha256'], steps=[step['context_sha256'] for step in row['steps']])
                   for row in native['ranks']])
    selected_path = Path(evidence['qualification'])
    selected_sha = write(selected_path, report)
    historical_path = selected_path
    historical_sha = selected_sha
    if case.context_operands:
        historical_path = selected_path.with_name(selected_path.stem + '_historical_fixture.json')
        historical_sha = write(historical_path, report | {'scope': 'Synthetic historical CPU owner contract only'})
    owner_sources = sources | {str(native_path): native_sha}
    name = 'synthetic-cpu-owner'
    owner = dict(identity, **scope, name=name, freeze_released=True, owner_exit_code=0,
                 terminal={'phase': 'Succeeded'}, source_hashes_unchanged=True,
                 native_business=str(native_path), native_business_sha256=native_sha,
                 qualification_report=str(historical_path), qualification_sha256=historical_sha,
                 source_sha256=owner_sources,
                 source_release_evidence=dict(name=name, live_phase='Succeeded', owner_exit_code=0,
                                              source_count=len(owner_sources), source_mount_verified=True,
                                              image_verified=True, **scope))
    write(Path(evidence['qualification_submission']), owner)
    return dict(qualification=dict(path=str(selected_path), sha256=selected_sha),
                native_business=dict(path=str(native_path), sha256=native_sha))


@pytest.mark.parametrize('cp', [1, 2])
@pytest.mark.parametrize('marked', [False, True])
def test_operand_release_factory_matches_fit_window(cp, marked, tmp_path):
    case = get_case(f'dense_te_cp{cp}_s4096_pp4' + ('' if marked else '_det'))
    case = case.operand_window(2, memory_marker='source-test' if marked else None)
    files = case.evidence(tmp_path)
    dependencies = write_operand_release_fixture(case, files)
    owner = json.loads(files['qualification_submission'].read_bytes())
    selected = json.loads(files['qualification'].read_bytes())
    native = json.loads(files['native_business'].read_bytes())
    for payload in (owner, selected, native):
        assert payload['synthetic'] is True
        assert payload['formal_timing_fidelity'] is False
        assert payload['formal_eligible'] is False
    assert all(sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
               for row in dependencies.values())
    wire.require_owner_release(case, owner, 'all', native_business_sha=dependencies['native_business']['sha256'])
    if case.context_operands:
        assert owner['qualification_sha256'] != dependencies['qualification']['sha256']
        assert selected['context_manifest']['native_business_sha256'] == dependencies['native_business']['sha256']
        with pytest.raises(ValueError, match='released CPU wire report'):
            wire.require_release(case, owner, dependencies['qualification']['sha256'], 'all')
    else:
        wire.require_release(case, owner, dependencies['qualification']['sha256'], 'all')
    original = files['native_business'].read_bytes()
    assert write_operand_release_fixture(case, files) == dependencies
    assert files['native_business'].read_bytes() == original


@pytest.mark.parametrize('cp', [1, 2])
def test_operand_release_factory_preserves_existing_native(cp, tmp_path):
    case = get_case(f'dense_te_cp{cp}_s4096_pp4_det').operand_window(2)
    files = case.evidence(tmp_path)
    write_operand_release_fixture(case, files)
    native = json.loads(files['native_business'].read_bytes())
    native['scope'] = 'Existing deterministic recorder fixture'
    expected_sha = write(files['native_business'], native)
    original = files['native_business'].read_bytes()
    dependencies = write_operand_release_fixture(case, files)
    assert dependencies['native_business']['sha256'] == expected_sha
    assert files['native_business'].read_bytes() == original
    owner = json.loads(files['qualification_submission'].read_bytes())
    wire.require_owner_release(case, owner, 'all', native_business_sha=expected_sha)


def owner_fixture(name, tmp_path, monkeypatch):
    case = get_case(name).operand_window(2)
    native = tmp_path / 'native.json'
    native_sha = write(native, {'case': case.name, 'scope': 'CPU test input only'})
    source = str(tmp_path / 'historical_qualifier.py')
    source_sha = sha256(b'historical qualifier source').hexdigest()
    report = dict(scope='CPU release contract fixture only; no formal timing evidence',
                  case=case.name, pilot_steps=case.pilot_steps, native_directory=str(case.native_directory()),
                  native_business_sha256=native_sha, passed=True, execution_completed=True,
                  ranks=case.world, steps=case.steps, total_rank_steps=case.world * case.steps,
                  initial_states=[dict(rank=i) for i in range(case.world)], source_sha256={source: source_sha})
    if case.context_operands:
        report['context_manifest'] = dict(
            case=case.name, pilot_steps=case.pilot_steps, native_business_sha256=native_sha,
            protocol=case.context_operands, sources={source: source_sha},
            ranks=[dict(rank=i, group=list(case.stage_ranks(i // case.cp)),
                        audit_sha256=wire.seal(['audit', i]),
                        steps=[wire.seal(['step', i, step]) for step in range(case.steps)])
                   for i in range(case.world)])
    path = tmp_path / 'historical.json'
    report_sha = write(path, report)
    owner = dict(case=case.name, pilot_steps=case.pilot_steps, freeze_released=True, owner_exit_code=0,
                 terminal={'phase': 'Succeeded'}, source_hashes_unchanged=True, name='cpu-owner-fixture',
                 native_directory=str(case.native_directory()), native_business=str(native),
                 native_business_sha256=native_sha, qualification_report=str(path), qualification_sha256=report_sha,
                 source_sha256={source: source_sha, str(native): native_sha},
                 source_release_evidence=dict(name='cpu-owner-fixture', live_phase='Succeeded', owner_exit_code=0,
                                              source_count=2, source_mount_verified=True, image_verified=True))
    selected = tmp_path / 'selected.json'
    selected_sha = write(selected, {**report, 'scope': 'Separately selected CPU qualification fixture'})
    owner_path = tmp_path / 'owner.json'
    write(owner_path, owner)
    files = dict(qualification=selected, qualification_submission=owner_path, native_business=native)
    monkeypatch.setattr(type(case), 'evidence', lambda self, *a, **kw: files)
    return case, owner, report, native_sha, selected_sha, files


@pytest.fixture(params=['dense_te_cp2', 'dense_te_cp1_s4096_pp4_det'])
def released_owner(request, tmp_path, monkeypatch):
    return owner_fixture(request.param, tmp_path, monkeypatch)


@pytest.fixture
def released_cp_owner(tmp_path, monkeypatch):
    return owner_fixture('dense_te_cp2', tmp_path, monkeypatch)


def test_historical_report_and_selected_digest_are_distinct(released_owner):
    case, owner, _, native_sha, selected_sha, _ = released_owner
    assert owner['qualification_sha256'] != selected_sha
    wire.require_owner_release(case, owner, 0, native_business_sha=native_sha)
    wire.require_owner_release(case, owner, 'all')
    wire.require_release(case, owner, owner['qualification_sha256'], 0)
    with pytest.raises(ValueError, match='released CPU'):
        wire.require_release(case, owner, selected_sha, 0)


@pytest.mark.parametrize('field,value', [
    ('passed', False), ('passed', 1), ('passed', 'true'), ('execution_completed', False),
    ('execution_completed', 1), ('case', 'other'), ('pilot_steps', None), ('ranks', 99),
    ('steps', 15), ('total_rank_steps', 0), ('native_directory', '/foreign'),
    ('native_business_sha256', 'f' * 64), ('source_sha256', {}), ('initial_states', []),
    ('release_error', {'message': 'release failed'}),
])
def test_owner_report_content_is_checked_after_digest_matches(released_owner, field, value):
    case, owner, report, native_sha, _, _ = released_owner
    report[field] = value
    owner['qualification_sha256'] = write(Path(owner['qualification_report']), report)
    with pytest.raises(ValueError):
        wire.require_owner_release(case, owner, 0, native_business_sha=native_sha)


@pytest.mark.parametrize('field', ['passed', 'execution_completed', 'case', 'ranks', 'steps',
                                 'total_rank_steps', 'native_business_sha256', 'source_sha256'])
def test_owner_report_required_fields_cannot_be_omitted(released_owner, field):
    case, owner, report, native_sha, _, _ = released_owner
    del report[field]
    owner['qualification_sha256'] = write(Path(owner['qualification_report']), report)
    with pytest.raises(ValueError):
        wire.require_owner_release(case, owner, 0, native_business_sha=native_sha)


@pytest.mark.parametrize('fault', ['release error', 'changed sources', 'missing sources', 'source mismatch',
                                 'native source mismatch', 'missing release evidence', 'failed release evidence',
                                 'digest mismatch', 'missing report', 'invalid JSON', 'non-object JSON'])
def test_owner_release_refuses_incomplete_evidence(released_owner, fault):
    case, owner, report, native_sha, _, _ = released_owner
    if fault == 'release error':
        owner['release_error'] = {'message': 'release failed'}
    elif fault == 'changed sources':
        owner['source_hashes_unchanged'] = 1
    elif fault == 'missing sources':
        owner.pop('source_sha256')
    elif fault == 'source mismatch':
        owner['source_sha256'].update({p: 'e' * 64 for p in report['source_sha256']})
    elif fault == 'native source mismatch':
        owner['source_sha256'][owner['native_business']] = 'f' * 64
    elif fault == 'missing release evidence':
        owner.pop('source_release_evidence')
    elif fault == 'failed release evidence':
        owner['source_release_evidence']['live_phase'] = 'Failed'
    elif fault == 'digest mismatch':
        owner['qualification_sha256'] = 'f' * 64
    elif fault == 'missing report':
        owner['qualification_report'] += '.missing'
    elif fault == 'invalid JSON':
        Path(owner['qualification_report']).write_text('{')
        owner['qualification_sha256'] = sha256(b'{').hexdigest()
    else:
        owner['qualification_sha256'] = write(Path(owner['qualification_report']), [])
    with pytest.raises(ValueError):
        wire.require_owner_release(case, owner, 0, native_business_sha=native_sha)


@pytest.mark.parametrize('rank', [-1, 999, True, '0'])
def test_owner_release_refuses_invalid_consumer_rank(released_owner, rank):
    case, owner, _, native_sha, _, _ = released_owner
    with pytest.raises(ValueError, match='consumer rank'):
        wire.require_owner_release(case, owner, rank, native_business_sha=native_sha)


def test_owner_native_digest_must_match_selected_native(released_owner):
    case, owner, _, _, _, files = released_owner
    with pytest.raises(ValueError, match='native business digest'):
        wire.require_owner_release(case, owner, 0, native_business_sha='f' * 64)
    write(files['native_business'], {'case': case.name, 'scope': 'different native bytes'})
    with pytest.raises(ValueError, match='native business digest'):
        wire.require_owner_release(case, owner, 0)


@pytest.mark.parametrize('fault', ['wrong rank', 'missing rank', 'wrong group', 'short window',
                                 'wrong pilot', 'wrong native', 'missing source', 'wrong source', 'wrong protocol'])
def test_historical_cp_wire_inventory_must_match_case_window(released_cp_owner, fault):
    case, owner, report, native_sha, _, _ = released_cp_owner
    manifest = report['context_manifest']
    if fault == 'wrong rank':
        manifest['ranks'][0]['rank'] = 1
    elif fault == 'missing rank':
        manifest['ranks'].pop()
    elif fault == 'wrong group':
        manifest['ranks'][0]['group'] = [2, 3]
    elif fault == 'short window':
        manifest['ranks'][0]['steps'].pop()
    elif fault == 'wrong pilot':
        manifest['pilot_steps'] = None
    elif fault == 'wrong native':
        manifest['native_business_sha256'] = 'f' * 64
    elif fault == 'missing source':
        manifest['sources'] = {}
    elif fault == 'wrong source':
        manifest['sources'] = {'unknown_source.py': 'f' * 64}
    else:
        manifest['protocol'] = 'other'
    owner['qualification_sha256'] = write(Path(owner['qualification_report']), report)
    with pytest.raises(ValueError):
        wire.require_owner_release(case, owner, 0, native_business_sha=native_sha)


@pytest.mark.parametrize('name,pilot', [('dense_te_cp2', None), ('dense_te_cp2', 2),
                                      ('dense_te_cp1_s4096_pp4_det', 2), ('dense_te_cp2_s4096_pp4_det', 2)])
def test_actual_historical_release_schema_remains_valid(name, pilot):
    case = get_case(name)
    if pilot is not None:
        case = case.operand_window(pilot)
    files = case.evidence()
    owner = json.loads(files['qualification_submission'].read_bytes())
    native_sha = sha256(files['native_business'].read_bytes()).hexdigest()
    wire.require_owner_release(case, owner, 'all', native_business_sha=native_sha)


def diagnostic(case, qualified, qualification_sha):
    from context_budget import PROTOCOL
    return dict(case=case.name, rank=0, timing_mode='nvtx', passed=True, execution_completed=True,
                pilot_steps=case.pilot_steps, recorded_steps=case.steps, warmup_steps=case.steps - 1,
                budget_diagnostic=dict(protocol=PROTOCOL, CUDA_DEVICE_MAX_CONNECTIONS='1', run='1' * 32,
                                       manifest=wire.seal(qualified['context_manifest']),
                                       qualification_sha256=qualification_sha))


def test_cp_budget_binds_selected_report_and_historical_owner_separately(released_cp_owner):
    from context_budget import replay_identity
    case, owner, _, _, selected_sha, files = released_cp_owner
    selected = json.loads(files['qualification'].read_bytes())
    report = diagnostic(case, selected, selected_sha)
    assert selected_sha != owner['qualification_sha256']
    assert replay_identity(report, case, report_only=True) == report['budget_diagnostic']
    report['budget_diagnostic']['qualification_sha256'] = owner['qualification_sha256']
    with pytest.raises(ValueError, match='changed operand qualification'):
        replay_identity(report, case, report_only=True)


def test_cp_budget_refuses_different_selected_native_even_with_resealed_manifest(released_cp_owner):
    from context_budget import replay_identity
    case, _, _, _, _, files = released_cp_owner
    selected = json.loads(files['qualification'].read_bytes())
    selected['native_business_sha256'] = selected['context_manifest']['native_business_sha256'] = 'f' * 64
    selected_sha = write(files['qualification'], selected)
    with pytest.raises(ValueError, match='changed operand qualification'):
        replay_identity(diagnostic(case, selected, selected_sha), case, report_only=True)


def test_strict_fit_preserves_cp_and_non_cp_release_binding(released_owner, monkeypatch):
    from run_fit_screen_child import check_strict_replay
    case, owner, report, native_sha, selected_sha, files = released_owner
    native = dict(case=case.name, pilot_steps=case.pilot_steps, execution_completed=True,
                  qualified_native_operands=True, total_rank_steps=case.world * case.steps,
                  ranks=[dict(rank=i) for i in range(case.world)])
    qualified = deepcopy(report)
    selected = {files['qualification']: qualified, files['native_business']: native,
                files['qualification_submission']: owner}
    hashes = {str(files['qualification']): selected_sha, str(files['native_business']): native_sha}
    artifact = dict(qualification_sha256=selected_sha, recorded_state_steps=case.steps)
    if not case.context_operands:
        monkeypatch.setattr(wire, 'require_owner_release', lambda *a, **kw: pytest.fail('non-CP used historical owner'))
        with pytest.raises(ValueError, match='released CPU operand report'):
            check_strict_replay(case, 0, artifact, {}, selected.__getitem__, hashes)
    else:
        class OwnerChecked(Exception):
            pass
        original = wire.require_owner_release

        def owner_checked(*args, **kwargs):
            assert kwargs['native_business_sha'] == native_sha
            original(*args, **kwargs)
            raise OwnerChecked

        monkeypatch.setattr(wire, 'require_owner_release', owner_checked)
        monkeypatch.setattr(wire, 'require_release', lambda *a, **kw: pytest.fail('CP used selected release digest'))
        with pytest.raises(OwnerChecked):
            check_strict_replay(case, 0, artifact, {}, selected.__getitem__, hashes)
