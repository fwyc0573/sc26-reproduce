"""Exercise the complete formal analysis orchestration with mocked capture/simulator IO."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
    return importlib.import_module("analyze_target_dense_q6")


def reference():
    return {"repetitions": [{"repetition": repetition, "complete_steps": True, "orphan_correlation_count": 0,
        "ranks": [{"rank": rank, "samples": [{"ordinal": ordinal, "qualified": True, "compute": {"active_ms": 3.0},
            "phases": {phase: {"active_ms": 1.0} for phase in ("forward", "backward", "optimizer")}}
            for ordinal in range(5, 15)]} for rank in range(4)]} for repetition in range(3)]}


@pytest.mark.parametrize("failure_mode", [None, "event_on", "active_on_nvtx"])
def test_all_rank_sample_pairing_modes_and_failure_preservation(analysis, monkeypatch, tmp_path, failure_mode):
    matrix = {"commands": [{"repetition": repetition, "rank": rank, "mode": mode,
        "rank_business": (repetition, rank, mode), "trace": "unused", "profile": (repetition, rank, mode)}
        for repetition in range(3) for rank in range(4) for mode in ("on", "nvtx", "on_nvtx")]}
    actual = {(repetition, ordinal): 100 + 10 * repetition + ordinal for repetition in range(3) for ordinal in range(5, 15)}

    def capture(inputs, identity, unused_trace, rank, mode, *, case):
        assert case == "dense"
        return {"samples": [{"ordinal": ordinal} for ordinal in range(15)]}, {ordinal: [f"rank:{rank}:sample{ordinal}"] for ordinal in range(5, 15)}

    def observed(inputs, identity, database, output):
        repetition, rank, mode = identity
        return {"steps": [{"label": f"dense_native_sample|rank={rank}|sample={ordinal}",
            "ordinal": ordinal, "rank": rank} for ordinal in range(15)]}

    def summarize(observed, *args, **kwargs):
        rank = observed["steps"][0]["rank"]
        native_rank = reference()["repetitions"][0]["ranks"][rank]
        return {"ranks": [native_rank], "orphan_correlation_count": 0}

    calls = []

    def simulate(mode, repetition, ordinal, ranks, value, output, *, case):
        assert case == "dense"
        assert set(ranks) == set(range(4)) and value == actual[repetition, ordinal]
        calls.append((mode, repetition, ordinal))
        if mode == failure_mode and (repetition, ordinal) == (0, 8):
            raise RuntimeError("retained simulator refusal; do not patch the simulator")
        return {"mode": mode, "repetition": repetition, "ordinal": ordinal,
                "actual_ms": value, "predicted_ms": value}

    def event_totals(sample, *, case):
        assert case == "dense"
        return {phase: 3.0 if phase == "total" else 1.0 for phase in analysis.PHASES}

    monkeypatch.setattr(analysis, "capture_samples", capture)
    monkeypatch.setattr(analysis, "observed_profile", observed)
    monkeypatch.setattr(analysis, "summarize_steps", summarize)
    monkeypatch.setattr(analysis, "event_totals", event_totals)
    monkeypatch.setattr(analysis, "convert_trace", lambda lines, step: (lines, {}))
    monkeypatch.setattr(analysis, "simulate_sample", simulate)
    result = analysis.analyze_formal(None, matrix, reference(), actual, tmp_path)
    assert len(calls) == 90 and len(result["compute"]["rows"]) == 48
    assert len(result["explanatory_compute"]) == 96 and result["compute"]["passed"]
    assert len(result["simulation_samples"]) == (90 if failure_mode is None else 89)
    if failure_mode is None:
        assert result["steps"]["passed"] and len(result["steps"]["rows"]) == 9
    else:
        assert result["simulation_failures"][0]["mode"] == failure_mode
        assert len(result["steps"]["rows"]) == 8
        assert result["steps"]["passed"] is (failure_mode != "event_on")
        assert any("simulator unchanged" in item for item in result["limitations"])


# Reuse the producer/terminal fixture, so comparison reads the same release the launcher admitted.
from tests.unit_tests.profiler.test_target_dense_timing_matrix import capture, producer_capture, replay


@pytest.mark.parametrize("case_name", ["dense", "dense_te_cp1"])
@pytest.mark.parametrize("mode", ["on", "on_nvtx"])
def test_capture_samples_groups_all_three_optimizer_commands(analysis, tmp_path, case_name, mode):
    case = analysis.get_case(case_name)
    row = {"rank": 0, "mode": mode, "case": case.name,
           "expected": analysis.timing.expected_counts(0, mode, case)}
    business, _ = capture(row)
    business["case"] = case.name
    business["samples"], lines = producer_capture(case, mode, 5)
    business_path, trace_path = tmp_path / "business.json", tmp_path / "rank0.txt"
    analysis.timing.write_json(business_path, business)
    trace_path.write_text("\n".join(lines) + "\n")
    inputs = analysis.Inputs(tmp_path)
    inputs.expected = {str(path): analysis.sha256(path) for path in (business_path, trace_path)}

    observed, grouped = analysis.capture_samples(inputs, business_path, trace_path, 0, mode, case=case.name)

    assert observed == business
    assert sorted(grouped) == list(range(5, 15))
    optimizer_uids = set()
    for ordinal, sample in enumerate(observed["samples"][5:], start=5):
        assert sample["optimizer_count"] == 1
        optimizer = [command for command in sample["commands"] if command["name"] == "optimizer_step"]
        assert len(optimizer) == 3
        parsed = [analysis.timing.trace_parser()(line) for line in grouped[ordinal]]
        optimizer_fields = [fields for _, name, fields in parsed if name == "optimizer_step"]
        assert [fields["batch_id"] for fields in optimizer_fields] == list(range(3 * (ordinal - 5), 3 * (ordinal - 4)))
        assert [line for line in grouped[ordinal] if ":optimizer_step(" in line] == [command["trace"] for command in optimizer]
        optimizer_uids.update(fields["cmd_uid"] for fields in optimizer_fields)
        assert analysis.event_totals(sample, case=case.name)["optimizer"] == sum(command["duration_ms"] for command in optimizer)
    assert len(optimizer_uids) == 30


def test_complete_released_attempts_feed_formal_comparison(analysis, replay, tmp_path, monkeypatch):
    r = replay.complete()
    native_marker = replay.case.native_timing_marker
    launcher = importlib.import_module("submit_target_dense_q6_analysis")
    monkeypatch.setattr(launcher, "verify_sources", lambda hashes: all(launcher.sha256(p) == h for p, h in hashes.items()))
    plan = launcher.prepare_plan("formal", "result", replay.path, replay.task, native_marker=native_marker, matrix_sha256=r.sha)
    selected = plan["replay_release"]
    assert selected == r.resolve("formal", native_marker)
    assert all(plan["source_sha256"][p] == h for p, h in selected["chain"].items())
    assert len(selected["placements"]) == 6 and len(selected["commands"]) == 24
    for rank in range(2):
        assert [(row["repetition"], row["mode"]) for row in selected["commands"] if row["rank"] == rank] == [
            (rep, mode) for rep in range(3) for mode in replay.timing.MODES]
    assert all("/attempt1/" in row["trace"] for row in selected["commands"] if (row["rank"], row["repetition"]) == (0, 1))
    inputs = analysis.Inputs(replay.cloud)
    inputs.expected = selected["artifacts"]
    native = reference()
    for row in native["repetitions"]:
        row["ranks"] = row["ranks"][:2]

    def observed(inputs, profile, database, destination):
        inputs.bind(profile)  # producer digest at the consumer
        rank = int(next(p for p in Path(profile).parts if p in ("rank0", "rank1"))[-1])
        return {"steps": [{"label": f"dense_native_sample|rank={rank}|sample={i}", "rank": rank} for i in range(15)]}

    def summarize(profile, *args, **kwargs):
        return {"ranks": [native["repetitions"][0]["ranks"][profile["steps"][0]["rank"]]], "orphan_correlation_count": 0}

    monkeypatch.setattr(analysis, "observed_profile", observed)
    monkeypatch.setattr(analysis, "summarize_steps", summarize)
    monkeypatch.setattr(analysis, "convert_trace", lambda lines, step: (lines, {}))
    monkeypatch.setattr(analysis, "simulate_sample", lambda mode, rep, i, ranks, value, output, **kw: {
        "mode": mode, "repetition": rep, "ordinal": i, "actual_ms": value, "predicted_ms": value})
    actual = {(rep, i): 100 + i + rep for rep in range(3) for i in range(5, 15)}
    result = analysis.analyze_formal(inputs, {**replay.plan, "commands": selected["commands"]}, native, actual, tmp_path)
    assert len(result["compute"]["rows"]) == 24 and len(result["simulation_samples"]) == 90
    assert result["compute"]["passed"] and result["steps"]["passed"]
    assert all(row["relative_error"] == 0 for row in result["compute"]["rows"])


def test_prediction_manifest_seals_inventory_but_formal_requires_all_cells(analysis, tmp_path):
    candidates = [{'name': None, 'policy': None, 'holdout_passed': True}]
    inventory = analysis.prediction_sample_inventory(candidates)
    payload = {
        'schema_version': 1,
        'case': 'dense_te_cp1_s4096_pp4_det',
        'fake_compute': {'repetitions': []},
        'explanatory_compute': [],
        'cells': [{**identity, 'status': 'FAILED',
                   'failure': {'type': 'RuntimeError', 'message': 'retained simulator refusal'}}
                  for identity in inventory],
        'sample_inventory': inventory,
        'input_sha256': {},
        'limitations': ['diagnostic failure retained'],
    }
    plan = {
        'case': payload['case'],
        'matrix_sha256': 'm' * 64,
        'replay_release': {'commands': [], 'chain': {}, 'artifacts': {}},
        'source_sha256': {},
        'attention_budget': None,
    }
    manifest_path, manifest_sha256, manifest = analysis.seal_predictions(tmp_path, plan, payload, candidates)

    assert manifest['manifest_sealed'] is True
    assert manifest['prediction_inventory_complete'] is True
    assert manifest['execution_completed'] is True
    assert manifest['all_cells_succeeded'] is False
    loaded_manifest, loaded_payload = analysis.prediction_manifest(
        manifest_path, manifest_sha256, case=payload['case'],
        matrix_sha256=plan['matrix_sha256'],
        replay_release_sha256=analysis.json_sha256(plan['replay_release']))
    assert loaded_manifest == manifest and loaded_payload == payload
    with pytest.raises(ValueError, match='every prediction cell to succeed'):
        analysis.prediction_manifest(
            manifest_path, manifest_sha256, case=payload['case'],
            matrix_sha256=plan['matrix_sha256'],
            replay_release_sha256=analysis.json_sha256(plan['replay_release']),
            require_all_succeeded=True)


def test_candidate_simulations_use_disjoint_output_directories(analysis, monkeypatch, tmp_path):
    def prepare(lines_by_rank, directory, case):
        directory.mkdir(parents=True, exist_ok=False)
        traces = directory / 'traces'
        schedule = directory / 'schedule'
        traces.mkdir()
        schedule.mkdir()
        return traces, schedule

    def run(command, **kwargs):
        report = Path(command[command.index('--report') + 1])
        report.write_text('{"execution_completed": true, "backend": "analytical", "distributed_step_ms": 1.0}\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(analysis, 'prepare_sample', prepare)
    monkeypatch.setattr(analysis.subprocess, 'run', run)
    rows = {rank: [] for rank in range(4)}
    first = analysis.simulate_sample('event_on', 0, 5, rows, None, tmp_path,
                                     case='dense', candidate='lane_a')
    second = analysis.simulate_sample('event_on', 0, 5, rows, None, tmp_path,
                                      case='dense', candidate='lane_b')
    assert Path(first['simulation']).parent.parent.parent.name == 'candidate_lane_a'
    assert Path(second['simulation']).parent.parent.parent.name == 'candidate_lane_b'
    assert first['simulation'] != second['simulation']


def test_prediction_aggregates_real_orphan_counts_and_unqualifies_compute(analysis, monkeypatch, tmp_path):
    case = type('Case', (), {
        'name': 'dense', 'world': 1, 'context_operands': None,
        'acceptance_contract': 'empirical-launch-active-v1', 'family': 'dense',
    })()
    monkeypatch.setattr(analysis, 'get_case', lambda name='dense': case)
    matrix = {'commands': [
        {'repetition': repetition, 'rank': 0, 'mode': mode,
         'rank_business': (repetition, mode), 'trace': (repetition, mode),
         'profile': (repetition, mode)}
        for repetition in range(3) for mode in ('on', 'on_nvtx')
    ]}

    def capture(inputs, business, trace, rank, mode, case_name):
        return ({'samples': [{'ordinal': ordinal} for ordinal in range(15)]},
                {ordinal: [f'rank:{rank}:sample={ordinal}'] for ordinal in range(5, 15)})

    def profile(inputs, identity, database, destination):
        repetition, mode = identity
        return {'steps': [
            {'label': f'dense_native_sample|rank=0|sample={ordinal}', 'rank': 0}
            for ordinal in range(15)
        ], 'repetition': repetition, 'mode': mode}

    policy = {"case": case.name, "capture_kind": "fake"}

    def summarize(observed, *args, **kwargs):
        assert kwargs["residual_policy"] is policy
        orphan_count = observed['repetition'] + 1
        samples = [{
            'ordinal': ordinal, 'qualified': True,
            'compute': {'active_ms': 2.0},
            'phases': {phase: {'active_ms': 1.0} for phase in ('forward', 'backward', 'optimizer')},
        } for ordinal in range(5, 15)]
        return {'ranks': [{'rank': 0, 'samples': samples}],
                'orphan_correlation_count': orphan_count}

    monkeypatch.setattr(analysis, 'capture_samples', capture)
    monkeypatch.setattr(analysis, 'observed_profile', profile)
    monkeypatch.setattr(analysis, 'summarize_steps', summarize)
    monkeypatch.setattr(analysis, 'event_totals', lambda sample, **kwargs: {
        'total': 2.0, 'forward': 1.0, 'backward': 1.0, 'optimizer': 0.0})
    monkeypatch.setattr(analysis, 'simulate_sample', lambda *args, **kwargs: {
        'predicted_ms': 1.0,
        'simulation': str(tmp_path / 'simulation.json'),
        'simulation_sha256': '0' * 64,
    })
    inputs = type('Inputs', (), {'sources': {}})()
    result = analysis.predict_empirical(inputs, matrix, tmp_path / 'prediction', {
        'case': case.name, 'matrix_sha256': 'm' * 64,
        'replay_release': {'commands': [], 'chain': {}, 'artifacts': {}},
        'source_sha256': {}, 'attention_budget': None}, policy)

    payload = analysis.read_json(Path(result['prediction_manifest']).with_name('prediction.json'))
    repetitions = payload['fake_compute']['repetitions']
    assert [row['orphan_correlation_count'] for row in repetitions] == [1, 2, 3]
    assert [row['ranks'][0]['orphan_correlation_count'] for row in repetitions] == [1, 2, 3]
    assert all(row['qualified_compute'] is False for row in repetitions)
    assert result['prediction_complete'] is True


def test_acceptance_opening_digest_and_bindings_are_rechecked(analysis, tmp_path):
    bindings = {
        'prediction_manifest_sha256': 'p' * 64,
        'native_reference_sha256': 'n' * 64,
        'replay_selection_sha256': 'r' * 64,
        'comparison_plan_sha256': 'c' * 64,
    }
    path = tmp_path / 'acceptance-opening.json'
    written = analysis.write_acceptance_opening(path, **bindings)
    loaded = analysis.read_acceptance_opening(path, bindings, expected_sha256=written['sha256'])
    assert loaded['path'] == str(path)
    assert loaded['sha256'] == written['sha256']
    path.write_text(path.read_text().replace('"prediction_manifest_sha256": "' + 'p' * 64,
                                             '"prediction_manifest_sha256": "' + 'q' * 64))
    with pytest.raises(ValueError, match='Acceptance opening changed'):
        analysis.read_acceptance_opening(path, bindings, expected_sha256=written['sha256'])


def test_formal_comparison_rejects_retained_failed_prediction_cells(analysis):
    with pytest.raises(ValueError, match='all-succeeded prediction manifest'):
        analysis.compare_frozen_predictions(
            None, {}, None, {},
            {'cells': [{'status': 'FAILED'}]},
            {'all_cells_succeeded': False}, case_name='dense')
