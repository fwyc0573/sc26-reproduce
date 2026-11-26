"""Exercise the complete formal analysis orchestration with mocked capture/simulator IO."""

import importlib
from pathlib import Path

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

    def capture(inputs, identity, unused_trace, rank, mode):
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

    def simulate(mode, repetition, ordinal, ranks, value, output):
        assert set(ranks) == set(range(4)) and value == actual[repetition, ordinal]
        calls.append((mode, repetition, ordinal))
        if mode == failure_mode and (repetition, ordinal) == (0, 8):
            raise RuntimeError("retained simulator refusal; do not patch the simulator")
        return {"mode": mode, "repetition": repetition, "ordinal": ordinal,
                "actual_ms": value, "predicted_ms": value}

    monkeypatch.setattr(analysis, "capture_samples", capture)
    monkeypatch.setattr(analysis, "observed_profile", observed)
    monkeypatch.setattr(analysis, "summarize_steps", summarize)
    monkeypatch.setattr(analysis, "event_totals", lambda sample: {phase: 3.0 if phase == "total" else 1.0 for phase in analysis.PHASES})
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
from tests.unit_tests.profiler.test_target_dense_timing_matrix import replay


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
