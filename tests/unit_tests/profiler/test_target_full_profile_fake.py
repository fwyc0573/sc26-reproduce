"""Full-profile functional gates with deliberately meaningless fake gradient values."""

from copy import deepcopy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
    return importlib.import_module("run_target_full_profile_fake")


def capture(tmp_path, rank=0):
    sample = {"forward_count": 2, "backward_count": 2, "optimizer_count": 1,
        "optimizer": {"update_successful": True, "grad_norm": "inf", "grad_norm_finite": False},
        "gradient_bucket_events": [{"status": "completed", "completion_observed_timestamp_ms": 2,
            "wait_end_timestamp_ms": 3, "data_parallel_world_size": 2}]}
    report = {"execution_completed": True, "rank": rank, "timing_mode": "on", "samples": [sample]}
    trace = tmp_path / "trace.txt"
    stage = rank // 2
    operations = ["send_forward", "recv_backward"] if stage == 0 else ["recv_forward", "send_backward"]
    coarse = [name for name in ("get_batch", "forward_step", "backward_step") for _ in range(2)]
    coarse += ["dp_allreduce", "optimizer_step", "optimizer_step", "optimizer_step"]
    if stage:
        coarse += ["loss_func", "loss_func"]
    sample["commands"] = [dict(name=name) for name in coarse]
    trace.write_text("\n".join(f"rank:{rank}:{name}()" for name in coarse)
                     + "\n" + "\n".join(f"rank:{rank}:{name}()" for name in operations for _ in range(2)))
    expected = {"microbatches": 2, "tp": 1, "dp": 2, "pp": 2}
    return report, trace, expected


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("norm,finite", [("inf", False), ("nan", False), (3.5, True), (0.0, True)])
def test_fake_norm_is_observation_with_complete_work(runner, tmp_path, rank, norm, finite):
    report, trace, expected = capture(tmp_path, rank)
    report["samples"][0]["optimizer"].update(grad_norm=norm, grad_norm_finite=finite)
    before = deepcopy(report)
    result = runner.validate_capture(report, trace, expected, rank)
    assert result["grad_norm"] == norm and result["grad_norm_finite"] is finite
    assert result["gradient_bucket_count"] == 1
    assert result["pipeline_stage"] == rank // 2
    assert result["coarse_records"] == (12 if rank else 10)
    assert result["coarse_trace_counts"]["optimizer_step"] == 3
    assert result["step_counts"]["optimizer_count"] == 1
    assert report == before


@pytest.mark.parametrize("mutation,error", [
    (lambda report: report["samples"][0]["optimizer"].pop("grad_norm"), "produce a gradient norm"),
    (lambda report: report["samples"][0]["optimizer"].update(grad_norm=None), "produce a gradient norm"),
    (lambda report: report["samples"][0]["optimizer"].update(update_successful=False), "optimizer update"),
    (lambda report: report["samples"][0].update(optimizer_count=0), "optimizer update"),
    (lambda report: report["samples"][0].update(backward_count=1), "every admitted"),
    (lambda report: report["samples"].append(deepcopy(report["samples"][0])), "exactly one"),
    (lambda report: report.update(execution_completed=False), "incomplete"),
    (lambda report: report.update(rank=1), "wrong rank"),
    (lambda report: report.update(timing_mode="off"), "operation recording"),
    (lambda report: report["samples"][0].update(gradient_bucket_events=[]), "gradient buckets"),
    (lambda report: report["samples"][0]["gradient_bucket_events"][0].update(status="pending"), "gradient buckets"),
    (lambda report: report["samples"][0]["gradient_bucket_events"][0].update(wait_end_timestamp_ms=None), "gradient buckets"),
])
def test_other_functional_gates_still_reject(runner, tmp_path, mutation, error):
    report, trace, expected = capture(tmp_path)
    mutation(report)
    with pytest.raises(ValueError, match=error):
        runner.validate_capture(report, trace, expected, 0)


def test_pipeline_counts_still_required(runner, tmp_path):
    report, trace, expected = capture(tmp_path)
    trace.write_text("rank:0:send_forward()\n")
    with pytest.raises(ValueError, match="Pipeline communication"):
        runner.validate_capture(report, trace, expected, 0)


def test_norm_observation_survives_a_later_functional_failure(runner, tmp_path):
    report, trace, expected = capture(tmp_path)
    trace.write_text("")
    business = {}
    with pytest.raises(ValueError, match="Pipeline communication"):
        runner.validate_capture(report, trace, expected, 0, business)
    assert business == {"grad_norm": "inf", "grad_norm_finite": False}


@pytest.mark.parametrize("missing_from", ["trace", "report"])
def test_missing_optimizer_reset_record_rejects(runner, tmp_path, missing_from):
    report, trace, expected = capture(tmp_path)
    if missing_from == "trace":
        trace.write_text(trace.read_text().replace("rank:0:optimizer_step()\n", "", 1))
    else:
        report["samples"][0]["commands"].pop()
    with pytest.raises(ValueError, match=f"coarse {missing_from} counts"):
        runner.validate_capture(report, trace, expected, 0)
