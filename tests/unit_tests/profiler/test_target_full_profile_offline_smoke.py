"""B.4 stage replication through the actual offline scheduler on CPU."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def simulator(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SIMULATOR_HARDWARE_TYPE", "H800_SXM")
    return importlib.import_module("simulate_trace_step")


def stage_trace(path, rank, *, microbatches=4, overlay=True, optimizer_resets=True):
    """Use capture fields, nonzero microbatch IDs and a separate finalize counter."""
    stage = rank // 2
    lines = []
    timestamp = 1000.0

    def append(name, duration, batch, state, **extra):
        nonlocal timestamp
        timestamp += duration
        fields = dict(stage_id=stage, batch_id=batch, mg_state=state, duration=duration,
                      timestamp=timestamp, cmd_uid=f"{name}-r{rank}-{batch}", sub_operations=[])
        fields.update(extra)
        if name == "ddp_grad_comm":
            for key in ("batch_id", "cmd_uid", "sub_operations"):
                fields.pop(key)
        lines.append(f"rank:{rank}:{name}(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")")

    if optimizer_resets:
        append("optimizer_step", .2, 0, None)
        append("optimizer_step", .3, 1, None)
    for batch in range(100, 100 + microbatches):
        if stage:
            append("recv_forward", .01, batch, "steady", group_kind="pp",
                   input__shape=[8, 1, 16], input__dtype="torch.float32")
        append("get_batch", .1, batch, "steady")
        append("forward_step", 2, batch, "steady")
        if stage:
            append("loss_func", .1, batch, "steady")
        append("backward_step", 4, batch, "cooldown")
        if batch == 100 + microbatches - 1 and overlay:
            append("ddp_grad_comm", .02, batch, "cooldown", comm_uid=f"bucket-r{rank}",
                   iter=25, group_kind="dp", comm_func="allreduce", buffer_id=0, bucket_id=0,
                   bucket_offset=0, bucket_numel=10000000, bucket_numel_unpadded=9999999,
                   param_count=1, trigger_cmd_uid=f"backward_step-r{rank}-{batch}",
                   trigger_op="backward_step", trigger_batch_id=batch,
                   compute_launch_offset_ms=1., trigger_timestamp_ms=timestamp - 4, launch_timestamp_ms=timestamp - 3,
                   launch_return_timestamp_ms=timestamp - 2.99,
                   completion_observed_timestamp_ms=timestamp,
                   timing_domain="actual", metadata_only=False, status="completed",
                   logical_stream_role="dp_comm", grad_dtype="torch.float32",
                   group_ranks=[rank, rank + 1], data_parallel_world_size=2,
                   wait_cmd_uid=f"dp_allreduce-r{rank}-25")
        if stage:
            append("send_backward", .01, batch, "cooldown", group_kind="pp",
                   input__shape=[8, 1, 16], input__dtype="torch.float32")
    wait = dict(op_semantics="wait_flush_only") if overlay else {}
    append("dp_allreduce", .2, 25, "finalize", group_kind="dp",
           input__shape=[10000000], input__dtype="torch.float32", **wait)
    append("optimizer_step", .5, 2 if optimizer_resets else 25, "finalize", sub_operations=[
        "trace_src_func=all_reduce,duration=0.01,timestamp=2000.0,input__shape=[1],"
        "input__dtype=torch.float32,group=mp,group_ranks=[0, 896],comm_func=allreduce"])

    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("optimizer_resets", [False, True])
def test_actual_stage_scheduler_consumes_all_microbatches(simulator, tmp_path, rank, optimizer_resets):
    overlay = True
    source = stage_trace(tmp_path / "source.txt", rank, overlay=overlay, optimizer_resets=optimizer_resets)
    original = source.read_bytes()
    result = simulator.simulate_replicated_stage_smoke(
        source, tmp_path / "offline", source_rank=rank, microbatches=4)
    assert result["scope"] == "single_gpu_fake_capture_stage_replicated_offline_sim_smoke"
    assert result["formal_timing_fidelity"] is False
    assert result["execution_completed"] and result["no_pending_work"]
    assert result["completed_ranks"] == [0, 1]
    assert result["overlap_mode"] == ("on" if overlay else "off")
    assert result["source_trace_sha256"] == hashlib.sha256(original).hexdigest()
    assert source.read_bytes() == original
    for row in result["ranks"]:
        assert all(row["counts"][name] == 4 for name in ("get_batch", "forward_step", "backward_step"))
        optimizers = [op for op in row["compute"] if op["name"] == "optimizer_step"]
        expected_ids = [0, 1, 2] if optimizer_resets else [25]
        assert row["counts"]["optimizer_step"] == len(expected_ids)
        assert [op["cmd_uid"] for op in optimizers] == [f"optimizer_step-r{rank}-{i}" for i in expected_ids]
        assert [op["batch_id"] for op in optimizers] == expected_ids
        assert [op["duration"] for op in optimizers] == pytest.approx([.2, .3, .5] if optimizer_resets else [.5])
        assert row["counts"].get("loss_func", 0) == (4 if rank else 0)
        buckets = [op for op in row["communication"] if op.get("trace_metadata")]
        assert len(buckets) == int(overlay)
        if overlay:
            metadata = buckets[0]["trace_metadata"]
            backward = next(op for op in row["compute"] if op["cmd_uid"] == metadata["trigger_cmd_uid"])
            assert backward["batch_id"] == metadata["trigger_batch_id"] == 3
            assert backward["cmd_uid"] == f"backward_step-r{rank}-103"
            assert metadata["wait_cmd_uid"] == f"dp_allreduce-r{rank}-25"
    report = json.loads((tmp_path / "offline/simulation.json").read_text())
    assert report == result


def test_partial_microbatch_selection_rejects_instead_of_dropping_bucket_trigger(simulator, tmp_path):
    source = stage_trace(tmp_path / "source.txt", 0)
    with pytest.raises(ValueError, match="microbatch"):
        simulator.simulate_replicated_stage_smoke(source, tmp_path / "offline", source_rank=0, microbatches=1)


@pytest.mark.parametrize("rank", [0, 2])
def test_coarse_trace_with_collective_metadata_completes(simulator, tmp_path, rank):
    source = stage_trace(tmp_path / "source.txt", rank, overlay=False)
    result = simulator.simulate_replicated_stage_smoke(
        source, tmp_path / "offline", source_rank=rank, microbatches=4)
    assert result["execution_completed"] and result["no_pending_work"]
    for row in result["ranks"]:
        reduction, = [op for op in row["communication"] if op["name"] == "dp_allreduce"]
        assert reduction["duration"] > 0
        update = [op for op in row["compute"] if op["name"] == "optimizer_step"][-1]
        assert update["join_time"] >= reduction["finish_time"]


@pytest.mark.parametrize("field,value,error", [
    ("trigger_cmd_uid", "absent", "trigger_cmd_uid"),
    ("trigger_batch_id", 102, "trigger identity"),
    ("wait_cmd_uid", "absent", "wait_cmd_uid"),
])
def test_bucket_identity_is_not_silently_repaired(simulator, tmp_path, field, value, error):
    source = stage_trace(tmp_path / "source.txt", 0)
    lines = source.read_text().splitlines()
    for i, line in enumerate(lines):
        name, fields = simulator._trace_parent(line, 0)
        if name == "ddp_grad_comm":
            fields[field] = value
            lines[i] = "rank:0:ddp_grad_comm(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
    source.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=error):
        simulator.simulate_replicated_stage_smoke(source, tmp_path / "offline", source_rank=0, microbatches=4)


def test_submission_manifest_covers_loaded_simulator_and_path_loaded_capture(simulator, monkeypatch):
    submit = importlib.import_module("submit_target_full_profile_fake")
    sources = submit.source_hashes()
    required = [
        ROOT / "megatron/profiler/cp_primitives.py",
        ROOT / "megatron/profiler/core020_capture.py",
        ROOT / "megatron/profiler/cmd.py",
        INTEGRATION / "simulate_trace_step.py",
        INTEGRATION / "run_target_full_profile_fake.py",
        ROOT / "megatron-sim-engine/src/core/simu_engine.py",
        ROOT / "megatron-sim-engine/src/core/megatron_trace.py",
        ROOT / "megatron-sim-engine/src/core/cc_backend/analytical_backend.py",
        ROOT / "megatron-sim-engine/src/core/cc_backend/collective_sim_backend.py",
        ROOT / "megatron-sim-engine/src/core/static_graphs/sim_parallel_state.py",
    ]
    assert all(sources[str(path)] == hashlib.sha256(path.read_bytes()).hexdigest() for path in required)
    assert str(INTEGRATION / "context_readiness.py") not in sources
    assert str(ROOT / "megatron-sim-engine/src/core/simu_engine1.py") not in sources
    assert str(INTEGRATION / "target_timing_resource_approvals.py") not in sources
    original = simulator.sha256

    def changed(raw):
        return original(raw + b"\n")

    monkeypatch.setattr(simulator, "sha256", changed)
    changed_sources = simulator.simulator_source_hashes()
    assert changed_sources[str(ROOT / "megatron-sim-engine/src/core/simu_engine.py")] != sources[
        str(ROOT / "megatron-sim-engine/src/core/simu_engine.py")]


@pytest.mark.parametrize("wait_semantics", [False, True])
def test_finalize_bucket_rejects_missing_wait_semantics_or_invalid_launch(simulator, tmp_path, wait_semantics):
    source = stage_trace(tmp_path / "source.txt", 2)
    lines = source.read_text().splitlines()
    for i, line in enumerate(lines):
        name, fields = simulator._trace_parent(line, 2)
        if name == "ddp_grad_comm":
            fields.update(trigger_cmd_uid="dp_allreduce-r2-25", trigger_op="dp_allreduce", trigger_batch_id=25)
            lines[i] = "rank:2:ddp_grad_comm(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
        elif name == "dp_allreduce" and not wait_semantics:
            fields.pop("op_semantics")
            lines[i] = "rank:2:dp_allreduce(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
    source.write_text("\n".join(lines) + "\n")
    error = (r"invalid compute_launch_offset_ms=1.0.*captured duration=0.2" if wait_semantics
             else "Unconsumed DDP overlap trace overlay")
    with pytest.raises(ValueError, match=error):
        simulator.simulate_replicated_stage_smoke(source, tmp_path / "offline", source_rank=2, microbatches=4)


@pytest.mark.parametrize("case,rank,microbatches", [("gpt175b", 0, 48), ("qwen3_a30b", 2, 32)])
def test_worker_passes_admitted_microbatches_into_actual_simulator(
        simulator, monkeypatch, tmp_path, case, rank, microbatches):
    """Replace GPU capture only; run the worker's validation and actual CPU simulator."""
    from types import SimpleNamespace
    import sys

    runner = importlib.import_module("run_target_full_profile_fake")
    output = tmp_path / "worker"
    target = tmp_path / "target"
    identity_path = tmp_path / "identity.json"
    identity = {"commit": "685fb8bd970185e9ac3283fe32a5d6667bf4b268", "extracted_path": str(target)}
    identity_path.write_text(json.dumps(identity))
    expected = dict(world_size=4, dp=2, tp=1, pp=2, ep=1, layers=4, hidden=16, experts=0,
                    seq=8, batch=2 * microbatches, microbatches=microbatches, ranks=[rank],
                    recompute_granularity=None, recompute_method=None, recompute_num_layers=None)
    configuration_path = tmp_path / "configuration.json"
    configuration = dict(target_commit=identity["commit"], target_source_sha256={}, cases={case: {
        "expected": expected, "target_sample_argv": [str(target / "pretrain_gpt.py"),
                                                     "--fake-process-group", "--overlap-grad-reduce"]}})
    configuration_path.write_text(json.dumps(configuration))
    qualification_path = tmp_path / "qualification.json"
    qualification = dict(passed=True, execution_completed=True, target_commit=identity["commit"],
                         target_source=str(target), target_source_sha256={},
                         configuration_sha256=runner.sha256(configuration_path),
                         cases=[dict(case=case, all_ranks_passed=True, ranks=[dict(expected, rank=rank)])])
    qualification_path.write_text(json.dumps(qualification))
    submission_path = tmp_path / "submission.json"
    submission = dict(target_identity=str(identity_path), target_identity_sha256=runner.sha256(identity_path),
                      configuration_sha256=runner.sha256(configuration_path),
                      qualification_sha256=runner.sha256(qualification_path), target_commit=identity["commit"],
                      case=case, rank=rank, world_size=4, output_directory=str(output),
                      submission_report=str(submission_path), source_sha256={str(identity_path): runner.sha256(identity_path)})
    submission_path.write_text(json.dumps(submission))
    # Keep all writes local while exercising the worker's cloud-path validation seam.
    relative_to = Path.relative_to

    def local_output(self, *other):
        if self == output and other == (Path("/mnt/codesign-exp/ycfeng"),):
            return relative_to(self, tmp_path)
        return relative_to(self, *other)

    monkeypatch.setattr(Path, "relative_to", local_output)
    monkeypatch.setattr(runner, "collect_worker_runtime", lambda source: {"test_cpu_capture": True})
    monkeypatch.setattr(runner, "validate_worker_runtime", lambda *args: None)

    def capture_command(*args, **kwargs):
        trace = stage_trace(output / f"rank{rank}.txt", rank, microbatches=microbatches)
        if rank == 0:
            with trace.open("a") as stream:
                for _ in range(microbatches):
                    stream.write(f"rank:{rank}:send_forward()\nrank:{rank}:recv_backward()\n")
        commands = [dict(name=name) for line in trace.read_text().splitlines()
                    for name, _ in [simulator._trace_parent(line, rank)]
                    if name in {"get_batch", "forward_step", "backward_step", "loss_func",
                                "optimizer_step", "dp_allreduce"}]
        sample = dict(forward_count=microbatches, backward_count=microbatches, optimizer_count=1,
                      commands=commands,
                      optimizer=dict(update_successful=True, grad_norm="inf", grad_norm_finite=False),
                      gradient_bucket_events=[dict(status="completed", completion_observed_timestamp_ms=1,
                                                   wait_end_timestamp_ms=2, data_parallel_world_size=2)])
        (output / f"rank{rank}.json").write_text(json.dumps(dict(
            execution_completed=True, rank=rank, timing_mode="on", samples=[sample])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", capture_command)
    monkeypatch.setattr(sys, "argv", [str(INTEGRATION / "run_target_full_profile_fake.py"),
        "--configuration", str(configuration_path), "--cpu-qualification", str(qualification_path),
        "--case", case, "--rank", str(rank), "--output-directory", str(output),
        "--submission-report", str(submission_path)])
    assert runner.main() == 0
    business = json.loads((output / "business.json").read_text())
    assert business["passed"] and business["execution_completed"] and business["source_hashes_unchanged"]
    assert business["scope"] == "single_gpu_fake_capture_stage_replicated_offline_sim_smoke"
    assert business["formal_timing_fidelity"] is False
    offline = business["offline_simulation"]
    assert offline["microbatches"] == microbatches
    assert offline["overlap_mode"] == "on" and offline["no_pending_work"]
    assert all(row["counts"]["backward_step"] == microbatches for row in offline["ranks"])

    expected_coarse = (4 if rank else 3) * microbatches + 4
    assert business["coarse_records"] == expected_coarse
    assert business["coarse_trace_counts"]["optimizer_step"] == 3
    assert business["step_counts"]["optimizer_count"] == 1
    for row in offline["ranks"]:
        assert row["counts"]["optimizer_step"] == 3
        assert [op["duration"] for op in row["compute"] if op["name"] == "optimizer_step"] == pytest.approx([.2, .3, .5])


@pytest.mark.parametrize("missing", [None, "image", "source_mount", "cloud_mount"])
def test_owner_release_checks_live_image_and_mounts(simulator, monkeypatch, tmp_path, missing):
    from contextlib import nullcontext
    from types import SimpleNamespace

    submit = importlib.import_module("submit_target_full_profile_fake")
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setattr(submit, "TASK", tmp_path)
    audit = {"excluded_nodes": []}
    monkeypatch.setattr(submit, "account_gpus", lambda *a, **k: audit)
    monkeypatch.setattr(submit, "require_admission", lambda *a: None)
    monkeypatch.setattr(submit, "excluded_node_templates", lambda *a: nullcontext())
    monkeypatch.setattr(submit, "exclusions_serialized", lambda *a: True)
    resources = {"requests": {"nvidia.com/gpu": "1"}, "limits": {"nvidia.com/gpu": "1"}}
    payload = {"replicas": 1, "positiveTags": ["H800"],
               "template": {"spec": {"containers": [{"resources": resources}]}}}
    monkeypatch.setattr(submit, "serialize_job", lambda *a: {
        "spec": {"taskSpecs": {"default": payload}}})
    report = {"cpu": 1, "gpu": 1, "mem_gb": 1, "image": "fixture-image",
              "expected_nfs": "fixture-host:/fixture:/fixture", "mounts": [],
              "command": ["fixture-worker"], "source_sha256": {},
              "submission_report": str(tmp_path / "submission.json")}
    checked_business = []

    def business(_):
        checked_business.append(True)
        return {"business_passed": True}

    monkeypatch.setattr(submit, "worker_business_evidence", business)
    workers_type = SimpleNamespace(wait=lambda workers: None)

    def spawn(*args, **kwargs):
        workers_type.wait(SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="fixture-job"))))
        return 0

    live_spec = {"image": report["image"], "source_mount": report["expected_nfs"],
                 "cloud_mount": "/mnt/codesign-exp"}
    if missing:
        live_spec.pop(missing)
    job = {"metadata": {"uid": "fixture-uid"}, "status": {"phase": "Succeeded"}, "spec": live_spec}
    replicas = [{"status": {"containerStatuses": [
        {"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}]}}]
    arguments = (report, False, None, lambda **kwargs: SimpleNamespace(**kwargs),
                 object, object, workers_type, spawn)
    reader = lambda *a, **k: (job, replicas)
    if missing:
        with pytest.raises(ValueError, match="Full-profile worker failed"):
            submit.execute(*arguments, reader=reader)
        assert report["freeze_released"] is False
        assert "source_release_evidence" not in report
        assert "image, source mount or cloud mount differs" in report["release_error"]["message"]
        assert checked_business == []
    else:
        assert submit.execute(*arguments, reader=reader)["freeze_released"] is True
        assert report["source_release_evidence"]["source_mount_verified"] is True
        assert report["source_release_evidence"]["image_verified"] is True
        assert checked_business == [True]
