"""Actual no-pipelining scheduler regressions for full-profile stage replay."""

import hashlib
import json

import pytest

from tests.unit_tests.profiler.test_target_full_profile_offline_smoke import simulator, stage_trace


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("optimizer_resets", [False, True])
@pytest.mark.parametrize("overlay", [False, True])
def test_no_pipelining_consumes_compute_and_preserves_optimizer_commands(
        simulator, tmp_path, rank, optimizer_resets, overlay):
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
        assert row["compute"][0]["join_time"] == 0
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


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("keep_backward_buckets", [False, True])
@pytest.mark.parametrize("metadata_only", [False, True])
def test_finalize_launched_bucket_waits_for_predicted_finish(
        simulator, tmp_path, rank, keep_backward_buckets, metadata_only):
    source = stage_trace(tmp_path / "source.txt", rank)
    original = source.read_bytes()
    lines = source.read_text().splitlines()
    parsed = [simulator._trace_parent(line, rank) for line in lines]
    wait = next(fields for name, fields in parsed if name == "dp_allreduce")
    wait_start = wait["timestamp"] - wait["duration"]
    bucket_index = next(i for i, (name, _) in enumerate(parsed) if name == "ddp_grad_comm")
    fields = dict(parsed[bucket_index][1])
    fields.update(comm_uid=f"finalize-bucket-r{rank}", bucket_id=1, bucket_offset=10000000,
                  trigger_cmd_uid=wait["cmd_uid"], trigger_op="dp_allreduce", trigger_batch_id=25,
                  compute_launch_offset_ms=.1, trigger_timestamp_ms=wait_start, launch_timestamp_ms=wait_start + .1,
                  launch_return_timestamp_ms=wait_start + .11,
                  completion_observed_timestamp_ms=wait["timestamp"],
                  duration=.1, timestamp=wait["timestamp"], metadata_only=metadata_only,
                  timing_domain="metadata_only" if metadata_only else "actual")
    line = f"rank:{rank}:ddp_grad_comm(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
    if keep_backward_buckets:
        lines.insert(next(i for i, text in enumerate(lines) if ":dp_allreduce(" in text), line)
    else:
        lines[bucket_index] = line
    source.write_text("\n".join(lines) + "\n")
    source_bytes = source.read_bytes()
    result = simulator.simulate_replicated_stage_smoke(
        source, tmp_path / "offline", source_rank=rank, microbatches=4)
    assert original != source_bytes and source.read_bytes() == source_bytes
    assert result["execution_completed"] and result["no_pending_work"]
    assert result["completed_ranks"] == [0, 1]
    assert result["scope"] == simulator.OFFLINE_SIM_SCOPE and result["formal_timing_fidelity"] is False
    for row in result["ranks"]:
        wait, = [op for op in row["compute"] if op["name"] == "dp_allreduce"]
        buckets = [op for op in row["communication"] if op.get("trace_metadata")]
        assert len(buckets) == 1 + int(keep_backward_buckets)
        launched, = [op for op in buckets if op["cmd_uid"] == f"finalize-bucket-r{rank}"]
        assert launched["join_time"] >= wait["join_time"] + .1 - .01
        assert launched["duration"] > fields["duration"]
        assert wait["finish_time"] == pytest.approx(max(op["finish_time"] for op in buckets), abs=.01)
        optimizers = [op for op in row["compute"] if op["name"] == "optimizer_step"]
        assert [op["duration"] for op in optimizers] == pytest.approx([.2, .3, .5])
        assert optimizers[-1]["join_time"] >= wait["finish_time"]


@pytest.mark.parametrize("rank", [0, 2])
def test_unlabelled_finalize_bucket_still_rejects_historical_semantics(simulator, tmp_path, rank):
    source = stage_trace(tmp_path / "source.txt", rank)
    lines = source.read_text().splitlines()
    for i, line in enumerate(lines):
        name, fields = simulator._trace_parent(line, rank)
        if name == "ddp_grad_comm":
            fields.update(trigger_cmd_uid=f"dp_allreduce-r{rank}-25", trigger_op="dp_allreduce", trigger_batch_id=25)
        elif name == "dp_allreduce":
            fields.pop("op_semantics")
        else:
            continue
        lines[i] = f"rank:{rank}:{name}(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
    source.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Unconsumed DDP overlap trace overlay"):
        simulator.simulate_replicated_stage_smoke(source, tmp_path / "offline", source_rank=rank, microbatches=4)


@pytest.mark.parametrize("rank", [0, 2])
def test_coarse_finalize_without_collective_metadata_is_rejected(simulator, tmp_path, rank):
    source = stage_trace(tmp_path / "source.txt", rank, overlay=False)
    lines = source.read_text().splitlines()
    for i, line in enumerate(lines):
        name, fields = simulator._trace_parent(line, rank)
        if name == "dp_allreduce":
            fields.update(group_kind=None, input__shape=None, input__dtype=None)
            lines[i] = f"rank:{rank}:dp_allreduce(" + ",".join(f"{k}={v!r}" for k, v in fields.items()) + ")"
    source.write_text("\n".join(lines) + "\n")
    original = source.read_bytes()
    with pytest.raises(ValueError, match="dp_allreduce.*collective metadata"):
        simulator.simulate_replicated_stage_smoke(source, tmp_path / "offline", source_rank=rank, microbatches=4)
    assert source.read_bytes() == original
