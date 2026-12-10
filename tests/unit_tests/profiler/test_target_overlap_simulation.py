"""CPU overlap admission and per-rank native/simulated structural comparisons."""

from copy import deepcopy
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.setenv("SIMULATOR_HARDWARE_TYPE", "H800_SXM")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return (importlib.import_module("analyze_target_dense_q6"),
            importlib.import_module("target_dense_q6"),
            importlib.import_module("simulate_trace_step"))


def trace_line(rank, name, **fields):
    return f"rank:{rank}:{name}(" + ",".join(f"{key}={value}" for key, value in fields.items()) + ")"


def bucket_line(rank, bucket, ordinal, launch, offset, *, trigger, trigger_op, trigger_batch_id, native):
    return trace_line(rank, "ddp_grad_comm", comm_uid=f"fake-r{rank}-b{bucket}",
        iter=ordinal, stage_id=rank // 2, mg_state="cooldown", group_kind="dp", comm_func="allreduce",
        buffer_id=0, bucket_id=bucket, bucket_offset=bucket * 10000000,
        bucket_numel=10000000, bucket_numel_unpadded=9999999, param_count=1,
        trigger_cmd_uid=trigger, trigger_op=trigger_op,
        trigger_batch_id=trigger_batch_id, trigger_timestamp_ms=launch,
        compute_launch_offset_ms=offset, launch_timestamp_ms=launch, launch_return_timestamp_ms=launch + .01,
        completion_observed_timestamp_ms=launch + .02,
        timing_domain="actual" if native else "metadata_only",
        metadata_only=not native, status="completed", logical_stream_role="dp_comm",
        grad_dtype="torch.float32", group_ranks=[0, 1] if rank < 2 else [2, 3],
        data_parallel_world_size=2, wait_cmd_uid=f"wait-r{rank}",
        duration=.02, timestamp=launch + .02, sub_operations=[])


def synthetic_traces(overlap=True, ordinal=5, bubble=False, native=False):
    """Real parser fields with 3/3/1/1 buckets; all four microbatches retained.

    ``bubble`` puts the stage-1 bucket records inside the reduction command, which is where the
    schedule launches them on every pipeline stage after the first, and labels that command as the
    wait it then performs. ``native`` gives the bucket records measured timing instead of the
    metadata-only timing a scaling-mode capture produces.
    """
    result = {}
    for rank in range(4):
        lines = []
        timestamp = 1000.0 + rank * 100
        operations = (("get_batch", .1), ("forward_step", 2), ("send_forward", .1),
                      ("recv_backward", .1), ("backward_step", 4)) if rank < 2 else (
                      ("recv_forward", .1), ("get_batch", .1), ("forward_step", 2),
                      ("backward_step", 4), ("send_backward", .1))
        for batch in range(4):
            for name, duration in operations:
                timestamp += duration
                extra = {"group_kind": "pp", "input__shape": [8, 1, 16], "input__dtype": "torch.float32"} if name.startswith(("send_", "recv_")) else {}
                state = "cooldown" if name in ("backward_step", "recv_backward", "send_backward") else "warmup"
                lines.append(trace_line(rank, name, stage_id=rank // 2, batch_id=4 * ordinal + batch,
                    mg_state=state, duration=duration, timestamp=timestamp,
                    cmd_uid=f"{name}-r{rank}-{batch}", sub_operations=[], **extra))
                if name == "backward_step" and batch == 3 and overlap and not (bubble and rank >= 2):
                    for bucket in range(3 if rank < 2 else 1):
                        lines.append(bucket_line(rank, bucket, ordinal,
                            timestamp - duration + 1 + bucket * .01, 1 + bucket * .01,
                            trigger=f"backward_step-r{rank}-3", trigger_op="backward_step",
                            trigger_batch_id=4 * ordinal + batch, native=native))
        if bubble and overlap and rank >= 2:
            # The schedule launches the buckets inside the reduction command itself, which spans
            # [timestamp, timestamp + .2] once the reduction line below closes it.
            lines.append(bucket_line(rank, 0, ordinal, timestamp + .1, .1, trigger=f"wait-r{rank}",
                trigger_op="dp_allreduce", trigger_batch_id=ordinal, native=native))
        timestamp += .2
        wait = {}
        if overlap:
            wait = (dict(op_semantics="wait_flush_only") if bubble
                    else dict(op_semantics="metadata_placeholder", finalize_base_duration_ms=.2))
        lines.append(trace_line(rank, "dp_allreduce", stage_id=rank // 2, batch_id=ordinal,
            mg_state="finalize", duration=.2, timestamp=timestamp, cmd_uid=f"wait-r{rank}",
            group_kind="dp", input__shape=[10000000], input__dtype="torch.float32", sub_operations=[], **wait))
        lines.append(trace_line(rank, "optimizer_step", stage_id=rank // 2, batch_id=ordinal,
            mg_state="finalize", duration=.5, timestamp=timestamp + .5, cmd_uid=f"opt-r{rank}", sub_operations=[]))
        result[rank] = lines
    return result


def run_synthetic(analysis, simulator, tmp_path, *, overlap, case):
    traces, schedule = analysis.prepare_sample(synthetic_traces(overlap), tmp_path, "dense")
    return simulator.simulate(traces, schedule, world_size=4, local_size=4,
        pp_size=2, tp_size=1, exp_size=1, microbatches=4, case=case)


def test_real_scheduler_admits_asymmetric_overlap_and_preserves_bucket_metadata(modules, tmp_path):
    analysis, _, simulator = modules
    result = run_synthetic(analysis, simulator, tmp_path, overlap=True, case="dense_overlap")
    assert result["execution_completed"] and result["overlap_mode"] == "on"
    assert result["slowdown_enabled"] is False
    counts = []
    for rank in result["ranks"]:
        buckets = [op for op in rank["communication"] if "trace_metadata" in op]
        counts.append(len(buckets))
        assert all(op["trace_metadata"]["metadata_only"] is True for op in buckets)
        assert all(left["finish_time"] <= right["join_time"] for left, right in zip(buckets, buckets[1:]))
        assert len({op["trace_metadata"]["comm_uid"] for op in buckets}) == len(buckets)
    assert counts == [3, 3, 1, 1]
    assert any(op["join_time"] > 1 + next(comp["join_time"] for comp in result["ranks"][0]["compute"]
                   if comp["cmd_uid"] == op["trace_metadata"]["trigger_cmd_uid"])
               for op in result["ranks"][0]["communication"] if "trace_metadata" in op)


@pytest.mark.parametrize("native", [False, True])
def test_reduction_command_waits_for_the_buckets_it_launched_itself(modules, tmp_path, native):
    """A stage after the first launches its buckets inside the reduction command and waits there."""
    analysis, _, simulator = modules
    traces, schedule = analysis.prepare_sample(synthetic_traces(bubble=True, native=native),
                                               tmp_path, "dense_overlap")
    result = simulator.simulate(traces, schedule, world_size=4, local_size=4, pp_size=2,
        tp_size=1, exp_size=1, microbatches=4, case="dense_overlap")
    assert result["execution_completed"] and result["overlap_mode"] == "on"
    assert [len([op for op in rank["communication"] if "trace_metadata" in op])
            for rank in result["ranks"]] == [3, 3, 1, 1]
    for rank in result["ranks"][2:]:
        reduction = next(op for op in rank["compute"] if op["name"] == "dp_allreduce")
        bucket = next(op for op in rank["communication"] if "trace_metadata" in op)
        # The bucket launches at its recorded offset into the command that launched it, and the
        # command does not end until the bucket does: the reduction is the wait.
        assert bucket["join_time"] == pytest.approx(reduction["join_time"] + .1, abs=.01)
        assert bucket["finish_time"] > reduction["join_time"] + .2
        assert reduction["finish_time"] == pytest.approx(bucket["finish_time"], abs=.01)
        assert min(op["join_time"] for op in rank["compute"]
                   if op["name"] == "optimizer_step") >= reduction["finish_time"]


def test_unlabelled_reduction_leaves_its_own_bucket_records_unconsumed(modules, tmp_path):
    """Without the wait label the command reads as a plain collective, so nothing replays its buckets."""
    analysis, _, simulator = modules
    lines = {rank: [line.replace(",op_semantics=wait_flush_only", "")
                    for line in rank_lines]
             for rank, rank_lines in synthetic_traces(bubble=True, native=True).items()}
    traces, schedule = analysis.prepare_sample(lines, tmp_path, "dense_overlap")
    with pytest.raises(ValueError, match="Unconsumed DDP overlap trace overlay remains for rank 2"):
        simulator.simulate(traces, schedule, world_size=4, local_size=4, pp_size=2,
            tp_size=1, exp_size=1, microbatches=4, case="dense_overlap")


def replay_overlap(modules, tmp_path, lines):
    analysis, _, simulator = modules
    trace, schedule = analysis.prepare_sample(lines, tmp_path, "dense_overlap")
    return simulator.simulate(trace, schedule, world_size=4, local_size=4, pp_size=2,
        tp_size=1, exp_size=1, microbatches=4, case="dense_overlap")


@pytest.mark.parametrize("native", [False, True])
def test_unresolved_bucket_wait_cannot_hide_behind_paired_sibling(modules, tmp_path, native):
    lines = synthetic_traces(bubble=True, native=native)
    for rank in (2, 3):
        index = next(i for i, line in enumerate(lines[rank]) if ":ddp_grad_comm(" in line)
        sibling = (lines[rank][index].replace(f"fake-r{rank}-b0", f"fake-r{rank}-b1")
                   .replace("bucket_id=0", "bucket_id=1").replace("bucket_offset=0", "bucket_offset=10000000")
                   .replace(f"wait_cmd_uid=wait-r{rank}", "wait_cmd_uid=absent"))
        lines[rank].insert(index + 1, sibling)
    with pytest.raises(ValueError, match=r"rank 2:.*fake-r2-b1.*wait_cmd_uid=absent"):
        replay_overlap(modules, tmp_path, lines)


@pytest.mark.parametrize("wait_uid", ["wait-r0", None])
def test_hook_bucket_requires_a_labelled_wait(modules, tmp_path, wait_uid):
    lines = synthetic_traces()
    lines[0] = [line.replace(",op_semantics=metadata_placeholder", "")
                .replace("wait_cmd_uid=wait-r0", f"wait_cmd_uid={wait_uid}") for line in lines[0]]
    # A launch-only legacy record can lack a wait UID. Leave it unassigned at collection too.
    if wait_uid is None:
        lines[0] = sorted(lines[0], key=lambda line: ":ddp_grad_comm(" in line)
    with pytest.raises(ValueError, match=rf"rank 0:.*fake-r0-b0.*wait_cmd_uid={wait_uid}"):
        replay_overlap(modules, tmp_path, lines)


def test_duplicate_input_bucket_uid_is_not_two_emissions(modules, tmp_path):
    lines = synthetic_traces()
    lines[0] = [line.replace("comm_uid=fake-r0-b1", "comm_uid=fake-r0-b0") for line in lines[0]]
    with pytest.raises(ValueError, match=r"rank 0:.*duplicate.*fake-r0-b0"):
        replay_overlap(modules, tmp_path, lines)


@pytest.mark.parametrize("domain,flag,status,valid", [
    ("actual", False, "completed", True), ("metadata_only", True, "completed", True),
    ("metadata_only", True, "launch_only", True), (None, True, None, True),
    ("actual", False, "failed", False), ("metadata_only", True, "failed", False),
    ("unknown", False, "completed", False), ("actual", True, "completed", False),
    ("metadata_only", False, "completed", False), ("actual", False, None, False),
])
def test_bucket_observation_admission(modules, tmp_path, domain, flag, status, valid):
    from src.core.simu_engine import MODE_SIMULATE, process_mg_files

    line = bucket_line(0, 0, 5, 100., 0., trigger="bwd", trigger_op="backward_step", trigger_batch_id=3, native=True)
    line = line.replace(",timing_domain=actual", "" if domain is None else f",timing_domain={domain}")
    line = line.replace("metadata_only=False", f"metadata_only={flag}")
    line = line.replace(",status=completed", "" if status is None else f",status={status}")
    (tmp_path / "rank0.txt").write_text(line + "\n")
    args = (tmp_path, {0: SimpleNamespace(_get_pp_local_rank=lambda: 0)}, MODE_SIMULATE, {}, True,
            SimpleNamespace(world_size=2, pp_size=1, tp_size=1, dp_size=2), 1)
    if valid:
        assert process_mg_files(*args)[0].operations_list[0].cmd_uid == "fake-r0-b0"
    else:
        with pytest.raises(ValueError, match=r"fake-r0-b0.*timing_domain=.*metadata_only=.*status="):
            process_mg_files(*args)


@pytest.mark.parametrize("explicit_base", [False, True])
def test_expanded_finalize_orders_embedding_after_interior_bucket_launch(modules, tmp_path, explicit_base):
    analysis, _, _ = modules
    lines = synthetic_traces(bubble=True, native=not explicit_base)
    observed = 0. if explicit_base else .01
    for rank, rank_lines in lines.items():
        i = next(i for i, line in enumerate(rank_lines) if ":dp_allreduce(" in line)
        _, _, fields = analysis.trace_utils.parse_trace_line(rank_lines[i])
        # The capture timestamps the call at entry; it ends .02 ms before the parent.
        child = (f"trace_src_func=all_reduce,duration={observed},timestamp={float(fields['timestamp']) - .02 - observed},"
                 f"input__shape=[10000000],input__dtype=torch.float32,group=ep,comm_func=allreduce,"
                 f"group_ranks={[rank % 2, rank % 2 + 2]}")
        base = ",finalize_base_duration_ms=0.2" if explicit_base else ""
        rank_lines[i] = rank_lines[i].replace("sub_operations=[]", f"sub_operations={[child]!r}{base}")
    result = replay_overlap(modules, tmp_path, lines)
    for rank in result["ranks"]:
        wait, = [op for op in rank["compute"] if op["name"] == "dp_allreduce"]
        embedding, = [op for op in rank["communication"] if op["name"] == "ep_allreduce"]
        buckets = [op for op in rank["communication"] if "trace_metadata" in op]
        if rank["rank"] >= 2:
            assert buckets[0]["join_time"] == pytest.approx(wait["join_time"] + .10)
        prefix = .2 - .02 - observed
        assert embedding["join_time"] == pytest.approx(max(wait["join_time"] + prefix, buckets[-1]["finish_time"]))
        assert embedding["duration"] > observed
        optimizer, = [op for op in rank["compute"] if op["name"] == "optimizer_step"]
        assert optimizer["join_time"] == pytest.approx(embedding["finish_time"] + .02)


def pp1_engine(modules, tmp_path, lines, *, profile=False):
    from src.core.simu_engine import MODE_PROFILE

    analysis, _, simulator = modules
    case = replace(analysis.get_case("dense_overlap"), world=2, pp=1)
    trace, schedule = analysis.prepare_sample(lines, tmp_path, case)
    groups = simulator.ParallelGroupManager(local_size=2, world_size=2, pp_size=1, tp_size=1, exp_size=1)
    mpu = groups.get_mpu_info()
    ranks = simulator.RankManager(mpu, 2, groups.get_all_groups()).get_rank_zoos()
    engine = simulator.SimulatorEngine(trace_filepath=str(trace), torchgraph_filepath=str(trace),
        stages_scheduling_filepath=str(schedule), strategy="no-pipelining", framwork="megatron-lm",
        running_mode=MODE_PROFILE if profile else simulator.MODE_SIMULATE, cc_backend_name="analytical")
    engine.optimization_enabled = False
    engine._set_mpu_info_and_init_key_relationship(mpu)
    engine._init_tmp_stages_dataset_and_timeline_manager(ranks, mpu)
    return engine


def pp1_hooks():
    return {rank: [line for line in lines if ":send_" not in line and ":recv_" not in line]
            for rank, lines in synthetic_traces().items() if rank < 2}


@pytest.mark.parametrize("keep_hooks", [False, True])
def test_no_pipelining_consumes_self_launch_and_existing_hooks(modules, tmp_path, keep_hooks):
    lines = pp1_hooks()
    for rank, rank_lines in lines.items():
        if not keep_hooks:
            rank_lines[:] = [line for line in rank_lines if ":ddp_grad_comm(" not in line]
        wait = next(i for i, line in enumerate(rank_lines) if ":dp_allreduce(" in line)
        _, _, fields = modules[0].trace_utils.parse_trace_line(rank_lines[wait])
        rank_lines.insert(wait, bucket_line(rank, 3, 5, float(fields['timestamp']) - .1, .1, trigger=f"wait-r{rank}",
            trigger_op="dp_allreduce", trigger_batch_id=5, native=False))
    engine = pp1_engine(modules, tmp_path, lines)
    engine.start_running()
    manager = engine.timeline_manager
    assert not manager.global_waiting_pool and not manager.pending_ddp_buckets_by_wait
    for rank, timeline in manager.stages_timeline_process_dict.items():
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        assert len(timeline.comm_timeline) == 1 + 3 * int(keep_hooks)
        wait, = [op for op in timeline.comp_timeline if op.name == "dp_allreduce"]
        bucket, = [op for op in timeline.comm_timeline if op.cmd_uid == f"fake-r{rank}-b3"]
        assert bucket.join_time >= wait.join_time + .1 - .01
        assert wait.finish_time == pytest.approx(max(op.finish_time for op in timeline.comm_timeline))
        optimizer, = [op for op in timeline.comp_timeline if op.name == "optimizer_step"]
        assert optimizer.join_time >= wait.finish_time


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("self_launch", [False, True])
def test_timed_bucket_uses_parent_prefix_with_unrelated_host_clock(modules, tmp_path, profile, self_launch):
    lines = pp1_hooks()
    for rank, rows in lines.items():
        rows[:] = [line for line in rows if ":ddp_grad_comm(" not in line]
        wait = next(i for i, line in enumerate(rows) if ":dp_allreduce(" in line)
        uid = f"wait-r{rank}" if self_launch else f"backward_step-r{rank}-3"
        rows.insert(wait, bucket_line(rank, 0, 5, 17., .12, trigger=uid,
            trigger_op="dp_allreduce" if self_launch else "backward_step",
            trigger_batch_id=5 if self_launch else 23, native=False))
    engine = pp1_engine(modules, tmp_path, lines, profile=profile)
    engine.start_running()
    for timeline in engine.timeline_manager.stages_timeline_process_dict.values():
        bucket, = timeline.comm_timeline
        trigger, = [op for op in timeline.comp_timeline if op.cmd_uid == bucket.trace_metadata['trigger_cmd_uid']]
        wait, = [op for op in timeline.comp_timeline if op.cmd_uid == bucket.trace_metadata['wait_cmd_uid']]
        assert bucket.join_time == pytest.approx(trigger.join_time + .12)
        assert wait.finish_time >= bucket.finish_time


@pytest.mark.parametrize("observed_child", [0., .06])
@pytest.mark.parametrize("host_gap", [0., 57424.56])
@pytest.mark.parametrize("self_launch", [False, True])
def test_metadata_profile_expanded_wait_excludes_host_replay_and_counts_child_once(modules, tmp_path, host_gap, self_launch, observed_child):
    lines = pp1_hooks()
    for rank, rows in lines.items():
        rows[:] = [line for line in rows if ":ddp_grad_comm(" not in line]
        wait = next(i for i, line in enumerate(rows) if ":dp_allreduce(" in line)
        _, _, fields = modules[0].trace_utils.parse_trace_line(rows[wait])
        end = fields['timestamp'] + host_gap
        child = (f"trace_src_func=all_reduce,duration={observed_child},timestamp={end - .02 - observed_child},input__shape=[10000000],"
                 "input__dtype=torch.float32,group=ep,comm_func=allreduce,group_ranks=[0, 1]")
        rows[wait] = (rows[wait].replace(f"timestamp={fields['timestamp']}", f"timestamp={end}")
                      .replace('metadata_placeholder', 'wait_flush_only')
                      .replace('sub_operations=[]', f'sub_operations={[child]!r}'))
        rows[wait + 1] = rows[wait + 1].replace(f"timestamp={fields['timestamp'] + .5}", f"timestamp={end + .5}")
        uid = f"wait-r{rank}" if self_launch else f"backward_step-r{rank}-3"
        rows.insert(wait, bucket_line(rank, 0, 5, 17., .12, trigger=uid,
            trigger_op='dp_allreduce' if self_launch else 'backward_step',
            trigger_batch_id=5 if self_launch else 23, native=False))
    engine = pp1_engine(modules, tmp_path, lines, profile=True)
    engine.start_running()
    for rank, timeline in engine.timeline_manager.stages_timeline_process_dict.items():
        bucket, child = timeline.comm_timeline
        wait, = [op for op in timeline.comp_timeline if op.cmd_uid == f'wait-r{rank}']
        backward, = [op for op in timeline.comp_timeline if op.cmd_uid == f'backward_step-r{rank}-3']
        optimizer, = [op for op in timeline.comp_timeline if op.name == 'optimizer_step']
        assert wait.join_time == pytest.approx(4 * (.1 + 2 + 4))
        assert bucket.join_time == pytest.approx((wait if self_launch else backward).join_time + .12)
        assert child.join_time == pytest.approx(max(wait.join_time + .18 - observed_child, bucket.finish_time))
        assert child.duration > 0
        assert optimizer.join_time == pytest.approx(child.finish_time + .02)


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("replacement", ["", "nan", "inf", "-0.01", "4.01", "True"])
def test_timed_bucket_rejects_missing_or_invalid_compute_prefix(modules, tmp_path, profile, replacement):
    lines = pp1_hooks()
    lines[0] = [line.replace("compute_launch_offset_ms=1.0,",
        f"compute_launch_offset_ms={replacement}," if replacement else "") for line in lines[0]]
    with pytest.raises(ValueError, match="fake-r0-b0.*invalid compute_launch_offset_ms=.*captured duration=4"):
        pp1_engine(modules, tmp_path, lines, profile=profile).start_running()


def test_actual_profile_retains_host_launch_and_completion_without_compute_prefix(modules, tmp_path):
    lines = pp1_hooks()
    for rank, rows in lines.items():
        rows[:] = [line for line in rows if ":ddp_grad_comm(" not in line]
        wait = next(i for i, line in enumerate(rows) if ":dp_allreduce(" in line)
        rows.insert(wait, bucket_line(rank, 0, 5, 17., .12, trigger=f"wait-r{rank}",
            trigger_op="dp_allreduce", trigger_batch_id=5, native=True).replace("compute_launch_offset_ms=0.12,", ""))
    engine = pp1_engine(modules, tmp_path, lines, profile=True)
    engine.start_running()
    for timeline in engine.timeline_manager.stages_timeline_process_dict.values():
        bucket, = timeline.comm_timeline
        assert (bucket.join_time, bucket.finish_time) == pytest.approx((17., 17.02))


@pytest.mark.parametrize("unrelated_comm", [False, True])
def test_actual_profile_replays_observed_bucket_and_expanded_finalize_once(modules, tmp_path, unrelated_comm):
    lines = pp1_hooks()
    for rank, rows in lines.items():
        rows[:] = [line for line in rows if ":ddp_grad_comm(" not in line]
        i = next(i for i, line in enumerate(rows) if ":dp_allreduce(" in line)
        _, _, fields = modules[0].trace_utils.parse_trace_line(rows[i])
        end = fields['timestamp']
        child = (f"trace_src_func=all_reduce,duration=0.06,timestamp={end - .08},input__shape=[2],"
                 "input__dtype=torch.float32,group=ep,comm_func=allreduce,group_ranks=[0, 1]")
        rows[i] = (rows[i].replace('metadata_placeholder', 'wait_flush_only')
                   .replace(',finalize_base_duration_ms=0.2', '')
                   .replace('sub_operations=[]', f'sub_operations={[child]!r}'))
        bucket = bucket_line(rank, 0, 5, end - 1., .12, trigger=f"backward_step-r{rank}-3",
            trigger_op="backward_step", trigger_batch_id=23, native=True).replace("compute_launch_offset_ms=0.12,", "")
        rows.insert(i, bucket)
        if unrelated_comm:
            rows.insert(i, trace_line(rank, 'ep_allreduce', stage_id=0, batch_id=5, mg_state='cooldown',
                group_kind='ep', group_ranks=[0, 1], duration=.05, timestamp=end - .25,
                input__shape=[2], input__dtype='torch.float32', cmd_uid=f'other-r{rank}', sub_operations=[]))
    engine = pp1_engine(modules, tmp_path, lines, profile=True)
    engine.start_running()
    for timeline in engine.timeline_manager.stages_timeline_process_dict.values():
        wait, = [op for op in timeline.comp_timeline if op.name == 'dp_allreduce']
        optimizer, = [op for op in timeline.comp_timeline if op.name == 'optimizer_step']
        bucket, = [op for op in timeline.comm_timeline if op.trace_metadata.get('trace_event_type') == 'ddp_grad_comm']
        child, = [op for op in timeline.comm_timeline if op.name == 'ep_allreduce' and op.cmd_uid is None]
        end = wait.end_timestamp
        assert (bucket.join_time, bucket.finish_time) == pytest.approx((end - 1., end - .98))
        assert (wait.join_time, wait.finish_time) == pytest.approx((end - .20, end - .08))
        assert (child.join_time, child.finish_time) == pytest.approx((end - .08, end - .02))
        assert optimizer.join_time == pytest.approx(end)


@pytest.mark.parametrize("profile,field,value,error", [
    (False, "wait_cmd_uid=wait-r0", "wait_cmd_uid=absent", "wait_cmd_uid=absent"),
    (True, "wait_cmd_uid=wait-r0", "wait_cmd_uid=absent", "wait_cmd_uid=absent"),
    (True, "trigger_cmd_uid=backward_step-r0-3", "trigger_cmd_uid=absent", "trigger_cmd_uid=absent"),
    (True, "group_ranks=[0, 1]", "group_ranks=[0]", "no emitted operation"),
])
def test_no_pipelining_hook_consumption(modules, tmp_path, profile, field, value, error):
    lines = pp1_hooks()
    engine = pp1_engine(modules, tmp_path / "valid", lines, profile=profile)
    engine.start_running()
    for rank, timeline in engine.timeline_manager.stages_timeline_process_dict.items():
        assert [op.cmd_uid for op in timeline.comm_timeline] == [f"fake-r{rank}-b{i}" for i in range(3)]
    lines[0] = [line.replace(field, value) if "fake-r0-b2" in line else line for line in lines[0]]
    with pytest.raises(ValueError, match=rf"rank 0:.*fake-r0-b2.*{error}"):
        pp1_engine(modules, tmp_path / "stale", lines, profile=profile).start_running()


@pytest.mark.parametrize("overlap,case,message", [
    (False, "dense_overlap", "forced on"), (True, "dense", "force-disabled"),
    (True, "expert_replicas", "force-disabled"), (True, "tensor_parallel", "force-disabled")])
def test_real_scheduler_strict_case_assertions(modules, tmp_path, overlap, case, message):
    analysis, _, simulator = modules
    with pytest.raises(ValueError, match=message):
        run_synthetic(analysis, simulator, tmp_path, overlap=overlap, case=case)


@pytest.mark.parametrize("case", ["dense", "expert_replicas", "tensor_parallel"])
def test_non_overlap_registry_cases_keep_identical_timeline(modules, tmp_path, case):
    analysis, _, simulator = modules
    expected = run_synthetic(analysis, simulator, tmp_path / "dense", overlap=False, case="dense")
    observed = run_synthetic(analysis, simulator, tmp_path / "case", overlap=False, case=case)
    assert observed["overlap_mode"] == "off" and observed["ranks"] == expected["ranks"]
    assert observed["distributed_step_ms"] == expected["distributed_step_ms"]


def comparison_fixture():
    native, simulated = [], []
    for rank in range(4):
        communication = []
        for bucket in range(3 if rank < 2 else 1):
            start = 2 + bucket * 4
            communication.append({"join_time": start, "finish_time": start + 4,
                "trace_metadata": {"trace_event_type": "ddp_grad_comm", "comm_uid": f"native-r{rank}-b{bucket}",
                    "trigger_cmd_uid": f"native-trigger-{rank}", "buffer_id": 0, "bucket_id": bucket,
                    "comm_func": "allreduce", "bucket_offset": bucket * 10, "param_count": 1,
                    "bucket_numel": 10, "bucket_numel_unpadded": 9,
                    "grad_dtype": "torch.float32", "group_ranks": [0, 1] if rank < 2 else [2, 3],
                    "launch_timestamp_ms": start + 1000, "completion_observed_timestamp_ms": start + 1004,
                    "timing_domain": "actual", "metadata_only": False}})
        row = {"rank": rank, "compute": [{"name": "backward_step", "cmd_uid": f"native-trigger-{rank}",
                "join_time": 0, "finish_time": 20}], "compute_intervals_ms": [[0, 3], [2, 4], [5, 7], [10, 12]],
                "communication": communication}
        native.append(row)
        predicted = deepcopy(row)
        predicted["compute"][0]["cmd_uid"] = f"fake-trigger-{rank}"
        for op in predicted["communication"]:
            op["trace_metadata"].update(comm_uid=op["trace_metadata"]["comm_uid"].replace("native", "fake"),
                trigger_cmd_uid=f"fake-trigger-{rank}", timing_domain="metadata_only", metadata_only=True)
        predicted["compute_intervals_ms"] = [[0, 4], [6, 8], [10, 12]]
        simulated.append(predicted)
    return native, {"ranks": simulated}


def test_overlap_metrics_keep_rank_asymmetry_union_and_signed_differences(modules):
    _, q6, _ = modules
    native, simulation = comparison_fixture()
    simulation["ranks"][0]["communication"][0]["join_time"] = 3
    result = q6.compare_overlap(native, simulation)
    assert result["exact_bucket_match"] and result["thresholds"] is None
    assert [rank["native"]["bucket_count"] for rank in result["ranks"]] == [3, 3, 1, 1]
    bucket = result["ranks"][0]["matched_buckets"][0]
    assert bucket["native"]["launch_offset_ms"] == 2
    assert bucket["simulated"]["launch_offset_ms"] == 3
    assert bucket["delta"]["launch_offset_ms"] == 1
    assert bucket["native"]["hidden_ms"] == 3  # [2,4] + [5,6], no double count
    assert bucket["native"]["hidden_share"] == .75
    assert bucket["simulated"]["hidden_ms"] == 1
    assert bucket["delta"]["hidden_ms"] == -2
    assert result["ranks"][0]["native"]["totals"]["hidden_ms"] == 6
    assert result["ranks"][2]["native"]["totals"]["hidden_ms"] == 3


@pytest.mark.parametrize("mutation", [None, "offset", "param_count", "collision", "split", "merge", "stable_id"])
def test_bucket_group_renumbering_preserves_physical_identity(modules, mutation):
    _, q6, _ = modules
    native, simulation = comparison_fixture()
    n, s = ([op["trace_metadata"] for op in row["communication"]]
            for row in (native[0], simulation["ranks"][0]))
    for i, (a, b) in enumerate(zip(n, s)):
        a.update(buffer_id=(1, 1, 0)[i], launch_source="target_start_grad_sync")
        b.update(buffer_id=(0, 0, 1)[i], launch_source="target_start_grad_sync")
    if mutation == "offset":
        s[0]["bucket_offset"] += 1
    elif mutation == "param_count":
        s[0]["param_count"] += 1
    elif mutation == "collision":
        # Distinct local groups and UIDs cannot resolve identical physical signatures.
        for side in (n, s):
            side[2].update(bucket_id=side[0]["bucket_id"], bucket_offset=side[0]["bucket_offset"])
    elif mutation == "split":
        s[1]["buffer_id"] = 2
    elif mutation == "merge":
        s[2]["buffer_id"] = 0
    elif mutation == "stable_id":
        for item in n + s:
            item["launch_source"] = "param_hook"
    simulation["ranks"][0]["communication"].reverse()
    result = q6.compare_overlap(native, simulation)
    assert result["exact_bucket_match"] is (mutation is None)
    row = result["ranks"][0]
    if mutation is None:
        assert {(m["native"]["buffer_id"], m["simulated"]["buffer_id"]) for m in row["matched_buckets"]} == {(1, 0), (0, 1)}
        assert len(row["matched_buckets"]) == 3
    elif mutation == "collision":
        assert all(row["duplicate_buckets"].values()) and len(row["matched_buckets"]) == 1
    elif mutation in ("split", "merge"):
        assert not row["matched_buffer_ids_bijective"]
    else:
        assert row["missing_buckets"] and row["unexpected_buckets"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "invented", "changed_payload", "duplicate_uid"])
def test_bucket_identity_hard_check_reports_mismatch(modules, mutation):
    _, q6, _ = modules
    native, simulation = comparison_fixture()
    buckets = simulation["ranks"][0]["communication"]
    if mutation == "missing":
        buckets.pop()
    elif mutation == "duplicate":
        buckets.append(deepcopy(buckets[0]))
    elif mutation == "invented":
        extra = deepcopy(buckets[0])
        extra["trace_metadata"].update(bucket_id=123, comm_uid="invented")
        buckets.append(extra)
    elif mutation == "changed_payload":
        buckets[0]["trace_metadata"]["bucket_numel"] += 1
    else:
        buckets[1]["trace_metadata"]["comm_uid"] = buckets[0]["trace_metadata"]["comm_uid"]
    result = q6.compare_overlap(native, simulation)
    assert not result["exact_bucket_match"]
    assert all(row["exact_bucket_match"] for row in result["ranks"][1:])
    rank = result["ranks"][0]
    assert rank["missing_buckets"] or rank["unexpected_buckets"] or any(rank["duplicate_buckets"].values()) or any(rank["duplicate_comm_uids"].values())


def test_serialization_intersections_are_data_and_zero_duration_share_is_null(modules):
    _, q6, _ = modules
    native, simulation = comparison_fixture()
    simulation["ranks"][0]["communication"][0]["finish_time"] = 8
    simulation["ranks"][1]["communication"][0]["finish_time"] = 2
    result = q6.compare_overlap(native, simulation)
    assert result["exact_bucket_match"] and not result["simulated_serialized"]
    assert result["ranks"][0]["simulated"]["serialization_intersections"][0]["intersection_ms"] == 2
    assert result["ranks"][1]["matched_buckets"][0]["simulated"]["hidden_share"] is None
    json.dumps(result, allow_nan=False)


def test_native_profile_alignment_uses_trigger_uid_and_gpu_compute_union(modules):
    analysis, q6, _ = modules
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE NVTX_EVENTS(start INT,end INT,globalTid INT,text TEXT)")
        connection.executemany("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?)", [
            (0, 20000000, 1, "cmd_trace|rank=0|op=backward_step|cmd_uid=native-trigger-0"),
            (1900000, 2200000, 1, "cmd_trace|rank=0|op=backward_step|cmd_uid=native-trigger-0|autograd_node=AccumulateGrad"),
            (2000000, 2100000, 1, "ddp_grad_bucket|rank=0|buffer=0|bucket=0")])
        ranges = analysis.overlap_profile_ranges(connection)
    fields = comparison_fixture()[0][0]["communication"][0]["trace_metadata"]
    fields.update(iter=5, completion_source="finish_grad_sync_return")
    lines = [trace_line(0, "ddp_grad_comm", **fields)]
    step = {"start_ns": 0, "end_ns": 20000000,
            "activities": [{"start_ns": 3000000, "end_ns": 5000000, "kind": "compute"}]}
    row = analysis.native_overlap_timeline(lines, step, ranges, 0, 5)
    assert "return from finish_grad_sync" in row["timing_basis"]
    assert row["communication"][0]["trace_metadata"]["completion_source"] == "finish_grad_sync_return"
    measured = q6._rank_overlap(row, native=True)
    assert measured["buckets"][0]["launch_offset_ms"] == 2
    assert measured["buckets"][0]["hidden_ms"] == 2
    assert measured["buckets"][0]["profile_minus_capture_launch_ms"] == -1000
    with pytest.raises(ValueError, match="one matching trigger"):
        analysis.native_overlap_timeline(lines, step, ranges[:1], 0, 5)


def test_capture_groups_overlay_by_iter_and_keeps_trigger_and_asymmetry(modules, monkeypatch, tmp_path):
    analysis, _, _ = modules
    per_step = dict(get_batch=4, forward_step=4, backward_step=4, dp_allreduce=1, optimizer_step=1)
    monkeypatch.setattr(analysis.timing, "expected_counts", lambda *args: dict(coarse_per_measured_step=per_step))
    monkeypatch.setattr(analysis.timing, "validate_capture", lambda *args: None)
    steps = {ordinal: synthetic_traces(ordinal=ordinal) for ordinal in range(5, 15)}
    grouped = {}
    for rank in range(4):
        samples = [{"ordinal": ordinal, "commands": []} for ordinal in range(15)]
        lines = []
        for ordinal, ranks in steps.items():
            for line in ranks[rank]:
                lines.append(line)
                _, name, fields = analysis.timing.trace_parser()(line)
                if name in per_step:
                    samples[ordinal]["commands"].append(dict(trace=line, name=name, duration_ms=fields["duration"]))
        business = tmp_path / f"rank{rank}.json"
        business.write_text(json.dumps(dict(samples=samples)))
        path = tmp_path / f"rank{rank}.txt"
        path.write_text("\n".join(lines))
        _, grouped[rank] = analysis.capture_samples(analysis.Inputs(tmp_path), business, path, rank, "on", "dense_overlap")
        assert set(grouped[rank]) == set(range(5, 15))
        assert all(sum(":ddp_grad_comm(" in line for line in sample) == (3 if rank < 2 else 1)
                   for sample in grouped[rank].values())
    traces, schedule = analysis.prepare_sample({rank: grouped[rank][7] for rank in range(4)}, tmp_path / "step", "dense_overlap")
    assert "trigger_batch_id=31" in (traces / "rank0.txt").read_text()
    assert "ddp_grad_comm" not in (schedule / "stage0_scheduling_plan.txt").read_text()


@pytest.mark.parametrize("overlap,case,success,message", [
    (True, "dense_overlap", True, None), (False, "dense", True, None),
    (False, "dense_overlap", False, "forced on"), (True, "dense", False, "force-disabled")])
def test_harness_cli_strict_modes(modules, tmp_path, overlap, case, success, message):
    analysis, _, _ = modules
    traces, schedule = analysis.prepare_sample(synthetic_traces(overlap), tmp_path / "inputs", "dense")
    report = tmp_path / "simulation.json"
    command = [sys.executable, "-B", str(INTEGRATION / "simulate_trace_step.py"), "--case", case,
        "--trace-directory", str(traces), "--schedule-directory", str(schedule), "--report", str(report),
        "--world-size", "4", "--local-size", "4", "--pp-size", "2", "--tp-size", "1", "--exp-size", "1", "--microbatches", "4"]
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT)
    (tmp_path / "harness.log").write_text(completed.stdout)
    assert (completed.returncode == 0) is success, completed.stdout
    if success:
        result = json.loads(report.read_text())
        assert result["execution_completed"] and result["overlap_mode"] == ("on" if overlap else "off")
    else:
        assert message in completed.stdout and not report.exists()


def test_simulate_sample_uses_real_harness_and_checks_source_uids(modules, tmp_path):
    analysis, _, _ = modules
    result = analysis.simulate_sample("event_on", 0, 5, synthetic_traces(), 60, tmp_path,
        python=sys.executable, case="dense_overlap")
    assert result["command"][result["command"].index("--case") + 1] == "dense_overlap"
    simulation = json.loads(Path(result["simulation"]).read_text())
    assert simulation["case"] == "dense_overlap" and result["predicted_ms"] > 0
    assert result["simulation_sha256"] == analysis.sha256(result["simulation"])


def reference():
    return {"repetitions": [{"repetition": repetition, "complete_steps": True, "orphan_correlation_count": 0,
        "ranks": [{"rank": rank, "samples": [{"ordinal": ordinal, "qualified": True,
            "compute": {"active_ms": 3}, "phases": {phase: {"active_ms": 1} for phase in ("forward", "backward", "optimizer")}}
            for ordinal in range(5, 15)]} for rank in range(4)]} for repetition in range(3)]}


@pytest.mark.parametrize("missing_bucket", [False, True])
def test_formal_q6_wires_native_structure_for_each_rank_and_step(modules, monkeypatch, tmp_path, missing_bucket):
    analysis, q6, _ = modules
    native, simulation = comparison_fixture()
    matrix = {"case": "dense_overlap", "commands": [{"repetition": repetition, "rank": rank, "mode": mode,
        "rank_business": (repetition, rank, mode), "trace": "unused", "profile": (repetition, rank, mode)}
        for repetition in range(3) for rank in range(4) for mode in ("on", "nvtx", "on_nvtx")]}
    capture = reference()
    capture["overlap_samples"] = [{"repetition": rep, "ordinal": ordinal, "ranks": native}
        for rep in range(3) for ordinal in range(5, 15)]
    actual = {(rep, ordinal): 40 for rep in range(3) for ordinal in range(5, 15)}
    monkeypatch.setattr(analysis, "capture_samples", lambda *args, **kwargs:
        ({"samples": [{"ordinal": ordinal} for ordinal in range(15)]},
         {ordinal: ["trace"] for ordinal in range(5, 15)}))
    monkeypatch.setattr(analysis, "observed_profile", lambda inputs, identity, *args, **kwargs:
        {"steps": [{"label": f"dense_native_sample|rank={identity[1]}|sample={ordinal}"} for ordinal in range(15)]})
    monkeypatch.setattr(analysis, "summarize_steps", lambda observed, *args, **kwargs:
        {"ranks": [reference()["repetitions"][0]["ranks"][int(observed["steps"][0]["label"].split("rank=")[1].split("|")[0])]],
         "orphan_correlation_count": 0})
    monkeypatch.setattr(analysis, "event_totals", lambda *args, **kwargs: {phase: 3 if phase == "total" else 1 for phase in analysis.PHASES})
    def no_projection(*args):
        raise ValueError("DDP overlap offsets require separate active-time qualification")
    monkeypatch.setattr(analysis, "convert_trace", no_projection)
    def simulate(mode, rep, ordinal, ranks, value, output, **kwargs):
        assert kwargs["case"] == "dense_overlap" and set(ranks) == set(range(4))
        path = tmp_path / f"{mode}-{rep}-{ordinal}.json"
        predicted = deepcopy(simulation)
        if missing_bucket and (rep, ordinal) == (1, 8):
            predicted["ranks"][0]["communication"].pop()
        path.write_text(json.dumps(predicted))
        return {"mode": mode, "repetition": rep, "ordinal": ordinal, "actual_ms": value,
                "predicted_ms": value, "simulation": str(path)}
    monkeypatch.setattr(analysis, "simulate_sample", simulate)
    result = analysis.analyze_formal(None, matrix, capture, actual, tmp_path)
    structure = result["overlap_structure"]
    assert structure["complete"] and structure["exact_bucket_match"] is (not missing_bucket)
    assert len(structure["samples"]) == 30
    assert all(len(sample["ranks"]) == 4 for sample in structure["samples"])
    assert len(result["simulation_samples"]) == 60  # both event modes, active conversion refused
    assert result["compute"]["passed"] and result["steps"]["passed"]
    markdown = q6.render_markdown({"case": "dense_overlap", "scope": "Synthetic", "overlap_structure": structure})
    assert "Overlap Structure" in markdown and "Native buckets" in markdown
    json.dumps(result, allow_nan=False)


def test_dense_overlap_cpu_source_freeze_uses_own_native_timing_and_parser(modules, monkeypatch, tmp_path):
    analysis, _, _ = modules
    launcher = importlib.import_module("submit_target_dense_q6_analysis")
    case = analysis.get_case("dense_overlap")
    receipt = {"image": launcher.IMAGE, "terminal": {"phase": "Succeeded"}, "owner_exit_code": 0,
               "freeze_released": True, "source_hashes_unchanged": True,
               "source_sha256": {str(ROOT / "megatron/profiler" / name): launcher.sha256(ROOT / "megatron/profiler" / name)
                                  for name in ("core020_capture.py", "cmd.py")}}
    for suffix in ("submission", "plan", "business", "verified"):
        (tmp_path / f"{case.prefix}_native_timing_{suffix}_{case.marker}.json").write_text(json.dumps(receipt))
    for rank in range(4):
        (tmp_path / f"{case.prefix}_timing_submission_matrix_rank{rank}.json").write_text(json.dumps(dict(receipt, rank=rank)))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"case": case.name, "marker": "matrix", "protocol": {"warmup_steps": 5,
        "measured_steps": 10, "repetitions": 3, "compute_error_limit": .05,
        "simulated_step_error_limit": .10, "trimming": False, "scaling": False}}))
    files = launcher.source_files("formal", tmp_path, matrix, case=case)
    assert INTEGRATION / "simulate_trace_step.py" in files
    assert INTEGRATION / "target_dense_q6.py" in files
    assert ROOT / "megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py" in files
    assert tmp_path / f"{case.prefix}_native_timing_business_{case.marker}.json" in files
    assert not any("20261119dw" in str(path) or "20261119dl" in str(path) for path in files)
    verify_sources = launcher.verify_sources
    def verify_fixture(hashes):
        for filename, expected in hashes.items():
            assert launcher.sha256(filename) == expected
        # Private pytest scratch is not a worker mount; check traversal for repo sources.
        verify_sources({filename: expected for filename, expected in hashes.items() if Path(filename).is_relative_to(ROOT)})
    monkeypatch.setattr(launcher, "verify_sources", verify_fixture)
    with pytest.raises(ValueError, match="released-unit matrix"):
        launcher.prepare_plan("formal", "synthetic", matrix, tmp_path, matrix_sha256=launcher.sha256(matrix))
    assert not (tmp_path / f"{case.prefix}_q6_plan_synthetic.json").exists()


def test_attribute_native_collects_all_overlap_ranks_samples_and_uses_strict_residuals(modules, monkeypatch, tmp_path):
    analysis, _, _ = modules
    commands = [{"tag": f"repetition{rep}_nvtx", "repetition": rep, "case": "dense_overlap",
        "world_size": 4, "directory": str(tmp_path)} for rep in range(3)]
    native, _ = comparison_fixture()
    steps, ranges = [], []
    for rank in range(4):
        lines = []
        for ordinal in range(15):
            origin_ns = (rank * 10000 + ordinal * 100) * 1000000
            steps.append({"label": f"dense_native_sample|rank={rank}|sample={ordinal}",
                "start_ns": origin_ns, "end_ns": origin_ns + 50000000, "activities": []})
            ranges.append({"start_ns": origin_ns, "end_ns": origin_ns + 20000000, "tid": rank,
                "kind": "command", "fields": {"rank": str(rank), "cmd_uid": f"native-trigger-{rank}", "op": "backward_step"}})
            for bucket, operation in enumerate(native[rank]["communication"]):
                fields = dict(operation["trace_metadata"], iter=ordinal)
                lines.append(trace_line(rank, "ddp_grad_comm", **fields))
                ranges.append({"start_ns": origin_ns + (2 + bucket * 4) * 1000000,
                    "end_ns": origin_ns + (2 + bucket * 4) * 1000000 + 100,
                    "tid": rank, "kind": "bucket", "fields": {"rank": str(rank), "buffer": "0", "bucket": str(bucket)}})
        (tmp_path / f"rank{rank}.txt").write_text("\n".join(lines))
    class Inputs:
        def json(self, filename):
            return {"warmup_steps": 5, "measured_steps": 10, "commands": commands}
        def bind(self, filename):
            assert Path(filename).is_relative_to(tmp_path)
            return Path(filename)
    monkeypatch.setattr(analysis, "export_commands", lambda *args: commands)
    def observed(*args, **kwargs):
        assert kwargs["include_overlap"] is True
        return {"steps": steps, "overlap_ranges": ranges}
    def summarize(*args, **kwargs):
        assert kwargs["case"] == "dense_overlap" and kwargs["residual_kind"] is None
        return {"qualified_compute": False}
    monkeypatch.setattr(analysis, "observed_profile", observed)
    monkeypatch.setattr(analysis, "summarize_steps", summarize)
    result = analysis.attribute_native(Inputs(), tmp_path, tmp_path / "out", "dense_overlap")
    assert len(result["overlap_samples"]) == 30 and not result["qualified_compute"]
    for sample in result["overlap_samples"]:
        assert [len(rank["communication"]) for rank in sample["ranks"]] == [3, 3, 1, 1]


def test_simulated_hidden_share_counts_compute_suboperations_and_excludes_wait(modules):
    _, q6, _ = modules
    native, simulation = comparison_fixture()
    rank = simulation["ranks"][0]
    rank.pop("compute_intervals_ms")
    # The parent has a zero-duration command anchor; only its executed compute sub-op covers the bucket.
    rank["compute"][0]["finish_time"] = 0
    rank["compute"].extend([
        {"name": "comp_subop", "join_time": 2, "finish_time": 4},
        {"name": "dp_allreduce", "join_time": 4, "finish_time": 20}])
    result = q6.compare_overlap(native, simulation)
    assert result["ranks"][0]["matched_buckets"][0]["simulated"]["hidden_ms"] == 2
    assert result["ranks"][0]["matched_buckets"][1]["simulated"]["hidden_ms"] == 0


def test_analytical_bucket_enqueue_order_uses_host_launch_not_compute_prefix(modules, tmp_path):
    lines = pp1_hooks()
    emitted = [(2, 2001., .10), (1, 2001., .03), (0, 2000., .17)]
    slots = [i for i, row in enumerate(lines[0]) if ':ddp_grad_comm(' in row]
    for i, (bucket, host, prefix) in zip(slots, emitted, strict=True):
        lines[0][i] = bucket_line(0, bucket, 5, host, prefix, trigger='backward_step-r0-3',
            trigger_op='backward_step', trigger_batch_id=23, native=False)
    engine = pp1_engine(modules, tmp_path, lines)
    engine.start_running()
    timeline = engine.timeline_manager.stages_timeline_process_dict[0]
    buckets = timeline.comm_timeline
    assert [(op.trace_metadata['bucket_id'], op.trace_metadata['launch_timestamp_ms'],
             op.trace_metadata['compute_launch_offset_ms']) for op in buckets] == [emitted[2], *emitted[:2]]
    parent, = [op for op in timeline.comp_timeline if op.cmd_uid == 'backward_step-r0-3']
    assert buckets[0].join_time == pytest.approx(parent.join_time + .17)
    assert all(op.resolved_ddp_wait_uid == 'wait-r0' for op in buckets)
