"""Replay the retained H800 trace to verify complete asynchronous attribution."""

import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest


root = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "nsys_launch_oracle", root / "tests/integration/megatron_fidelity/analyze_nsys_launches.py"
)
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
fixture = root / "tests/integration/megatron_fidelity/fixtures/async_launch_projection.json"


def connection(projection=fixture):
    conn = sqlite3.connect(":memory:")
    tables = json.loads(projection.read_text())["tables"]
    for name, table in tables.items():
        conn.execute('CREATE TABLE "' + name + '" (' + ','.join('"' + col + '"' for col in table["columns"]) + ')')
        conn.executemany('INSERT INTO "' + name + '" VALUES (' + ','.join('?' for _ in table["columns"]) + ')', table["rows"])
    return conn


def test_launch_attribution_recovers_all_streams_and_boundary_spill():
    with connection() as conn:
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    step = report["steps"][0]
    assert report["qualified"]
    assert len(step["kernels"]) == 54
    assert {k["stream"] for k in step["kernels"]} == {7, 13}
    assert sum(k["outlives_cmd"] for k in step["kernels"]) == 6
    for phase in ("forward_step", "backward_step", "optimizer_step"):
        assert sum(k["op"] == phase for k in step["kernels"]) == 18
    assert step["compute"]["active_ms"] < sum(row["active_ms"] for row in step["phases"].values())
    assert step["compute"]["kernel_ms"] >= step["compute"]["active_ms"]


def test_legacy_host_clipping_is_not_the_compute_oracle():
    with connection() as conn:
        report = oracle.analyze(conn, "fidelity_oracle_probe")
        ranges = oracle.breakdown.load_nvtx_cmd_ranges(conn, "cmd_trace", oracle.breakdown.DEFAULT_OPS, None)
        legacy = oracle.breakdown.summarize_nvtx_ranges(ranges, oracle.breakdown.load_kernels_for_ranges(conn, ranges))
    actual = report["steps"][0]["phases"]
    for row in legacy:
        assert abs(row["compute_kernel_ms"] - actual[row["op"]]["active_ms"]) / actual[row["op"]]["active_ms"] > 0.90


def test_missing_runtime_correlation_disqualifies_the_trace():
    with connection() as conn:
        conn.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE rowid=(SELECT MAX(rowid) FROM CUPTI_ACTIVITY_KIND_RUNTIME)")
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    assert not report["qualified"]
    assert len(report["orphan_correlations"]) == 1


def test_unlabelled_autograd_thread_is_rejected_in_actual_cuda_projection():
    projection = root / "tests/integration/megatron_fidelity/fixtures/autograd_sequence_activities.json"
    tables = json.loads(projection.read_text())["tables"]
    with sqlite3.connect(":memory:") as conn:
        for name, table in tables.items():
            conn.execute('CREATE TABLE "' + name + '" (' + ','.join('"' + col + '"' for col in table["columns"]) + ')')
            conn.executemany('INSERT INTO "' + name + '" VALUES (' + ','.join('?' for _ in table["columns"]) + ')', table["rows"])
        report = oracle.analyze(conn, "autograd_sequence_probe")
    samples = [row for row in report["steps"] if "sample=-1" not in row["label"]]
    assert len(samples) == 3
    assert not report["qualified"]
    assert set(report["activity_tables"]) == {"kernel", "memcpy", "memset"}
    for sample in samples:
        assert len(sample["kernels"]) == 12
        assert len(sample["unknown_kernels"]) == 7
        assert all(row["launch_tid"] != sample["kernels"][0]["launch_tid"]
                   for row in sample["unknown_kernels"])


def test_memory_launches_contribute_to_complete_compute_union():
    with connection() as conn:
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start,end,streamId,globalPid,correlationId)")
        kernel = conn.execute("SELECT start,end,streamId,globalPid,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1").fetchone()
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?)", kernel)
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    step = report["steps"][0]
    assert report["qualified"]
    assert len(step["activities"]) == 55
    assert len(step["kernels"]) == 54
    assert step["compute"]["memory_ms"] > 0
    assert step["compute"]["gpu_activity_ms"] > step["compute"]["kernel_ms"]


def test_actual_autograd_node_labels_resolve_both_threads_and_memory():
    projection = root / "tests/integration/megatron_fidelity/fixtures/autograd_node_activities.json"
    document = json.loads(projection.read_text())
    assert document["business"]["node_provenance"]
    with sqlite3.connect(":memory:") as conn:
        for name, table in document["tables"].items():
            conn.execute('CREATE TABLE "' + name + '" (' + ','.join('"' + col + '"' for col in table["columns"]) + ')')
            conn.executemany('INSERT INTO "' + name + '" VALUES (' + ','.join('?' for _ in table["columns"]) + ')', table["rows"])
        report = oracle.analyze(conn, "autograd_sequence_probe")
    measured = [row for row in report["steps"] if "sample=-1" not in row["label"]]
    assert len(measured) == 3
    for sample in measured:
        assert sample["qualified"]
        assert len(sample["activities"]) == 14
        assert len(sample["kernels"]) == 12
        assert len({row["launch_tid"] for row in sample["kernels"]}) == 2
        assert len(sample["unknown_activities"]) == 0
        assert sample["compute"]["memory_ms"] > 0


def test_engine_frame_owns_gradient_add_after_node_hooks():
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE NVTX_EVENTS (start,end,globalTid,text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start,globalTid,correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start,end,streamId,globalPid,correlationId)")
        pid = 1 << 24
        tid = pid + 2
        node = "cmd_trace|rank=0|op=backward_step|state=steady|stage=0|batch=0|iter=0|cmd_uid=bwd1|autograd_node=AddBackward0"
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)", [
            (0, 1000, pid + 1, "engine_probe|step=0"),
            (100, 500, tid, "autograd::engine::evaluate_function: AddBackward0"),
            (150, 300, tid, node), (160, 290, tid, node + "|phase=compute"),
        ])
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (400,?,7)", (tid,))
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (450,600,7,?,7)", (pid,))
        report = oracle.analyze(conn, "engine_probe")
    assert report["qualified"]
    activity = report["steps"][0]["activities"][0]
    assert activity["op"] == "backward_step"
    assert activity["kind"] == "compute"
    assert activity["outlives_cmd"]


def test_standalone_compute_phase_retains_its_explicit_command_identity():
    with connection() as conn:
        row = conn.execute("SELECT start,end,streamId,globalPid,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1").fetchone()
        api = conn.execute("SELECT start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=?", (row[4],)).fetchone()
        conn.execute("DELETE FROM NVTX_EVENTS WHERE globalTid=? AND start<=? AND end>? AND text LIKE 'cmd_trace|%'", (api[1], api[0], api[0]))
        label = "cmd_trace|rank=0|op=optimizer_step|state=finalize|stage=0|batch=0|iter=0|cmd_uid=opt1|phase=compute|optimizer_phase=zero_grad"
        conn.execute("INSERT INTO NVTX_EVENTS (start,end,globalTid,text) VALUES (?,?,?,?)", (api[0],api[0]+1,api[1],label))
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    activity = next(row for row in report["steps"][0]["activities"] if row["activity_id"] == 1)
    assert activity["op"] == "optimizer_step"
    assert activity["kind"] == "compute"
    assert activity["cmd_uid"] == "opt1"


def test_explicit_replay_io_is_accounted_separately_from_compute():
    with connection() as conn:
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start,end,streamId,globalPid,correlationId)")
        row = conn.execute("SELECT start,end,streamId,globalPid,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1").fetchone()
        api = conn.execute("SELECT start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=?", (row[4],)).fetchone()
        correlation = 900001
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start,globalTid,correlationId) VALUES (?,?,?)", (api[0],api[1],correlation))
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?)", (*row[:4],correlation))
        conn.execute("INSERT INTO NVTX_EVENTS (start,end,globalTid,text) VALUES (?,?,?,?)", (api[0],api[0]+1,api[1],"scaling_replay_io|rank=0"))
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    step = report["steps"][0]
    assert step["qualified"]
    assert len(step["replay_activities"]) == 2
    assert step["replay_io"]["active_ms"] > 0
    assert step["compute"]["memory_ms"] == 0


def test_empty_communication_scope_retains_actual_launch_boundary():
    with connection() as conn:
        start, tid = conn.execute("SELECT start, globalTid FROM NVTX_EVENTS WHERE text LIKE 'fidelity_oracle_probe|%'").fetchone()
        conn.execute("INSERT INTO NVTX_EVENTS (start,end,globalTid,text) VALUES (?,?,?,?)",
            (start + 1, start + 11, tid,
             "cmd_trace|rank=0|op=loss_func|state=steady|stage=0|batch=0|iter=0|cmd_uid=loss1|phase=comm"))
        report = oracle.analyze(conn, "fidelity_oracle_probe")
    scope = next(row for row in report["steps"][0]["phase_ranges"]
                 if row["fields"].get("cmd_uid") == "loss1")
    assert scope["start"] == start + 1
    assert scope["end"] == start + 11
    assert scope["fields"]["phase"] == "comm"


def native_qwen_forward_connection():
    return connection(root / "tests/integration/megatron_fidelity/fixtures/native_qwen_forward_scalar_activities.json")


def test_native_forward_call_owns_scalar_work_after_model_cmd():
    with native_qwen_forward_connection() as conn:
        report = oracle.analyze(conn, "dense_native_sample")
    step = report["steps"][0]
    assert report["qualified"]
    assert len(step["activities"]) == 5
    assert not step["unknown_activities"]
    assert sum(row["kind"] == "comm" for row in step["activities"]) == 1
    assert step["communication"]["active_ms"] == 0.317279
    assert step["compute"]["active_ms"] == 0.00912
    for activity in step["activities"]:
        if activity["kind"] == "compute":
            assert activity["op"] == "forward_step"
            assert activity["cmd_uid"] == "cmd-d42ecadb7cfa"


def test_native_forward_call_with_multiple_command_uids_stays_unqualified():
    with native_qwen_forward_connection() as conn:
        row = conn.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE text LIKE 'cmd_trace|%' AND text NOT LIKE '%phase=%' AND text LIKE '%op=forward_step|%'").fetchone()
        conn.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)", (*row[:3], row[3].replace("cmd-d42ecadb7cfa", "ambiguous-second-command")))
        report = oracle.analyze(conn, "dense_native_sample")
    assert not report["qualified"]
    assert len(report["steps"][0]["unknown_activities"]) == 3


TP_FINALIZATION = root / "tests/integration/megatron_fidelity/fixtures/native_qwen_tp_finalization_activities.json"


def test_native_finalization_owns_local_work_and_real_collective_without_cmd_uid():
    with connection(TP_FINALIZATION) as conn:
        report = oracle.analyze(conn, "dense_native_sample")
    assert report["qualified"]
    step = report["steps"][0]
    assert len(step["activities"]) == 3
    assert step["compute"]["active_ms"] == 0.004896
    assert step["communication"]["active_ms"] == 1.023678
    assert sum(row["kind"] == "comm" for row in step["activities"]) == 1
    for row in step["activities"]:
        assert row["op"] == "finalize_model_grads"
        assert row["cmd_uid"] is None
        assert row["native_call"] == "2_finalize_model_grads_func"


def test_native_finalization_classification_uses_launch_scope_not_kernel_name():
    with connection(TP_FINALIZATION) as conn:
        conn.execute("UPDATE StringIds SET value='local_kernel' WHERE id=(SELECT demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE rowid=625927)")
        conn.execute("UPDATE StringIds SET value='nccl_misleading_name' WHERE id=(SELECT demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE rowid=625925)")
        report = oracle.analyze(conn, "dense_native_sample")
    assert report["qualified"]
    assert report["steps"][0]["communication"]["active_ms"] == 1.023678
    assert report["steps"][0]["compute"]["active_ms"] == 0.004896


def test_missing_native_finalization_scope_does_not_claim_its_activities():
    with connection(TP_FINALIZATION) as conn:
        conn.execute("DELETE FROM NVTX_EVENTS WHERE text='2_finalize_model_grads_func'")
        report = oracle.analyze(conn, "dense_native_sample")
    assert not report["qualified"]
    assert len(report["steps"][0]["unknown_activities"]) == 3


def test_explicit_cmd_phase_keeps_identity_inside_native_finalization():
    with connection(TP_FINALIZATION) as conn:
        label = "cmd_trace|rank=2|op=dp_allreduce|state=finalize|stage=0|batch=0|iter=5|cmd_uid=actual-dp-command"
        conn.executemany("INSERT INTO NVTX_EVENTS(start,end,globalTid,text) VALUES (?,?,?,?)", [
            (23372436222, 23372474909, 281647178065944, label),
            (23372436222, 23372474909, 281647178065944, label + "|phase=compute"),
        ])
        report = oracle.analyze(conn, "dense_native_sample")
    assert report["qualified"]
    rows = {row["activity_id"]: row for row in report["steps"][0]["activities"]}
    assert rows[625925]["cmd_uid"] == "actual-dp-command"
    assert rows[625925]["op"] == "dp_allreduce"
    assert rows[625927]["cmd_uid"] is None
    assert rows[54709]["cmd_uid"] is None


def test_coalesced_dp_allreduce_launch_scope_separates_comm_from_local_scaling_without_kernel_name():
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId, demangledName)")
        pid = 1 << 24
        tid = pid + 1
        label = "cmd_trace|rank=0|op=dp_allreduce|state=finalize|stage=0|batch=0|iter=5|cmd_uid=dp-cmd-1"
        conn.executemany("INSERT INTO StringIds VALUES (?, ?)", [
            (1, "nccl_misleading_local_scale"),
            (2, "aten_misleading_comm_kernel"),
        ])
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", [
            (0, 1000, tid, "dense_native_sample|rank=0|sample=5"),
            (100, 900, tid, label),
            (105, 895, tid, label + "|phase=compute"),
            (300, 800, tid, "c10d::allreduce_coalesced_, seq = 1, op_id = 2"),
            (310, 790, tid, "nccl:allreduce_coalesced, op_id = 3"),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", [
            (150, tid, 101),
            (400, tid, 102),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)", [
            (1_000_000, 3_000_000, 7, pid, 101, 1),
            (4_000_000, 44_000_000, 22, pid, 102, 2),
        ])
        report = oracle.analyze(conn, "dense_native_sample")
    assert report["qualified"]
    step = report["steps"][0]
    assert step["unknown_activities"] == []
    assert step["compute"]["active_ms"] == 2.0
    assert step["communication"]["active_ms"] == 40.0
    by_corr = {row["correlation_id"]: row for row in step["activities"]}
    assert by_corr[101]["kind"] == "compute"
    assert by_corr[101]["op"] == "dp_allreduce"
    assert by_corr[101]["cmd_uid"] == "dp-cmd-1"
    assert by_corr[102]["kind"] == "comm"
    assert by_corr[102]["op"] == "dp_allreduce"
    assert by_corr[102]["cmd_uid"] is None


def test_empty_fake_coalesced_dp_scope_preserves_active_trace_subop_conversion():
    active_spec = importlib.util.spec_from_file_location(
        "active_trace_for_coalesced_test",
        root / "tests/integration/megatron_fidelity/build_active_compute_trace.py",
    )
    active_trace = importlib.util.module_from_spec(active_spec)
    active_spec.loader.exec_module(active_trace)

    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId)")
        pid = 1 << 24
        tid = pid + 1
        label = "cmd_trace|rank=0|op=dp_allreduce|state=finalize|stage=0|batch=0|iter=5|cmd_uid=dp-cmd-1"
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", [
            (0, 1000, tid, "dense_native_sample|rank=0|sample=5"),
            (100, 900, tid, label),
            (105, 895, tid, label + "|phase=compute"),
            (200, 210, tid, label + "|phase=comm"),
            (220, 230, tid, label + "|phase=comm"),
            (300, 800, tid, "c10d::allreduce_coalesced_, op_id = 9"),
        ])
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (150, tid, 201))
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (1_000_000, 3_000_000, 7, pid, 201))
        report = oracle.analyze(conn, "dense_native_sample")
    step = report["steps"][0]
    assert step["qualified"]
    subops = [
        "trace_src_func=all_reduce,duration=0.0,timestamp=97.0,input__shape=[2048],input__dtype=torch.float16,group=dp,comm_func=allreduce",
        "trace_src_func=all_reduce,duration=0.0,timestamp=98.0,input__shape=[2048],input__dtype=torch.float16,group=dp,comm_func=allreduce",
    ]
    line = (
        "rank:0:dp_allreduce(stage_id=0,batch_id=0,mg_state=finalize,"
        "duration=5.0,group_kind=dp,cmd_uid=dp-cmd-1,op_semantics=None,"
        "finalize_base_duration_ms=5.0,input__shape=[4096],"
        f"input__dtype=torch.float16,timestamp=100.0,sub_operations={subops})"
    )
    corrected, result = active_trace.convert_trace([line], step)
    assert result["compute_active_ms"] == 2.0
    assert result["commands"][0]["sub_operation_count"] == 2
    _, _, fields = active_trace.trace_utils.parse_trace_line(corrected[0])
    assert fields["duration"] == 2.0
    assert fields["finalize_base_duration_ms"] == 2.0
    assert len(fields["sub_operations"]) == 2


def test_multi_pid_multi_step_analyze_preserves_exact_order_and_provenance():
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start, end, streamId, globalPid, correlationId)")
        pid0, pid1 = 1 << 24, 2 << 24
        tid0, tid1 = pid0 + 1, pid1 + 1
        cmd0 = "cmd_trace|rank=0|op=forward_step|state=steady|stage=0|batch=0|iter=0|cmd_uid=c0"
        cmd1 = "cmd_trace|rank=1|op=backward_step|state=steady|stage=0|batch=0|iter=0|cmd_uid=c1"
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", [
            (0, 1000, tid0, "multi_probe|rank=0|sample=0"),
            (1000, 2000, tid0, "multi_probe|rank=0|sample=1"),
            (100, 300, tid0, cmd0),
            (110, 290, tid0, cmd0 + "|phase=compute"),
            (350, 450, tid0, "scaling_replay_io|rank=0"),
            (1100, 1300, tid0, "aten::add_"),
            (1120, 1280, tid0, "aten::scalar"),
            (0, 2000, tid1, "multi_probe|rank=1|sample=0"),
            (200, 400, tid1, cmd1),
            (210, 390, tid1, cmd1 + "|phase=compute"),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", [
            (150, tid0, 11),
            (380, tid0, 12),
            (1150, tid0, 13),
            (250, tid1, 21),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", [
            (200_000, 500_000, 7, pid0, 11),
            (1_200_000, 1_400_000, 7, pid0, 13),
            (300_000, 700_000, 8, pid1, 21),
        ])
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)", (400_000, 500_000, 7, pid0, 12))
        report = oracle.analyze(conn, "multi_probe")
    assert [row["label"] for row in report["steps"]] == [
        "multi_probe|rank=0|sample=0",
        "multi_probe|rank=1|sample=0",
        "multi_probe|rank=0|sample=1",
    ]
    s0, s2, s1 = report["steps"]
    assert [row["correlation_id"] for row in s0["activities"]] == [11, 12]
    assert s0["compute"]["active_ms"] == 0.3
    assert s0["replay_io"]["active_ms"] == 0.1
    assert [row["fields"]["op"] for row in s0["phase_ranges"] if "op" in row["fields"]] == ["forward_step"]
    assert len(s1["unknown_activities"]) == 1
    assert [row["text"] for row in s1["unknown_activities"][0]["enclosing_nvtx"]] == [
        "aten::scalar", "aten::add_", "multi_probe|rank=0|sample=1",
    ]
    assert [row["correlation_id"] for row in s2["activities"]] == [21]
    assert s2["compute"]["active_ms"] == 0.4


def test_observed_profile_exports_to_tmpdir_cleans_sqlite_and_writes_compact_launches(monkeypatch, tmp_path):
    q6_spec = importlib.util.spec_from_file_location(
        "analyze_target_dense_q6_for_profile_test",
        root / "tests/integration/megatron_fidelity/analyze_target_dense_q6.py",
    )
    q6_mod = importlib.util.module_from_spec(q6_spec)
    fidelity_dir = str(root / "tests/integration/megatron_fidelity")
    monkeypatch.syspath_prepend(fidelity_dir)
    q6_spec.loader.exec_module(q6_mod)

    scratch = tmp_path / "worker_tmp"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    inputs_root = tmp_path / "cloud"
    inputs_root.mkdir()
    rep = inputs_root / "sample.nsys-rep"
    rep.write_bytes(b"nsys")
    inputs = q6_mod.Inputs(inputs_root)
    destination = tmp_path / "exports" / "rep0.sqlite"
    export_commands = []

    def fake_run(command, check, stdout, stderr):
        export_commands.append(command)
        output_arg = next(item.split("=", 1)[1] for item in command if item.startswith("--output="))
        output_path = Path(output_arg)
        assert output_path.is_relative_to(scratch / "nsys_sqlite")
        with sqlite3.connect(output_path) as conn:
            conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
            conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
            conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId)")
            pid = 1 << 24
            tid = pid + 1
            conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", [
                (0, 500, tid, "dense_native_sample|rank=0|sample=5"),
                (100, 400, tid, "cmd_trace|rank=0|op=forward_step|state=steady|stage=0|batch=0|iter=5|cmd_uid=f1"),
                (110, 390, tid, "cmd_trace|rank=0|op=forward_step|state=steady|stage=0|batch=0|iter=5|cmd_uid=f1|phase=compute"),
            ])
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (150, tid, 1))
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (200_000, 1_200_000, 7, pid, 1))
        stdout.write("exported\n")

    monkeypatch.setattr(q6_mod.subprocess, "run", fake_run)
    result = q6_mod.observed_profile(inputs, rep, None, destination)
    assert len(export_commands) == 1
    assert "--force-overwrite=true" in export_commands[0]
    assert not destination.exists()
    assert list((scratch / "nsys_sqlite").iterdir()) == []
    assert result["steps"][0]["activities"]
    launches = json.loads(destination.with_suffix(".launches.json").read_text())
    assert launches["qualified"] is True
    step_summary = launches["steps"][0]
    assert step_summary["activity_count"] == 1
    assert step_summary["kernel_count"] == 1
    assert step_summary["phase_range_count"] == 1
    for omitted in ("activities", "kernels", "replay_activities", "phase_ranges", "unknown_kernels"):
        assert omitted not in step_summary


def test_observed_profile_skips_warmup_provenance_serialization_and_preserves_measured(monkeypatch, tmp_path):
    q6_spec = importlib.util.spec_from_file_location(
        "analyze_target_dense_q6_for_warmup_test",
        root / "tests/integration/megatron_fidelity/analyze_target_dense_q6.py",
    )
    q6_mod = importlib.util.module_from_spec(q6_spec)
    monkeypatch.syspath_prepend(str(root / "tests/integration/megatron_fidelity"))
    q6_spec.loader.exec_module(q6_mod)

    controls_spec = importlib.util.spec_from_file_location(
        "analyze_old_dense_native_controls_for_warmup_test",
        root / "tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py",
    )
    controls_mod = importlib.util.module_from_spec(controls_spec)
    controls_spec.loader.exec_module(controls_mod)

    scratch = tmp_path / "worker_tmp"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    inputs = q6_mod.Inputs(tmp_path)
    db_path = tmp_path / "profile.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId)")
        pid = 1 << 24
        tid = pid + 1
        nvtx_rows = []
        runtime_rows = []
        kernel_rows = []
        for ordinal in range(15):
            base = ordinal * 1000
            nvtx_rows.append((base, base + 900, tid, f"dense_native_sample|rank=0|sample={ordinal}"))
            if ordinal in (0, 5):
                nvtx_rows.append((base + 100, base + 400, tid, "aten::add_, op_id = 1"))
                corr = ordinal + 1
                runtime_rows.append((base + 200, tid, corr))
                kernel_rows.append((1_000_000 + base, 1_000_500 + base, 7, pid, corr))
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", nvtx_rows)
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", runtime_rows)
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", kernel_rows)

    destination = tmp_path / "exports" / "rep0.sqlite"
    result = q6_mod.observed_profile(inputs, None, db_path, destination)
    assert len(result["steps"]) == 15
    assert result["steps"][0]["unknown_activities"][0]["enclosing_nvtx"] == []
    assert [row["text"] for row in result["steps"][5]["unknown_activities"][0]["enclosing_nvtx"]]

    launches = json.loads(destination.with_suffix(".launches.json").read_text())
    warmup_step = launches["steps"][0]
    assert warmup_step["warmup"] is True
    assert warmup_step["unknown_activity_count"] == 1
    assert warmup_step["unknown_kernel_count"] == 1
    assert "unknown_activities" not in warmup_step
    assert "unknown_kernels" not in warmup_step

    measured_step = launches["steps"][5]
    assert "warmup" not in measured_step
    assert measured_step["unknown_activity_count"] == 1
    assert measured_step["unknown_kernel_count"] == 1
    assert "unknown_kernels" not in measured_step
    assert len(measured_step["unknown_activities"]) == 1
    assert any("aten::add_" in row["text"] for row in measured_step["unknown_activities"][0]["enclosing_nvtx"])

    summary = controls_mod.summarize_steps(result, 5, 10, 1)
    assert summary["complete_steps"] is True
    assert not summary["qualified_compute"]
    assert len(summary["ranks"][0]["samples"]) == 10


def test_c10d_reduce_scatter_launch_scopes_separate_comm_in_forward_and_autograd_backward():
    active_spec = importlib.util.spec_from_file_location(
        "active_trace_for_rs_test",
        root / "tests/integration/megatron_fidelity/build_active_compute_trace.py",
    )
    active_trace = importlib.util.module_from_spec(active_spec)
    active_spec.loader.exec_module(active_trace)

    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, globalTid, correlationId)")
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, streamId, globalPid, correlationId)")
        pid = 1 << 24
        main_tid = pid + 1
        bwd_tid = pid + 2
        fwd_label = "cmd_trace|rank=0|op=forward_step|state=steady|stage=0|batch=0|iter=5|cmd_uid=fwd-1"
        bwd_label = "cmd_trace|rank=0|op=backward_step|state=steady|stage=0|batch=0|iter=5|cmd_uid=bwd-1"
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", [
            (0, 2000, main_tid, "dense_native_sample|rank=0|sample=5"),
            (100, 500, main_tid, fwd_label),
            (110, 490, main_tid, fwd_label + "|phase=compute"),
            (200, 300, main_tid, "c10d::reduce_scatter_, op_id = 1"),
            (600, 1500, main_tid, bwd_label),
            (610, 1490, main_tid, bwd_label + "|phase=compute"),
            (700, 1300, bwd_tid, "autograd::engine::evaluate_function: MmBackward0"),
            (710, 1290, bwd_tid, bwd_label + "|autograd_node=MmBackward0"),
            (720, 1280, bwd_tid, bwd_label + "|phase=compute|autograd_node=MmBackward0"),
            (800, 1000, bwd_tid, "c10d::reduce_scatter_, op_id = 2"),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", [
            (150, main_tid, 101),
            (250, main_tid, 102),
            (750, bwd_tid, 103),
            (850, bwd_tid, 104),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", [
            (100_000, 1_100_000, 7, pid, 101),
            (1_200_000, 4_200_000, 7, pid, 102),
            (5_000_000, 7_000_000, 7, pid, 103),
            (7_100_000, 12_100_000, 7, pid, 104),
        ])
        report = oracle.analyze(conn, "dense_native_sample")
    step = report["steps"][0]
    assert step["qualified"] is True
    assert step["compute"]["active_ms"] == pytest.approx(3.0)
    assert step["communication"]["active_ms"] == pytest.approx(8.0)
    assert step["phases"]["forward_step"]["active_ms"] == pytest.approx(1.0)
    assert step["phases"]["backward_step"]["active_ms"] == pytest.approx(2.0)

    subop = (
        "trace_src_func=reduce_scatter,duration=0.0,timestamp=97.0,"
        "input__shape=[256, 1024],input__dtype=torch.bfloat16,group=tp,comm_func=reducescatter"
    )
    lines = [
        "rank:0:forward_step(stage_id=0,batch_id=0,mg_state=steady,duration=1.0,"
        "cmd_uid=fwd-1,timestamp=100.0,sub_operations=[])",
        "rank:0:backward_step(stage_id=0,batch_id=0,mg_state=steady,duration=2.0,"
        f"cmd_uid=bwd-1,timestamp=200.0,sub_operations=[{subop!r}])",
    ]
    # Add placeholder phase=comm range inside backward_step matching the sub_operation.
    step_with_comm = dict(step, phase_ranges=[
        dict(r) for r in step["phase_ranges"]
    ] + [{"start": 800, "end": 1000, "fields": {"op": "backward_step", "phase": "comm", "cmd_uid": "bwd-1"}}])
    corrected, converted = active_trace.convert_trace(lines, step_with_comm)
    assert converted["compute_active_ms"] == pytest.approx(3.0)
    assert [row["sub_operation_count"] for row in converted["commands"]] == [0, 1]
    assert len(corrected) == 2


@pytest.mark.parametrize('rank', (0, 3))
def test_cp2_training_launch_witnesses(monkeypatch, tmp_path, rank):
    monkeypatch.syspath_prepend(str(root / 'tests/integration/megatron_fidelity'))
    from probe_context_budget import get_case, refused
    from probe_context_budget_controls import training_launch_controls

    training_launch_controls(get_case('dense_te_cp2'), tmp_path, rank, refused)


def test_forward_lane_binding_requires_the_full_regime_and_a_decisive_release(monkeypatch):
    monkeypatch.syspath_prepend(str(root / 'tests/integration/megatron_fidelity'))
    from context_budget import ForwardLanes, get_case, lane_regime, measured_window, overlap_summary, protocol
    from context_budget_analysis import forward_overlap

    case = get_case('dense_te_cp2')
    roles = ('setup', 'partial.0', 'partial.1', 'correction.0', 'correction.1')
    groups = {k: [dict(launch_ns=t, start_ns=t+1, end_ns=t+2, correlation_id=t, activity='kernel',
                       stream=slot, budget_owner=dict(role=k))]
              for k, t, slot in zip(roles, range(0, 50, 10), (7, 7, 13, 7, 13), strict=True)}
    identity = dict(case=case.name, device='CPU fixture', CUDA_DEVICE_MAX_CONNECTIONS='1')
    serial = forward_overlap(groups, 0, [], True)
    assert serial['verdict'] == 'serial-in-issue-order'
    samples = [dict(rank=r, step=step, lane_identity=identity, lane_capture=dict(run=r), parents=[
        dict(phase='forward', mb=mb, forward_overlap=[dict(serial, invocation=i) for i in range(protocol(case).invocations)])
        for mb in range(case.microbatches)]) for r in range(case.world) for step in measured_window(case)]
    window = overlap_summary(case, samples)
    with pytest.raises(ValueError, match='delayed peer release control'):
        lane_regime(case, window, [])
    early = dict(release_ns=5, drain_start_ns=10, drain_end_ns=11, partial0=[2, 3, 8], partial1=[15, 16, 17], correction0=[20, 21, 22])
    for local, policy in [([20, 21, 22], ForwardLanes.READY), ([20, 104, 105], ForwardLanes.ORDERED)]:
        late = dict(early, release_ns=100, partial1=[15, 101, 102], correction0=local)
        controls = [dict(protocol='cp-peer-release-v1', rank=r, identity=identity, sham=dict(passed=True),
                         trials=[dict(early=early, delayed=late)]) for r in range(case.world)]
        bound = lane_regime(case, window, controls)
        assert bound['policy'] == policy and bound['invocations'] == 2560
        assert bound['peer_holds'] == dict(partial_start=False, drain_return=False)
    # Only rank 0 changes. A decisive control on the other three cannot qualify it.
    with pytest.raises(ValueError, match='control for each rank'):
        lane_regime(case, window, controls[1:])
    queued = dict(late, partial1=[15, 110, 111], correction0=[20, 114, 115])
    control = dict(controls[0], trials=[dict(early=early, delayed=queued)])
    assert lane_regime(case, window, [control, *controls[1:]])['policy'] == ForwardLanes.ORDERED
    for change, reason in [
        (dict(partial0=[2, 101, 108]), 'partial did not finish before peer release'),
        (dict(drain_end_ns=102, partial1=[105, 110, 111], correction0=[112, 114, 115]), 'late host issue'),
        (dict(correction0=[103, 114, 115]), 'late host issue'),
        (dict(partial0=[]), 'missing partial0'),
    ]:
        changed = dict(control, trials=[dict(early=early, delayed=queued | change)])
        with pytest.raises(ValueError, match=reason):
            lane_regime(case, window, [changed, *controls[1:]])
    for sham in ({'passed': False}, {}, None):
        with pytest.raises(ValueError, match='missing or failed peer release sham'):
            lane_regime(case, window, [dict(control, sham=sham), *controls[1:]])
    samples[-1]['lane_identity'] = dict(identity, CUDA_DEVICE_MAX_CONNECTIONS='8')
    changed = overlap_summary(case, samples)
    assert changed['stage=1/position=1']['verdict'] == 'refused'
    with pytest.raises(ValueError, match='refused forward lane window'):
        lane_regime(case, changed, controls)
    samples[-1]['lane_identity'] = identity
    samples[-1]['parents'][-1]['forward_overlap'].pop()
    assert overlap_summary(case, samples)['stage=1/position=1']['reasons'] == ['incomplete invocation window']
