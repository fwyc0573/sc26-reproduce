"""Replay the retained H800 trace to verify complete asynchronous attribution."""

import importlib.util
import json
from pathlib import Path
import sqlite3


root = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "nsys_launch_oracle", root / "tests/integration/megatron_fidelity/analyze_nsys_launches.py"
)
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
fixture = root / "tests/integration/megatron_fidelity/fixtures/async_launch_projection.json"


def connection():
    conn = sqlite3.connect(":memory:")
    tables = json.loads(fixture.read_text())["tables"]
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
