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
