"""CPU regressions for formal Dense matrix isolation, accounting and strict workers."""

from collections import Counter
import copy
import importlib
from itertools import product
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    return SimpleNamespace(
        timing=importlib.import_module("target_dense_timing_matrix"),
        cases=importlib.import_module("target_timing_cases"),
        fake=importlib.import_module("target_dense_fake_work"),
        launcher=importlib.import_module("submit_target_dense_timing_matrix"),
        worker=importlib.import_module("run_target_dense_timing_matrix"),
        release=importlib.import_module("release_target_dense_timing_matrix"))


def capture(row):
    expected = row["expected"]
    samples = [{"ordinal": ordinal, "iteration": ordinal + 1, "measured": ordinal >= 5,
                "forward_count": 4, "backward_count": 4, "optimizer_count": 1,
                "commands": [{"name": name, "duration_ms": 1.0}
                             for name, count in expected["coarse_per_measured_step"].items()
                             for unused in range(count)] if ordinal >= 5 else []}
               for ordinal in range(15)]
    verdict = {"rank": row["rank"], "timing_mode": row["mode"], "warmup_steps": 5,
               "recorded_steps": 15, "pipeline_receives": 60, "execution_completed": True,
               "passed": True, "samples": samples,
               "reductions": [{"ordinal": ordinal, "collectives": [{"local_input_exact": True, "output_exact": True}]}
                              for ordinal in range(15)]}
    lines = [f"rank:{row['rank']}:{name}(duration=0.0)"
             for name, count in {**expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}.items()
             for unused in range(count * 10)]
    return verdict, lines


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_mode_specific_counts(modules, rank, mode):
    expected = modules.timing.expected_counts(rank, mode)
    timed = mode in ("on", "on_nvtx")
    assert expected["coarse_records"] == ((140 if rank < 2 else 180) if timed else 0)
    assert expected["pp_records"] == (80 if timed else 0)
    assert expected["raw_records"] == ((220 if rank < 2 else 260) if timed else 0)
    assert expected["pipeline_receives"] == 60 and expected["strict_reductions"] == 15
    assert expected["profile_required"] == (mode in ("nvtx", "on_nvtx"))
    row = next(row for row in modules.timing.rank_commands("/example", rank) if row["mode"] == mode)
    verdict, lines = capture(row)
    observed = modules.timing.validate_capture(verdict, row, lines)
    assert observed["coarse_records"] == expected["coarse_records"]
    assert observed["pp_records"] == expected["pp_records"]


def test_order_and_separate_outputs(modules):
    rows = [row for rank in range(4) for row in modules.timing.rank_commands("/matrix", rank)]
    assert len(rows) == 48
    for field in ("directory", "output_directory", "log", "rank_business", "trace"):
        assert len({row[field] for row in rows}) == 48
    assert len({row["profile"] for row in rows if row["profile"]}) == 24
    for rank in range(4):
        selected = [row for row in rows if row["rank"] == rank]
        assert [(row["repetition"], row["mode"]) for row in selected] == [
            (repetition, mode) for repetition in range(3) for mode in modules.timing.MODES]
        for row in selected:
            command = row["command"]
            assert command[command.index("--output-directory") + 1] == row["output_directory"]
            assert command[command.index("--rank") + 1] == str(rank)
            assert command[command.index("--warmup-steps") + 1] == "5"
            assert (command[0] == "nsys") == row["expected"]["profile_required"]
    assert sum(row["expected"]["coarse_records"] for row in rows) == 3840
    assert sum(row["expected"]["pp_records"] for row in rows) == 1920


def overlap_business(case):
    ranks = []
    for rank in range(case.world):
        group_ranks = [rank % 2, rank % 2 + 2]
        ranks.append({"rank": rank, "report": f"/native/rank{rank}.json",
            "report_sha256": "a" * 64, "bucket_layout": [{
                "buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
                "param_dtype": "torch.float32", "grad_dtype": "torch.float32",
                "bucket_id": 0, "bucket_offset": 0, "bucket_numel": 4,
                "bucket_numel_unpadded": 4, "param_count": 1,
                "parameters": [f"rank{rank}.weight"], "group_ranks": group_ranks}]})
    return {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "ranks": ranks}


def qwen_overlap_business(case):
    ranks = []
    for rank in range(case.world):
        stage = rank // 4
        dense = list(range(stage * 4, stage * 4 + 4))
        layout = []
        for kind, members, count in (("dense", dense, 2 if stage == 0 else 1),
                                      ("expert", dense[rank % 2::2], 1)):
            for bucket in range(count):
                layout.append({"buffer_kind": kind, "buffer_index": 0, "chunk_index": 0,
                    "param_dtype": "torch.bfloat16", "grad_dtype": "torch.float32",
                    "bucket_id": bucket, "bucket_offset": bucket * 4, "bucket_numel": 4,
                    "bucket_numel_unpadded": 4, "param_count": 1,
                    "parameters": [f"stage{stage}.{kind}.weight{bucket}"], "group_ranks": members})
        ranks.append({"rank": rank, "report": f"/native/rank{rank}.json",
            "report_sha256": "a" * 64, "bucket_layout": layout})
    return {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "ranks": ranks}


def test_qwen_overlap_matrix_routes_all_rows_to_qwen_fake_worker_and_binds_layout(modules):
    case = modules.cases.get_case("expert_replicas_overlap")
    business = qwen_overlap_business(case)
    rows = [row for rank in range(case.world)
            for row in modules.timing.rank_commands("/qwen-matrix", rank, case, business)]

    assert len(rows) == 8 * 3 * 4
    assert {(row["rank"], row["repetition"], row["mode"]) for row in rows} == {
        (rank, repetition, mode)
        for rank in range(8) for repetition in range(3)
        for mode in modules.timing.MODES}
    for row in rows:
        command = row["command"]
        assert any(Path(argument).name == "target_qwen_fake_work.py" for argument in command)
        assert command[command.index("--case") + 1] == case.name
        assert row["expected"]["ddp_bucket_layout"] == business["ranks"][row["rank"]]["bucket_layout"]
        assert row["expected"]["ddp_grad_comm_per_measured_step"] == (
            len(business["ranks"][row["rank"]]["bucket_layout"]) if row["mode"] in ("on", "on_nvtx") else 0)


def overlap_capture(modules, row):
    expected = row["expected"]
    layout = expected["ddp_bucket_layout"]
    events = [{**bucket, "timing_domain": "metadata_only", "metadata_only": True,
        "status": "completed"} for bucket in layout]
    samples = []
    for ordinal in range(15):
        measured = ordinal >= 5
        timed = row["mode"] in ("on", "on_nvtx")
        samples.append({"ordinal": ordinal, "measured": measured,
            "forward_count": 4, "backward_count": 4, "optimizer_count": 1,
            "commands": [{"name": name, "duration_ms": 1.0}
                for name, count in expected["coarse_per_measured_step"].items()
                for unused in range(count)] if measured else [],
            "gradient_bucket_events": events if measured and timed else []})
    reductions = [{"ordinal": ordinal, "collectives": [
        {"local_input_exact": True, "output_exact": True,
         "ddp_bucket_metadata": bucket} for bucket in layout]}
        for ordinal in range(15)]
    counts = {**expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}
    if row["mode"] in ("on", "on_nvtx"):
        counts["ddp_grad_comm"] = expected["ddp_grad_comm_per_measured_step"]
    traces = [f"rank:{row['rank']}:{name}(duration=0.0)"
        for name, count in counts.items() for unused in range(count * 10)]
    verdict = {"case": "dense_overlap", "rank": row["rank"], "passed": True,
        "execution_completed": True, "timing_mode": row["mode"], "warmup_steps": 5,
        "recorded_steps": 15, "pipeline_receives": 60, "reductions": reductions,
        "samples": samples}
    return verdict, traces


def test_overlap_matrix_uses_published_layout_and_formal_protocol(modules, monkeypatch, tmp_path):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    source = tmp_path / "source.py"
    source.write_text("source-bound")
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [source])
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    case = modules.cases.get_case("dense_overlap")
    evidence = case.evidence(tmp_path)
    business = overlap_business(case)
    evidence["native_business"].write_text(json.dumps(business))
    monkeypatch.setattr(modules.timing, "prerequisites", lambda paths, case: {
        "native_operands_released": True, "bucket_layouts": {
            str(rank): case.bucket_layout(rank, business) for rank in range(case.world)}})

    matrix = modules.timing.prepare_matrix(case.name)
    modules.timing.validate_matrix(matrix)
    assert matrix["marker"] == case.marker
    assert matrix["protocol"]["warmup_steps"] == 5
    assert matrix["protocol"]["measured_steps"] == 10
    assert matrix["protocol"]["repetitions"] == 3
    assert matrix["protocol"]["modes"] == list(modules.timing.MODES)
    assert len(matrix["commands"]) == 48
    assert matrix["verification"]["planned_strict_state_replays"] == 4
    assert matrix["verification"]["planned_strict_state_rank_steps"] == 60
    assert matrix["verification"]["planned_ddp_grad_comm_records"] == 240
    for rank in range(4):
        rows = [row for row in matrix["commands"] if row["rank"] == rank]
        assert [(row["repetition"], row["mode"]) for row in rows] == [
            (repetition, mode) for repetition in range(3) for mode in modules.timing.MODES]
        assert all(row["command"][row["command"].index("--case") + 1] == case.name for row in rows)
        assert all(row["expected"]["ddp_grad_comm_per_measured_step"] ==
            (1 if row["mode"] in ("on", "on_nvtx") else 0) for row in rows)
        assert all(row["expected"]["ddp_grad_comm_records"] ==
            (10 if row["mode"] in ("on", "on_nvtx") else 0) for row in rows)


@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_overlap_fake_capture_counts_native_bucket_events_and_rejects_mismatch(modules, mode):
    case = modules.cases.get_case("dense_overlap")
    business = overlap_business(case)
    row = next(row for row in modules.timing.rank_commands("/matrix", 0, case, business)
               if row["mode"] == mode)
    verdict, traces = overlap_capture(modules, row)
    result = modules.timing.validate_capture(verdict, row, traces)
    assert result["strict_reductions"] == 15
    assert result["trace_name_counts"].get("ddp_grad_comm", 0) == row["expected"]["ddp_grad_comm_records"]

    broken = copy.deepcopy(verdict)
    if mode in ("on", "on_nvtx"):
        broken["samples"][5]["gradient_bucket_events"].clear()
    else:
        broken["reductions"][0]["collectives"][0]["ddp_bucket_metadata"]["bucket_id"] = 1
    with pytest.raises(ValueError):
        modules.timing.validate_capture(broken, row, traces)


@pytest.mark.parametrize("policy", ("overlap", "dense"))
def test_state_comparison_excludes_reduced_pre_dp_observation_only_for_overlap(modules, policy):
    fields = ("iteration", "forward_count", "backward_count", "finalization_count",
        "optimizer_count", "batches", "pipeline", "rng_before_step", "pre_dp_grads",
        "post_dp_grads", "grads_before_optimizer", "optimizer", "optimizer_state",
        "model_weights_after_optimizer", "scheduler_before_step", "collective_count", "rng_after_step")
    initial = {"parameter_shapes": [], "optimizer_initial_state": {}, "scheduler_initial_state": {},
        "gradient_scaling_factors": [], "shared_weights": [], "initial_rng_state": {}}
    reference_step = {name: [] for name in fields}
    candidate_step = copy.deepcopy(reference_step)
    candidate_step["pre_dp_grads"] = ["reduced"]
    reference = dict(initial, execution_completed=True, steps=[reference_step])
    candidate = dict(initial, execution_completed=True, steps=[candidate_step])
    case = "dense_overlap" if policy == "overlap" else "dense"
    result = modules.fake.compare_work(reference, candidate, case)
    assert result["exact"] is (policy == "overlap")
    if policy == "overlap":
        assert result["excluded_state_fields"] == ["pre_dp_grads"]
        assert result["state_comparison_policy"] == \
            "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions"


@pytest.mark.parametrize("valid", (True, False))
def test_overlap_worker_requires_exact_strict_state_preflight(modules, tmp_path, monkeypatch, valid):
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))
    monkeypatch.setattr(modules.worker, "socket_path", lambda path: "short-socket")
    row = {"command": [modules.timing.PYTHON, "target_dense_fake_work.py",
        "--output-directory", str(tmp_path / "unused"), "--rank", "0",
        "--timing-mode", "off", "--warmup-steps", "5"]}
    matrix = {"case": "dense_overlap", "cloud_directory": str(tmp_path / "cloud")}
    report = {"commands": []}

    def runner(command, **kwargs):
        output = Path(command[command.index("--output-directory") + 1])
        output.mkdir(parents=True)
        comparison = {"exact": valid,
            "steps": [{"exact": True} for _ in range(15)],
            "state_comparison_policy": "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions",
            "excluded_state_fields": ["pre_dp_grads"]}
        (output / "business.json").write_text(json.dumps({"case": "dense_overlap",
            "passed": valid, "execution_completed": True, "comparison": comparison}))
        audit = output / "audit"
        audit.mkdir()
        (audit / "rank0.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    save_calls = []
    def save():
        save_calls.append(True)

    if valid:
        result = modules.worker.run_strict_state_replay(matrix, 0, [row], report, save, runner)
        assert result["comparison"]["exact"]
        assert len(save_calls) == 1 and report["strict_state_replay"]["passed"]
    else:
        with pytest.raises(ValueError, match="did not exactly match native per-step state"):
            modules.worker.run_strict_state_replay(matrix, 0, [row], report, save, runner)


def receipt(directory, filename, name, gpu, terminal=None):
    value = {"name": name, "gpu": gpu}
    if terminal:
        value["terminal"] = {"phase": terminal}
    (directory / filename).write_text(json.dumps(value))


def platform(phases, nodes=None):
    calls = []

    def read(client, name, replicas=False):
        calls.append((name, replicas))
        job = {"status": {"phase": phases[name]}}
        return job, [{"status": {"nodeName": node}} for node in (nodes or {}).get(name, [])] if replicas else []

    return read, calls


def test_receipt_accounting_skips_terminal_and_deduplicates(modules, tmp_path):
    receipt(tmp_path, "a.json", "complete", 8, "Succeeded")
    receipt(tmp_path, "b.json", "pending", 2)
    receipt(tmp_path, "c.json", "starting", 1)
    receipt(tmp_path, "d.json", "running", 4)
    receipt(tmp_path, "e.json", "running", 4)
    receipt(tmp_path, "f.json", "live_terminal", 8)
    receipt(tmp_path, "g.json", "cpu", 0)
    read, calls = platform({"pending": "Pending", "starting": "Starting", "running": "Running", "live_terminal": "Failed"},
                           {"pending": ["node-a"], "starting": ["node-b"], "running": ["node-c"]})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 8 and not audit["blockers"]
    assert not any(name in ("complete", "cpu") for name, unused in calls)
    assert Counter(name for name, replicas in calls if not replicas)["running"] == 1
    assert audit["excluded_nodes"] == ["node-a", "node-b", "node-c"]
    assert audit["absent_jobs"] == []


def test_worktree_gpu_inventory_counts_and_excludes_sibling(modules, monkeypatch, tmp_path):
    roots = [tmp_path / 'current', tmp_path / 'sibling checkout']
    relative = Path('task_memory/task')
    current, sibling = [root / relative for root in roots]
    current.mkdir(parents=True)
    sibling.mkdir(parents=True)
    monkeypatch.setattr(modules.timing, 'ROOT', roots[0])

    def listing(command):
        assert command == ['git', '-C', str(roots[0]), 'worktree', 'list', '--porcelain']
        return ''.join(f'worktree {root}\nHEAD abc\n\n' for root in roots).encode()

    monkeypatch.setattr(modules.launcher.subprocess, 'check_output', listing)
    receipt(sibling, 'cp1.json', 'cp1', 2)
    read, calls = platform({'cp1': 'Running', 'unbound': 'Pending'}, {'cp1': ['cp1-node'], 'unbound': []})
    audit = modules.launcher.account_gpus(None, current, requested=4, reader=read)
    assert audit['known_active_task_gpu'] == 2 and audit['aggregate_task_gpu'] == 6
    assert audit['excluded_nodes'] == ['cp1-node'] and not audit['blockers']

    receipt(current, 'copy.json', 'cp1', 2)
    receipt(sibling, 'unbound.json', 'unbound', 3)
    calls.clear()
    audit = modules.launcher.account_gpus(None, current, requested=4, reader=read)
    assert audit['aggregate_task_gpu'] == 9 and audit['excluded_nodes'] == ['cp1-node']
    assert calls.count(('cp1', False)) == calls.count(('cp1', True)) == 1
    assert len(audit['resource_jobs']['cp1']['receipts']) == 2
    with pytest.raises(ValueError, match=r'unbound.*Eight-GPU task ceiling exceeded: 5 active \+ 4 requested'):
        modules.launcher.require_admission(audit)


def test_nine_gpus_refused(modules, tmp_path):
    receipt(tmp_path, "job.json", "busy", 8)
    read, unused = platform({"busy": "Running"}, {"busy": ["node-a", "node-b"]})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 9
    with pytest.raises(ValueError, match="8 active.*1 requested"):
        modules.launcher.require_admission(audit)


@pytest.mark.parametrize("phase", ("Pending", "Starting", "Running"))
@pytest.mark.parametrize("nodes", ([], [None], ["bound", None]))
def test_unbound_task_job_refused(modules, tmp_path, phase, nodes):
    receipt(tmp_path, "job.json", "unbound", 4)
    read, unused = platform({"unbound": phase}, {"unbound": nodes})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 5
    with pytest.raises(ValueError, match="unbound"):
        modules.launcher.require_admission(audit)


def test_absent_jobs_count_zero_but_other_query_errors_refuse(modules, tmp_path):
    receipt(tmp_path, "job.json", "deleted", 4)
    receipt(tmp_path, "duplicate.json", "deleted", 4)
    historical = {path.name: path.read_text() for path in tmp_path.iterdir()}

    class NotFoundException(Exception):
        status = 404

    class Forbidden(Exception):
        status = 403

    for disappears_during_replica_query in (False, True):
        def read(client, name, replicas=False):
            if disappears_during_replica_query and not replicas:
                return {"status": {"phase": "Running"}}, []
            raise NotFoundException()

        audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
        modules.launcher.require_admission(audit)
        assert audit["known_active_task_gpu"] == 0 and audit["aggregate_task_gpu"] == 1
        assert audit["absent_jobs"] == ["deleted"] and audit["excluded_nodes"] == []
        assert audit["resource_jobs"]["deleted"]["absent"]
        assert not audit["resource_jobs"]["deleted"]["active"]
        assert "query_error" not in audit["resource_jobs"]["deleted"]

    for error in (Forbidden(), TimeoutError()):
        def read(*args, **kwargs):
            raise error

        audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
        assert audit["aggregate_task_gpu"] is None and audit["absent_jobs"] == []
        with pytest.raises(ValueError, match="Cannot establish live phase/nodes"):
            modules.launcher.require_admission(audit)
    assert historical == {path.name: path.read_text() for path in tmp_path.iterdir()}


def test_malformed_receipt_is_fail_closed_but_unrelated_profile_is_not(modules, tmp_path):
    (tmp_path / "profile.json").write_text('{"latency": Na')
    audit = modules.launcher.account_gpus(None, tmp_path)
    assert not audit["blockers"] and audit["ignored_malformed_nonreceipt_json"] == ["profile.json"]
    (tmp_path / "receipt.json").write_text('{"name":"job", "gpu":')
    audit = modules.launcher.account_gpus(None, tmp_path)
    assert audit["aggregate_task_gpu"] is None
    with pytest.raises(ValueError, match="Malformed"):
        modules.launcher.require_admission(audit)


@pytest.mark.parametrize("failure", ("get_batch", "loss_func", "warmup", "reduction", "receives", "pp", "duration"))
def test_strict_command_checks_refuse_bad_capture(modules, failure):
    row = modules.timing.rank_commands("/example", 2)[1]
    verdict, lines = capture(row)
    if failure in ("get_batch", "loss_func"):
        index = next(index for index, command in enumerate(verdict["samples"][5]["commands"]) if command["name"] == failure)
        verdict["samples"][5]["commands"].pop(index)
    elif failure == "warmup":
        verdict["samples"][0]["commands"] = [{"name": "get_batch", "duration_ms": 1.0}]
    elif failure == "reduction":
        verdict["reductions"][10]["collectives"][0]["output_exact"] = False
    elif failure == "receives":
        verdict["pipeline_receives"] = 59
    elif failure == "pp":
        lines.pop()
    elif failure == "duration":
        verdict["samples"][5]["commands"][0]["duration_ms"] = float("nan")
    with pytest.raises(ValueError):
        modules.timing.validate_capture(verdict, row, lines)


@pytest.mark.parametrize("failure", (None, "returncode", "profile", "coarse"))
def test_worker_fresh_processes_and_failure_receipts(modules, tmp_path, monkeypatch, failure):
    rows = modules.timing.rank_commands(tmp_path / "cloud", 0)
    report = {"commands": [dict(row, verdict="NOT_RUN", returncode=None) for row in rows]}
    observed, snapshots = [], []
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))

    def runner(command, **kwargs):
        row = rows[len(observed)]
        observed.append((command, kwargs["env"]["TMPDIR"]))
        assert kwargs["cwd"] == modules.timing.TARGET
        assert command == row["command"]
        if failure == "returncode" and len(observed) == 2:
            kwargs["stdout"].write("injected failure\n")
            return SimpleNamespace(returncode=17)
        directory = Path(row["output_directory"])
        directory.mkdir()
        verdict, lines = capture(row)
        if failure == "coarse" and len(observed) == 2:
            verdict["samples"][5]["commands"].pop()
        Path(row["rank_business"]).write_text(json.dumps(verdict))
        Path(row["trace"]).write_text("\n".join(lines) + "\n")
        if row["profile"] and failure != "profile":
            Path(row["profile"]).write_bytes(b"nonempty profile")
        return SimpleNamespace(returncode=0)

    code = modules.worker.run_commands(rows, report, lambda: snapshots.append(copy.deepcopy(report)), runner)
    if failure:
        expected_runs = 3 if failure == "profile" else 2
        assert len(observed) == expected_runs
        assert code == (17 if failure == "returncode" else 1)
        assert report["commands"][expected_runs - 1]["verdict"] == "FAIL"
        assert all(row["verdict"] == "NOT_RUN" for row in report["commands"][expected_runs:])
        assert not report["passed"]
    else:
        assert code == 0 and report["passed"] and report["execution_completed"]
        assert len(observed) == 12 and all(row["verdict"] == "PASS" for row in report["commands"])
    assert [directory for unused, directory in observed] == [str(temporary / f"{ordinal:02d}") for ordinal in range(len(observed))]
    assert snapshots[-1] == report
    assert all(Path(row["log"]).is_file() for row in report["commands"] if row["verdict"] != "NOT_RUN")


@pytest.mark.parametrize("rank", range(4))
def test_worker_socket_paths_fit_unix_limit(modules, rank):
    # multiprocessing listeners live at $TMPDIR/pymp-XXXXXXXX/listener-XXXXXXXX; sun_path holds 107 bytes plus NUL.
    matrix = {"marker": modules.timing.MARKER}
    unused, command = modules.launcher.worker_command(Path("matrix.json"), matrix, rank)
    exports = dict(line.removeprefix("export ").split("=", 1) for line in command[2].splitlines() if line.startswith("export "))
    last = len(modules.timing.rank_commands(modules.timing.CLOUD, rank)) - 1
    socket = f"{exports['TMPDIR']}/{last:02d}/pymp-{'X' * 8}/listener-{'X' * 8}"
    assert exports["TMPDIR"].endswith(f"target_dense_timing_{modules.timing.MARKER}_rank{rank}")
    assert len(socket) <= 107


def test_recursive_task_module_freeze(modules, tmp_path):
    found = modules.timing.task_module_sources([INTEGRATION / "target_dense_fake_work.py"])
    assert {"target_dense_fake_work.py", "target_dense_replay.py", "capture_target_native.py",
            "dense_reduction_replay.py", "target_work_audit.py", "audit_old_dense_work.py"} <= {path.name for path in found}
    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    hashes = {str(source): modules.timing.sha256(source)}
    assert all(modules.timing.verify_hashes(hashes).values())
    source.write_text("value = 2\n")
    assert not all(modules.timing.verify_hashes(hashes).values())
    source.chmod(0o600)
    with pytest.raises(ValueError, match="world-readable"):
        modules.timing.verify_readable([source])


def test_release_verifies_live_container_and_source_freeze(modules, tmp_path):
    source = tmp_path / "source.py"
    source.write_text("frozen\n")
    matrix = tmp_path / "matrix.json"
    matrix.write_text("{}")
    receipt_value = {"name": "job", "terminal": {"phase": "Succeeded"}, "image": "qualified-image",
                     "expected_nfs": "qualified-nfs", "source_hashes_unchanged": True,
                     "source_sha256": {str(source): modules.timing.sha256(source)},
                     "matrix": str(matrix), "matrix_sha256": modules.timing.sha256(matrix)}
    container = {"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}

    def read(*args, **kwargs):
        return {"metadata": {"uid": "uid"}, "status": {"phase": "Succeeded"},
                "spec": {"image": "qualified-image", "mount": "qualified-nfs"}}, [
                    {"status": {"containerStatuses": [container]}}]

    assert modules.release.verify_release(None, receipt_value, 0, read)["replica_exit_codes"] == [0]
    container["restartCount"] = 1
    with pytest.raises(ValueError, match="zero restarts"):
        modules.release.verify_release(None, receipt_value, 0, read)
    container["restartCount"] = 0
    source.write_text("changed")
    with pytest.raises(ValueError, match="freeze changed"):
        modules.release.verify_release(None, receipt_value, 0, read)


@pytest.mark.parametrize("h800_required", (True, False))
def test_launcher_wraps_templates_preserves_h800_and_records_absent_jobs(modules, tmp_path, monkeypatch, capsys, h800_required):
    matrix = {"marker": modules.timing.MARKER, "cloud_directory": str(modules.timing.CLOUD / f"target_dense_timing_{modules.timing.MARKER}"),
              "status": "prepared_not_submitted", "submitted": False, "source_sha256": {}}
    matrix["commands"] = [row for rank in range(4) for row in modules.timing.rank_commands(matrix["cloud_directory"], rank)]
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(matrix))
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    monkeypatch.setattr(modules.launcher, "worker_command", lambda *args: ({"image": "image"}, ["worker"]))
    read, unused = platform({"active": "Running"}, {"active": ["node-a"]})
    receipt(tmp_path, "active.json", "active", 4)
    receipt(tmp_path, "deleted.json", "deleted", 2)

    class NotFoundException(Exception):
        status = 404

    def reader(client, name, replicas=False):
        if name == "deleted":
            raise NotFoundException()
        return read(client, name, replicas=replicas)

    account = modules.launcher.account_gpus
    monkeypatch.setattr(modules.launcher, "account_gpus", lambda client, task: account(client, task, reader=reader))
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setattr(sys, "argv", ["launcher", "--matrix", str(path), "--rank", "1", "--dry-run"])
    configs = []

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            configs.append(self)

    class Task:
        def to_k8s_template(self, **kwargs):
            return {"replicas": 1, "positiveTags": configs[-1].positive_tags if h800_required else [],
                    "template": {"spec": {
                        "containers": [{"resources": {"limits": {"cpu": 8, "memory": "128000Mi", "nvidia.com/gpu": 1}}}],
                        "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                            "nodeSelectorTerms": [{"matchExpressions": [{"key": "gpu", "operator": "In", "values": ["H800"]}]}]}}}}}}

    original_template = Task.to_k8s_template

    class Job:
        def __init__(self, *args, **kwargs):
            self.job = self

        def add(self, *args, **kwargs):
            pass

        def to_k8s_template(self, **kwargs):
            return {"spec": {"taskSpecs": {"default": Task().to_k8s_template()}}}

    def forbidden(*args, **kwargs):
        pytest.fail("Dry-run must not submit or wait")

    for name, attributes in {
        "brainpp.rjob.struct": {"Task": Task},
        "steptron.exp.base_exp": {"ResourceConfig": Config},
        "steptron.utils.stepmind": {"RJob": Job, "get_rjob_client": lambda: None, "spawn_tasks": forbidden},
        "steptron.utils.stepmind_control": {"RJobWorkers": SimpleNamespace(wait=forbidden)},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    assert modules.launcher.main() == (0 if h800_required else 2)
    output = json.loads(capsys.readouterr().out)
    assert output["job_created"] is False and len(output["worker_commands"]) == 12
    assert output["gpu_admission"]["aggregate_task_gpu"] == 5
    assert output["absent_jobs"] == output["gpu_admission"]["absent_jobs"] == ["deleted"]
    assert output["gpu_admission"]["unresolved_job_count"] == 0
    assert output["node_exclusion_check"]["excluded_nodes_enforced"]
    assert output["node_exclusion_check"]["h800_required"] is h800_required
    assert bool(output["gpu_admission"]["blockers"]) is not h800_required
    assert modules.launcher.exclusions_serialized(output["affinity"], ["node-a"])
    assert Task.to_k8s_template is original_template
    assert configs[0].gpu == 1 and configs[0].cpu == 8 and configs[0].mem_gb == 128
    assert configs[0].positive_tags == ["H800"] and not hasattr(configs[0], "node_selectors")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["active.json", "deleted.json", "matrix.json"]

    if h800_required:
        control = sys.modules["steptron.utils.stepmind_control"]
        monkeypatch.setattr(control.RJobWorkers, "wait", lambda workers: None)
        monkeypatch.chdir(ROOT)
        monkeypatch.setenv("EXP_ID", "test")
        monkeypatch.setattr(sys, "argv", ["launcher", "--matrix", str(path), "--rank", "1"])

        def spawn(*args, **kwargs):
            assert Task.to_k8s_template is not original_template
            payload = Task().to_k8s_template()
            assert modules.launcher.exclusions_serialized(payload["template"]["spec"]["affinity"], ["node-a"])
            control.RJobWorkers.wait(SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="submitted"))))

        monkeypatch.setattr(sys.modules["steptron.utils.stepmind"], "spawn_tasks", spawn)
        monkeypatch.setattr(modules.launcher, "inspect_job", lambda *args, **kwargs: ({"status": {"phase": "Succeeded"}}, []))
        assert modules.launcher.main() == 0
        submitted = json.loads((tmp_path / f"target_dense_timing_submission_{modules.timing.MARKER}_rank1.json").read_text())
        assert submitted["absent_jobs"] == submitted["gpu_admission"]["absent_jobs"] == ["deleted"]
        assert submitted["excluded_nodes"] == ["node-a"]
        assert submitted["aggregate_committed_gpus_including_this"] == 5
        assert Task.to_k8s_template is original_template


def test_template_exclusions_preserve_every_term_and_restore_original(modules):
    excluded = ["occupied-a", "occupied-b"]
    h800 = {"key": "gpu", "operator": "In", "values": ["H800"]}
    required = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
        "nodeSelectorTerms": [
            {"matchExpressions": [h800], "matchFields": [{"key": "metadata.name", "operator": "In", "values": ["allowed"]}]},
            {"matchExpressions": [h800, {"key": "zone", "operator": "In", "values": ["east"]}]}]}}}

    class Task:
        def to_k8s_template(self, marker):
            assert marker == "forwarded"
            return {"positiveTags": ["H800"], "template": {"spec": {"affinity": copy.deepcopy(required)}}}

    original_template = Task.to_k8s_template
    baseline = Task().to_k8s_template("forwarded")
    with modules.launcher.excluded_node_templates(Task, []):
        assert Task.to_k8s_template is original_template
        assert Task().to_k8s_template("forwarded") == baseline
    with modules.launcher.excluded_node_templates(Task, excluded):
        payload = Task().to_k8s_template(marker="forwarded")
        assert payload["positiveTags"] == ["H800"]
        affinity = payload["template"]["spec"]["affinity"]
        assert modules.launcher.exclusions_serialized(affinity, excluded)
        terms = affinity["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        originals = required["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        for term, original in zip(terms, originals):
            assert term["matchExpressions"] == original["matchExpressions"]
            assert term["matchFields"] == original.get("matchFields", []) + [
                {"key": "metadata.name", "operator": "NotIn", "values": [node]} for node in excluded]
    assert Task.to_k8s_template is original_template
    with pytest.raises(RuntimeError, match="injected"):
        with modules.launcher.excluded_node_templates(Task, excluded):
            raise RuntimeError("injected")
    assert Task.to_k8s_template is original_template
    assert not modules.launcher.exclusions_serialized({}, excluded)
    assert modules.launcher.exclusions_serialized({}, [])
    terms.append({"matchExpressions": [h800]})
    assert not modules.launcher.exclusions_serialized(affinity, excluded)
    terms.pop()
    terms[-1]["matchFields"][-1]["values"] = ["occupied-a"]
    assert not modules.launcher.exclusions_serialized(affinity, excluded)
    terms[-1]["matchFields"][-2:] = [{"key": "metadata.name", "operator": "NotIn", "values": excluded}]
    assert not modules.launcher.exclusions_serialized(affinity, excluded)


def qwen_overlap_prerequisites(modules, monkeypatch, task, case=None):
    timing = modules.timing
    case = case or modules.cases.get_case("expert_replicas_overlap")
    monkeypatch.setattr(timing, "TASK", task)
    target = task / "target"
    target.mkdir()
    monkeypatch.setattr(timing, "TARGET", target)
    source_hashes = {}
    for name in ("native", "cpu", "qualification", "readiness"):
        # Every real receipt freezes the immutable target checkout alongside the harness that
        # produced it, and only the target half gates consumption.
        sources = (target / f"{name}.py", task / f"{name}.py")
        for source in sources:
            source.write_text(f"# {name} {source.parent.name}\n")
        source_hashes[name] = {str(source): timing.sha256(source) for source in sources}
    business = qwen_overlap_business(case)
    arguments = modules.cases.training_arguments(case, None)
    business.update(source_hashes_unchanged=True, total_rank_steps=case.world * 15,
        deterministic_backward=case.deterministic_backward,
        configuration_report=str(case.configuration),
        commands=[{"case": case.name, "training_arguments": arguments}])
    reductions = []
    unique_buckets = {json.dumps(bucket, sort_keys=True): bucket
        for rank in business["ranks"] for bucket in rank["bucket_layout"]}
    for step in range(15):
        for ordinal, bucket in enumerate(unique_buckets.values()):
            reductions.append({"step": step, "ordinal": ordinal,
                "members": bucket["group_ranks"], "ddp_bucket_metadata": bucket})
    docs = {
        "native_business": business,
        "native_submission": {"freeze_released": True, "owner_exit_code": 0,
            "terminal": {"phase": "Succeeded"}, "image": modules.cases.IMAGE,
            "source_sha256": source_hashes["native"],
            "command": ["/bin/bash", "-c", "exec native"]},
        "qualification_submission": {"freeze_released": True, "owner_exit_code": 0,
            "terminal": {"phase": "Succeeded"}, "image": modules.cases.IMAGE},
        "qualification": {"passed": True, "execution_completed": True, "case": case.name,
            "ranks": case.world, "steps": 15, "total_rank_steps": case.world * 15,
            "native_directory": str(case.native_directory()),
            "source_sha256": source_hashes["qualification"], "reductions": reductions},
        "native_verified": {"passed": True},
        "cpu_qualification": {"passed": True, "execution_completed": True, "case": case.name,
            "target_source": str(target), "arguments": arguments, "source_sha256": source_hashes["cpu"]},
        "readiness": {"passed": True, "execution_completed": True, "case": case.name,
            "capture_fixture": {"passed": True}, "bucket_fixture": {"passed": True},
            "dense_replay": {"passed": True, "cases": [{"passed": True}]},
            "parallel_replay": {"passed": True, "timed_parallel_replay_boundaries_exact": 40,
                "timed_parallel_metadata_records": 40}, "source_sha256": source_hashes["readiness"]},
    }
    files = case.evidence(task)

    def save():
        files["native_business"].write_text(json.dumps(docs["native_business"]))
        docs["qualification"]["native_business_sha256"] = timing.sha256(files["native_business"])
        docs["native_verified"]["business_sha256"] = timing.sha256(files["native_business"])
        for key, value in docs.items():
            files[key].write_text(json.dumps(value))

    save()
    return case, files, docs, save


def test_prepare_qwen_overlap_matrix_uses_shared_complete_prerequisites(modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [files["native_business"]])
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    matrix = modules.timing.prepare_matrix(case.name)
    modules.timing.validate_matrix(matrix)
    assert len(matrix["commands"]) == 96
    assert matrix["verification"]["planned_strict_state_replays"] == 8
    assert matrix["verification"]["planned_strict_state_rank_steps"] == 120
    assert matrix["verification"]["planned_ddp_grad_comm_records"] == 1200
    evidence = matrix["prerequisite_evidence"]
    assert evidence["native_release_verified"]
    assert evidence["native_bucket_layouts"] == {str(rank): 3 if rank < 4 else 2 for rank in range(8)}
    assert all(len(evidence["bucket_collective_orders"][str(rank)]) == 15 for rank in range(8))
    assert evidence["training_arguments"] == docs["cpu_qualification"]["arguments"]


@pytest.mark.parametrize("failure", [
    "parallel_boundaries", "parallel_metadata", "native_image", "qualification_image",
    "native_source_unchanged", "rank_coverage", "native_verified_file", "native_verified_binding",
    "cpu_file", "cpu_arguments", "cpu_hash", "native_target_hash", "training_arguments",
    "deterministic_backward", "empty_layout", "duplicate_layout", "missing_bucket", "duplicate_bucket",
    "readiness_hash", "qualification_hash", "unmeasured_replay", "native_not_released", "qualification_not_released",
    "capture_seam", "gradient_bucket", "missing_readiness_target", "other_readiness_target",
])
def test_qwen_overlap_prerequisites_refuse_incomplete_evidence(modules, monkeypatch, tmp_path, failure):
    case, files, docs, save = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    if failure == "parallel_boundaries":
        docs["readiness"]["parallel_replay"]["timed_parallel_replay_boundaries_exact"] = 39
    elif failure == "parallel_metadata":
        docs["readiness"]["parallel_replay"]["timed_parallel_metadata_records"] = 39
    elif failure.endswith("_image"):
        docs[failure.removesuffix("_image") + "_submission"]["image"] = "different"
    elif failure == "native_source_unchanged":
        docs["native_business"]["source_hashes_unchanged"] = False
    elif failure == "rank_coverage":
        docs["native_business"]["ranks"].pop()
    elif failure == "cpu_arguments":
        docs["cpu_qualification"]["arguments"] = []
    elif failure.endswith("_hash"):
        key = {"native_target_hash": "native_submission", "cpu_hash": "cpu_qualification",
               "readiness_hash": "readiness", "qualification_hash": "qualification"}[failure]
        Path(next(path for path in docs[key]["source_sha256"]
                  if Path(path).is_relative_to(modules.timing.TARGET))).write_text("# changed\n")
    elif failure == "training_arguments":
        docs["native_business"]["commands"][0]["training_arguments"] = []
    elif failure == "deterministic_backward":
        docs["native_business"]["deterministic_backward"] = False
    elif failure == "empty_layout":
        docs["native_business"]["ranks"][0]["bucket_layout"] = []
    elif failure == "duplicate_layout":
        layout = docs["native_business"]["ranks"][0]["bucket_layout"]
        layout.append(copy.deepcopy(layout[0]))
    elif failure == "missing_bucket":
        docs["qualification"]["reductions"].pop()
    elif failure == "duplicate_bucket":
        docs["qualification"]["reductions"].append(copy.deepcopy(docs["qualification"]["reductions"][-1]))
    elif failure == "unmeasured_replay":
        docs["readiness"]["dense_replay"]["cases"] = []
    elif failure == "missing_readiness_target":
        sources = docs["readiness"]["source_sha256"]
        docs["readiness"]["source_sha256"] = {path: digest for path, digest in sources.items()
            if not Path(path).is_relative_to(modules.timing.TARGET)}
    elif failure == "other_readiness_target":
        docs["readiness"]["target_source"] = str(tmp_path / "other-checkout")
    elif failure == "capture_seam":
        docs["readiness"]["capture_fixture"]["passed"] = False
    elif failure == "gradient_bucket":
        docs["readiness"]["bucket_fixture"]["passed"] = False
    elif failure.endswith("_not_released"):
        docs[failure.removesuffix("_not_released") + "_submission"]["freeze_released"] = False
    save()
    if failure == "native_verified_file":
        files["native_verified"].unlink()
    elif failure == "native_verified_binding":
        files["native_verified"].write_text(json.dumps({"passed": True, "business_sha256": "stale"}))
    elif failure == "cpu_file":
        files["cpu_qualification"].unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        modules.timing.prerequisites([], case)


def test_overlap_prerequisites_report_a_moved_harness_source_without_refusing_it(
        modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    moved = next(path for path in docs["readiness"]["source_sha256"]
                 if not Path(path).is_relative_to(modules.timing.TARGET))
    Path(moved).write_text("# moved\n")
    drift = modules.timing.prerequisites([], case)["harness_source_drift"]["readiness"]
    assert drift == {"refrozen": [], "unobserved": [moved]}
    drift = modules.timing.prerequisites([Path(moved)], case)["harness_source_drift"]["readiness"]
    assert drift == {"refrozen": [moved], "unobserved": []}


def test_overlap_matrix_sources_include_readiness_freeze(modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    paths = modules.timing.source_paths(case)
    assert set(map(Path, docs["readiness"]["source_sha256"])) <= set(paths)
    assert files["native_verified"] in paths and files["cpu_qualification"] in paths
    assert INTEGRATION / "submit_target_dense_overlap_qualification.py" in paths


def test_overlap_qualification_plan_selects_family_and_freezes_ring(modules, monkeypatch, tmp_path):
    from dataclasses import replace
    launcher = importlib.import_module("submit_target_dense_overlap_qualification")
    case = replace(modules.cases.get_case("expert_replicas_overlap"), name="next_qwen_overlap")
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    configuration = tmp_path / "next.json"
    original = json.loads(case.configuration.read_text())
    original["case"] = case.name
    configuration.write_text(json.dumps(original))
    case = replace(case, configuration=configuration)
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    case, files, _, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path, case)
    # Preparation refuses previously published qualification outputs.
    files["qualification"].unlink()
    files["qualification_submission"].unlink()
    ring = tmp_path / "ring.json"
    ring.write_text(json.dumps({"groups": []}))
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    with pytest.raises(ValueError, match="four-member data-parallel"):
        launcher.prepare_plan(case.name)
    plan = launcher.prepare_plan(case.name, ring_schedule=ring)
    command = plan["command"]
    assert Path(command[2]).name == "qualify_target_qwen_operands.py"
    assert command[command.index("--case") + 1] == case.name
    assert command[command.index("--native-directory") + 1] == str(case.native_directory())
    assert command[command.index("--ring-schedule") + 1] == str(ring)
    assert command[command.index("--threads") + 1] == "16"
    assert str(ring) in plan["source_sha256"]
    assert command[2] in plan["source_sha256"]


@pytest.mark.parametrize("case_name, family_probes", [
    ("dense_overlap", ("probe_target_dense_replay.py",)),
    ("expert_replicas_overlap", ("probe_target_qwen_parallel_replay.py", "probe_target_qwen_overlap_replay.py")),
])
def test_overlap_readiness_freezes_executed_probes_and_transitive_imports(modules, case_name, family_probes):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    # Both registered overlap families run two pipeline stages, so both execute the capture seam and
    # gradient bucket probes and both freeze them next to their own family probes.
    probes = [INTEGRATION / name for name in ("prepare_target_overlap_cpu.py", "probe_target_capture.py",
        "probe_target_gradient_buckets.py", *family_probes)]
    paths = set(readiness.source_paths(modules.cases.get_case(case_name), Path("/absent"), probes))
    assert set(probes) <= paths
    assert {INTEGRATION / name for name in ("target_reduction_capture.py", "capture_target_native.py")} <= paths
    assert ROOT / "megatron-sim-engine/src/core/simu_engine.py" in paths


@pytest.mark.parametrize("pad", [False, True])
def test_overlap_readiness_refuses_missing_capture_cell_even_if_padded(modules, pad):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    rows = [dict(record_overlap_events=flag, timing_mode=mode, stage=stage)
            for flag, mode, stage in product((False, True), modules.timing.MODES, (0, 1))]
    report = dict(passed=True, execution_completed=True, cases=rows)
    readiness.capture_fixture_ready(report)
    rows.remove(dict(record_overlap_events=True, timing_mode="off", stage=1))
    if pad:
        rows.append(rows[0])
    with pytest.raises(ValueError, match=r"missing .*True, 'off', 1"):
        readiness.capture_fixture_ready(report)


def test_readiness_preserves_child_digests_and_rejects_drift(modules, monkeypatch, tmp_path):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    helper = tmp_path / "helpers_cpp.so"
    helper.write_bytes(b"observed by child")
    child = {"source_sha256": {str(helper): modules.timing.sha256(helper)}}
    assert readiness.source_manifest([], [child]) == child["source_sha256"]
    helper.write_bytes(b"changed after child ran")
    with pytest.raises(ValueError, match="changed during preparation"):
        readiness.source_manifest([], [child])
    with pytest.raises(ValueError, match="different digests"):
        readiness.source_manifest([helper], [child])


@pytest.mark.parametrize("case_name", ["dense", "dense_overlap"])
def test_dense_plans_byte_identical_to_released_baseline_with_real_bucket_layouts(modules, monkeypatch, case_name):
    import hashlib
    import subprocess
    from datetime import datetime, timezone

    native_path = Path("/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/") / (
        "task_2026-11-12_megatron_trace_fidelity_migration/"
        "target_dense_overlap_native_inputs_business_20261121b3inputsb.json")
    if not native_path.is_file():
        pytest.skip("Released four-H800 native receipt is required for the byte-compatibility check")
    business = json.loads(native_path.read_text())
    assert {row["rank"]: len(row["bucket_layout"]) for row in business["ranks"]} == {0: 65, 1: 65, 2: 1, 3: 1}
    baseline = ModuleType("timing_d7c1fba")
    baseline.__file__ = str(INTEGRATION / "target_dense_timing_matrix.py")
    source = subprocess.check_output(["git", "show", "d7c1fba:tests/integration/megatron_fidelity/target_dense_timing_matrix.py"], cwd=ROOT)
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)

    class FixedDatetime:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 24, tzinfo=timezone.utc)

    read_text = Path.read_text
    expected_path = modules.cases.get_case("dense_overlap").evidence(modules.timing.TASK)["native_business"]
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
        json.dumps(business) if path == expected_path else read_text(path, *args, **kwargs))
    plans = []
    for module in (baseline, modules.timing):
        monkeypatch.setattr(module, "datetime", FixedDatetime)
        monkeypatch.setattr(module, "source_paths", lambda *args: [INTEGRATION / "target_timing_cases.py"])
        monkeypatch.setattr(module, "prerequisites", lambda *args: {"stubbed": True})
        monkeypatch.setattr(module, "verify_readable", lambda paths: None)
        plans.append(json.dumps(module.prepare_matrix(case_name), indent=2).encode() + b"\n")
    assert plans[0] == plans[1]
    print("BASELINE_PLAN", case_name, "sha256", hashlib.sha256(plans[1]).hexdigest(), "bytes", len(plans[1]))
