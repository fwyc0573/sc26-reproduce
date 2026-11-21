"""CPU regressions for formal Dense matrix isolation, accounting and strict workers."""

from collections import Counter
import copy
import importlib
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
    assert matrix["marker"] == "20261121b3formal"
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
