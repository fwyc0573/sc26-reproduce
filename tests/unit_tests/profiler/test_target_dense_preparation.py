"""CPU preparation regressions using the real capture validator and simulator."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SIMULATOR_HARDWARE_TYPE", "H800_SXM")
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    Path("/data/ycfeng/tmp/ticket09-dense-preparation-20261207").mkdir(parents=True, exist_ok=True)
    prep = importlib.import_module("prepare_target_dense_timing")
    timing = prep.timing
    task = tmp_path / "task"
    task.mkdir()
    for path in (task, tmp_path, tmp_path.parent):
        path.chmod(0o755)
    readiness = importlib.import_module("test_dense_cpu_readiness")
    original = timing.ORIGINAL
    case = timing.get_case("dense")
    files = case.evidence(task)
    synthetic = {
        "synthetic_test_fixture": True,
        "scope": "Synthetic test rebinding of historical Dense payloads; not fresh native or qualification evidence.",
    }
    historical_qualification = original / "target_dense_operand_qualification_1115fo.json"
    qualified = json.loads(historical_qualification.read_text())
    historical_directory = qualified["native_directory"]
    native = json.loads((original / "target_dense_operand_business_1115fk.json").read_text().replace(
        historical_directory, str(case.native_directory())))
    native.update(synthetic, case=case.name, cloud_directory=str(case.native_directory()), source_hashes_unchanged=True)
    capture = next(index for index, argument in enumerate(native["command"])
                   if Path(argument).name == "capture_target_native.py")
    native["command"][capture] = str(INTEGRATION / "capture_target_native.py")
    timing.write_json(files["native_business"], native)
    arguments = timing.training_arguments(case, native)
    pins = {str(source): timing.sha256(source) for source in timing.TARGET.rglob("*.py")}
    pins.update({str(source): timing.sha256(source) for source in (
        ROOT / "megatron/profiler/core020_capture.py", ROOT / "megatron/profiler/cmd.py",
        INTEGRATION / "capture_target_native.py", INTEGRATION / "target_work_audit.py",
        INTEGRATION / "target_dataloader_flags.py", INTEGRATION / "target_timing_cases.py",
    )})
    pins.update({str(path): timing.sha256(path) for path in timing.task_module_sources(
        [Path(name) for name in pins if Path(name).is_relative_to(timing.ROOT)])})
    timing.write_json(files["cpu_qualification"], dict(synthetic, case=case.name, passed=True,
        execution_completed=True, target_source=str(timing.TARGET), world_size=case.world,
        arguments=arguments, source_sha256=pins,
        cases=[dict(case=case.name, world_size=case.world, arguments=arguments,
                    ranks=[dict(rank=rank, microbatches=case.microbatches) for rank in range(case.world)])]))
    pins[str(files["cpu_qualification"])] = timing.sha256(files["cpu_qualification"])
    release = dict(synthetic, name="synthetic-native", uid="synthetic-native-uid",
                   live_phase="Succeeded", owner_exit_code=0, source_count=len(pins))
    historical_owner = json.loads((original / "target_dense_operand_submission_1115fk.json").read_text())
    native_owner = dict(synthetic, case=case.name, name=release["name"], image=historical_owner["image"],
        command=historical_owner["command"], receipt_path=str(files["native_submission"]),
        local_report=str(files["native_business"]), verified_path=str(files["native_verified"]),
        cloud_directory=str(case.native_directory()), freeze_released=True, owner_exit_code=0,
        terminal={"phase": "Succeeded"}, source_hashes_unchanged=True,
        cpu_qualification=str(files["cpu_qualification"]), qualification_sha256=pins[str(files["cpu_qualification"])],
        source_release_evidence=release, source_sha256=dict(pins))
    native_owner.update(marker=case.native_marker, target_commit=readiness.readiness.TARGET_COMMIT,
                        target_source=str(timing.TARGET))
    timing.write_json(files["native_submission"], native_owner)
    ready = readiness.synthetic_readiness(case, target=timing.TARGET, monkeypatch=monkeypatch,
                                          native_submission=files["native_submission"])
    timing.write_json(files["readiness"], ready)
    timing.write_json(files["native_verified"], dict(synthetic, passed=True,
        business_sha256=timing.sha256(files["native_business"]), release_evidence=release))
    qualified = json.loads(json.dumps(qualified).replace(historical_directory, str(case.native_directory())))
    qualified.update(synthetic, case=case.name, native_business_sha256=timing.sha256(files["native_business"]),
                     dataloader_flags_sent=[1, 1, 1], source_sha256={str(INTEGRATION / name): timing.sha256(INTEGRATION / name)
                         for name in timing.DENSE_RECONSTRUCTION_MODULES})
    timing.write_json(files["qualification"], qualified)
    qualification_owner = dict(synthetic, case=case.name, name="synthetic-qualification", image=timing.IMAGE,
        cpu_qualification=str(files["cpu_qualification"]), cpu_qualification_sha256=pins[str(files["cpu_qualification"])],
        qualification_submission=str(files["qualification_submission"]), local_report=str(files["qualification"]),
        qualification_report=str(files["qualification"]), qualification_sha256=timing.sha256(files["qualification"]),
        source_release_evidence=dict(release, name="synthetic-qualification"),
        freeze_released=True, owner_exit_code=0, terminal={"phase": "Succeeded"}, source_hashes_unchanged=True,
        native_submission=str(files["native_submission"]), native_business=str(files["native_business"]),
        native_verified=str(files["native_verified"]), native_business_sha256=timing.sha256(files["native_business"]),
        source_sha256=pins | qualified["source_sha256"] | {str(files[key]): timing.sha256(files[key])
                            for key in ("native_submission", "native_business", "native_verified")})
    timing.write_json(files["qualification_submission"], qualification_owner)
    monkeypatch.setattr(timing, "TASK", task)
    monkeypatch.setattr(timing, "CLOUD", tmp_path / "captures")
    worker = importlib.import_module("run_target_dense_preparation")
    # Isolate the worker's driver query from other modules that use subprocess on the CPU host.
    def query(command, *, text):
        assert command == ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"] and text
        return "NVIDIA H800, GPU-00000000-0000-0000-0000-000000000001\n"
    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(check_output=query))
    for key in ("RJOB_NAME", "REPLICA_NAME", "NODE_NAME"):
        monkeypatch.setenv("KUBEBRAIN_" + key, "fixture-" + key.lower())
    return SimpleNamespace(prep=prep, timing=timing, task=task, evidence=files,
        original=original, qualification=files["qualification"], historical_qualification=historical_qualification,
        worker=worker,
        analysis=importlib.import_module("analyze_target_dense_q6"),
        fixtures=importlib.import_module("test_target_dense_timing_matrix"))


def plans(modules):
    return [modules.prep.prepare_plan("fresh", rank, modules.task) for rank in range(4)]


def scheduled_capture(modules, row):
    """Synthetic child evidence with real CMD serialization and all fifteen steps."""
    business, _ = modules.fixtures.capture(row)
    case = modules.timing.get_case("dense")
    lines = []
    widths = row["expected"]["coarse_per_measured_step"]
    for ordinal in range(5, 15):
        step, counts, commands = [], Counter(), []

        def append(name):
            batch = (ordinal - 5) * widths.get(name, 4) + counts[name]
            counts[name] += 1
            state = ("finalize" if name in ("optimizer_step", "dp_allreduce") else
                     "cooldown" if name in ("backward_step", "recv_backward", "send_backward") else "warmup")
            if name in row["expected"]["pp_per_measured_step"]:
                line = modules.fixtures.pp_trace(case, row["rank"], name, batch).replace("mg_state=steady", "mg_state=" + state)
            else:
                line = modules.fixtures.cmd_formatter()(row["rank"], name,
                    dict(stage_id=row["rank"] // 2, batch_id=batch, mg_state=state, duration=1.,
                        timestamp=1000. + len(step), cmd_uid=f"{name}-r{row['rank']}-b{batch}"))
                commands.append(dict(name=name, duration_ms=1., trace=line))
            step.append(line)

        append("optimizer_step")
        append("optimizer_step")
        for _ in range(4):
            if row["rank"] < 2:
                operations = ("get_batch", "forward_step", "send_forward", "recv_backward", "backward_step")
            else:
                operations = ("recv_forward", "get_batch", "forward_step", "loss_func", "backward_step", "send_backward")
            for operation in operations:
                append(operation)
        append("dp_allreduce")
        append("optimizer_step")
        business["samples"][ordinal]["commands"] = commands
        lines.extend(step)
    return business, lines


def child_runner(modules, plan, mutate=None):
    def run(command, **kwargs):
        row = next(row for row in plan["commands"] if row["command"] == command)
        business, lines = scheduled_capture(modules, row)
        if mutate:
            mutate(business, lines, row)
        Path(row["output_directory"]).mkdir()
        modules.timing.write_json(row["rank_business"], business)
        Path(row["trace"]).write_text("\n".join(lines) + "\n")
        if row["profile"]:
            Path(row["profile"]).write_bytes(b"synthetic profile; not GPU evidence")
        return SimpleNamespace(returncode=0)
    return run


def capture_plan(modules, monkeypatch, plan, mutate=None):
    # Keep the existing AF_UNIX check, with a short test-only temporary path.
    temporary = Path(tempfile.mkdtemp(prefix="worker-", dir="/data/ycfeng/tmp/ticket09-dense-preparation-20261207"))
    monkeypatch.setenv("TMPDIR", str(temporary))
    modules.timing.write_json(plan["plan_path"], plan, exclusive=True)
    return modules.worker.run(plan, child_runner(modules, plan, mutate))


def terminal_reader(plan, *, restart=0):
    def read(client, name, replicas=False):
        job = {"metadata": {"uid": name + "-uid"}, "status": {"phase": "Succeeded"},
               "spec": {"image": plan["image"], "nfs": "local:/data/ycfeng:/data/ycfeng"}}
        replicas = [{"name": "fixture-replica_name", "uid": "fixture-replica-uid",
            "status": {"nodeName": "fixture-node_name", "containerStatuses": [{"restartCount": restart,
            "state": {"terminated": {"exitCode": 0}}}]}}]
        return job, replicas
    return read


def release_plan(modules, plan, *, restart=0):
    receipt = dict(plan, name="fixture-rjob_name", uid="fixture-rjob_name-uid", matrix=plan["plan_path"],
        matrix_sha256=modules.timing.sha256(plan["plan_path"]), source_hashes_unchanged=True,
        terminal={"phase": "Succeeded", "replicas": [{"name": "fixture-replica_name", "uid": "fixture-replica-uid",
            "status": {"nodeName": "fixture-node_name"}}]}, expected_nfs="local:/data/ycfeng:/data/ycfeng")
    modules.prep.release_fit(None, receipt, 0, terminal_reader(plan, restart=restart))
    modules.timing.write_json(plan["receipt_path"], receipt, exclusive=True)
    return receipt


@contextmanager
def mutated_artifact(path, mutation):
    path = Path(path)
    original = path.read_bytes()
    try:
        if mutation == "changed":
            path.write_bytes(original + b"\nmutated after hashing\n")
        else:
            path.unlink()
        yield
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize("flags", [None, [], [1, 0], [1, 0, 2], [True, 0, 1]])
def test_dense_preparation_refuses_missing_or_invalid_native_flags_before_allocation(modules, flags):
    qualification = json.loads(modules.qualification.read_text())
    if flags is None:
        qualification.pop("dataloader_flags_sent")
    else:
        qualification["dataloader_flags_sent"] = flags
    modules.qualification.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match="capture native operands again"):
        modules.prep.prepare_plan("flags-refusal", 0, modules.task)
    assert not list(modules.task.glob("*flags-refusal*"))


def test_dense_preparation_reproduces_actual_historical_input_refusal(modules):
    historical = modules.historical_qualification.read_bytes()
    assert "dataloader_flags_sent" not in json.loads(historical)
    modules.qualification.write_bytes(historical)
    with pytest.raises(ValueError, match="lacks recorded dataloader flags"):
        modules.prep.prepare_plan("historical-refusal", 0, modules.task)
    assert modules.qualification.read_bytes() == modules.historical_qualification.read_bytes() == historical
    assert not list(modules.task.glob("*historical-refusal*"))


def test_existing_dense_plan_rechecks_qualified_native_flags(modules):
    plan = modules.prep.prepare_plan("flags-recheck", 0, modules.task)
    qualification = json.loads(modules.qualification.read_text())
    qualification.pop("dataloader_flags_sent")
    modules.qualification.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match="lacks recorded dataloader flags"):
        modules.prep.check_plan(plan)


def test_preparation_rejects_worker_digest_without_host_binding(modules):
    plan = modules.prep.prepare_plan("original-release", 0, modules.task)
    path = modules.evidence["qualification_submission"]
    receipt = json.loads(path.read_bytes())
    receipt.pop("qualification_sha256")
    modules.timing.write_json(path, receipt)
    with pytest.raises(ValueError, match="not bound to its release owner"):
        modules.prep.prepare_plan("new-diagnostic", 0, modules.task)
    with pytest.raises(ValueError, match="not bound to its release owner"):
        modules.prep.check_plan(plan)


@pytest.mark.parametrize(("fault", "reason"), (
    ("arguments", "CPU argument qualification is stale or unbound"),
    ("capture", "Native timing capture source changed"),
    ("owner-closure", "qualification target source manifest is empty or incomplete"),
))
def test_preparation_rejects_changed_producer_inputs(modules, fault, reason):
    files = modules.evidence
    if fault == "arguments":
        path = files["cpu_qualification"]
        record = json.loads(path.read_bytes())
        record["arguments"] = []
    elif fault == "capture":
        path = files["native_submission"]
        record = json.loads(path.read_bytes())
        record["source_sha256"][str(ROOT / "megatron/profiler/cmd.py")] = "0" * 64
        # Bind the modified native owner to isolate the current capture check.
        owner = json.loads(files["qualification_submission"].read_bytes())
        modules.timing.write_json(path, record)
        owner["source_sha256"][str(path)] = modules.timing.sha256(path)
        modules.timing.write_json(files["qualification_submission"], owner)
    else:
        path = files["qualification_submission"]
        record = json.loads(path.read_bytes())
        record["source_sha256"] = {k: v for k, v in record["source_sha256"].items()
                                   if not Path(k).is_relative_to(modules.timing.TARGET)}
    modules.timing.write_json(path, record)
    with pytest.raises(ValueError, match=reason):
        modules.prep.prepare_plan("stale-input", 0, modules.task)
    assert not list(modules.task.glob("*stale-input*"))


def test_dense_archived_release_matches_both_original_files(modules, tmp_path):
    timing, original = modules.timing, modules.evidence
    case = timing.get_case('dense')
    archive = tmp_path / 'archive'
    archive.mkdir()
    files = case.evidence(archive)
    for key in ('qualification', 'qualification_submission'):
        files[key].write_bytes(original[key].read_bytes())
    report = json.loads(files['qualification'].read_bytes())
    owner = json.loads(files['qualification_submission'].read_bytes())
    def check():
        timing.require_qualification_release(case, files, owner, report, owner_report_path=files['qualification'])
    check()
    with original['qualification_submission'].open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='not bound to its original release owner'):
        check()


def test_fresh_plans_reuse_actual_commands_operands_and_source_closure(modules):
    selected = plans(modules)
    for rank, plan in enumerate(selected):
        assert plan["configuration_matching"]["operands_qualified_and_released"] is True
        assert plan["commands"] == [row for row in modules.timing.rank_commands(plan["cloud_directory"], rank)
                                    if row["repetition"] == 0 and row["mode"] in ("on", "on_nvtx")]
        assert [row["expected"]["coarse_records"] for row in plan["commands"]] == [160 if rank < 2 else 200] * 2
        assert all(row["expected"]["coarse_per_measured_step"]["optimizer_step"] == 3 for row in plan["commands"])
        assert plan["protocol"]["warmup_steps"] == 5 and plan["protocol"]["measured_steps"] == 10
        assert not plan["formal_accuracy_passed"] and plan["gpu"] == 1
        assert plan["resource_stage"] == "operand_diagnostic"
        modules.prep.check_plan(plan)
        assert not Path(plan["plan_path"]).exists()
    pinned = set(selected[0]["source_sha256"])
    assert str(INTEGRATION / "prepare_target_dense_timing.py") in pinned
    assert str(ROOT / "megatron-sim-engine/src/core/simu_engine.py") in pinned
    assert all(str(path) in pinned for path in modules.evidence.values())
    assert str(modules.original / "target_dense_operand_business_1115fk.json") not in pinned
    native = json.loads(modules.evidence["native_business"].read_text())
    assert native["synthetic_test_fixture"] is True
    assert [row["rank"] for row in native["ranks"]] == list(range(4))
    assert all([step["step"] for step in row["steps"]] == list(range(15)) for row in native["ranks"])
    assert all(str(path) in pinned for path in modules.timing.TARGET.rglob("*.py"))
    assert not any("20261119zzdj" in path or "20261119do.json" in path for path in pinned)


def test_synthetic_fresh_evidence_uses_real_native_release_binding(modules):
    timing, files = modules.timing, modules.evidence
    case = timing.get_case("dense")
    owner, verified, qualification_owner = (
        json.loads(files[key].read_text())
        for key in ("native_submission", "native_verified", "qualification_submission"))
    timing.check_frozen_native_inputs(case, files, owner, verified, qualification_owner)
    for key in ("native_submission", "native_business", "native_verified"):
        changed = deepcopy(qualification_owner)
        changed["source_sha256"][str(files[key])] = "0" * 64
        with pytest.raises(ValueError, match="Unbound native business or verifier"):
            timing.check_frozen_native_inputs(case, files, owner, verified, changed)
    changed = deepcopy(verified)
    changed["release_evidence"]["uid"] = "foreign-native-owner"
    with pytest.raises(ValueError, match="Unbound verified native business or terminal owner"):
        timing.check_frozen_native_inputs(case, files, owner, changed, qualification_owner)
    for receipt in (owner, qualification_owner):
        target, _ = timing.target_source_drift(receipt["source_sha256"])
        assert target and all(target.values())


def test_plan_cli_emits_plans_without_preempting_executor_publication(modules, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prepare_target_dense_timing.py", "plan", "--marker", "fresh", "--task", str(modules.task)])
    modules.prep.main()
    output = json.loads(capsys.readouterr().out)
    assert output["submitted"] is False and len(output["plans"]) == 4
    assert not any(modules.task.glob("*fresh*"))


def test_existing_executor_dry_run_uses_preparation_worker_and_one_gpu(modules, monkeypatch):
    fixtures = importlib.import_module("test_target_timing_cases")
    launcher = importlib.import_module("submit_target_native_timing")
    plan = modules.prep.prepare_plan("fresh", 0, modules.task)
    monkeypatch.setattr(launcher, "account_gpus", lambda *args, **kwargs: {"excluded_nodes": [], "admitted": True})
    forbidden = lambda *args, **kwargs: pytest.fail("Preparation dry-run must not submit or query a GPU")
    result = launcher.execute(plan, True, fixtures.Resources, fixtures.Job, fixtures.Task, fixtures.Workers,
        forbidden, forbidden, worker_entry="run_target_dense_preparation.py", release=modules.prep.release_fit)
    assert result["dry_run"] and not result["job_created"]
    assert "run_target_dense_preparation.py" in result["command"][2]
    assert result["serialized_task"]["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == 1
    assert not Path(plan["plan_path"]).exists()


@pytest.mark.parametrize("fault", ["missing_reset", "updates", "truncated", "profile", "source_drift"])
def test_worker_retains_capture_refusals_and_nonzero_exit(modules, monkeypatch, fault):
    plan = modules.prep.prepare_plan("fresh", 0, modules.task)
    source = modules.task / "test-source.py"
    source.write_text("original")
    plan["source_sha256"][str(source)] = modules.timing.sha256(source)

    def mutate(business, lines, row):
        if fault == "missing_reset":
            reset = business["samples"][5]["commands"].pop(0)
            lines.remove(reset["trace"])
        elif fault == "updates":
            business["samples"][5]["optimizer_count"] = 3
        elif fault == "truncated":
            business["samples"].pop()
        elif fault == "source_drift":
            source.write_text("changed after launch")
    runner = child_runner(modules, plan, mutate)
    if fault == "profile":
        def run(command, **kwargs):
            result = runner(command, **kwargs)
            row = next(row for row in plan["commands"] if row["command"] == command)
            if row["profile"]:
                Path(row["profile"]).write_bytes(b"")
            return result
    else:
        run = runner
    temporary = Path(tempfile.mkdtemp(prefix="fault-", dir="/data/ycfeng/tmp/ticket09-dense-preparation-20261207"))
    monkeypatch.setenv("TMPDIR", str(temporary))
    modules.timing.write_json(plan["plan_path"], plan, exclusive=True)
    assert modules.worker.run(plan, run) != 0
    report = json.loads(Path(plan["local_report"]).read_text())
    assert not report["passed"] and not report["execution_completed"]
    if fault == "source_drift":
        assert report["source_hashes_unchanged"] is False
        assert all(row["verdict"] == "PASS" for row in report["commands"])
    else:
        failed = next(row for row in report["commands"] if row["verdict"] == "FAIL")
        assert any(word in failed["error"] for word in ("counts changed", "work counts", "coverage", "Empty Nsight"))
    assert not modules.prep.preparation_record(modules.task).exists()


def test_fit_release_rejects_foreign_worker_and_wrong_gpu(modules, monkeypatch):
    plan = modules.prep.prepare_plan("worker-binding", 0, modules.task)
    assert capture_plan(modules, monkeypatch, plan) == 0
    path = Path(plan["local_report"])
    report = json.loads(path.read_text())
    for key, value, reason in (("replica", "foreign", "terminal job"),
                               ("nvidia_smi", report["worker"]["nvidia_smi"].replace("H800", "H100"), "GPU model"),
                               ("nvidia_smi", "NVIDIA H800, GPU-x", "UUID")):
        changed = deepcopy(report)
        changed["worker"][key] = value
        modules.timing.write_json(path, changed)
        with pytest.raises(ValueError, match=reason):
            release_plan(modules, plan)
        assert not Path(plan["receipt_path"]).exists()
    modules.timing.write_json(path, report)
    receipt = release_plan(modules, plan)
    owner_path = Path(plan["receipt_path"])
    assert receipt["freeze_released"]
    for field, reason in (("uid", "job UID"), ("replica", "live release evidence")):
        changed = deepcopy(receipt)
        if field == "uid":
            changed["uid"] = "another-job-uid"
        else:
            changed["terminal"]["replicas"][0]["uid"] = "another-replica-uid"
        modules.timing.write_json(owner_path, changed)
        with pytest.raises(ValueError, match=reason):
            modules.prep.released_fit(modules.task, "worker-binding", 0)
        with pytest.raises(ValueError, match=reason):
            modules.prep.release_fit(None, changed, 0, terminal_reader(plan))
        assert not changed["freeze_released"]
    modules.timing.write_json(owner_path, receipt)
    assert len(modules.prep.released_fit(modules.task, "worker-binding", 0)[1]) == 7


def test_release_requires_live_zero_restart_owner(modules, monkeypatch):
    plan = modules.prep.prepare_plan("fresh", 0, modules.task)
    assert capture_plan(modules, monkeypatch, plan) == 0
    with pytest.raises(ValueError, match="zero restarts"):
        release_plan(modules, plan, restart=1)
    assert not Path(plan["receipt_path"]).exists()
    receipt = release_plan(modules, plan)
    receipt["freeze_released"] = False
    modules.timing.write_json(plan["receipt_path"], receipt)
    with pytest.raises(ValueError, match="successfully released"):
        modules.prep.released_fit(modules.task, "fresh", 0)


@pytest.mark.parametrize("mutation", ["changed", "missing"])
def test_released_capture_artifact_mutations_block_admission(modules, monkeypatch, mutation):
    plan = modules.prep.prepare_plan("fresh", 0, modules.task)
    assert capture_plan(modules, monkeypatch, plan) == 0
    release_plan(modules, plan)
    _, artifacts, _ = modules.prep.released_fit(modules.task, "fresh", 0)
    assert len(artifacts) == 7
    for path in artifacts:
        with mutated_artifact(path, mutation):
            assert not modules.timing.verify_hashes({path: artifacts[path]})[path]
            with pytest.raises(ValueError, match="capture artifacts changed"):
                modules.prep.released_fit(modules.task, "fresh", 0)
            with pytest.raises(ValueError, match="capture artifacts changed"):
                modules.prep.admit("fresh", modules.task / "admission-output", modules.task)
            assert not modules.prep.preparation_record(modules.task).exists()
            assert not (modules.task / "target_dense_preparation_fresh_admission.json").exists()
            assert not (modules.task / "admission-output").exists()
        assert modules.prep.released_fit(modules.task, "fresh", 0)[1] == artifacts


@pytest.mark.parametrize("mutation", ["changed", "missing"])
@pytest.mark.parametrize("artifact_kind", ["capture", "simulation"])
def test_admission_rejects_artifacts_changed_during_execution(modules, monkeypatch, artifact_kind, mutation):
    selected = plans(modules)
    for plan in selected:
        assert capture_plan(modules, monkeypatch, plan) == 0
        release_plan(modules, plan)

    def analyze(inputs, matrix, output):
        # Inject changes at the publication boundary; real simulator coverage is separate.
        samples = []
        for ordinal in range(5, 15):
            destination = output / f"simulation_{ordinal}.json"
            modules.timing.write_json(destination, {"execution_completed": True})
            samples.append(dict(ordinal=ordinal, simulation=str(destination),
                                simulation_sha256=modules.timing.sha256(destination)))
        target = Path(selected[0]["commands"][1]["trace"] if artifact_kind == "capture" else samples[-1]["simulation"])
        if mutation == "changed":
            target.write_bytes(target.read_bytes() + b"\nmutated during admission\n")
        else:
            target.unlink()
        return dict(simulation_samples=samples, simulation_failures=[], simulation_admission_completed=True)

    monkeypatch.setattr(modules.analysis, "analyze_admission", analyze)
    message = "capture artifacts changed during admission" if artifact_kind == "capture" else "simulator artifacts changed"
    with pytest.raises(ValueError, match=message):
        modules.prep.admit("fresh", modules.task / "admission-output", modules.task)
    assert not modules.prep.preparation_record(modules.task).exists()
    retained = json.loads((modules.task / "target_dense_preparation_fresh_admission.json").read_text())
    assert retained["simulation_admission_completed"] and retained["formal_accuracy_passed"] is False


def test_actual_all_rank_admission_is_consumed_with_current_capture_gate(modules, monkeypatch):
    selected = plans(modules)
    for plan in selected:
        assert capture_plan(modules, monkeypatch, plan) == 0
        release_plan(modules, plan)
        report = json.loads(Path(plan["local_report"]).read_text())
        assert [row["verdict"] for row in report["commands"]] == ["PASS", "PASS"]
        for row in plan["commands"]:
            business, grouped = modules.analysis.capture_samples(modules.analysis.Inputs(modules.timing.CLOUD),
                row["rank_business"], row["trace"], plan["rank"], row["mode"])
            assert list(grouped) == list(range(5, 15))
            assert all(sample["optimizer_count"] == 1 for sample in business["samples"])
            assert all(sum(":optimizer_step(" in line for line in grouped[step]) == 3 for step in range(5, 15))
    record = modules.prep.admit("fresh", modules.task / "admission-output", modules.task)
    observed = json.loads(Path(record["admission"]["path"]).read_text())
    assert observed["simulation_admission_completed"] and not observed["simulation_failures"]
    assert [sample["ordinal"] for sample in observed["simulation_samples"]] == list(range(5, 15))
    assert all(sample["actual_ms"] is None for sample in observed["simulation_samples"])
    for sample in observed["simulation_samples"]:
        simulation = json.loads(Path(sample["simulation"]).read_text())
        assert simulation["execution_completed"] and len(simulation["ranks"]) == 4
        for rank in simulation["ranks"]:
            optimizer = [op for op in rank["compute"] if op["name"] == "optimizer_step"]
            assert [op["batch_id"] for op in optimizer] == [0, 1, 2]
            assert len({op["cmd_uid"] for op in optimizer}) == 3
            assert [op["duration"] for op in optimizer] == [1., 1., 1.]
        assert modules.timing.sha256(sample["simulation"]) == sample["simulation_sha256"]
    assert modules.prep.read_preparation(modules.task) == record
    paths = modules.timing.source_paths("dense", modules.task)
    evidence = modules.timing.prerequisites(paths, "dense", modules.task)
    assert evidence["admission_capture_is_current"] is True and evidence["dense_preparation_marker"] == "fresh"
    selected_record = modules.prep.preparation_record(modules.task)
    assert selected_record.name == f"target_dense_preparation_{modules.timing.get_case('dense').operand_marker}.json"
    assert selected_record in paths and evidence["dense_preparation_record"] == str(selected_record)
    assert not any("20261119zzdj" in str(path) or "20261119do.json" in str(path) for path in paths)
    artifacts = {path: "capture artifacts changed" for path in record["artifacts"]}
    artifacts.update({sample["simulation"]: "simulator artifacts changed" for sample in observed["simulation_samples"]})
    matrix_artifacts = {selected[0]["commands"][0]["trace"], observed["simulation_samples"][-1]["simulation"]}
    for path, message in artifacts.items():
        for mutation in ("changed", "missing"):
            with mutated_artifact(path, mutation):
                with pytest.raises(ValueError, match=message):
                    modules.prep.read_preparation(modules.task)
                if path in matrix_artifacts:
                    with pytest.raises(ValueError, match=message):
                        modules.timing.source_paths("dense", modules.task)
                    with pytest.raises(ValueError, match=message):
                        modules.timing.prerequisites(paths, "dense", modules.task)
    assert modules.prep.read_preparation(modules.task) == record
    with pytest.raises(ValueError, match="already exists"):
        modules.prep.admit("fresh", modules.task / "duplicate", modules.task)
    foreign = deepcopy(record)
    foreign["source_sha256"].pop(str(modules.evidence["qualification"]))
    modules.timing.write_json(selected_record, foreign)
    with pytest.raises(ValueError, match="did not freeze the selected operand qualification"):
        modules.prep.read_preparation(modules.task)
    changed = deepcopy(record)
    changed["admission_capture_sha256"] = "0" * 64
    modules.timing.write_json(modules.prep.preparation_record(modules.task), changed)
    with pytest.raises(ValueError, match="capture is stale"):
        modules.timing.prerequisites(paths, "dense", modules.task)
    modules.timing.write_json(modules.prep.preparation_record(modules.task), record)
    observed["simulation_samples"].pop()
    modules.timing.write_json(record["admission"]["path"], observed)
    with pytest.raises(ValueError, match="source or input changed"):
        modules.prep.read_preparation(modules.task)


def test_no_preparation_never_uses_historical_fit_or_admission(modules):
    legacy = modules.task / "target_dense_preparation.json"
    legacy.write_bytes(b"sealed previous preparation\n")
    original = modules.timing.sha256(legacy)
    with pytest.raises(ValueError, match="Missing current Dense preparation record"):
        modules.timing.source_paths("dense", modules.task)
    with pytest.raises(FileNotFoundError):
        modules.prep.admit("fresh", modules.task / "no-fit", modules.task)
    assert modules.timing.sha256(legacy) == original
    assert not modules.prep.preparation_record(modules.task).exists()


def test_fit_release_reads_original_capture_files_on_selected_mount(modules, monkeypatch):
    import getpass
    import shlex
    import subprocess

    plan = modules.prep.prepare_plan("fresh", 0, modules.task)
    assert capture_plan(modules, monkeypatch, plan) == 0
    cloud = modules.timing.CLOUD
    reader = importlib.import_module("dense_capture_files")
    remote = modules.task.parent / "mounted cloud"
    remote.mkdir()
    report = json.loads(Path(plan["local_report"]).read_bytes())
    artifacts = modules.prep.capture_artifacts(plan, report)
    for filename in artifacts:
        source = Path(filename)
        mounted = remote / source.relative_to(cloud)
        mounted.parent.mkdir(parents=True, exist_ok=True)
        source.rename(mounted)
    with pytest.raises(ValueError, match="capture artifacts changed"):
        release_plan(modules, plan)
    assert not Path(plan["receipt_path"]).exists()
    run = subprocess.run
    host = getpass.getuser() + "@fixture"
    monkeypatch.setenv("DENSE_CAPTURE_SSH_ROOT", host + ":" + str(remote))

    def remote_python(argv, **options):
        assert argv[:-1] == ["ssh", "-o", "BatchMode=yes", "--", host]
        python, *args = shlex.split(argv[-1])
        assert python == "python3"
        return run([sys.executable, *args], **options)

    monkeypatch.setattr(reader.subprocess, "run", remote_python)
    changed = remote / Path(plan["commands"][-1]["profile"]).relative_to(cloud)
    with mutated_artifact(changed, "changed"):
        with pytest.raises(ValueError, match="capture artifacts changed"):
            release_plan(modules, plan)
    assert not Path(plan["receipt_path"]).exists()
    assert release_plan(modules, plan)["freeze_released"]
    assert modules.prep.released_fit(modules.task, "fresh", 0)[1] == artifacts


def test_operand_qualification_requires_the_same_released_dense_recorder(modules):
    from submit_target_dense_overlap_qualification import prepare_plan

    files = modules.timing.get_case("dense").evidence(modules.task)
    owner = json.loads(files["native_submission"].read_bytes())
    original = files["native_submission"].read_bytes()
    for change in ({"case": "dense_overlap"}, {"owner_exit_code": False}, {"terminal": None},
                   {"source_hashes_unchanged": False}, {"budget_diagnostic": True},
                   {"source_release_evidence": {"name": "different"}},
                   {"source_sha256": {**owner["source_sha256"], owner["cpu_qualification"]: "0" * 64}}):
        modules.timing.write_json(files["native_submission"], {**owner, **change})
        with pytest.raises(ValueError):
            prepare_plan("dense", modules.task)
    files["native_submission"].write_bytes(original)
    assert not list(modules.task.glob("*plan.json"))
