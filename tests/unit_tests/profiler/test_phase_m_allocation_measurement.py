"""CPU callbacks exercise real runner validation; fixtures are never GPU evidence."""

from copy import deepcopy
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SIMULATOR_HARDWARE_TYPE", "H800_SXM")
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    prep = importlib.import_module("prepare_phase_m_allocation_measurement")
    timing = prep.timing
    cases = importlib.import_module("target_timing_cases")
    # Synthetic owners exercise the ordinary native-release protocol, not the registered archive.
    for name in ("expert_replicas", "tensor_parallel"):
        monkeypatch.setitem(cases.CASES, name, replace(cases.get_case(name), operand_marker="fixture_native_release"))
    fixtures = importlib.import_module("test_target_dense_timing_matrix")
    task, records, cloud, target = (tmp_path / name for name in ("task", "original", "captures", "target"))
    for path in (task, records, cloud, target):
        path.mkdir()
    # pytest may place tmp_path below the task scratch root without execute permission;
    # production verify_traversable() must still exercise the real safety check.
    fixture_root = Path("/data/ycfeng/tmp").resolve()
    path = tmp_path.resolve()
    if path.is_relative_to(fixture_root):
        while True:
            path.chmod(path.stat().st_mode | 0o111)
            if path == fixture_root:
                break
            path = path.parent
    for path in (task, records):
        path.chmod(0o755)
    source = target / "pretrain_gpt.py"
    source.write_text("# CPU test target identity; never executed.\n")
    monkeypatch.setattr(timing, "TARGET", target)
    monkeypatch.setattr(timing, "CLOUD", cloud)
    monkeypatch.setattr(cases, "CLOUD", cloud)
    monkeypatch.setattr(prep, "PERSONAL_CLOUD", cloud)
    return SimpleNamespace(prep=prep, timing=timing, cases=cases, fixtures=fixtures,
        worker=importlib.import_module("run_phase_m_allocation_measurement"),
        fake=importlib.import_module("target_dense_fake_work"),
        task=task, records=records, cloud=cloud, target=target, source=source, monkeypatch=monkeypatch)


def inputs(env, name="expert_replicas"):
    case = env.cases.get_case(name)
    files = case.evidence(env.records)
    pins = {str(path): env.timing.sha256(path) for path in (
        env.source, *env.timing.task_module_sources([ROOT / "megatron/profiler/core020_capture.py"]))}
    if name == "dense":
        cmd = ROOT / "megatron/profiler/cmd.py"
        pins[str(cmd)] = env.timing.sha256(cmd)
        readiness_fixture = importlib.import_module("test_dense_cpu_readiness")
        schedule = env.target / "megatron/core/pipeline_parallel/schedules.py"
        schedule.parent.mkdir(parents=True)
        schedule.write_text("# Synthetic CPU readiness target.\n")
        pins[str(schedule)] = env.timing.sha256(schedule)
    if case.configuration:
        _, files, docs, _ = env.fixtures.qwen_overlap_prerequisites(env, env.monkeypatch, env.records, case)
        # That existing fixture provides an independent immutable target checkout.
        env.source = Path(next(iter(docs["native_submission"]["source_sha256"])))
        env.target = env.timing.TARGET
        docs["native_business"]["qualified_native_operands"] = True
        if case.family == "dense":
            docs["readiness"]["replay"] = {"passed": True}
    else:
        arguments = ["--tensor-model-parallel-size", str(case.tp), "--pipeline-model-parallel-size", str(case.pp),
                     "--expert-model-parallel-size", str(case.ep), "--global-batch-size", str(case.global_batch),
                     "--train-iters", "15", "--transformer-impl", case.transformer_impl]
        capture = "capture_target_dense.py" if case.family == "dense" else "capture_target_qwen_parallel_inputs.py"
        if case.family == "dense":
            capture = "capture_target_native.py"
        command = [env.timing.PYTHON, str(INTEGRATION / capture), "--target-source", str(env.target),
                   "--audit-work", *arguments]
        ranks = [{"rank": rank, "steps": [{"step": i} for i in range(15)]} for rank in range(case.world)]
        configuration = env.records / "configuration.json"
        configuration.write_text(json.dumps({"cases": [{"case": name, "arguments": arguments}]}))
        native = {"execution_completed": True, "qualified_native_operands": True,
                  "source_hashes_unchanged": True, "case": name, "total_rank_steps": case.world * 15,
                  "ranks": ranks, "command": command, "deterministic_backward": case.deterministic_backward,
                  "configuration_report": str(configuration), "configuration_report_sha256": env.timing.sha256(configuration),
                  "commands": [{"case": name, "world_size": case.world, "steps": 15, "command": command, "ranks": ranks}]}
        owner = {"freeze_released": True, "owner_exit_code": 0, "terminal": {"phase": "Succeeded"},
                 "image": env.cases.IMAGE, "source_sha256": pins,
                 "command": ["/bin/bash", "-c", "set -e\nexec native"]}
        readiness = {"passed": True, "execution_completed": True, "source_sha256": pins,
            "dense_replay": {"passed": True},
            "parallel_replay": {"timed_parallel_replay_boundaries_exact": 40, "timed_parallel_metadata_records": 40}}
        if name == "dense":
            owner.update(marker=case.native_marker, target_source=str(env.target),
                         target_commit=readiness_fixture.readiness.TARGET_COMMIT)
        docs = {"native_business": native, "native_submission": deepcopy(owner), "qualification_submission": deepcopy(owner),
                "qualification": {"passed": True, "execution_completed": True, "case": name,
                    "ranks": case.world, "steps": 15, "total_rank_steps": case.world * 15, "pipeline_operands": 240},
                "readiness": readiness}
    native_directory = case.native_directory()
    native_directory.mkdir()
    initial_states = []
    for rank in range(case.world):
        initial = native_directory / f"initial-rank{rank}.pt"
        initial.write_bytes(b"synthetic CPU initial inventory; never torch loaded")
        stat = initial.stat()
        initial_states.append({"rank": rank, "path": str(initial), "bytes": stat.st_size,
                               "mtime_ns": stat.st_mtime_ns, "model_optimizer_rng_scheduler_exact": True})
    # Match the successful source inventory published by each existing qualifier.
    names = list(env.timing.DENSE_RECONSTRUCTION_MODULES) if name == "dense" else ["qualify_target_dense_operands.py"]
    if case.family != "dense":
        names += ["qualify_target_qwen_operands.py", "dense_reduction_replay.py", "parallel_collective_replay.py"]
        if case.overlap_grad_reduce:
            names += ["target_timing_cases.py"]
    elif case.overlap_grad_reduce:
        names += ["dense_reduction_replay.py", "target_work_audit.py", "target_timing_cases.py",
                  "audit_old_dense_work.py", "compare_dense_work_audits.py"]
    qualification_sources = [INTEGRATION / name for name in names]
    if case.family != "dense" or case.configuration is not None:
        execution_sources = {env.source, *map(Path, docs["qualification_submission"]["source_sha256"]),
                             *env.timing.task_module_sources(qualification_sources)}
        docs["qualification_submission"]["source_sha256"] = {
            str(path): env.timing.sha256(path) for path in execution_sources}
    docs["qualification"].update(initial_states=initial_states, native_directory=str(native_directory),
        source_sha256={str(path): env.timing.sha256(path) for path in qualification_sources})
    env.timing.write_json(files["native_business"], docs["native_business"])
    digest = env.timing.sha256(files["native_business"])
    docs["qualification"]["native_business_sha256"] = digest
    if name == "dense":
        docs["cpu_qualification"] = dict(case=name, target_source=str(env.target), arguments=arguments, passed=True,
                                         execution_completed=True, source_sha256=pins)
        docs["native_verified"] = dict(passed=True)
    if "native_verified" in docs:
        docs["native_verified"]["business_sha256"] = digest
    for key, doc in docs.items():
        env.timing.write_json(files[key], doc)
    # The historical owner receipts and the selected fresh report are separate
    # evidence layers, but both must carry an explicit successful release contract.
    owner_release = {"case": name, "source_hashes_unchanged": True,
                     "source_release_evidence": {"fixture": "cpu-phase-m"}}
    docs["native_submission"].update(owner_release)
    docs["qualification_submission"].update(owner_release,
        qualification_report=str(files["qualification"].resolve()),
        qualification_sha256=env.timing.sha256(files["qualification"]))
    env.timing.write_json(files["native_submission"], docs["native_submission"])
    env.timing.write_json(files["qualification_submission"], docs["qualification_submission"])
    if name == "dense":
        prior, owner = docs["native_submission"], docs["qualification_submission"]
        docs["native_verified"]["release_evidence"] = prior["source_release_evidence"]
        env.timing.write_json(files["native_verified"], docs["native_verified"])
        args_digest = env.timing.sha256(files["cpu_qualification"])
        prior.update(synthetic_test_fixture=True, receipt_path=str(files["native_submission"]), local_report=str(files["native_business"]),
                     verified_path=str(files["native_verified"]), cpu_qualification=str(files["cpu_qualification"]),
                     qualification_sha256=args_digest)
        prior["source_sha256"][str(files["cpu_qualification"])] = args_digest
        env.timing.write_json(files["native_submission"], prior)
        owner.update(native_submission=prior["receipt_path"], native_business=prior["local_report"],
                     native_verified=prior["verified_path"], cpu_qualification=prior["cpu_qualification"],
                     cpu_qualification_sha256=args_digest, qualification_submission=str(files["qualification_submission"]))
        owner["source_sha256"] = pins | docs["qualification"]["source_sha256"] | {
            str(files[k]): env.timing.sha256(files[k]) for k in ("native_submission", "native_business", "native_verified", "cpu_qualification")}
        env.timing.write_json(files["qualification_submission"], owner)
        docs["readiness"] = readiness_fixture.synthetic_readiness(case, target=env.target, monkeypatch=env.monkeypatch,
                                                               native_submission=files["native_submission"])
        env.timing.write_json(files["readiness"], docs["readiness"])
    (native_directory / "business.json").write_bytes(files["native_business"].read_bytes())
    # Only this independent path is selected; the registry's report remains untouched.
    fresh = env.task / "fresh-qualification.json"
    fresh.write_bytes(files["qualification"].read_bytes())
    # The production source verifier intentionally requires world-traversable parents.
    # pytest may recreate its private root with mode 0700 between cases, so repair every
    # fixture artifact parent immediately before the worker path is consumed.
    fixture_root = Path("/data/ycfeng/tmp").resolve()
    fixture_paths = [*files.values(), fresh, native_directory, *native_directory.glob("*")]
    for doc in docs.values():
        if not isinstance(doc, dict):
            continue
        fixture_paths.extend(Path(path) for path in doc.get("source_sha256", {})
                             if Path(path).is_relative_to(fixture_root))
        for key in ("configuration_report", "qualification_report", "native_business", "native_verified"):
            value = doc.get(key)
            if value and Path(value).is_relative_to(fixture_root):
                fixture_paths.append(Path(value))
    for artifact in fixture_paths:
        path = Path(artifact).resolve()
        if not path.is_relative_to(fixture_root):
            continue
        while True:
            path.chmod(path.stat().st_mode | 0o111)
            if path == fixture_root:
                break
            path = path.parent
    return SimpleNamespace(case=case, files=files, docs=docs, fresh=fresh, native_directory=native_directory)


def plan(env, selected, unit="rep0", rank=0):
    return env.prep.prepare_plan(selected.case.name, "cpu_fixture", rank, unit,
        qualification_report=selected.fresh, prerequisite_records=env.records, task=env.task)


def placement(plan):
    return {"node": "cpu-fixture-node", "uuid": "GPU-00000000-0000-0000-0000-000000000000",
            "runtime": plan["policy"]["runtime"], "pci_device_id": plan["policy"]["pci_device_id"],
            "memory": "80 GiB", "sm_clock": "CPU fixture", "power_limit": "CPU fixture"}


def owner(env, plan):
    env.timing.write_json(plan["plan_path"], plan, exclusive=True)
    receipt = dict(plan, name="cpu-fixture-job", uid="cpu-fixture-job-uid", matrix=plan["plan_path"],
        matrix_sha256=env.timing.sha256(plan["plan_path"]), source_hashes_unchanged=True, excluded_nodes=[],
        freeze_released=False, expected_nfs="fixture:/data/ycfeng:/data/ycfeng", terminal={"phase": "Succeeded"})
    env.timing.write_json(plan["receipt_path"], receipt, exclusive=True)
    env.monkeypatch.setenv("KUBEBRAIN_RJOB_NAME", receipt["name"])
    env.monkeypatch.setenv("KUBEBRAIN_REPLICA_NAME", "cpu-fixture-replica")
    Path("/data/ycfeng/tmp/phase-m-allocation-measurement-20261207").mkdir(exist_ok=True, parents=True)
    temporary = tempfile.mkdtemp(prefix="pm-", dir="/data/ycfeng/tmp/phase-m-allocation-measurement-20261207")
    env.monkeypatch.setenv("TMPDIR", temporary)
    return receipt


def runner(env, plan, fault=None):
    invoked = []

    def run(command, **kwargs):
        ordinal = len(invoked)
        row = plan["commands"][ordinal]
        invoked.append(command)
        assert command == row["command"] and kwargs["cwd"] == env.timing.TARGET
        assert Path(kwargs["env"]["TMPDIR"]).name == f"{ordinal:02d}"
        if fault == "exception":
            raise OSError("CPU fixture child launch failure")
        if fault == "exit":
            return SimpleNamespace(returncode=7)
        if row["tag"] == "strict":
            business, audit = env.fixtures.strict_reports(env, plan["case"], plan["rank"])
            Path(row["audit"]).parent.mkdir(parents=True)
            if fault == "strict":
                business["comparison"]["steps"][0]["exact"] = False
            env.timing.write_json(row["audit"], audit)
        else:
            if env.cases.get_case(plan["case"]).overlap_grad_reduce:
                business, lines = env.fixtures.overlap_capture(env, row)
            else:
                business, lines = env.fixtures.capture(row)
            case = env.cases.get_case(plan["case"])
            business.update(case=case.name, pipeline_receives=row["expected"]["pipeline_receives"])
            for sample in business["samples"]:
                sample.update(forward_count=case.microbatches, backward_count=case.microbatches)
            if case.family != "dense":
                business.update(timing_deterministic_backward=case.deterministic_backward,
                    routing_steps=[{"ordinal": i} for i in range(5, 15)],
                    parallel_replay=[{"step": i, "deterministic_graph_scope": "train_step" if case.deterministic_backward else None,
                        "checks": [{"local_input_exact": True, "input_only_output_exact": True}]} for i in range(15)])
            if fault == "truncated":
                business["samples"].pop()
            if fault == "reduction":
                business["reductions"][0]["collectives"][0]["output_exact"] = False
            Path(row["rank_business"]).parent.mkdir(parents=True)
            Path(row["trace"]).write_text("\n".join(lines) + "\n")
            if row["profile"]:
                Path(row["profile"]).write_bytes(b"" if fault == "profile" else b"CPU fixture; not a real Nsight profile")
        kwargs["stdout"].write("CPU fixture callback; no GPU child was invoked\n")
        env.timing.write_json(row["rank_business"], business)
        if fault == "source":
            env.source.write_text("# changed while the diagnostic child was running\n")
        return SimpleNamespace(returncode=0)
    return run, invoked


def reader(env, plan, *, restart=0, uid="cpu-fixture-job-uid", phase="Succeeded", code=0):
    def read(client, name, replicas=False):
        job = {"metadata": {"uid": uid}, "status": {"phase": phase},
               "spec": {"image": plan["image"], "nfs": "fixture:/data/ycfeng:/data/ycfeng"}}
        rows = [{"name": "cpu-fixture-replica", "uid": "cpu-fixture-replica-uid", "status": {
            "nodeName": "cpu-fixture-node", "containerStatuses": [{"restartCount": restart, "imageID": plan["image"],
                "state": {"terminated": {"exitCode": code, "startedAt": "2026-12-07T00:00:00Z",
                    "finishedAt": "2026-12-07T00:01:00Z"}}}]}}]
        return job, rows
    return read


@pytest.mark.parametrize("name", ("dense", "expert_replicas", "tensor_parallel", "dense_overlap", "expert_replicas_overlap"))
@pytest.mark.parametrize("unit", ("strict", "rep0"))
def test_five_cases_use_explicit_reports_and_real_worker_validation(env, name, unit):
    selected = inputs(env, name)
    original = selected.files["qualification"].read_bytes()
    prepared = plan(env, selected, unit)
    assert not Path(prepared["plan_path"]).exists()
    assert prepared["resource_stage"] == "operand_diagnostic" and prepared["gpu"] == 1
    assert prepared["resource_allocation_id"] == "rank0/" + unit
    assert prepared["formal_eligible"] is False and prepared["formal_accuracy_passed"] is False
    assert prepared["residual_policy_missing"] is True and prepared["residual_policy_evaluated"] is False
    assert prepared["protocol"]["recorded_steps"] == 15
    assert prepared["mounts"] == [
        "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp",
        "juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant",
    ]
    assert not {"units", "upper_elapsed_minutes", "bounds"}.intersection(prepared)
    assert len(prepared["commands"]) == (1 if unit == "strict" else 4)
    for row in prepared["commands"]:
        argv = row["command"]
        assert argv[argv.index("--qualification-report") + 1] == str(selected.fresh)
        assert argv[argv.index("--native-directory") + 1] == str(selected.native_directory)
        assert argv[argv.index("--warmup-steps") + 1] == "5"
        assert ("--timing-mode" in argv) is (unit != "strict")
    if unit != "strict":
        assert {row["mode"] for row in prepared["commands"]} == set(env.timing.MODES)
    receipt = owner(env, prepared)
    callback, invoked = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    assert len(invoked) == len(prepared["commands"])
    report = env.prep.read(prepared["local_report"])
    assert report["passed"] and report["source_hashes_unchanged"]
    events = [json.loads(line) for line in Path(prepared["observation_path"]).read_text().splitlines()]
    assert events[-1]["report"] == env.prep.ref(prepared["local_report"])
    assert all(event["elapsed_ns"] == event["end_ns"] - event["start_ns"] >= 0 for event in events)
    for kind in ("child", "validation"):
        assert len([event for event in events if event["kind"] == kind]) == len(invoked)
    assert len([event for event in events if event["kind"] == "publication"]) == events[-1]["publication_count"]
    env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"] and receipt["source_release_evidence"]["observations"] == env.prep.ref(prepared["observation_path"])
    assert selected.files["qualification"].read_bytes() == original


@pytest.mark.parametrize("fault", ("missing", "stale", "wrong_native", "truncated", "initial"))
def test_missing_or_invalid_cpu_evidence_refuses_before_any_plan_publication(env, fault):
    selected = inputs(env)
    if fault == "missing":
        selected.fresh.unlink()
    elif fault in ("stale", "wrong_native", "truncated", "initial"):
        report = env.prep.read(selected.fresh)
        if fault == "stale":
            report["source_sha256"][str(INTEGRATION / "qualify_target_qwen_operands.py")] = "0" * 64
        elif fault == "wrong_native":
            report["native_business_sha256"] = "0" * 64
        elif fault == "truncated":
            report["steps"] = 2
        else:
            report["initial_states"].pop()
        env.timing.write_json(selected.fresh, report)
    with pytest.raises((ValueError, FileNotFoundError)):
        plan(env, selected)
    assert not list(env.task.glob("*plan.json"))


@pytest.mark.parametrize("name", ("expert_replicas", "dense_overlap", "expert_replicas_overlap"))
@pytest.mark.parametrize("policy_state", ("missing", "stale"))
def test_diagnostic_collects_before_residual_policy_exists_or_is_reaccepted(env, name, policy_state):
    selected = inputs(env, name)
    path = env.task / "unused-policy.json"
    if policy_state == "stale":
        path.write_text("Deliberately invalid unused policy; must never be opened.\n")
    case = replace(selected.case, residual_policies={"native": path, "fake": None})
    env.monkeypatch.setitem(env.cases.CASES, name, case)
    prepared = plan(env, selected, "strict")
    assert prepared["residual_policy_missing"] and not prepared["residual_policy_evaluated"]
    assert str(path) not in prepared["source_sha256"]
    receipt = owner(env, prepared)
    callback, _ = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    report = env.prep.read(prepared["local_report"])
    assert report["residual_policy_missing"] and report["formal_accuracy_passed"] is False
    env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"]


@pytest.mark.parametrize("fault", ("command", "protocol", "resource", "mounts", "recipe", "source"))
def test_worker_refuses_plan_tampering_before_runner(env, fault):
    selected = inputs(env)
    prepared = plan(env, selected)
    if fault == "command":
        prepared["commands"][0]["command"] += ["--unqualified-option"]
    elif fault == "protocol":
        prepared["protocol"]["recorded_steps"] = 2
    elif fault == "resource":
        prepared["gpu"] = 2
    elif fault == "mounts":
        prepared["mounts"].pop()
    elif fault == "recipe":
        prepared["recipe"] += "echo changed\n"
    else:
        prepared["source_sha256"].pop(next(iter(prepared["source_sha256"])))
    with pytest.raises(ValueError, match="identity changed"):
        env.worker.run(prepared, runner=lambda *a, **kw: pytest.fail("must refuse before child"), observe=placement)


@pytest.mark.parametrize("fault", ("exit", "exception", "truncated", "reduction", "profile", "source", "strict"))
def test_real_runner_refusals_retain_observations_and_failure(env, fault):
    selected = inputs(env)
    prepared = plan(env, selected, "strict" if fault == "strict" else "rep0")
    owner(env, prepared)
    callback, invoked = runner(env, prepared, fault)
    assert env.worker.run(prepared, runner=callback, observe=placement) != 0
    report = env.prep.read(prepared["local_report"])
    assert not report["passed"] and not report["execution_completed"]
    assert invoked
    if fault != "source":
        assert report["failed_command"] and any(row["verdict"] == "FAIL" for row in report["commands"])
    else:
        assert report["source_hashes_unchanged"] is False
    events = [json.loads(line) for line in Path(prepared["observation_path"]).read_text().splitlines()]
    assert events[-1]["kind"] == "worker_report_complete" and events[-1]["passed"] is False


@pytest.mark.parametrize("fault", ("summary_missing", "wrong_plan", "wrong_owner", "missing_command",
                                      "artifact", "capture_expected", "summary_tampered", "journal",
                                      "observation_identity", "observation_elapsed"))
def test_release_refuses_unbound_or_changed_shared_evidence(env, fault):
    selected = inputs(env)
    unit = "rep0" if fault == "capture_expected" else "strict"
    prepared = plan(env, selected, unit)
    receipt = owner(env, prepared)
    callback, _ = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    summary_path = Path(prepared["validation_summary"])
    if fault == "summary_missing":
        summary_path.unlink()
    elif fault == "wrong_plan":
        summary = env.prep.read(summary_path)
        summary["plan_sha256"] = "0" * 64
        env.timing.write_json(summary_path, summary)
    elif fault == "wrong_owner":
        summary = env.prep.read(summary_path)
        summary["owner"]["uid"] = "foreign-owner"
        summary["summary_sha256"] = env.prep._summary_digest(summary)
        env.timing.write_json(summary_path, summary)
    elif fault == "missing_command":
        summary = env.prep.read(summary_path)
        summary["commands"].pop()
        summary["summary_sha256"] = env.prep._summary_digest(summary)
        env.timing.write_json(summary_path, summary)
    elif fault == "artifact":
        summary = env.prep.read(summary_path)
        summary["commands"][0]["artifacts"][0]["sha256"] = "0" * 64
        summary["summary_sha256"] = env.prep._summary_digest(summary)
        env.timing.write_json(summary_path, summary)
    elif fault == "capture_expected":
        summary = env.prep.read(summary_path)
        summary["commands"][0]["semantic"]["validation"]["coarse_records"] += 1
        summary["summary_sha256"] = env.prep._summary_digest(summary)
        env.timing.write_json(summary_path, summary)
    elif fault == "summary_tampered":
        summary = env.prep.read(summary_path)
        summary["validation_result"] = "FAIL"
        env.timing.write_json(summary_path, summary)
    if fault == "journal":
        path = Path(prepared["observation_path"])
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    if fault.startswith("observation_"):
        path = Path(prepared["observation_path"])
        events = [json.loads(line) for line in path.read_text().splitlines()]
        child = next(row for row in events if row["kind"] == "child")
        if fault == "observation_identity":
            child["command"] = ["foreign-child"]
        else:
            child["elapsed_ns"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"] is False


def test_release_succeeds_without_worker_only_cloud_artifacts(env):
    selected = inputs(env)
    prepared = plan(env, selected, "strict")
    receipt = owner(env, prepared)
    callback, _ = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    for row in prepared["commands"]:
        for name in ("log", "rank_business", "audit", "trace", "profile"):
            if row.get(name):
                Path(row[name]).unlink(missing_ok=True)
    env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"] is True
    assert receipt["source_release_evidence"]["validation_summary_sha256"]


def test_release_failure_preserves_original_receipt_freeze_state(env):
    selected = inputs(env)
    prepared = plan(env, selected, "strict")
    receipt = owner(env, prepared)
    callback, _ = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    with pytest.raises((ValueError, KeyError)):
        env.prep.release_measurement(None, receipt, 0, reader(env, prepared, restart=1))
    assert receipt["freeze_released"] is False


def test_cli_plan_only_reports_pending_cpu_artifacts_without_writing_plan(env, capsys):
    env.monkeypatch.setattr(sys, "argv", ["prepare_phase_m_allocation_measurement.py", "--case", "expert_replicas",
        "--marker", "fresh", "--rank", "0", "--unit", "strict", "--prerequisite-records", str(env.records),
        "--qualification-report", str(env.task / "pending.json")])
    assert env.prep.main() == 2
    result = json.loads(capsys.readouterr().out)
    assert result["admissible"] is False and result["submitted"] is False and "Missing" in result["error"]
    assert not list(env.task.glob("*plan.json"))


def test_unchanged_native_executor_seam_and_staged_refusal(env):
    selected = inputs(env)
    prepared = plan(env, selected)
    launcher = importlib.import_module("submit_target_native_timing")
    fixtures = importlib.import_module("test_target_timing_cases")
    forbidden = lambda *args, **kwargs: pytest.fail("No submission or platform inspection is allowed")
    env.monkeypatch.setattr(launcher, "account_gpus", lambda *args, **kwargs: {"excluded_nodes": [], "admitted": True})
    result = env.prep.execute(prepared, True, fixtures.Resources, fixtures.Job, fixtures.Task, fixtures.Workers,
                              forbidden, forbidden)
    assert result["dry_run"] and not result["job_created"]
    assert "run_phase_m_allocation_measurement.py" in result["command"][2]
    assert result["serialized_task"]["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == 1
    env.monkeypatch.setattr(importlib.import_module("target_timing_resource_approvals"), "STAGED_BUDGET_APPROVALS", {})
    with pytest.raises(ValueError, match="No unique registered staged budget"):
        env.prep.execute(prepared, False, fixtures.Resources, fixtures.Job, fixtures.Task, fixtures.Workers,
                          forbidden, forbidden)
    assert not Path(prepared["plan_path"]).exists()


@pytest.mark.parametrize("unit", ("rep0", "rep1", "rep2"))
def test_repetition_and_strict_have_independent_cold_allocation_plans(env, unit):
    selected = inputs(env)
    strict, repeated = plan(env, selected, "strict"), plan(env, selected, unit)
    assert strict["resource_allocation_id"] != repeated["resource_allocation_id"]
    for key in ("cloud_directory", "plan_path", "receipt_path", "local_report", "observation_path"):
        assert strict[key] != repeated[key]
    assert {row["repetition"] for row in repeated["commands"]} == {int(unit[3:])}
    assert not {"dependency", "strict_certificate", "units"}.intersection(repeated)
    assert repeated["protocol"]["modes"] == list(env.timing.MODES)


def test_diagnostic_does_not_call_formal_release_or_unit_bounds(env):
    selected = inputs(env)
    forbidden = lambda *args, **kwargs: pytest.fail("Diagnostic must not require formal release or operational bounds")
    env.monkeypatch.setattr(importlib.import_module("target_timing_release"), "MatrixRelease", forbidden)
    env.monkeypatch.setattr(env.timing, "unit_contract", forbidden)
    prepared = plan(env, selected, "strict")
    receipt = owner(env, prepared)
    callback, _ = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement) == 0
    env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"]


def test_worker_recipe_and_actual_placement_share_the_runtime_identity(env):
    selected = inputs(env)
    prepared = plan(env, selected, "strict")
    runtime = prepared["policy"]["runtime"]
    assert f"export REPLAY_IMAGE={env.prep.shlex.quote(runtime['image'])}\n" in prepared["recipe"]
    placement_module = importlib.import_module("run_target_dense_timing_matrix")
    env.monkeypatch.setenv("REPLAY_IMAGE", runtime["image"])
    env.monkeypatch.setenv("POD_CPU_LIMIT", str(prepared["cpu"]))
    env.monkeypatch.setenv("OMP_NUM_THREADS", str(runtime["omp_threads"]))
    env.monkeypatch.setenv("MKL_NUM_THREADS", str(runtime["mkl_threads"]))
    env.monkeypatch.setenv("KUBEBRAIN_NODE_NAME", "cpu-fixture-node")
    env.monkeypatch.setattr(placement_module, "version", runtime["libraries"].__getitem__)

    def query(command, **kwargs):
        assert command[0] == "nvidia-smi" and kwargs == {"text": True}
        return ", ".join((runtime["model"], placement(prepared)["uuid"], runtime["driver"],
                          "CPU fixture", "CPU fixture", prepared["policy"]["pci_device_id"], "80 GiB"))

    env.monkeypatch.setattr(placement_module.subprocess, "check_output", query)
    receipt = owner(env, prepared)
    callback, invoked = runner(env, prepared)
    assert env.worker.run(prepared, runner=callback, observe=placement_module.placement) == 0
    assert len(invoked) == 1
    report = env.prep.read(prepared["local_report"])
    assert report["placement"]["runtime"] == runtime
    env.prep.release_measurement(None, receipt, 0, reader(env, prepared))
    assert receipt["freeze_released"]


def test_socket_length_refuses_before_a_gpu_worker_is_allocated(env):
    selected = inputs(env)
    with pytest.raises(ValueError, match="socket path too long"):
        env.prep.prepare_plan(selected.case.name, "x" * 108, 0, "strict",
            qualification_report=selected.fresh, prerequisite_records=env.records, task=env.task)
    assert not list(env.task.glob("*plan.json"))


def test_dense_freezes_all_reconstruction_and_readiness_sources_without_rewriting_the_report(env):
    selected = inputs(env, "dense")
    qualified = env.prep.read(selected.fresh)
    assert set(Path(path).name for path in qualified["source_sha256"]) == set(env.timing.DENSE_RECONSTRUCTION_MODULES)
    original = selected.fresh.read_bytes()
    strict, repeated = plan(env, selected, "strict"), plan(env, selected, "rep0")
    assert strict["qualification_report"] == repeated["qualification_report"] == str(selected.fresh)
    assert selected.fresh.read_bytes() == original
    assert qualified["source_sha256"].items() <= strict["source_sha256"].items()
    assert selected.docs["readiness"]["source_sha256"].items() <= strict["source_sha256"].items()


@pytest.mark.parametrize("fault", ("missing", "stale"))
def test_dense_real_qualifier_pin_remains_required(env, fault):
    selected = inputs(env, "dense")
    qualified = env.prep.read(selected.fresh)
    qualifier = str(INTEGRATION / "qualify_target_dense_operands.py")
    if fault == "missing":
        qualified["source_sha256"].pop(qualifier)
    else:
        qualified["source_sha256"][qualifier] = "0" * 64
    env.timing.write_json(selected.fresh, qualified)
    with pytest.raises(ValueError, match="Qualification source pins are missing or stale|did not observe the current reconstruction source"):
        plan(env, selected, "strict")
    assert not list(env.task.glob("*plan.json"))


@pytest.mark.parametrize("name", ("dense", "expert_replicas"))
@pytest.mark.parametrize("fault", ("pin", "source"))
def test_original_native_target_identity_refuses_current_rehash(env, name, fault):
    selected = inputs(env, name)
    native_owner = env.prep.read(selected.files["native_submission"])
    if fault == "pin":
        native_owner["source_sha256"][str(env.source)] = "0" * 64
        env.timing.write_json(selected.files["native_submission"], native_owner)
    else:
        env.source.write_text("# Native target changed after original publication.\n")
    original = selected.files["native_submission"].read_bytes()
    if name == "dense":
        refusal = "Frozen native target source changed"
    elif fault == "source":
        refusal = "qualification owner target or immutable source changed or is incomplete"
    else:
        refusal = "native operand target or immutable source changed or is incomplete"
    with pytest.raises(ValueError, match=refusal):
        plan(env, selected, "strict")
    assert selected.files["native_submission"].read_bytes() == original
    assert not list(env.task.glob("*plan.json"))


def test_dense_readiness_rejects_a_different_native_owner(env):
    selected = inputs(env, "dense")
    native_owner = env.prep.read(selected.files["native_submission"])
    harness = str(INTEGRATION / "dense_reduction_replay.py")
    native_owner["source_sha256"][harness] = "0" * 64
    env.timing.write_json(selected.files["native_submission"], native_owner)
    original = selected.files["native_submission"].read_bytes()
    with pytest.raises(ValueError, match="native owner or target pins"):
        plan(env, selected, "strict")
    assert selected.files["native_submission"].read_bytes() == original


@pytest.mark.parametrize("changed", ("native_verified", "cpu_qualification"))
def test_dense_diagnostic_refuses_split_owners(env, changed):
    selected = inputs(env, "dense")
    path = selected.files[changed]
    record = env.prep.read(path)
    if changed == "native_verified":
        record["release_evidence"] = {"fixture": "different native recording"}
    else:
        record["arguments"] += ["--overlap-grad-reduce"]
    env.timing.write_json(path, record)
    with pytest.raises(ValueError, match="Unbound verified native business|CPU argument qualification is stale or unbound"):
        plan(env, selected, "strict")
    assert not list(env.task.glob("*plan.json"))


@pytest.mark.parametrize(("record", "field", "value"), [
    ("native_submission", "terminal", None), ("native_submission", "source_sha256", None),
    ("qualification_submission", "owner_exit_code", False), ("qualification_submission", "qualification_report", None),
])
def test_dense_plans_refuse_malformed_release_records(env, record, field, value):
    selected = inputs(env, "dense")
    path = selected.files[record]
    owner = env.prep.read(path)
    owner[field] = value
    env.timing.write_json(path, owner)
    with pytest.raises(ValueError):
        plan(env, selected, "strict")
    assert not list(env.task.glob("*plan.json"))
