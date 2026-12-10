"""Registry, native platform serialization and fail-closed Qwen timing checks."""

import copy
import importlib
import json
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


QWEN = ("expert_replicas", "tensor_parallel")


@pytest.fixture
def modules(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    result = SimpleNamespace(**{name: importlib.import_module(module) for name, module in (
        ("cases", "target_timing_cases"), ("timing", "target_dense_timing_matrix"),
        ("submit", "submit_target_dense_timing_matrix"), ("native", "submit_target_native_timing"),
        ("worker", "run_target_native_timing"), ("analysis", "analyze_target_dense_q6"),
        ("q6", "target_dense_q6"), ("attribution", "analyze_old_dense_native_controls"),
        ("residuals", "target_dense_residuals"), ("cpu", "submit_target_dense_q6_analysis"))})
    verify_readable = result.timing.verify_readable
    monkeypatch.setattr(result.timing, "verify_readable", lambda paths: verify_readable(
        [path for path in paths if Path(path).is_relative_to(result.timing.ROOT)]))
    return result


def native_fixture(modules, case, task, monkeypatch):
    # Bind a source from this fixture's checkout without requiring the external target tree.
    target = task / "pinned-target"
    target.mkdir()
    target_entry = target / "pretrain_gpt.py"
    target_entry.write_text("# synthetic pinned entry\n")

    # verify_traversable checks every parent of each worker source. Preserve all existing
    # permissions while adding only the execute bit required for fixture traversal.
    for directory in (task.parent, task, target):
        directory.chmod(directory.stat().st_mode | 0o111)
    monkeypatch.setattr(modules.timing, "TARGET", target)

    specification = modules.cases.get_case(case)
    arguments = ["--tensor-model-parallel-size", str(specification.tp), "--pipeline-model-parallel-size", "2",
        "--expert-model-parallel-size", "2", "--global-batch-size", str(specification.global_batch),
        "--train-iters", "15", "--transformer-impl", "transformer_engine", "--moe-router-topk", "4"]
    configuration = task / "configuration.json"
    configuration.write_text(json.dumps({"cases": [{"case": case, "arguments": arguments}]}))

    source_pins = {
        str(target_entry.resolve()): modules.timing.sha256(target_entry),
        **{str(path): modules.timing.sha256(path) for path in modules.timing.task_module_sources(
            [modules.timing.ROOT / "megatron/profiler/core020_capture.py"])},
    }
    business = {"case": case, "execution_completed": True, "qualified_native_operands": True,
        "source_hashes_unchanged": True, "total_rank_steps": specification.world * 15,
        "scope": "structural-release-fixture-only", "formal_accuracy_passed": False,
        "formal_timing_fidelity": False,
        "configuration_report": str(configuration),
        "configuration_report_sha256": modules.timing.sha256(configuration),
        "deterministic_backward": True, "commands": [{"case": case, "world_size": specification.world,
            "steps": 15, "command": ["python", "capture_target_qwen_parallel_inputs.py", "--target-source", "target",
                "--parallel-input-directory", "parallel", "--output-directory", "samples",
                "--warmup-steps", "5", "--timing-mode", "off", "--audit-work", "--deterministic-backward", *arguments]}]}
    evidence = specification.evidence(task)
    native_submission = evidence["native_submission"].resolve()
    native_business = evidence["native_business"].resolve()
    native_verified = (task / f"{specification.prefix}_native_verified_fixture.json").resolve()
    selected_qualification = evidence["qualification"].resolve()
    historical_qualification = task / f"historical_{selected_qualification.name}"
    release_evidence = {"case": case, "source_sha256": source_pins, "source_count": len(source_pins)}

    business["source_sha256"] = source_pins
    native_business.write_text(json.dumps(business, sort_keys=True))
    business_digest = modules.timing.sha256(native_business)
    verified = {"passed": True, "business_sha256": business_digest,
        "release_evidence": release_evidence, "case": case,
        "scope": "release-binding-only", "formal_accuracy_passed": False,
        "formal_timing_fidelity": False}
    native_verified.write_text(json.dumps(verified, sort_keys=True))

    native_owner = {"case": case, "image": modules.cases.IMAGE, "freeze_released": True,
        "owner_exit_code": 0, "terminal": {"phase": "Succeeded"},
        "source_hashes_unchanged": True, "source_release_evidence": release_evidence,
        "source_sha256": source_pins, "receipt_path": str(native_submission),
        "local_report": str(native_business), "verified_path": str(native_verified),
        "command": ["/bin/bash", "-c", "export PYTHONPATH=target\nexport TMPDIR=/very/long/path\nexec python native"]}
    evidence["native_submission"].write_text(json.dumps(native_owner, sort_keys=True))

    qualification = {"passed": True, "execution_completed": True, "case": case,
        "ranks": specification.world, "steps": 15, "total_rank_steps": specification.world * 15,
        "scope": "structural-qualification-fixture-only", "formal_accuracy_passed": False,
        "formal_timing_fidelity": False,
        "native_business_sha256": business_digest,
        "native_directory": str(specification.native_directory()), "source_sha256": source_pins}
    selected_qualification.write_text(json.dumps(qualification, sort_keys=True))
    historical_qualification.write_bytes(selected_qualification.read_bytes())
    qualification_digest = modules.timing.sha256(historical_qualification)
    qualification_owner = {"case": case, "image": modules.cases.IMAGE, "freeze_released": True,
        "owner_exit_code": 0, "terminal": {"phase": "Succeeded"},
        "source_hashes_unchanged": True, "source_release_evidence": release_evidence,
        "source_sha256": source_pins, "qualification_report": str(historical_qualification),
        "qualification_sha256": qualification_digest, "native_business": str(native_business),
        "native_business_sha256": business_digest, "native_submission": str(native_submission)}
    evidence["qualification_submission"].write_text(json.dumps(qualification_owner, sort_keys=True))

    # Ordinary Qwen admission compares the owner path with the registry case's path.
    # Keep that historical path distinct from the selected evidence path in this fixture.
    original_get_case = modules.timing.get_case

    class HistoricalEvidenceCase:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.name = wrapped.name

        def evidence(self, evidence_task):
            files = dict(self._wrapped.evidence(evidence_task))
            files["qualification"] = historical_qualification
            return files

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    historical_case = HistoricalEvidenceCase(specification)

    def fixture_get_case(name):
        caller = sys._getframe(1)
        local_case = caller.f_locals.get("case")
        if (caller.f_code.co_name == "prerequisites"
                and getattr(local_case, "name", None) == specification.name
                and name == specification.name):
            return historical_case
        return original_get_case(name)

    monkeypatch.setattr(modules.timing, "get_case", fixture_get_case)

    readiness = {"passed": True, "execution_completed": True, "case": case,
        "scope": "structural-readiness-fixture-only", "formal_accuracy_passed": False,
        "formal_timing_fidelity": False,
        "dense_replay": {"passed": True},
        "parallel_replay": {"timed_parallel_replay_boundaries_exact": 40,
            "timed_parallel_metadata_records": 40}, "source_sha256": source_pins}
    evidence["readiness"].write_text(json.dumps(readiness, sort_keys=True))
    for path in task.glob("*.json"):
        path.chmod(0o644)
    historical_qualification.chmod(0o644)
    return business


@pytest.mark.parametrize("case", QWEN)
@pytest.mark.parametrize("rank", range(8))
def test_all_rank_commands_counts_order_and_short_socket(modules, monkeypatch, tmp_path, case, rank):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    native_fixture(modules, case, tmp_path, monkeypatch)
    specification = modules.cases.get_case(case)
    rows = modules.timing.rank_commands(modules.timing.CLOUD / "new", rank, case)
    assert len(rows) == 12 and (rows[0]["repetition"], rows[0]["mode"]) == (0, "on")
    assert len({row["output_directory"] for row in rows}) == 12
    assert {(row["repetition"], row["mode"]) for row in rows} == {(rep, mode) for rep in range(3) for mode in modules.timing.MODES}
    for row in rows:
        expected = row["expected"]
        assert expected["pipeline_receives"] == 120 and expected["strict_reductions"] == 15
        timed = row["mode"] in ("on", "on_nvtx")
        assert expected["coarse_records"] == ((280 if rank < 4 else 360) if timed else 0)
        assert expected["pp_records"] == (160 if timed else 0)
        assert expected["raw_records"] == ((440 if rank < 4 else 520) if timed else 0)
        assert row["command"][row["command"].index("--case") + 1] == case
        assert expected["profile_required"] == (row["mode"] in ("nvtx", "on_nvtx"))
    policy, _ = modules.timing.registered_policy(modules.cases.ACTIVE_POLICY)
    # Exercise the worker recipe with planned members; a short socket path needs no elapsed estimate.
    units = {f'rank{rank}/{unit}': dict(attempts=[0], directory=f'rank{rank}/{unit}/attempt{{attempt}}',
             members=['strict'] if unit == 'strict' else [r['tag'] for r in rows if unit == f"rep{r['repetition']}"])
             for unit in ('strict', 'rep0', 'rep1', 'rep2')}
    release = SimpleNamespace(case=specification, path=tmp_path / "matrix.json", sha="0" * 64, plan={
        "policy": policy, "cloud_directory": "new", "commands": rows, "units": units})
    for unit in ("strict", "rep0", "rep1", "rep2"):
        command = modules.submit.worker_command(release, rank, unit, 0)
        temporary = f"/workspace/tmp/r{release.sha[:10]}-{rank}-{unit}-0"
        assert f"export TMPDIR={temporary}\n" in command[2]
        assert f"--rank {rank} --unit {unit} --attempt 0" in command[2]
        assert all(len(modules.cases.socket_path(temporary + f"/{index:02d}").encode()) <= 107 for index in range(4))


def test_dense_registry_preserves_default_protocol_and_command_order(modules):
    specification = modules.cases.get_case("dense")
    assert (specification.world, specification.tp, specification.pp, specification.ep,
            specification.global_batch, specification.microbatches) == (4, 1, 2, 1, 8, 4)
    assert specification.deterministic_backward is False
    assert modules.timing.MARKER == specification.marker == "20261119formal2"
    rows = [row for rank in range(4) for row in modules.timing.rank_commands(modules.timing.CLOUD / "dense", rank)]
    assert len(rows) == 48
    assert [(row["repetition"], row["mode"]) for row in rows[:12]] == [(rep, mode) for rep in range(3) for mode in modules.timing.MODES]


@pytest.mark.parametrize("case", QWEN)
def test_registry_matrix_preparation_with_qualified_fixtures(modules, monkeypatch, tmp_path, case):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    native_fixture(modules, case, tmp_path, monkeypatch)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [tmp_path / "configuration.json"])
    evidence = modules.timing.prerequisites([tmp_path / "configuration.json"], case)
    assert evidence["timing_deterministic_backward"] and evidence["audit_deterministic_backward"]
    with pytest.raises(ValueError, match="estimate"):
        modules.timing.prepare_matrix(case, "fresh")


class Resources(SimpleNamespace):
    def __iter__(self):
        yield "default", self


class Task:
    def to_k8s_template(self):
        return {"template": {"spec": {"affinity": {"nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [{}, {}]}}}}}}


class Job:
    def __init__(self, name, charged_group, cfg, exp_id):
        self.cfg = cfg
        self.job = self

    def add(self, command, **kwargs):
        self.command = command

    def to_k8s_template(self, namespace):
        payload = Task().to_k8s_template()
        payload.update(replicas=self.cfg.replica, positiveTags=self.cfg.positive_tags)
        payload["template"]["spec"]["containers"] = [{"image": self.cfg.image, "mounts": self.cfg.mounts,
            "resources": {"requests": {"cpu": self.cfg.cpu, "nvidia.com/gpu": self.cfg.gpu},
                "limits": {"cpu": self.cfg.cpu, "nvidia.com/gpu": self.cfg.gpu}}}]
        return {"spec": {"taskSpecs": {"default": payload}}}


class Workers:
    def wait(self):
        return 0


def platform_reader(client, name, replicas=False):
    return {"status": {"phase": "Running"}}, [{"status": {"nodeName": "active-node"}}] if replicas else []


@pytest.mark.parametrize("case", QWEN)
@pytest.mark.parametrize("committed", [0, 1, 8])
def test_native_mock_dry_run_resources_hashes_mounts_and_admission(modules, monkeypatch, tmp_path, case, committed):
    approvals = importlib.import_module("target_timing_resource_approvals")
    monkeypatch.setattr(approvals, "STAGED_BUDGET_APPROVALS", {})
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    business = native_fixture(modules, case, tmp_path, monkeypatch)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [tmp_path / "configuration.json"])
    plan = modules.native.prepare_plan(case, "fresh", tmp_path)
    (tmp_path / "live.json").write_text(json.dumps({"name": "active", "gpu": committed}))
    forbidden = lambda *args, **kwargs: pytest.fail("dry-run must not submit")
    result = modules.native.execute(plan, True, Resources, Job, Task, Workers, forbidden, None, platform_reader)
    assert result["dry_run"] and not result["job_created"]
    payload = result["serialized_task"]
    assert payload["replicas"] == 1 and payload["positiveTags"] == ["H800"]
    assert payload["template"]["spec"]["containers"][0]["resources"]["requests"] == {"cpu": 64, "nvidia.com/gpu": 8}
    assert payload["template"]["spec"]["containers"][0]["mounts"] == modules.native.MOUNTS
    assert "export OMP_NUM_THREADS=8\n" in plan["recipe"] and "export MKL_NUM_THREADS=8\n" in plan["recipe"]
    assert plan["image"] == modules.cases.IMAGE and not Path(plan["plan_path"]).exists()
    assert len(plan["source_sha256"]) > 1 and all(modules.timing.verify_hashes(plan["source_sha256"]).values())
    admission = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    assert str(admission / "target_timing_admission.py") in plan["source_sha256"]
    assert str(admission / "target_timing_resource_approvals.py") not in plan["source_sha256"]
    commands = plan["commands"]
    assert [row["mode"] for row in commands] == ["off"] * 3 + ["nvtx"] * 3
    assert [row["repetition"] for row in commands] == [0, 1, 2] * 2
    for row in commands:
        argv = row["command"]
        assert "--audit-work" not in argv and "--deterministic-backward" in argv
        assert Path(argv[argv.index("--nproc-per-node") + 2]).name == "capture_target_native_timing.py"
        assert argv[argv.index("--nproc-per-node") + 1] == "8"
        assert argv[argv.index("--timing-mode") + 2:] == modules.cases.training_arguments(case, business)
    assert result["gpu_admission"]["blockers"] == []
    assert result["gpu_admission"]["aggregate_task_gpu"] == committed + 8
    if committed:
        for term in payload["template"]["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]:
            assert term["matchFields"] == [{"key": "metadata.name", "operator": "NotIn", "values": ["active-node"]}]
        with pytest.raises(ValueError, match="No unique registered staged budget"):
            modules.native.execute(plan, False, Resources, Job, Task, Workers, forbidden, None, platform_reader)


@pytest.mark.parametrize("case", QWEN)
def test_native_changed_source_is_rejected_before_platform(modules, monkeypatch, tmp_path, case):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    native_fixture(modules, case, tmp_path, monkeypatch)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [tmp_path / "configuration.json"])
    plan = modules.native.prepare_plan(case, "hash", tmp_path)
    (tmp_path / "configuration.json").write_text("changed")
    with pytest.raises(ValueError, match="sources changed"):
        modules.native.execute(plan, True, Resources, Job, Task, Workers, None, None)


@pytest.mark.parametrize("requested,committed,blocked", [(1, 7, False), (1, 8, True), (8, 0, False), (8, 1, True)])
def test_shared_eight_gpu_limit(modules, tmp_path, requested, committed, blocked):
    (tmp_path / "receipt.json").write_text(json.dumps({"name": "live", "gpu": committed}))
    audit = modules.submit.account_gpus(None, tmp_path, requested, platform_reader)
    assert bool(audit["blockers"]) == blocked
    if blocked:
        with pytest.raises(ValueError):
            modules.submit.require_admission(audit)


@pytest.mark.parametrize("case", QWEN)
def test_qwen_unknown_residuals_keep_all_launch_provenance_unqualified(modules, monkeypatch, case):
    monkeypatch.setitem(modules.cases.get_case(case).residual_policies, "native", None)
    activities = [{"activity": "kernel", "activity_id": index, "start_ns": 10 * index,
        "end_ns": 10 * index + 5, "launch_ns": 10 * index, "name": f"unknown-{index}",
        "enclosing_nvtx": [{"text": "dense_native_sample|rank=0|sample=5"}, {"text": "aten::add"}]} for index in range(12)]
    step = {"label": "dense_native_sample|rank=0|sample=5", "host_ms": 1, "start_ns": 0, "end_ns": 200,
        "activities": [], "unknown_activities": activities, "unknown_kernels": activities,
        "compute": {"active_ms": 0}, "communication": {"active_ms": 0}, "phase_ranges": [], "qualified": False}
    result = modules.attribution.summarize_steps({"steps": [step], "orphan_correlations": []}, 5, 10, 8, "native", case=case)
    sample = result["ranks"][0]["samples"][0]
    assert not sample["qualified"] and not result["qualified_compute"]
    assert len(sample["out_of_cmd_activities"]) == 12 and len(sample["residual"]["unexplained_activities"]) == 12
    assert sum(row["count"] for row in sample["residual"]["unexplained_by_provenance"]) == 12
    assert sample["residual"]["unexplained_by_provenance"][0]["enclosing_ranges"] == ["aten::add"]
    assert sample["residual"]["groups"] == [] and not sample["residual"]["policy_applied"]
    empty = dict(step, unknown_activities=[], unknown_kernels=[])
    assert not modules.residuals.explain_case(empty, 0, case, "native")["qualified"]
    assert not modules.residuals.explain_case(empty, 0, case, "fake")["qualified"]


def capture_reference():
    return {"repetitions": [{"repetition": rep, "complete_steps": True, "orphan_correlation_count": 0,
        "ranks": [{"rank": rank, "samples": [{"ordinal": ordinal, "qualified": True, "compute": {"active_ms": 300},
            "phases": {phase: {"active_ms": 100} for phase in ("forward", "backward", "optimizer")}}
            for ordinal in range(5, 15)]} for rank in range(8)]} for rep in range(3)]}


@pytest.mark.parametrize("case", QWEN)
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("phase", ("total", "forward", "backward", "optimizer"))
def test_qwen_q6_no_rank_phase_repetition_cancellation(modules, case, rank, phase):
    native, fake = capture_reference(), capture_reference()
    for sample in fake["repetitions"][1]["ranks"][rank]["samples"]:
        target = sample["compute"] if phase == "total" else sample["phases"][phase]
        target["active_ms"] *= 1.06
    result = modules.q6.compare_compute(native, fake, case=case)
    assert len(result["rows"]) == 96 and not result["passed"]
    assert [(row["rank"], row["phase"], row["repetition"]) for row in result["rows"] if row["verdict"] == "FAIL"] == [(rank, phase, 1)]
    assert all(row["case"] == case for row in result["rows"])


@pytest.mark.parametrize("case", QWEN)
def test_qwen_formal_pairs_all_eight_ranks_and_repetition_samples(modules, monkeypatch, tmp_path, case):
    matrix = {"case": case, "commands": [{"repetition": rep, "rank": rank, "mode": mode,
        "rank_business": (rep, rank, mode), "trace": "unused", "profile": (rep, rank, mode)}
        for rep in range(3) for rank in range(8) for mode in ("on", "nvtx", "on_nvtx")]}
    def capture(inputs, identity, trace, rank, mode, **kwargs):
        assert kwargs["case"] == case
        return {"samples": [{"ordinal": ordinal} for ordinal in range(15)]}, {ordinal: [str(rank)] for ordinal in range(5, 15)}
    def profile(inputs, identity, database, destination):
        return {"steps": [{"label": f"dense_native_sample|rank={identity[1]}|sample={ordinal}"} for ordinal in range(15)]}
    def summarize(analysis, *args, **kwargs):
        assert args[2] == 8 and kwargs["case"] == case
        rank = int(analysis["steps"][0]["label"].split("rank=")[1].split("|")[0])
        return {"ranks": [capture_reference()["repetitions"][0]["ranks"][rank]], "orphan_correlation_count": 0}
    calls = []
    actual = {(rep, ordinal): rep * 100 + ordinal for rep in range(3) for ordinal in range(5, 15)}
    def simulate(mode, rep, ordinal, ranks, value, output, **kwargs):
        assert set(ranks) == set(range(8)) and value == actual[rep, ordinal] and kwargs["case"] == case
        calls.append((mode, rep, ordinal))
        return {"mode": mode, "repetition": rep, "ordinal": ordinal, "actual_ms": value, "predicted_ms": value}
    monkeypatch.setattr(modules.analysis, "capture_samples", capture)
    monkeypatch.setattr(modules.analysis, "observed_profile", profile)
    monkeypatch.setattr(modules.analysis, "summarize_steps", summarize)
    monkeypatch.setattr(modules.analysis, "event_totals", lambda *args, **kwargs: {phase: 300 if phase == "total" else 100 for phase in modules.analysis.PHASES})
    monkeypatch.setattr(modules.analysis, "convert_trace", lambda lines, step: (lines, {}))
    monkeypatch.setattr(modules.analysis, "simulate_sample", simulate)
    result = modules.analysis.analyze_formal(None, matrix, capture_reference(), actual, tmp_path)
    assert len(calls) == 90 and len(result["compute"]["rows"]) == 96
    assert result["compute"]["passed"] and result["steps"]["passed"]


@pytest.mark.parametrize("case", ("dense", *QWEN))
def test_native_steps_select_trace_off_rank_maxima_with_mixed_modes(modules, tmp_path, case):
    configuration = modules.cases.get_case(case)
    commands = []
    inputs = modules.analysis.Inputs(tmp_path)
    for mode in ("off", "nvtx"):
        for rep in range(3):
            hashes = {}
            for rank in range(configuration.world):
                path = tmp_path / f"{mode}-{rep}-{rank}.json"
                path.write_text(json.dumps({"rank": rank, "execution_completed": True, "timing_mode": mode,
                    "samples": [{"ordinal": ordinal, "measured": ordinal >= 5, "forward_count": configuration.microbatches,
                        "backward_count": configuration.microbatches, "optimizer_count": 1, "wall_ms": rep * 100 + ordinal + rank} for ordinal in range(15)]}))
                hashes[str(path)] = modules.timing.sha256(path)
            commands.append({"mode": mode, "repetition": rep, "returncode": 0, "command": ["--timing-mode", mode],
                "rank_report_sha256": hashes, "distributed_step_ms": [rep * 100 + ordinal + configuration.world - 1 for ordinal in range(5, 15)]})
    business = tmp_path / "business.json"
    business.write_text(json.dumps({"execution_completed": True, "warmup_steps": 5, "measured_steps": 10,
        "repetitions": 3, "commands": commands}))
    verified = tmp_path / "verified.json"
    verified.write_text(json.dumps({"passed": True, "business_sha256": modules.timing.sha256(business)}))
    values, _ = modules.analysis.native_steps(inputs, business, verified, case)
    assert values == {(rep, ordinal): rep * 100 + ordinal + configuration.world - 1 for rep in range(3) for ordinal in range(5, 15)}


@pytest.mark.parametrize("case", QWEN)
def test_native_release_verifies_bound_plan_terminal_resources_and_business(modules, monkeypatch, tmp_path, case):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    native_fixture(modules, case, tmp_path, monkeypatch)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [])
    plan = modules.native.prepare_plan(case, "release", tmp_path)
    Path(plan["plan_path"]).write_text(json.dumps(plan))
    Path(plan["local_report"]).write_text(json.dumps({"execution_completed": True, "source_hashes_unchanged": True,
        "commands": [{"returncode": 0, "results": {"qualified_work": True}} for index in range(6)]}))
    config = Resources(cpu=64, gpu=8, mem_gb=256, replica=1, image=plan["image"], positive_tags=["H800"], mounts=plan["mounts"])
    job = {"metadata": {"uid": "native", "labels": {"kubebrain.brainpp.cn/creator": "i-fengyicheng"}},
        "status": {"phase": "Succeeded"}, "spec": Job("native", "codesign", config, "native").to_k8s_template("shai-core")["spec"]}
    job["spec"]["nfs"] = "expected-nfs"
    replicas = [{"status": {"containerStatuses": [{"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}]}}]
    receipt = dict(plan, name="native", matrix=plan["plan_path"], matrix_sha256=modules.timing.sha256(plan["plan_path"]),
        terminal={"phase": "Succeeded"}, expected_nfs="expected-nfs", source_hashes_unchanged=True)
    reader = lambda *args, **kwargs: (job, replicas)
    modules.native.release_native(None, receipt, 0, reader)
    assert receipt["freeze_released"] and json.loads(Path(plan["verified_path"]).read_text())["passed"]
    modules.native.release_native(None, receipt, 0, reader)
    job["status"]["phase"] = "Running"
    with pytest.raises(ValueError, match="Owner job did not succeed"):
        modules.native.release_native(None, receipt, 0, reader)


@pytest.mark.parametrize("case", QWEN)
@pytest.mark.parametrize("kind", ["native", "formal", "admission"])
def test_qwen_cpu_launcher_prepares_case_bound_zero_gpu_dry_run(modules, monkeypatch, tmp_path, case, kind):
    monkeypatch.setattr(modules.timing, "TASK", tmp_path)
    native_fixture(modules, case, tmp_path, monkeypatch)
    specification = modules.cases.get_case(case)
    native_receipt = {"image": modules.cases.IMAGE, "terminal": {"phase": "Succeeded"},
        "freeze_released": True, "owner_exit_code": 0, "source_hashes_unchanged": True, "case": case}
    (tmp_path / f"{specification.prefix}_native_timing_submission_native.json").write_text(json.dumps(native_receipt))
    for rank in range(8):
        (tmp_path / f"{specification.prefix}_timing_submission_matrix_rank{rank}.json").write_text(json.dumps(dict(native_receipt, rank=rank)))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"case": case, "marker": "matrix", "protocol": {
        "warmup_steps": 5, "measured_steps": 10, "repetitions": 3, "compute_error_limit": .05,
        "simulated_step_error_limit": .1, "trimming": False, "scaling": False}}))
    source = modules.timing.ROOT / "tests/integration/megatron_fidelity/target_timing_cases.py"
    monkeypatch.setattr(modules.cpu, "source_files", lambda *args, **kwargs: [source])
    if kind in ("formal", "admission"):
        with pytest.raises(ValueError, match="released-unit matrix"):
            modules.cpu.prepare_plan(kind, "cpu", matrix, tmp_path, native_marker="native", matrix_sha256=modules.timing.sha256(matrix))
        assert not (tmp_path / f"{specification.prefix}_q6_plan_cpu.json").exists()
        return
    plan = modules.cpu.prepare_plan(kind, "cpu", matrix, tmp_path, native_marker="native")
    assert plan["case"] == case and plan["native_marker"] == "native" and plan["gpu"] == 0
    assert len(plan["prerequisites"]) == 1
    forbidden = lambda *args, **kwargs: pytest.fail("CPU dry-run cannot query or submit")
    result = modules.cpu.execute(plan, True, Resources, Job, forbidden, Workers, forbidden)
    assert result["dry_run"] and not result["job_created"]
    assert result["serialized_task"]["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == 0

    def stop_before_submission(path, value):
        assert str(path) == plan["plan_path"]
        raise RuntimeError("Reached pre-platform boundary with Qwen prerequisites")

    monkeypatch.setattr(modules.cpu, "write_json", stop_before_submission)
    with pytest.raises(RuntimeError, match="Reached pre-platform boundary with Qwen prerequisites"):
        modules.cpu.execute(plan, False, Resources, Job, forbidden, Workers, forbidden)
    if kind != "admission":
        native_receipt["terminal"] = {"phase": "Running"}
        (tmp_path / f"{specification.prefix}_native_timing_submission_native.json").write_text(json.dumps(native_receipt))
        with pytest.raises(ValueError, match="Capture reader is not terminal and released"):
            modules.cpu.execute(plan, False, Resources, Job, forbidden, Workers, forbidden)


@pytest.mark.parametrize("case", QWEN)
def test_early_admission_uses_only_repetition_zero_on_and_all_eight_ranks(modules, monkeypatch, tmp_path, case):
    cloud = modules.timing.CLOUD / f"{modules.cases.get_case(case).prefix}_timing_fresh"
    matrix = {"case": case, "marker": "fresh", "cloud_directory": str(cloud), "status": "prepared_not_submitted", "submitted": False,
        "protocol": {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3, "preserve_all_samples": True,
            "trimming": False, "scaling": False, "compute_error_limit": .05, "simulated_step_error_limit": .10},
        "commands": [row for rank in range(8) for row in modules.timing.rank_commands(cloud, rank, case)]}
    calls = []
    def capture(inputs, business, trace, rank, mode, **kwargs):
        assert mode == "on" and "repetition0_" in str(business)
        return {}, {ordinal: [str(rank)] for ordinal in range(5, 15)}
    def simulate(mode, rep, ordinal, ranks, actual, output, **kwargs):
        assert mode == "event_on" and rep == 0 and actual is None and set(ranks) == set(range(8))
        calls.append(ordinal)
        return {"mode": mode, "repetition": rep, "ordinal": ordinal, "predicted_ms": 1}
    monkeypatch.setattr(modules.analysis, "capture_samples", capture)
    monkeypatch.setattr(modules.analysis, "simulate_sample", simulate)
    result = modules.analysis.analyze_admission(None, matrix, tmp_path)
    assert result["simulation_admission_completed"] and calls == list(range(5, 15))


@pytest.mark.parametrize("case", QWEN)
def test_simulator_assembly_rebases_all_ranks_with_registry_stage_membership(modules, tmp_path, case):
    traces = {rank: [f"rank:{rank}:get_batch(batch_id=40,mg_state=steady,duration=0.1)",
        f"rank:{rank}:get_batch(batch_id=41,mg_state=steady,duration=0.1)"] for rank in range(8)}
    directory, schedule = modules.analysis.prepare_sample(traces, tmp_path, case)
    assert {path.name for path in directory.glob("*.txt")} == {f"rank{rank}.txt" for rank in range(8)}
    assert "batch_id=0" in (directory / "rank7.txt").read_text()
    assert len(list(schedule.glob("stage*_scheduling_plan.txt"))) == 2
    with pytest.raises(ValueError, match="every case rank"):
        modules.analysis.prepare_sample({rank: traces[rank] for rank in range(7)}, tmp_path / "missing", case)


def test_unmeasured_broadcast_configuration_fails_without_fallback(modules):
    simulator = importlib.import_module("simulate_trace_step")
    communication = simulator.nccl_comm
    for scope, size in ((communication.INTRA_COMM, 4), (communication.INTER_COMM, 2)):
        with pytest.raises(ValueError, match="No measured broadcast profile"):
            communication._find_best_matching_config(size, scope, "broadcast")
    original = communication._find_best_matching_config
    with simulator.measured_profiles(True):
        assert communication._find_best_matching_config(2, communication.INTRA_COMM, "broadcast") == (2, 1.0)
        with pytest.raises(ValueError, match="configuration adaptation is forbidden"):
            communication._find_best_matching_config(3, communication.INTRA_COMM, "allreduce_ring")
    assert communication._find_best_matching_config is original


@pytest.mark.parametrize("case", QWEN)
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_qwen_capture_validation_requires_every_step_and_exact_route_replay(modules, case, rank, mode):
    row = next(candidate for candidate in modules.timing.rank_commands(modules.timing.CLOUD / "test", rank, case)
               if candidate["mode"] == mode)
    expected = row["expected"]
    from test_target_dense_timing_matrix import coarse_commands, fixture_line
    business = {"case": case, "rank": rank, "passed": True, "execution_completed": True,
        "timing_mode": mode, "timing_deterministic_backward": True, "warmup_steps": 5,
        "recorded_steps": 15, "pipeline_receives": 120,
        "routing_steps": [{"ordinal": ordinal} for ordinal in range(5, 15)],
        "parallel_replay": [{"step": ordinal, "deterministic_graph_scope": "train_step",
            "checks": [{"local_input_exact": True, "input_only_output_exact": True}]} for ordinal in range(15)],
        "reductions": [{"ordinal": ordinal, "collectives": [{"local_input_exact": True, "output_exact": True}]} for ordinal in range(15)],
        "samples": [{"ordinal": ordinal, "measured": ordinal >= 5, "forward_count": 8,
            "backward_count": 8, "optimizer_count": 1,
            "commands": coarse_commands(row, ordinal - 5) if ordinal >= 5 else []} for ordinal in range(15)]}
    lines = [fixture_line(row, name, step * count + index) for step in range(10)
             for name, count in {**expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}.items()
             for index in range(count)]
    result = modules.timing.validate_capture(business, row, lines)
    assert result["coarse_records"] == expected["coarse_records"] and result["raw_records"] == expected["raw_records"]
    if mode == 'on' and rank == 0:
        seq = 256 if case == 'expert_replicas' else 128
        i = next(i for i, line in enumerate(lines) if ':send_forward(' in line)
        for good, bad in [(f'input__shape=[{seq}, 1, 1024]', 'input__shape=[1]'), ('torch.bfloat16', 'torch.float32')]:
            assert good in lines[i]
            with pytest.raises(ValueError, match='pipeline CMD'):
                modules.timing.validate_capture(business, row, [*lines[:i], lines[i].replace(good, bad), *lines[i+1:]])
    mismatched_mode = dict(business, timing_deterministic_backward=False)
    with pytest.raises(ValueError, match="algorithm context mismatch"):
        modules.timing.validate_capture(mismatched_mode, row, lines)
    mismatched_scope = dict(business, parallel_replay=[
        {**item, "deterministic_graph_scope": None} for item in business["parallel_replay"]])
    with pytest.raises(ValueError, match="Qwen parallel replay"):
        modules.timing.validate_capture(mismatched_scope, row, lines)
    business["parallel_replay"][14]["checks"][0]["input_only_output_exact"] = False
    with pytest.raises(ValueError, match="Qwen parallel replay"):
        modules.timing.validate_capture(business, row, lines)


@pytest.mark.parametrize("case", QWEN)
def test_native_worker_runs_six_fresh_processes_and_preserves_rank_maxima(modules, monkeypatch, tmp_path, case):
    cloud = tmp_path / "cloud"
    cloud.mkdir()
    business = native_fixture(modules, case, tmp_path, monkeypatch)
    commands = modules.native.native_commands(case, business, cloud)
    arguments = modules.cases.training_arguments(case, business)
    plan = {"case": case, "commands": commands, "cloud_directory": str(cloud),
        "configuration_matching": {"training_arguments": arguments}}
    monkeypatch.setenv("TMPDIR", str(tmp_path / "temporary"))
    monkeypatch.setattr(modules.worker, "socket_path", lambda *args: "mock-socket")
    calls = []
    def run(command, **kwargs):
        mode = command[command.index("--timing-mode") + 1]
        directory = Path(command[command.index("--output-directory") + 1])
        directory.mkdir()
        assert kwargs["cwd"] == modules.timing.TARGET and "--audit-work" not in command
        calls.append(kwargs["env"]["TMPDIR"])
        for rank in range(8):
            (directory / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "execution_completed": True,
                "timing_mode": mode, "arguments": arguments,
                "timing_deterministic_backward": True, "deterministic_graph_scope": "train_step",
                "samples": [{"ordinal": ordinal,
                    "measured": ordinal >= 5, "forward_count": 8, "backward_count": 8, "optimizer_count": 1,
                    "commands": [], "wall_ms": rank + ordinal, "optimizer": {"update_successful": True, "grad_norm_finite": True}}
                    for ordinal in range(15)]}))
        if mode == "nvtx":
            profile = next(argument.split("=", 1)[1] for argument in command if argument.startswith("--output="))
            assert Path(profile).parent == Path(kwargs["env"]["TMPDIR"])
            Path(profile + ".nsys-rep").write_bytes(b"profile")
        return SimpleNamespace(returncode=0)
    report = {"commands": []}
    modules.worker.run_windows(plan, report, lambda: None, run)
    assert report["execution_completed"] and report["total_rank_steps"] == 720 and report["measured_rank_steps"] == 480
    assert len(calls) == len(set(calls)) == 6
    assert all(row["distributed_step_ms"] == list(range(12, 22)) and len(row["rank_report_sha256"]) == 8 for row in report["commands"])
    assert all(
        (Path(row["profile"]).stat().st_mode & 0o777) == 0o644 and Path(row["profile"]).read_bytes() == b"profile"
        for row in report["commands"] if row["profile"]
    )
    assert all(not Path(directory).exists() for directory in calls)

    bad_cloud = tmp_path / "bad_cloud"
    bad_cloud.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "bad_temporary"))
    bad_commands = modules.native.native_commands(case, business, bad_cloud)
    bad_plan = {"case": case, "commands": bad_commands, "cloud_directory": str(bad_cloud),
        "configuration_matching": {"training_arguments": arguments}}
    def run_nondet(command, **kwargs):
        mode = command[command.index("--timing-mode") + 1]
        directory = Path(command[command.index("--output-directory") + 1])
        directory.mkdir()
        for rank in range(8):
            (directory / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "execution_completed": True,
                "timing_mode": mode, "arguments": arguments,
                "timing_deterministic_backward": False, "deterministic_graph_scope": None,
                "samples": [{"ordinal": ordinal, "measured": ordinal >= 5, "forward_count": 8,
                    "backward_count": 8, "optimizer_count": 1, "commands": [], "wall_ms": 1.0}
                    for ordinal in range(15)]}))
        return SimpleNamespace(returncode=0)
    with pytest.raises(ValueError, match="Native algorithm/mode/time differs from plan"):
        modules.worker.run_windows(bad_plan, {"commands": []}, lambda: None, run_nondet)


def test_dense_overlap_native_plan_commands_and_actual_bucket_event_admission(modules, tmp_path):
    case = modules.cases.get_case("dense_overlap")
    config = json.loads(case.configuration.read_text())
    business = {"commands": [{"case": case.name, "training_arguments": config["arguments"]}]}
    commands = modules.native.native_commands(case, business, tmp_path / "cloud")
    assert len(commands) == 6
    assert [(row["mode"], row["repetition"]) for row in commands] == [
        (mode, repetition) for mode in ("off", "nvtx") for repetition in range(3)]
    assert all("--record-overlap-events" in row["command"] for row in commands)
    assert all("--overlap-grad-reduce" in row["command"] for row in commands)

    layout = {"bucket_id": 0, "bucket_offset": 0, "bucket_numel": 16,
        "bucket_numel_unpadded": 16, "param_count": 1, "grad_dtype": "torch.float32",
        "group_ranks": [0, 2]}
    peer = {**layout, "group_ranks": [0, 1, 2, 3]}
    order = {str(step): [layout, peer] for step in range(15)}
    first = {**layout, "timing_domain": "actual", "metadata_only": False,
        "status": "completed", "launch_timestamp_ms": 1.0, "completion_observed_timestamp_ms": 3.0,
        "wait_start_timestamp_ms": 2.0, "wait_end_timestamp_ms": 3.0}
    # Distinct groups can finish in reverse order and reuse the same local bucket ID.
    second = {**first, **peer, "launch_timestamp_ms": 1.5, "completion_observed_timestamp_ms": 2.5}
    rank_report = {"rank": 0, "samples": [{"ordinal": step,
        "gradient_bucket_events": [second.copy(), first.copy()]} for step in range(15)]}
    trace = tmp_path / "rank0.txt"
    trace.write_text("\n".join("rank:0:ddp_grad_comm(bucket_id=0)" for _ in range(30)))
    def validate():
        return modules.worker.validate_native_overlap_rank(rank_report, {"rank": 0},
            [layout, peer], order, trace)

    assert validate() == 30
    event = rank_report["samples"][0]["gradient_bucket_events"][0]
    for ambiguous in (None, float("nan"), first["launch_timestamp_ms"]):
        event["launch_timestamp_ms"] = ambiguous
        with pytest.raises(ValueError, match="distinct finite timestamps"):
            validate()
    event["launch_timestamp_ms"] = 0.5
    with pytest.raises(ValueError, match="identity or collective order"):
        validate()
    event.update(launch_timestamp_ms=1.5, timing_domain="metadata_only")
    with pytest.raises(ValueError, match="actual-domain observation"):
        validate()


@pytest.mark.parametrize("case", QWEN)
def test_qwen_policy_is_independent_and_added_through_one_registry_entry(modules, tmp_path, case):
    specification = modules.cases.get_case(case)
    source = tmp_path / "source.py"
    source.write_text("evidence")
    policy = {"case": case, "capture_kind": "native", "evidence": "lead-accepted Qwen evidence",
        "source_sha256": {str(source): modules.timing.sha256(source)}, "groups": [{"group": "case-specific",
            "source": "bound Qwen source", "counts_by_rank": {str(rank): {} for rank in range(8)},
            "selector": {"position": "step", "activity": "kernel", "required_ranges": ["aten::add"]}}]}
    step = {"label": "dense_native_sample|rank=0|sample=5", "unknown_activities": [], "activities": [], "phase_ranges": []}
    before = specification.residual_policies["native"]
    try:
        specification.residual_policies["native"] = policy
        assert modules.residuals.explain_case(step, 0, case, "native")["qualified"]
        assert not modules.residuals.explain_case(step, 0, case, "fake")["qualified"]
        wrong = dict(policy, case="dense")
        with pytest.raises(ValueError, match="bound to this case"):
            modules.residuals.explain_case(step, 0, case, "native", wrong)
    finally:
        specification.residual_policies["native"] = before


def test_qwen_fake_work_captures_reduce_scatter_suboperations_without_editing_frozen_profiler(modules):
    import importlib
    from types import SimpleNamespace
    import torch
    from torch.distributed import distributed_c10d

    fake_work = importlib.import_module("target_qwen_fake_work")
    recorded = []

    class DummyCmd:
        _current = None

        def __init__(self, name_cmd):
            self.name_cmd = name_cmd
            self.sub_operations = []
            self.use_cuda = False
            self.args = SimpleNamespace(do_trace=True, trace_kernel_ground_truth_phase=False, is_scaling_mode=True)

        @staticmethod
        def get_current_cmd():
            return DummyCmd._current

        def _is_timing_enabled(self):
            return True

        def phase_range(self, phase):
            return __import__("contextlib").nullcontext()

        def add_sub_operation(self, op_name, duration, attr_info, timestamp_ms=None):
            recorded.append((op_name, duration, dict(attr_info)))

        @staticmethod
        def get_trace_decorator(attrs=None, group_type=None, comm_func=None, overlap_op=None, dynamic_attrs=None):
            def deco(fn):
                def wrapped(*a, **kw):
                    duration = 0.0
                    attr_info = {
                        "input__shape": list(a[0].shape),
                        "input__dtype": a[0].dtype,
                        "group": a[1],
                        "group_ranks": a[2],
                        "async_op": a[3],
                        "reduce_op": a[4],
                        "source_rank": a[5],
                        "input_split_sizes": a[6],
                        "output_split_sizes": a[7],
                        "comm_func": comm_func,
                    }
                    DummyCmd._current.add_sub_operation(fn.__name__, duration, attr_info)
                    return a[8]()
                return wrapped
            return deco

    fake_capture = SimpleNamespace(
        cmd_type=DummyCmd,
        cmd_args=SimpleNamespace(do_trace=True, trace_kernel_ground_truth_phase=False),
    )
    tp_group = object()
    original_rs = torch.distributed.reduce_scatter
    original_c10d_rs = distributed_c10d.reduce_scatter
    fake_parallel_state = SimpleNamespace(
        get_tensor_model_parallel_group=lambda: tp_group,
        get_expert_model_parallel_group=lambda: None,
        get_expert_tensor_parallel_group=lambda: None,
        get_expert_tensor_and_model_parallel_group=lambda: None,
    )
    fake_megatron = SimpleNamespace(core=SimpleNamespace(parallel_state=fake_parallel_state))
    try:
        DummyCmd._current = DummyCmd("backward_step")
        with __import__("unittest.mock").mock.patch.object(
            torch.distributed, "reduce_scatter", lambda output, input_list, op=None, group=None, async_op=False: "ok"
        ), __import__("unittest.mock").mock.patch.object(
            distributed_c10d, "reduce_scatter", torch.distributed.reduce_scatter
        ), __import__("unittest.mock").mock.patch.object(
            torch.distributed, "get_process_group_ranks", lambda g: [0, 1]
        ), __import__("unittest.mock").mock.patch.dict(
            sys.modules,
            {
                "megatron": fake_megatron,
                "megatron.core": fake_megatron.core,
                "megatron.core.parallel_state": fake_parallel_state,
            },
        ):
            with fake_work.capture_qwen_reduce_scatter(fake_capture):
                assert torch.distributed.reduce_scatter is distributed_c10d.reduce_scatter
                out = torch.zeros(128, 1024)
                inp = [torch.zeros(100, 1024), torch.zeros(156, 1024)]
                assert torch.distributed.reduce_scatter(out, inp, op=torch.distributed.ReduceOp.SUM, group=tp_group) == "ok"
    finally:
        DummyCmd._current = None
        assert torch.distributed.reduce_scatter is original_rs
        assert distributed_c10d.reduce_scatter is original_c10d_rs
    assert len(recorded) == 1
    op_name, duration, attrs = recorded[0]
    assert op_name == "reduce_scatter"
    assert duration == 0.0
    assert attrs["comm_func"] == "reducescatter"
    assert attrs["group"] == "tp"
    assert attrs["group_ranks"] == [0, 1]
    assert attrs["input__shape"] == [256, 1024]
    assert attrs["input_split_sizes"] == [100, 156]



def test_further_qwen_case_needs_one_registry_entry_not_caller_changes(modules, monkeypatch, capsys, tmp_path):
    specification = replace(modules.cases.get_case("expert_replicas"), name="additional_qwen",
        native_stem="additional_native", operand_stem="additional_operand", residual_policies={"native": None, "fake": None})
    monkeypatch.setitem(modules.cases.CASES, specification.name, specification)
    business = native_fixture(modules, specification.name, tmp_path, monkeypatch)
    rows = modules.timing.rank_commands(modules.timing.CLOUD / "additional", 7, specification.name)
    assert len(rows) == 12 and rows[0]["mode"] == "on" and rows[0]["case"] == specification.name
    assert len(modules.native.native_commands(specification.name, business, modules.timing.CLOUD / "additional")) == 6
    assert modules.q6.compare_compute(capture_reference(), capture_reference(), case=specification.name)["passed"]
    monkeypatch.setattr(sys, "argv", ["target_qwen_fake_work.py", "--help"])
    fake = importlib.import_module("target_qwen_fake_work")
    with pytest.raises(SystemExit) as result:
        fake.main()
    assert result.value.code == 0 and specification.name in capsys.readouterr().out


@pytest.mark.parametrize("case", QWEN)
def test_qwen_simulator_command_uses_registry_and_exact_profile_admission(modules, monkeypatch, tmp_path, case):
    traces = {rank: [f"rank:{rank}:get_batch(batch_id=40,mg_state=steady,duration=0.1)"] for rank in range(8)}
    specification = modules.cases.get_case(case)
    def runner(command, **kwargs):
        assert command[-1] == "--require-measured-collectives"
        for option, expected in (("--world-size", 8), ("--local-size", 8), ("--pp-size", 2),
                                 ("--tp-size", specification.tp), ("--exp-size", 2), ("--microbatches", 8)):
            assert command[command.index(option) + 1] == str(expected)
        assert kwargs["env"]["SIMULATOR_HARDWARE_TYPE"] == "H800_SXM" and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        Path(command[command.index("--report") + 1]).write_text(json.dumps({"execution_completed": True,
            "backend": "analytical", "distributed_step_ms": 1}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(modules.analysis.subprocess, "run", runner)
    result = modules.analysis.simulate_sample("event_on", 1, 5, traces, 1, tmp_path, case=case)
    assert result["predicted_ms"] == 1 and result["repetition"] == 1 and result["ordinal"] == 5


def test_native_timing_wrapper_enforces_deterministic_backward_and_rejects_audit(modules, monkeypatch, tmp_path):
    import types
    import torch

    wrapper = importlib.import_module("capture_target_native_timing")
    output_dir = tmp_path / "native_out"
    output_dir.mkdir()
    target_dir = tmp_path / "target"
    target_dir.mkdir()

    fake_schedules = types.ModuleType("megatron.core.pipeline_parallel.schedules")
    fake_training = types.ModuleType("megatron.training.training")
    observed_backward_modes = []
    observed_outside_modes = []

    def backward_step():
        observed_backward_modes.append(torch.are_deterministic_algorithms_enabled())

    def train_step():
        fake_schedules.backward_step()
        fake_schedules.backward_step()

    fake_schedules.backward_step = backward_step
    fake_training.train_step = train_step

    fake_capture = types.ModuleType("capture_target_native")
    fake_capture.__file__ = str(tmp_path / "capture_target_native.py")

    def fake_capture_main():
        assert "--audit-work" not in sys.argv
        assert "--deterministic-backward" not in sys.argv
        for _ in range(2):
            observed_outside_modes.append(torch.are_deterministic_algorithms_enabled())
            fake_training.train_step()
        observed_outside_modes.append(torch.are_deterministic_algorithms_enabled())
        (output_dir / "rank0.json").write_text(json.dumps({"rank": 0, "execution_completed": True}))
        return 0

    fake_capture.main = fake_capture_main

    for name, mod in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.core", types.ModuleType("megatron.core")),
        ("megatron.core.pipeline_parallel", types.ModuleType("megatron.core.pipeline_parallel")),
        ("megatron.core.pipeline_parallel.schedules", fake_schedules),
        ("megatron.training", types.ModuleType("megatron.training")),
        ("megatron.training.training", fake_training),
        ("capture_target_native", fake_capture),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("RANK", "0")
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        code = wrapper.run_capture([
            "--target-source", str(target_dir),
            "--output-directory", str(output_dir),
            "--deterministic-backward",
            "--timing-mode", "off",
            "--transformer-impl", "local",
        ])
    finally:
        torch.use_deterministic_algorithms(previous)
    assert code == 0
    assert observed_backward_modes == [True, True, True, True]
    assert observed_outside_modes == [False, False, False]
    saved = json.loads((output_dir / "rank0.json").read_text())
    assert saved["timing_deterministic_backward"] is True
    assert saved["deterministic_graph_scope"] == "train_step"
    assert saved["backward_deterministic_steps"] == 2
    assert (output_dir / "rank0.json").stat().st_mode & 0o777 == 0o644
    with pytest.raises(SystemExit) as failure:
        wrapper.run_capture([
            "--target-source", str(target_dir),
            "--output-directory", str(output_dir),
            "--audit-work",
        ])
    assert failure.value.code == 2


def test_replay_qwen_timed_steps_preloads_uses_non_nested_ranges_and_refuses_mismatch(modules, monkeypatch, tmp_path):
    from contextlib import contextmanager
    import types
    import torch

    reductions_mod = importlib.import_module("dense_reduction_replay")
    dense_replay_mod = importlib.import_module("target_dense_replay")
    qwen_replay_mod = importlib.import_module("target_qwen_parallel_replay")
    audit_mod = importlib.import_module("audit_old_dense_work")

    native_dir = tmp_path / "native"
    reductions_dir = native_dir / "samples/audit/reductions"

    # Build step 0 operands for ranks 0..3:
    # 0) 2-rank SUM on tensor([1.0, 2.0, 3.0, 4.0]) and peer tensor([10.0, 20.0, 30.0, 40.0])
    # 1) 4-rank scalar FP32 SUM requiring a qualified scalar_schedule
    rank_inputs = {
        0: (torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1.0])),
        1: (torch.tensor([10.0, 20.0, 30.0, 40.0]), torch.tensor([2.0])),
        2: (None, torch.tensor([4.0])),
        3: (None, torch.tensor([8.0])),
    }
    expected_vec = rank_inputs[0][0] + rank_inputs[1][0]
    expected_scalar = ((rank_inputs[0][1] + rank_inputs[1][1]) + rank_inputs[2][1]) + rank_inputs[3][1]
    for rank in range(4):
        cap = reductions_mod.DenseReductionCapture(reductions_dir, rank, 0)
        if rank in (0, 1):
            vec = rank_inputs[rank][0].clone()
            cap.all_reduce(vec, "SUM", [0, 1], lambda v=vec: v.copy_(expected_vec))
        scalar = rank_inputs[rank][1].clone()
        cap.all_reduce(scalar, "SUM", [0, 1, 2, 3], lambda s=scalar: s.copy_(expected_scalar))
        cap.finish()

    scalar_schedule = {
        "passed": True,
        "execution_completed": True,
        "native_input_directory": str(reductions_dir),
        "groups": [{"members": [0, 1, 2, 3], "shape": [1], "steps": [0], "tree": "(((0+1)+2)+3)"}],
    }
    qualification = {"scalar_schedule": scalar_schedule}
    audit = {"logical_rank": 0, "steps": [{"ordinal": 0}], "initial_state": {"path": str(tmp_path / "init.pt")}}

    observed_restore = []
    monkeypatch.setattr(
        dense_replay_replay := dense_replay_mod,
        "restore_initial_state",
        lambda model, opt, sched, path, ref: observed_restore.append(("init", path, ref["logical_rank"])) or "rng-token",
    )
    monkeypatch.setattr(dense_replay_mod, "restore_rng_state", lambda rng: observed_restore.append(("rng", rng)))
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "fake")
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(group))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(
        audit_mod,
        "deterministic_backward",
        lambda enabled: __import__("contextlib").nullcontext(),
    )

    fake_training = types.ModuleType("megatron.training.training")

    def native_train_step(model, optimizer, opt_param_scheduler, corrupt_first=False):
        vec = rank_inputs[0][0].clone()
        if corrupt_first:
            vec[0] += 99.0
        torch.distributed.all_reduce(vec, group=[0, 1])
        scalar = rank_inputs[0][1].clone()
        torch.distributed.all_reduce(scalar, group=[0, 1, 2, 3])
        return vec, scalar

    fake_training.train_step = native_train_step
    for name, mod in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.training", types.ModuleType("megatron.training")),
        ("megatron.training.training", fake_training),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    range_events = []
    depth = 0

    @contextmanager
    def replay_range():
        nonlocal depth
        depth += 1
        assert depth == 1, "Nested replay_range double-subtracts CMD intervals"
        range_events.append("enter")
        try:
            yield
        finally:
            range_events.append("exit")
            depth -= 1

    with qwen_replay_mod.replay_qwen_timed_steps(native_dir, audit, replay_range, qualification, case="expert_replicas") as reductions:
        vec_out, scalar_out = fake_training.train_step("m", "o", "s")
        assert torch.equal(vec_out, expected_vec)
        assert torch.equal(scalar_out, expected_scalar)

    assert observed_restore == [("init", str(tmp_path / "init.pt"), 0), ("rng", "rng-token")]
    assert range_events == ["enter", "exit"] * 4
    assert len(reductions) == 1 and len(reductions[0]["collectives"]) == 2
    assert all(row["local_input_exact"] and row["output_exact"] for row in reductions[0]["collectives"])

    range_events.clear()
    with pytest.raises(ValueError, match="Fake local collective input differs from native"):
        with qwen_replay_mod.replay_qwen_timed_steps(native_dir, audit, replay_range, qualification, case="expert_replicas"):
            fake_training.train_step("m", "o", "s", corrupt_first=True)


def test_qwen_fake_work_capture_outer_to_timed_replay_excludes_preload_and_verify(modules, monkeypatch, tmp_path):
    from contextlib import ExitStack, contextmanager, nullcontext
    from functools import wraps
    import types
    import torch
    from torch.distributed import distributed_c10d

    fake_work = importlib.import_module("target_qwen_fake_work")
    dense_replay_mod = importlib.import_module("target_dense_replay")
    qwen_replay_mod = importlib.import_module("target_qwen_parallel_replay")
    capture_qwen_mod = importlib.import_module("capture_target_qwen_parallel_inputs")
    parallel_mod = importlib.import_module("parallel_collective_replay")
    reductions_mod = importlib.import_module("dense_reduction_replay")
    audit_mod = importlib.import_module("audit_old_dense_work")

    native_dir = tmp_path / "native"
    red_dir = native_dir / "samples/audit/reductions"
    par_dir = native_dir / "parallel"

    # Populate 1 collective for _TimedReductionReplay (world=[0, 1]) and 1 parallel collective (tp=[0, 1]).
    for rank in range(2):
        cap = reductions_mod.DenseReductionCapture(red_dir, rank, 0)
        t = torch.tensor([float(rank + 1), float(rank + 2)])
        cap.all_reduce(t, "SUM", [0, 1], lambda tensor=t: tensor.copy_(torch.tensor([3.0, 5.0])))
        cap.finish()

        p_dir = par_dir / f"rank{rank}/step0"
        p_dir.mkdir(parents=True, exist_ok=True)
        pt_path = p_dir / "collective0.pt"
        pt_path.write_text("stub")
        meta = {
            "rank": rank, "step": 0, "ordinal": 0, "group_ordinal": 0, "members": [0, 1],
            "kind": "all_gather", "op": "SUM",
            "input_identity": audit_mod.tensor_identity(torch.tensor([float(rank + 1)])),
            "output_identity": audit_mod.tensor_identity(torch.tensor([1.0, 2.0])),
            "bytes": pt_path.stat().st_size, "mtime_ns": pt_path.stat().st_mtime_ns,
        }
        (p_dir / "collectives.json").write_text(json.dumps({"completed": True, "records": [meta]}))

    readiness = tmp_path / "parallel_ready.json"
    readiness.write_text(json.dumps({"passed": True, "completed": True}))

    class StubParallelVerifier:
        def __init__(self, directory, rank, step, ready):
            self.directory = Path(directory)
            self.rank = rank
            self.step = step
            self.indexes = {
                r: {((0, 1), 0): json.loads((self.directory / f"rank{r}/step{step}/collectives.json").read_text())["records"][0]}
                for r in range(2)
            }

    monkeypatch.setattr(qwen_replay_mod, "ParallelCollectiveReplay", StubParallelVerifier)
    monkeypatch.setattr(qwen_replay_mod, "assemble_collective", lambda record, inputs, peers: torch.tensor([1.0, 2.0]))
    orig_torch_load = torch.load

    def selective_load(path, **kwargs):
        if "parallel" in str(path):
            rank_num = int(Path(path).parts[-3][4:])
            return {
                "rank": rank_num, "step": 0, "ordinal": 0, "group_ordinal": 0,
                "members": [0, 1], "kind": "all_gather", "op": "SUM",
                "input": torch.tensor([float(rank_num + 1)]),
            }
        return orig_torch_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", selective_load)
    tp_group = [0, 1]
    world_group = [0, 1]
    monkeypatch.setattr(dense_replay_mod, "restore_initial_state", lambda *a: "rng")
    monkeypatch.setattr(dense_replay_mod, "restore_rng_state", lambda rng: None)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "fake")
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(group))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(distributed_c10d, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_replay_mod, "deterministic_backward", lambda enabled: nullcontext())
    monkeypatch.setattr(qwen_replay_mod, "target_parallel_groups", lambda: (tp_group,))
    monkeypatch.setattr(qwen_replay_mod, "patch_target_tp_collective_aliases", lambda d: nullcontext())
    monkeypatch.setattr(fake_work, "capture_qwen_reduce_scatter", lambda c: nullcontext())

    events = []
    capture_active = False

    fake_training = types.ModuleType("megatron.training.training")

    def native_train_step(model, optimizer, opt_param_scheduler):
        assert capture_active is True
        events.append("train_step_body")
        t_red = torch.tensor([1.0, 2.0])
        torch.distributed.all_reduce(t_red, group=world_group)
        out_ag = torch.empty(2)
        torch.distributed.all_gather_into_tensor(out_ag, torch.tensor([1.0]), group=tp_group)
        return t_red, out_ag

    fake_training.train_step = native_train_step
    fake_megatron_training = types.ModuleType("megatron.training")
    fake_megatron_training.get_args = lambda: SimpleNamespace(rank=0)
    fake_megatron_training.training = fake_training
    for name, mod in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.training", fake_megatron_training),
        ("megatron.training.training", fake_training),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    orig_step_init = qwen_replay_mod._TimedStepReplay.__init__
    orig_step_finish = qwen_replay_mod._TimedStepReplay.finish
    orig_red_init = qwen_replay_mod._TimedReductionReplay.__init__
    orig_red_finish = qwen_replay_mod._TimedReductionReplay.finish

    def spy(name, fn):
        def wrapped(*a, **kw):
            events.append((name, capture_active))
            return fn(*a, **kw)
        return wrapped

    monkeypatch.setattr(qwen_replay_mod._TimedStepReplay, "__init__", spy("parallel_preload", orig_step_init))
    monkeypatch.setattr(qwen_replay_mod._TimedStepReplay, "finish", spy("parallel_verify", orig_step_finish))
    monkeypatch.setattr(qwen_replay_mod._TimedReductionReplay, "__init__", spy("reduction_preload", orig_red_init))
    monkeypatch.setattr(qwen_replay_mod._TimedReductionReplay, "finish", spy("reduction_verify", orig_red_finish))

    @contextmanager
    def fake_capture_installed():
        orig = fake_training.train_step

        @wraps(orig)
        def wrapped_step(*a, **kw):
            nonlocal capture_active
            orig_ar = torch.distributed.all_reduce
            orig_ag = torch.distributed.all_gather_into_tensor

            def cap_ar(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
                events.append(("capture_all_reduce", capture_active))
                return orig_ar(tensor, op=op, group=group, async_op=async_op)

            def cap_ag(out, inp, group=None, async_op=False):
                events.append(("capture_all_gather", capture_active))
                return orig_ag(out, inp, group=group, async_op=async_op)

            capture_active = True
            events.append(("capture_step_enter", capture_active))
            try:
                with __import__("unittest.mock").mock.patch.object(torch.distributed, "all_reduce", cap_ar), \
                        __import__("unittest.mock").mock.patch.object(torch.distributed, "all_gather_into_tensor", cap_ag):
                    return orig(*a, **kw)
            finally:
                events.append(("capture_step_exit", capture_active))
                capture_active = False

        with __import__("unittest.mock").mock.patch.object(fake_training, "train_step", wrapped_step):
            yield

    audit = {"logical_rank": 0, "steps": [{"ordinal": 0}], "initial_state": {"path": str(tmp_path / "init.pt")}}
    with fake_capture_installed(), \
            qwen_replay_mod.replay_target_parallel_inputs(par_dir, readiness, False, lambda: nullcontext()) as par_res, \
            qwen_replay_mod.replay_qwen_timed_steps(native_dir, audit, lambda: nullcontext(), None, case="expert_replicas") as red_res:
        t_red, out_ag = fake_training.train_step("m", "o", "s")
        assert torch.equal(t_red, torch.tensor([3.0, 5.0]))
        assert torch.equal(out_ag, torch.tensor([1.0, 2.0]))

    assert len(par_res) == 1 and len(red_res) == 1
    assert events == [
        ("reduction_preload", False),
        ("parallel_preload", False),
        ("capture_step_enter", True),
        "train_step_body",
        ("capture_all_reduce", True),
        ("capture_all_gather", True),
        ("capture_step_exit", True),
        ("parallel_verify", False),
        ("reduction_verify", False),
    ]
    source_text = Path(fake_work.__file__).read_text()
    assert source_text.index("capture.installed(entry)") < source_text.rindex("replay_target_parallel_inputs(case_directory")
    assert source_text.rindex("replay_target_parallel_inputs(case_directory") < source_text.index("replay_qwen_timed_steps(case_directory")


def test_native_capture_shutdown_releases_target_process_groups(modules, monkeypatch):
    """The overlap operand capture hung in exit-time NCCL abort without this teardown."""
    import torch
    from megatron.core import parallel_state

    capture = importlib.import_module("capture_target_native")
    observed = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: observed.append("synchronize"))
    monkeypatch.setattr(parallel_state, "destroy_model_parallel",
                        lambda: observed.append("destroy_model_parallel"))
    monkeypatch.setattr(torch.distributed, "destroy_process_group",
                        lambda: observed.append("destroy_process_group"))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    capture.shut_down_distributed()
    assert observed == ["synchronize", "destroy_model_parallel", "destroy_process_group"]

    observed.clear()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    capture.shut_down_distributed()
    assert observed == []
    assert "shut_down_distributed()" in Path(capture.__file__).read_text()


def test_dense_te_cp1_uses_only_its_own_inputs_and_full_window(modules, tmp_path):
    case = modules.cases.get_case("dense_te_cp1")
    evidence = case.evidence(tmp_path)
    assert all(case.name in path.name for path in evidence.values())
    for other in modules.cases.CASES.values():
        if other != case:
            assert set(evidence.values()).isdisjoint(other.evidence(tmp_path).values())
            assert {case.native_marker, case.operand_marker, case.marker}.isdisjoint(
                {other.native_marker, other.operand_marker, other.marker})
    frozen = json.loads(case.configuration.read_text())
    provenance = frozen["provenance"]
    assert modules.timing.sha256(case.configuration.parent / provenance["base"]) == provenance["base_sha256"]
    args = modules.cases.training_arguments(case, None)
    assert (case.world, case.tp, case.pp, case.ep, case.cp, case.microbatches) == (2, 1, 2, 1, 1, 4)
    assert args[args.index("--context-parallel-size") + 1] == "1"
    assert int(args[args.index("--seq-length") + 1]) % (2 * 4) == 0
    assert case.residual_policies == {"native": None, "fake": None}
    with pytest.raises(FileNotFoundError) as failure:
        modules.timing.prerequisites([], case, tmp_path)
    assert Path(failure.value.filename) == evidence["native_submission"]
    rows = [row for rank in range(case.world) for row in modules.timing.rank_commands(tmp_path, rank, case)]
    assert len(rows) == len({row["output_directory"] for row in rows}) == 24
    for row in rows:
        command, counts = row["command"], row["expected"]
        assert row["case"] == command[command.index("--case") + 1] == case.name
        assert command[command.index("--native-directory") + 1] == str(case.native_directory())
        assert command[command.index("--qualification-report") + 1] == str(case.evidence()["qualification"])
        timed = row["mode"] in ("on", "on_nvtx")
        assert counts["coarse_records"] == ((160, 200)[row["rank"]] if timed else 0)
        assert counts["pp_records"] == (80 if timed else 0) and counts["pipeline_receives"] == 60
        assert "ddp_grad_comm_records" not in counts


@pytest.mark.parametrize("field,wrong", [("transformer_impl", "local"), ("sequence_parallel", True), ("cp", 2)])
def test_dense_te_cp1_native_admission_checks_resolved_values(modules, field, wrong):
    preparer = importlib.import_module("prepare_target_overlap_cpu")
    probe = importlib.import_module("probe_target_model_constructors")
    case = modules.cases.get_case("dense_te_cp1")
    args = modules.cases.training_arguments(case, None)
    row = {"execution_completed": True, "case": case.name, "rank": 1, "arguments": args,
           "microbatches": 4, "resolved_configuration": probe.expected_control(case)}
    assert preparer.prepared_rank_matches(case, 1, row, args)
    row["resolved_configuration"][field] = wrong
    assert not preparer.prepared_rank_matches(case, 1, row, args)


def test_dense_te_cp1_submit_requires_both_te_stages_and_source_bound_readiness(modules, monkeypatch, tmp_path):
    submit = importlib.import_module("submit_target_overlap_operands")
    probe = importlib.import_module("probe_target_model_constructors")
    case = modules.cases.get_case("dense_te_cp1")
    target = tmp_path / "target"
    monkeypatch.setattr(modules.timing, "TARGET", target)
    qualification = case.evidence(tmp_path)["cpu_qualification"]
    entry = target / "pretrain_gpt.py"
    extension = target / "megatron/core/extensions/transformer_engine.py"
    extension.parent.mkdir(parents=True)
    for path in (qualification, entry, extension):
        path.write_text("fixture")
    paths = (qualification, case.configuration, Path(probe.__file__), entry, extension)
    stages = [{"rank": rank, "pp_rank": rank, "layers": 16, "mask": "causal", "pre_process": rank == 0,
               "post_process": rank == 1, "core_attention": "megatron.core.extensions.transformer_engine.TEDotProductAttention"}
              for rank in (0, 1)]
    readiness = {"passed": True, "execution_completed": True, "case": case.name, "target_source": str(target),
        "target_commit": submit.TARGET_COMMIT, "native_cpu_preparation": {"passed": True, "ranks": 2,
            "report": str(qualification), "report_sha256": modules.timing.sha256(qualification)},
        "capture_fixture": {"passed": True}, "replay": {"passed": True},
        "constructors": {"passed": True, "execution_completed": True, "case": case.name, "stages": stages,
            "resolved_configuration": probe.expected_control(case), "arguments": modules.cases.training_arguments(case, None)},
        "source_sha256": {str(path): modules.timing.sha256(path) for path in paths}}
    submit.validate_control_readiness(case, readiness, qualification)
    original = stages[1]["core_attention"]
    stages[1]["core_attention"] = "megatron.core.transformer.dot_product_attention.DotProductAttention"
    with pytest.raises(ValueError, match="TE constructors"):
        submit.validate_control_readiness(case, readiness, qualification)
    stages[1]["core_attention"] = original
    del readiness["source_sha256"][str(qualification)]
    with pytest.raises(ValueError, match="readiness sources"):
        submit.validate_control_readiness(case, readiness, qualification)


@pytest.mark.parametrize("name", ["dense", "expert_replicas", "tensor_parallel",
                                 "dense_overlap", "expert_replicas_overlap"])
def test_phase_m_allocation_route_does_not_register_an_elapsed_bound(modules, name):
    case = modules.cases.get_case(name)
    assert case.cp == 1
    assert modules.cases.ALLOCATION_EVIDENCE[name] == "operational"
    assert name not in modules.cases.REPLAY_POLICIES["allocation-v1"][1]
    assert name not in modules.cases.REPLAY_POLICIES["schema-2"][1]


def test_operand_pilot_allocation_route_is_limited_to_recording_cases(modules):
    routes = modules.cases.ALLOCATION_EVIDENCE
    assert {name for name, kind in routes.items() if kind == "operand-pilot"} == set(modules.cases.RECORDING_CASES)
    assert all(isinstance(modules.cases.REPLAY_POLICIES["allocation-v1"][1][name],
                          modules.cases.SealedAllocationBounds) for name in modules.cases.RECORDING_CASES)


@pytest.fixture
def dense_native_business(modules):
    path = modules.timing.ORIGINAL / "target_dense_operand_business_1115fk.json"
    return json.loads(path.read_text())


def test_dense_training_arguments_preserve_actual_native_business_command(modules, dense_native_business):
    original = copy.deepcopy(dense_native_business)
    command = original["command"]
    expected = command[command.index("--num-layers"):]
    arguments = modules.cases.training_arguments("dense", dense_native_business)
    assert arguments == expected
    assert "--expert-model-parallel-size" not in arguments
    assert arguments[arguments.index("--transformer-impl") + 1] == "local"
    assert arguments[arguments.index("--train-iters") + 1] == "15"
    assert dense_native_business == original


@pytest.mark.parametrize("fault", ["missing_rank", "duplicate_rank", "short_steps", "reordered_steps", "rank_step_total",
                                 "--tensor-model-parallel-size", "--pipeline-model-parallel-size",
                                 "--expert-model-parallel-size", "--global-batch-size", "--train-iters"])
def test_dense_training_arguments_refuse_changed_native_topology_or_window(modules, dense_native_business, fault):
    business = dense_native_business
    if fault == "missing_rank":
        business["ranks"].pop()
    elif fault == "duplicate_rank":
        business["ranks"][-1]["rank"] = 0
    elif fault == "short_steps":
        business["ranks"][0]["steps"].pop()
    elif fault == "reordered_steps":
        business["ranks"][0]["steps"].reverse()
    elif fault == "rank_step_total":
        business["total_rank_steps"] -= 1
    elif fault == "--expert-model-parallel-size":
        business["command"].extend([fault, "2"])
    else:
        business["command"][business["command"].index(fault) + 1] = "99"
    with pytest.raises(ValueError, match="Accepted native (rank/window differs from|arguments disagree with) registry"):
        modules.cases.training_arguments("dense", business)


def test_dense_operand_evidence_names_bind_fresh_receipts_without_copying(modules, tmp_path):
    case = modules.cases.get_case("dense")
    marker, qualification = "20261207flags1", "20261208host1"
    expected = {
        "native_submission": f"target_dense_operand_submission_{marker}.json",
        "native_business": f"target_dense_operand_business_{marker}.json",
        "native_verified": f"target_dense_operand_{marker}_verified.json",
        "cpu_qualification": f"target_dense_operand_cpu_{marker}.json",
        "qualification_submission": f"target_dense_operand_qualification_submission_{qualification}.json",
        "qualification": f"target_dense_operand_qualification_{qualification}.json",
        "readiness": "target_dense_timing_cpu_20261208host1.json",
    }
    files = {key: modules.timing.TASK / name for key, name in expected.items()}
    local_files = {key: tmp_path / name for key, name in expected.items()}
    assert case.configuration is None
    assert (case.native_marker, case.operand_marker) == (marker, qualification)
    assert case.native_directory() == modules.cases.CLOUD / f"target_dense_operands_{marker}"
    assert case.qualification_directory() == modules.cases.CLOUD / f"target_dense_qualification_{qualification}"
    assert case.evidence() == files
    assert case.evidence(tmp_path) == local_files
    assert modules.timing.operand_evidence("dense") == files
    assert modules.timing.operand_evidence("dense", tmp_path) == local_files
