"""Mocked-platform CPU owner, source freeze, prerequisite and release checks."""

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    module = importlib.import_module("submit_target_dense_q6_analysis")
    monkeypatch.setattr(module, "source_files", lambda *args, **kwargs: [directory / "target_dense_q6.py"])
    return module


def setup_task(launcher, directory):
    receipt = {"name": "native", "terminal": {"phase": "Succeeded"}, "freeze_released": True,
               "owner_exit_code": 0, "source_hashes_unchanged": True}
    receipt.update(image=launcher.IMAGE, source_sha256={str(launcher.ROOT / "megatron/profiler" / name):
                   launcher.sha256(launcher.ROOT / "megatron/profiler" / name)
                   for name in ("core020_capture.py", "cmd.py")})
    for suffix in ("submission", "plan", "business", "verified"):
        (directory / f"target_dense_native_timing_{suffix}_{launcher.get_case().native_timing_marker}.json").write_text(json.dumps(receipt))
    for rank in range(4):
        (directory / f"target_dense_timing_submission_20261119formal_rank{rank}.json").write_text(json.dumps({**receipt, "name": f"rank{rank}", "rank": rank}))
    matrix = directory / "matrix.json"
    matrix.write_text(json.dumps({"marker": "20261119formal", "protocol": {"warmup_steps": 5, "measured_steps": 10,
        "repetitions": 3, "compute_error_limit": 0.05, "simulated_step_error_limit": 0.10, "trimming": False, "scaling": False}}))
    return matrix


class Resources:
    def __init__(self, **values):
        self.__dict__.update(values)


class Job:
    def __init__(self, name, charged, cfg, exp_id):
        self.cfg = cfg
        self.job = self

    def add(self, command, **kwargs):
        self.command = command

    def to_k8s_template(self, namespace):
        return {"spec": {"taskSpecs": {"default": {"replicas": self.cfg.replica,
            "positiveTags": self.cfg.positive_tags,
            "template": {"spec": {"containers": [{"image": self.cfg.image,
                "resources": {"requests": {"cpu": self.cfg.cpu, "nvidia.com/gpu": self.cfg.gpu},
                              "limits": {"cpu": self.cfg.cpu, "nvidia.com/gpu": self.cfg.gpu}},
                "mounts": self.cfg.mounts}]}}}}}}


class Workers:
    def wait(self):
        return None


def terminal_platform(receipt, phase="Succeeded", code=0):
    config = Resources(cpu=4, gpu=0, mem_gb=64, replica=1, image=receipt["image"], positive_tags=[], mounts=receipt["mounts"])
    spec = Job("cpu", "codesign", config, "cpu").to_k8s_template("shai-core")["spec"]
    spec["nfs"] = receipt["expected_nfs"]
    job = {"metadata": {"uid": "cpu-id", "labels": {"kubebrain.brainpp.cn/creator": "i-fengyicheng"}},
           "status": {"phase": phase}, "spec": spec}
    replicas = [{"status": {"containerStatuses": [{"restartCount": 0, "state": {"terminated": {"exitCode": code}}}]}}]
    return job, replicas


def test_cpu_dry_run_serializes_resources_mounts_and_hashes_without_queries(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    plan = launcher.prepare_plan("native", "dry", matrix, tmp_path)
    forbidden = lambda *args, **kwargs: pytest.fail("dry-run must not query or submit")
    result = launcher.execute(plan, True, Resources, Job, forbidden, Workers, forbidden)
    assert result["dry_run"] and not result["job_created"]
    task = result["serialized_task"]
    assert task["replicas"] == 1 and task["positiveTags"] == []
    assert task["template"]["spec"]["containers"][0]["resources"]["requests"] == {"cpu": 4, "nvidia.com/gpu": 0}
    assert (plan["gpu"], plan["cpu"], plan["mem_gb"]) == (0, 4, 64)
    assert plan["image"] == launcher.IMAGE
    assert plan["mounts"] == launcher.MOUNTS
    assert plan["source_sha256"] and not Path(plan["plan_path"]).exists()
    assert "--plan-sha256" in result["command"][2]
    assert "H800_SXM" in result["command"][2] and "CUDA_VISIBLE_DEVICES=" in result["command"][2]
    assert plan["output_directory"].startswith(str(launcher.CLOUD_BASE) + "/target_dense_q6_")


def test_review_foreign_matrix_under_expected_receipt_names_refuses(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    for path in tmp_path.glob("*timing_submission*rank*.json"):
        receipt = json.loads(path.read_text())
        path.write_text(json.dumps(dict(receipt, matrix_sha256="f" * 64)))
    with pytest.raises(ValueError, match="released-unit matrix"):
        launcher.require_prerequisites("formal", tmp_path, "20261119formal", matrix=matrix,
                                       matrix_sha256=launcher.sha256(matrix))


def test_image_and_q6_changes_refuse(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    receipt_path = tmp_path / f"target_dense_native_timing_submission_{launcher.get_case().native_timing_marker}.json"
    receipt_path.write_text(json.dumps({**json.loads(receipt_path.read_text()), "image": "unapproved"}))
    with pytest.raises(ValueError, match="company digest"):
        launcher.prepare_plan("native", "image", matrix, tmp_path)
    data = json.loads(matrix.read_text())
    data["protocol"]["compute_error_limit"] = 0.06
    matrix.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Q6 protocol"):
        launcher.prepare_plan("native", "limits", matrix, tmp_path)


def test_mutated_source_is_rejected(launcher, tmp_path):
    path = tmp_path / "source.py"
    path.write_text("original")
    wanted = launcher.sha256(path)
    path.write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        launcher.verify_sources({str(path): wanted})


def test_new_plan_is_world_readable_even_with_private_umask(launcher, tmp_path):
    previous = os.umask(0o077)
    try:
        launcher.write_json(tmp_path / "new_plan.json", {"new": True})
    finally:
        os.umask(previous)
    assert (tmp_path / "new_plan.json").stat().st_mode & 0o777 == 0o644


def test_serialized_gpu_default_is_refused_before_submission(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    plan = launcher.prepare_plan("native", "bad_serializer", matrix, tmp_path)

    class WrongJob(Job):
        def to_k8s_template(self, namespace):
            result = super().to_k8s_template(namespace)
            result["spec"]["taskSpecs"]["default"]["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] = 1
            return result

    with pytest.raises(ValueError, match="zero-GPU"):
        launcher.execute(plan, True, Resources, WrongJob, None, Workers, None)


def test_existing_analysis_marker_never_overwrites_evidence(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    (tmp_path / "target_dense_q6_submission_existing.json").write_text("retained evidence")
    with pytest.raises(ValueError, match="already has local evidence"):
        launcher.prepare_plan("native", "existing", matrix, tmp_path)
    assert (tmp_path / "target_dense_q6_submission_existing.json").read_text() == "retained evidence"


def test_nonpersonal_backend_is_rejected(launcher, tmp_path, monkeypatch):
    matrix = setup_task(launcher, tmp_path)
    plan = launcher.prepare_plan("native", "backend", matrix, tmp_path)
    monkeypatch.setenv("STEPMIND_BACKEND", "local")
    with pytest.raises(ValueError, match="personal StepMind"):
        launcher.execute(plan, True, Resources, Job, None, Workers, None)


def test_mocked_submission_blocks_then_checks_release(launcher, tmp_path):
    matrix = setup_task(launcher, tmp_path)
    plan = launcher.prepare_plan("native", "submit", matrix, tmp_path)
    calls = []
    original_wait = Workers.wait

    def spawn(config, **kwargs):
        calls.append("spawn")
        assert config.gpu == 0 and kwargs["code_mount_point"] == "/data/ycfeng"
        assert kwargs["charged_group"] == "codesign" and kwargs["use_image"] is True
        worker = Workers()
        worker.rjob = SimpleNamespace(meta=SimpleNamespace(name="cpu-job"))
        worker.wait()
        calls.append("terminal")
        Path(plan["local_report"]).write_text(json.dumps({"execution_completed": True, "source_hashes_unchanged": True}))

    def reader(client, name):
        calls.append("release-query")
        assert calls[-2] == "terminal"
        receipt = json.loads(Path(plan["receipt_path"]).read_text())
        return terminal_platform(receipt)

    result = launcher.execute(plan, False, Resources, Job, spawn, Workers, lambda: "client", reader)
    assert result["freeze_released"] and calls == ["spawn", "terminal", "release-query"]
    assert Workers.wait is original_wait
    receipt = json.loads(Path(plan["receipt_path"]).read_text())
    assert receipt["terminal"]["container_exit_codes"] == [0]
    assert receipt["expected_nfs"].endswith(":/data/ycfeng:/data/ycfeng")
    assert receipt["plan_sha256"] == launcher.sha256(plan["plan_path"])


@pytest.mark.parametrize("fault", ["running", "restart", "creator", "gpu", "mount", "exit"])
def test_release_refuses_false_terminal_resource_or_identity_evidence(launcher, tmp_path, fault):
    matrix = setup_task(launcher, tmp_path)
    plan = launcher.prepare_plan("native", "release", matrix, tmp_path)
    launcher.write_json(plan["plan_path"], plan)
    receipt = {**plan, "name": "cpu", "expected_nfs": "local:/data/ycfeng:/data/ycfeng", "plan_sha256": launcher.sha256(plan["plan_path"])}
    job, replicas = terminal_platform(receipt)
    if fault == "running":
        job["status"]["phase"] = "Running"
    elif fault == "restart":
        replicas[0]["status"]["containerStatuses"][0]["restartCount"] = 1
    elif fault == "creator":
        job["metadata"]["labels"]["kubebrain.brainpp.cn/creator"] = "someone_else"
    elif fault == "gpu":
        job["spec"]["taskSpecs"]["default"]["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] = 1
    elif fault == "mount":
        job["spec"].pop("nfs")
    else:
        replicas[0]["status"]["containerStatuses"][0]["state"]["terminated"]["exitCode"] = 1
    with pytest.raises(ValueError):
        launcher.release_check(None, receipt, 0, lambda *args: (job, replicas))


def test_relative_fake_policy_resolves_to_absolute_source_keys(monkeypatch, tmp_path):
    directory = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.reload(importlib.import_module("submit_target_dense_q6_analysis"))
    tmp_path.chmod(0o755)
    matrix = setup_task(module, tmp_path)
    source = tmp_path / "megatron/profiler/core020_capture.py"
    source.parent.mkdir(parents=True)
    source.write_text("bound")
    relative_runner = Path("tests/integration/megatron_fidelity/target_dense_fake_work.py")
    runner = tmp_path / relative_runner
    runner.parent.mkdir(parents=True)
    runner.write_text("runner")
    pins = {str(path): module.sha256(path) for path in (source, runner)}
    other = tmp_path / "worker"
    worker_pins = {str(other / Path(path).relative_to(tmp_path)): digest for path, digest in pins.items()}
    capture = json.loads(matrix.read_bytes()) | {"commands": [{"mode": "nvtx", "command":
        ["python", "-u", str(other / relative_runner), "--target-source", str(module.timing.TARGET)]}],
        "source_sha256": pins | worker_pins}
    matrix.write_text(json.dumps(capture))
    policy = tmp_path / "relative_policy.json"
    policy.write_text(json.dumps({"case": "dense", "capture_kind": "fake", "source_sha256": pins}))
    policy.chmod(0o644)
    monkeypatch.chdir(tmp_path)
    fake_rel = Path("relative_policy.json")
    monkeypatch.setattr(module, "verify_sources", lambda hashes: all(module.sha256(path) == digest for path, digest in hashes.items()))
    files = module.source_files("formal", Path("."), Path("matrix.json"), fake_rel)
    assert all(path.is_absolute() for path in files)
    assert policy.resolve() in files and source.resolve() in files
    # The old checkout still matches every policy digest; only the worker's source differs.
    capture["source_sha256"][str(other / source.relative_to(tmp_path))] = "0" * 64
    matrix.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="fake residual source differs from the executed capture"):
        module.source_files("predict", Path("."), Path("matrix.json"), fake_rel)
    monkeypatch.setattr(module, "verify_sources", lambda hashes: None)
    monkeypatch.setattr(module, "require_prerequisites", lambda *args, **kwargs: [])
    # Verify prepare_plan preserves absolute paths in source_sha256 even when given relative Paths.
    plan = module.prepare_plan("native", "rel", Path("matrix.json"), Path("."), fake_rel)
    assert all(Path(key).is_absolute() for key in plan["source_sha256"])
    assert str(policy.resolve()) in plan["source_sha256"]


def test_prediction_prerequisites_use_prediction_release_scope(launcher, monkeypatch, tmp_path):
    calls = []
    case = launcher.get_case('dense')

    class Release:
        def __init__(self, path, expected):
            self.case = case
            self.marker = 'matrix'

        def resolve(self, kind, native_marker):
            calls.append(kind)
            return {'chain': {str(tmp_path / 'replay.json'): 'a' * 64}}

    monkeypatch.setattr(launcher, 'MatrixRelease', Release)
    result = launcher.require_prerequisites(
        'predict', tmp_path, 'matrix', case='dense', matrix=tmp_path / 'matrix.json',
        matrix_sha256='m' * 64)
    assert calls == ['predict']
    assert result == [tmp_path / 'replay.json']


def test_prediction_source_files_exclude_native_acceptance_readers(launcher, tmp_path):
    matrix = tmp_path / 'matrix.json'
    matrix.write_text('{}')
    importlib.reload(launcher)
    files = launcher.source_files(
        'predict', tmp_path, matrix, case='dense_te_cp1_s4096_pp4_det')
    names = {path.name for path in files}
    assert not any(name.startswith('target_dense_te_cp1_s4096_pp4_det_native_timing_')
                   for name in names)
    assert 'target_timing_release.py' in names


def test_formal_plan_extends_prediction_closure_with_native_sources(launcher, monkeypatch, tmp_path):
    case_name = 'dense_te_cp1_s4096_pp4_det'
    case = launcher.get_case(case_name)
    matrix = tmp_path / 'matrix.json'
    matrix.write_text(json.dumps({
        'case': case_name, 'marker': 'matrix',
        'protocol': {'warmup_steps': 5, 'measured_steps': 10, 'repetitions': 3,
                     'compute_error_limit': 0.05, 'simulated_step_error_limit': 0.10,
                     'trimming': False, 'scaling': False},
    }))
    (tmp_path / f'{case.prefix}_native_timing_submission_{case.native_timing_marker}.json').write_text(
        json.dumps({'image': launcher.IMAGE}))
    base = tmp_path / 'replay_source.py'
    native = tmp_path / 'native_acceptance.py'
    base.write_text('replay')
    native.write_text('native')
    replay_path = tmp_path / 'replay.json'
    artifact_path = tmp_path / 'artifact.json'
    prediction_manifest = tmp_path / 'prediction_manifest.json'
    prediction_sources = {
        str(base): launcher.sha256(base),
        str(replay_path): 'a' * 64,
        str(artifact_path): 'b' * 64,
    }
    prediction_manifest.write_text(json.dumps({'source_sha256': prediction_sources}))
    cloud = tmp_path / 'cloud'
    monkeypatch.setattr(launcher, 'CLOUD_BASE', cloud)
    monkeypatch.setattr(launcher, 'verify_sources', lambda hashes: None)
    monkeypatch.setattr(launcher, 'source_files',
                        lambda kind, *args, **kwargs: [base] if kind == 'predict' else [base, native])

    class Release:
        def __init__(self, path, expected):
            self.plan = {'case': case_name}

        def resolve(self, kind, native_marker):
            return {'commands': [], 'placements': {},
                    'chain': {str(replay_path): 'a' * 64},
                    'artifacts': {str(artifact_path): 'b' * 64}}

    monkeypatch.setattr(launcher, 'MatrixRelease', Release)
    import analyze_target_dense_q6
    monkeypatch.setattr(analyze_target_dense_q6, 'prediction_manifest', lambda *args, **kwargs: ({}, {}))
    prediction_plan = launcher.prepare_plan(
        'predict', 'pred', matrix, tmp_path, matrix_sha256='m' * 64)
    formal_plan = launcher.prepare_plan(
        'formal', 'formal', matrix, tmp_path, native_marker=case.native_timing_marker,
        matrix_sha256='m' * 64,
        prediction_manifest_path=prediction_manifest,
        prediction_manifest_sha256=launcher.sha256(prediction_manifest))
    assert str(native) not in prediction_plan['source_sha256']
    assert str(native) in formal_plan['source_sha256']
    assert formal_plan['prediction_source_sha256'] == prediction_sources


def test_fresh_dense_native_marker_binds_only_current_reference(launcher, monkeypatch, tmp_path):
    importlib.reload(launcher)
    setup_task(launcher, tmp_path)
    matrix = tmp_path / "matrix.json"
    marker = "fresh_dense"
    receipt = {"image": launcher.IMAGE, "terminal": {"phase": "Succeeded"},
               "freeze_released": True, "owner_exit_code": 0,
               "source_sha256": {str(launcher.ROOT / "megatron/profiler" / name): launcher.sha256(launcher.ROOT / "megatron/profiler" / name)
                                  for name in ("core020_capture.py", "cmd.py")}}
    for suffix in ("submission", "plan", "business", "verified"):
        path = tmp_path / f"target_dense_native_timing_{suffix}_{marker}.json"
        path.write_text(json.dumps(receipt))
        path.chmod(0o644)
    monkeypatch.setattr(launcher, "verify_sources", lambda hashes: None)
    plan = launcher.prepare_plan("native", "fresh_analysis", matrix, tmp_path, native_marker=marker)
    assert plan["native_marker"] == marker
    names = {Path(path).name for path in plan["source_sha256"]}
    assert f"target_dense_native_timing_business_{marker}.json" in names
    assert not any("20261119dw" in name or "20261119dl" in name or "20261118ac" in name for name in names)
    assert plan["prerequisites"] == [str(tmp_path / f"target_dense_native_timing_submission_{marker}.json")]


def test_native_policy_and_bound_sources_are_frozen_and_mutation_refuses(launcher, monkeypatch, tmp_path):
    importlib.reload(launcher)
    matrix = setup_task(launcher, tmp_path)
    relative = Path("megatron/profiler/core020_capture.py")
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    source.write_bytes((launcher.ROOT / relative).read_bytes())
    owner = tmp_path / f"target_dense_native_timing_submission_{launcher.get_case().native_timing_marker}.json"
    receipt = json.loads(owner.read_bytes())
    worker = launcher.ROOT / "tests/integration/megatron_fidelity/capture_target_native_timing.py"
    receipt["commands"] = [{"mode": "nvtx", "command": ["python", "-m", "torch.distributed.run",
        "--nproc-per-node", "4", str(worker), "--target-source", str(launcher.timing.TARGET)]}]
    owner.write_text(json.dumps(receipt))
    policy = tmp_path / "native_policy.json"
    policy.write_text(json.dumps({"case": "dense", "capture_kind": "native",
        "source_sha256": {str(source): launcher.sha256(source)}}))
    # The pytest fixture is private; assert hashes without worker traversal checks.
    def verify(hashes):
        for path, digest in hashes.items():
            if launcher.sha256(path) != digest:
                raise ValueError("Bound analysis source changed: " + path)
    monkeypatch.setattr(launcher, "verify_sources", verify)
    plan = launcher.prepare_plan("native", "policy", matrix, tmp_path, native_policy=policy)
    assert plan["native_residual_policy"] == str(policy)
    assert str(policy) in plan["source_sha256"] and str(source) in plan["source_sha256"]
    source.write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        launcher.prepare_plan("native", "stale_policy", matrix, tmp_path, native_policy=policy)


@pytest.mark.parametrize("mutation", ["core020_capture.py", "cmd.py", "cp_primitives.py"])
def test_native_plan_freezes_current_capture_files_until_execution(launcher, monkeypatch, tmp_path, mutation):
    importlib.reload(launcher)
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(launcher, "ROOT", checkout)
    monkeypatch.setattr(launcher.timing, "ROOT", checkout)
    captures = {}
    for name in ("core020_capture.py", "cmd.py", "cp_primitives.py"):
        current = checkout / "megatron/profiler" / name
        current.parent.mkdir(parents=True, exist_ok=True)
        current.write_text("original " + name)
        captures[name] = current
    matrix = setup_task(launcher, tmp_path)
    receipt_path = tmp_path / f"target_dense_native_timing_submission_{launcher.get_case().native_timing_marker}.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["source_sha256"] = {
        str(tmp_path / "producer/megatron/profiler" / name): launcher.sha256(path)
        for name, path in captures.items()
    }
    receipt_path.write_text(json.dumps(receipt))
    # Populate only the fixture checkout; production source files remain untouched.
    for path in launcher.source_files("native", tmp_path, matrix):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture source")
    verify_sources = launcher.verify_sources
    # Pytest's private parents are irrelevant to this source-integrity regression.
    monkeypatch.setattr(launcher, "verify_sources", lambda hashes: None)
    plan = launcher.prepare_plan("native", "capture_freeze", matrix, tmp_path)
    assert all(str(path) in plan["source_sha256"] for path in captures.values())
    source = captures[mutation]
    source.write_text("changed after plan preparation")
    with pytest.raises(ValueError, match="Bound analysis source changed"):
        verify_sources({str(source): plan["source_sha256"][str(source)]})


def test_direct_native_cli_checks_registered_policy_before_opening_profiles(monkeypatch, tmp_path):
    directory = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"
    monkeypatch.syspath_prepend(str(directory))
    analysis = importlib.import_module("analyze_target_dense_q6")
    case = analysis.get_case("expert_replicas")
    monkeypatch.setattr(analysis, "TASK", tmp_path)
    policy = tmp_path / "policy.json"
    observer = directory.parents[2] / "megatron/profiler/core020_capture.py"
    policy.write_text(json.dumps({"case": case.name, "capture_kind": "native",
                                  "source_sha256": {str(observer): analysis.sha256(observer)}}))
    monkeypatch.setitem(case.residual_policies, "native", policy)
    marker = "capture"
    submission = tmp_path / f"{case.prefix}_native_timing_submission_{marker}.json"
    submission.write_text(json.dumps({"case": case.name, "terminal": {"phase": "Succeeded"},
        "freeze_released": True, "owner_exit_code": 0, "source_sha256": {str(observer): "0" * 64},
        "commands": [{"mode": "nvtx", "command": ["python", "-m", "torch.distributed.run",
            "--nproc-per-node", "8", str(directory / "capture_target_native_timing.py"),
            "--target-source", str(analysis.timing.TARGET)]}]}))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"marker": "matrix"}))
    output = tmp_path / "analysis"
    monkeypatch.setattr(analysis.sys, "argv", ["analyze", "--kind", "native", "--case", case.name,
        "--native-marker", marker, "--matrix", str(matrix), "--output-directory", str(output)])
    with pytest.raises(ValueError, match="native residual source differs from the executed capture"):
        analysis.main()
    assert not output.exists()
