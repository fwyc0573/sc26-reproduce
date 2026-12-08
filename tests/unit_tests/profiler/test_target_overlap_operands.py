"""CPU checks for native overlap layout publication, operands and launch admission."""

from dataclasses import asdict
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    result = SimpleNamespace(**{name: importlib.import_module(module) for name, module in (
        ("cases", "target_timing_cases"), ("timing", "target_dense_timing_matrix"),
        ("submit", "submit_target_overlap_operands"), ("worker", "run_target_overlap_operands"),
        ("qualification_submit", "submit_target_dense_overlap_qualification"),
        ("native", "submit_target_native_timing"), ("reductions", "dense_reduction_replay"))})
    monkeypatch.setattr(result.timing, "verify_readable", lambda paths: None)
    return result


def synthetic_native_recipe(modules, case, tmp_path, monkeypatch):
    """Create a private historical producer and native recipe receipt for CPU admission tests."""
    producer = tmp_path / "historical-producer"
    for source in modules.submit.rank_sources(ROOT, modules.timing.TARGET, case):
        if source.is_relative_to(ROOT):
            destination = producer / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    for source in (case.configuration, INTEGRATION / "prepare_target_overlap_cpu.py",
                   INTEGRATION / "target_timing_cases.py"):
        destination = producer / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())

    target_sources = {str(path): modules.timing.sha256(path)
                      for path in modules.timing.TARGET.rglob("*.py")}
    extensions = list((modules.timing.TARGET / "megatron/core/datasets").glob("helpers_cpp*.so"))
    assert len(extensions) == 1
    target_sources[str(extensions[0])] = modules.timing.sha256(extensions[0])
    receipt = {
        "case": case.name,
        "target_commit": modules.submit.TARGET_COMMIT,
        "target_source": str(modules.timing.TARGET),
        "image": modules.cases.IMAGE,
        "freeze_released": True,
        "owner_exit_code": 0,
        "source_hashes_unchanged": True,
        "terminal": {"phase": "Succeeded"},
        "source_sha256": target_sources,
        "command": ["/bin/bash", "-c", "set -euo pipefail\numask 022\nexport TRITON_LIBCUDA_PATH=/usr/local/cuda/lib64\n"
                    + ("export CUDA_DEVICE_MAX_CONNECTIONS=1\n" if case.cp > 1 else "")
                    + "exec native"],
    }
    receipt_path = tmp_path / "native_recipe_submission.json"
    receipt_path.write_text(json.dumps(receipt))
    monkeypatch.setattr(modules.submit, "RECIPE_RECEIPT", receipt_path)
    monkeypatch.setattr(modules.submit, "worktree_roots", lambda: [producer])
    return producer


def qualification(modules, case, tmp_path, monkeypatch):
    case = modules.cases.get_case(case)
    producer = synthetic_native_recipe(modules, case, tmp_path, monkeypatch)
    config = {"world_size": case.world, "tp": case.tp, "pp": case.pp, "ep": case.ep,
        "global_batch_size": case.global_batch, "overlap_grad_reduce": True, "ddp_bucket_size": case.bucket_size}
    arguments = modules.cases.training_arguments(case, None)
    # An isolated current qualification, with the same inventories as the two CPU writers.
    pinned = json.loads(modules.submit.RECIPE_RECEIPT.read_text())['source_sha256']
    target = {k: v for k, v in pinned.items() if Path(k).is_relative_to(modules.timing.TARGET)}
    sources = {str(path): modules.timing.sha256(path)
               for path in modules.submit.rank_sources(producer, modules.timing.TARGET, case)}
    sources.update({k: v for k, v in target.items() if k.endswith('.so')})
    aggregate = {**target, **sources, **{str(producer / p.relative_to(ROOT)): modules.timing.sha256(producer / p.relative_to(ROOT))
                 for p in (case.configuration, INTEGRATION / 'prepare_target_overlap_cpu.py', INTEGRATION / 'target_timing_cases.py')}}
    if case.overlap_grad_reduce:
        rank_fields = {"overlap_configuration": config}
    else:
        from probe_target_model_constructors import expected_control
        rank_fields = {"case": case.name, "resolved_configuration": expected_control(case)}
    path = tmp_path / "cpu.json"
    path.write_text(json.dumps({"passed": True, "execution_completed": True, "case": case.name,
        "world_size": case.world, "target_commit": modules.submit.TARGET_COMMIT,
        "target_source": str(modules.timing.TARGET), "bucket_size": case.bucket_size,
        "native_deterministic_backward": case.deterministic_backward, "arguments": arguments,
        "prepared_ranks": [{"rank": rank, "execution_completed": True, "arguments": arguments,
            "microbatches": case.microbatches, **rank_fields, "source_sha256": sources}
            for rank in range(case.world)], "source_sha256": aggregate}))
    return path


class Resources(SimpleNamespace):
    def __iter__(self):
        yield "default", self


class Task:
    def to_k8s_template(self):
        return {"template": {"spec": {"affinity": {}}}}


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
            "resources": {key: {"cpu": self.cfg.cpu, "nvidia.com/gpu": self.cfg.gpu}
                          for key in ("requests", "limits")}}]
        return {"spec": {"taskSpecs": {"default": payload}}}


class Workers:
    def wait(self):
        return 0


def reader(client, name, replicas=False):
    return {"status": {"phase": "Running"}}, [{"status": {"nodeName": "active-node"}}] if replicas else []


@pytest.mark.parametrize("name,world", [("dense_overlap", 4), ("expert_replicas_overlap", 8)])
def test_plan_and_mocked_serialization_use_cpu_case_and_shared_accounting(modules, tmp_path, monkeypatch, name, world):
    path = qualification(modules, name, tmp_path, monkeypatch)
    plan = modules.submit.prepare_plan(name, path, tmp_path)
    admission = INTEGRATION / "target_timing_admission.py"
    approval_table = INTEGRATION / "target_timing_resource_approvals.py"
    assert str(admission) in plan["source_sha256"]
    assert str(approval_table) not in plan["source_sha256"]
    assert plan["gpu"] == world and plan["cpu"] == 8 * world and plan["memory_gb"] == 256
    assert len(plan["commands"]) == 1
    assert plan["marker"] == modules.cases.get_case(name).native_marker
    command = plan["commands"][0]["command"]
    assert command[command.index("--nproc-per-node") + 1] == str(world)
    assert command[command.index("--case") + 1] == name
    assert command.count("--overlap-grad-reduce") == 1
    assert command[command.index("--ddp-bucket-size") + 1] == str(modules.cases.get_case(name).bucket_size)
    assert ("--parallel-input-directory" in command) is (world == 8)
    assert ("--deterministic-backward" in command) is (world == 8)
    assert ("export CUBLAS_WORKSPACE_CONFIG=:4096:8\n" in plan["recipe"]) is (world == 8)
    (tmp_path / "live.json").write_text(json.dumps({"name": "active", "gpu": 1}))
    forbidden = lambda *args, **kwargs: pytest.fail("must not submit")
    result = modules.native.execute(plan, True, Resources, Job, Task, Workers, forbidden, None, reader,
        worker_entry="run_target_overlap_operands.py", release=modules.submit.release_operands)
    assert not result["job_created"] and result["gpu_admission"]["requested_gpu"] == world
    assert result["gpu_admission"]["aggregate_task_gpu"] == world + 1
    assert bool(result["gpu_admission"]["blockers"]) is (world == 8)
    payload = result["serialized_task"]
    assert payload["replicas"] == 1 and payload["positiveTags"] == ["H800"]
    assert payload["template"]["spec"]["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == world
    assert "run_target_overlap_operands.py" in result["command"][2]
    assert "export TRITON_LIBCUDA_PATH=" in result["command"][2]
    assert "active-node" in json.dumps(payload["template"]["spec"]["affinity"])
    assert not Path(plan["plan_path"]).exists() and not Path(plan["receipt_path"]).exists()
    if world == 8:
        # The production registry points at released task records; this unit fixture owns no
        # staged budget, so isolate the admission lookup and assert the intended fail-closed path.
        import target_timing_admission as admission
        monkeypatch.setattr(admission, "_registered_budgets", lambda task: [])
        with pytest.raises(ValueError, match="No unique registered staged budget"):
            modules.native.execute(plan, False, Resources, Job, Task, Workers, forbidden, None, reader,
                worker_entry="run_target_overlap_operands.py", release=modules.submit.release_operands)


@pytest.mark.parametrize("change", ["rank", "arguments", "source", "bucket"])
def test_plan_refuses_incomplete_or_changed_admission(modules, tmp_path, monkeypatch, change):
    path = qualification(modules, "dense_overlap", tmp_path, monkeypatch)
    value = json.loads(path.read_text())
    if change == "rank":
        value["prepared_ranks"].pop()
    elif change == "arguments":
        value["arguments"].remove("--overlap-grad-reduce")
    elif change == "source":
        value["source_sha256"][next(iter(value["source_sha256"]))] = "stale"
    else:
        value["prepared_ranks"][0]["overlap_configuration"]["ddp_bucket_size"] = 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="CPU"):
        modules.submit.prepare_plan("dense_overlap", path, tmp_path)


@pytest.mark.parametrize('change', ['empty', 'target file', 'preparation', 'rank empty', 'rank file', 'digest'])
def test_cp_plan_refuses_incomplete_cpu_manifests(modules, tmp_path, change, monkeypatch):
    case = modules.cases.get_case('dense_te_cp2')
    path = qualification(modules, case, tmp_path, monkeypatch)
    receipt = json.loads(path.read_text())
    aggregate = receipt['source_sha256']
    rank = receipt['prepared_ranks'][2]['source_sha256']
    if change == 'empty':
        aggregate.clear()
        for row in receipt['prepared_ranks']:
            row.pop('source_sha256')
    elif change == 'target file':
        del aggregate[str(modules.timing.TARGET / 'megatron/core/extensions/transformer_engine.py')]
    elif change == 'preparation':
        del aggregate[next(k for k in aggregate if k.endswith('/prepare_target_overlap_cpu.py'))]
    elif change == 'rank empty':
        rank.clear()
    elif change == 'rank file':
        del rank[str(modules.timing.TARGET / 'pretrain_gpt.py')]
    else:
        rank[str(modules.timing.TARGET / 'pretrain_gpt.py')] = '0' * 64
    copy = tmp_path / 'qualification.json'
    copy.write_text(json.dumps(receipt))
    diagnostic = 'CPU rank 2' if change in ('rank empty', 'rank file', 'digest') else 'CPU aggregate'
    with pytest.raises(ValueError, match=diagnostic + ' source manifest'):
        modules.submit.prepare_plan(case, copy, tmp_path, exchanges=True)


@pytest.mark.parametrize('name', ['dense_overlap', 'expert_replicas_overlap', 'dense_te_cp1', 'dense_te_cp2'])
def test_published_cpu_source_inventories(modules, name, tmp_path, monkeypatch):
    case = modules.cases.get_case(name)
    path = qualification(modules, case, tmp_path, monkeypatch)
    receipt = json.loads(path.read_text())
    modules.submit.validate_cpu_manifest(case, receipt,
        json.loads(modules.submit.RECIPE_RECEIPT.read_text())['source_sha256'])


def test_qwen_non_overlap_registry_and_commands_are_byte_identical_to_head(modules):
    # A source snapshot avoids reading or changing released plans/receipts.
    import subprocess
    source = subprocess.check_output(["git", "show", "HEAD:tests/integration/megatron_fidelity/target_timing_cases.py"],
                                     cwd=ROOT, text=True)
    spec = importlib.util.spec_from_loader("baseline_overlap_cases", loader=None)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    baseline.__file__ = str(INTEGRATION / "target_timing_cases.py")
    try:
        exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)
        for name in ("expert_replicas", "tensor_parallel"):
            current, prior = modules.cases.get_case(name), baseline.get_case(name)
            assert {key: asdict(current)[key] for key in asdict(prior)} == asdict(prior)
            assert current.evidence() == prior.evidence()
            assert current.native_directory() == prior.native_directory()
            assert current.qualification_directory() == prior.qualification_directory()
            assert current.prefix == prior.prefix
            actual = json.dumps([modules.timing.rank_commands("/unused", rank, name) for rank in range(current.world)], sort_keys=True)
            cases = modules.timing.get_case
            modules.timing.get_case = baseline.get_case
            try:
                expected = json.dumps([modules.timing.rank_commands("/unused", rank, name) for rank in range(prior.world)], sort_keys=True)
            finally:
                modules.timing.get_case = cases
            assert actual == expected
    finally:
        sys.modules.pop(spec.name, None)


def test_pinned_native_layout_and_audit_probe(modules, tmp_path):
    import os
    import subprocess
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(["/data/ycfeng/envs/megatron-core020-cu130/bin/python", "-B",
        str(INTEGRATION / "probe_target_overlap_operands.py"), "--target-source",
        str(modules.timing.TARGET), "--output-directory", str(tmp_path / "native")],
        env=environment, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "TARGET_OVERLAP_OPERANDS_CPU_PASS" in completed.stdout


@pytest.mark.parametrize("name", ["dense_overlap", "expert_replicas_overlap"])
def test_operand_release_checks_terminal_source_and_published_native_layout(modules, tmp_path, monkeypatch, name):
    plan = modules.submit.prepare_plan(name, qualification(modules, name, tmp_path, monkeypatch), tmp_path)
    Path(plan["plan_path"]).write_text(json.dumps(plan))
    case = modules.cases.get_case(name)
    ranks = []
    for rank in range(case.world):
        path = tmp_path / f"rank{rank}.json"
        layout = [{"fixture_rank": rank}]
        path.write_text(json.dumps({"case": name, "logical_rank": rank, "execution_completed": True,
            "overlap_grad_reduce": True, "ddp_bucket_size": case.bucket_size,
            "bucket_layout_source": "native_grad_data_tensor_identity", "bucket_layout": layout}))
        ranks.append({"rank": rank, "report": str(path), "report_sha256": modules.timing.sha256(path),
            "bucket_layout": layout})
    Path(plan["local_report"]).write_text(json.dumps({"case": name, "execution_completed": True,
        "source_hashes_unchanged": True, "qualified_native_operands": True,
        "total_rank_steps": case.world * 15, "ranks": ranks}))
    resources = Resources(cpu=plan["cpu"], gpu=case.world, replica=1, image=plan["image"],
        positive_tags=["H800"], mounts=plan["mounts"])
    job = {"metadata": {"uid": "fixture-native"}, "status": {"phase": "Succeeded"},
        "spec": Job("native", "codesign", resources, "native").to_k8s_template("shai-core")["spec"]}
    job["spec"]["nfs"] = "expected-nfs"
    replicas = [{"status": {"containerStatuses": [{"restartCount": 0,
        "state": {"terminated": {"exitCode": 0}}}]}}]
    receipt = dict(plan, name="native", matrix=plan["plan_path"],
        matrix_sha256=modules.timing.sha256(plan["plan_path"]), terminal={"phase": "Succeeded"},
        expected_nfs="expected-nfs", source_hashes_unchanged=True)
    terminal_reader = lambda *args, **kwargs: (job, replicas)
    modules.submit.release_operands(None, receipt, 0, terminal_reader)
    assert receipt["freeze_released"] and json.loads(Path(plan["verified_path"]).read_text())["passed"]
    modules.submit.release_operands(None, receipt, 0, terminal_reader)
    changed = Path(ranks[0]["report"])
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        modules.submit.release_operands(None, receipt, 0, terminal_reader)
    job["status"]["phase"] = "Running"
    with pytest.raises(ValueError, match="Owner job did not succeed"):
        modules.submit.release_operands(None, receipt, 0, terminal_reader)


def test_dense_release_preserves_the_argument_digest_for_qualification(modules, tmp_path):
    case = modules.cases.get_case("dense")
    files = case.evidence(tmp_path)
    args = files["cpu_qualification"]
    args.write_text("{}")
    digest = modules.timing.sha256(args)
    plan = dict(case=case.name, marker=case.native_marker, gpu=case.world, image=modules.cases.IMAGE,
                cpu_qualification=str(args), qualification_sha256=digest, source_sha256={str(args): digest},
                commands=[{"steps": case.steps}], local_report=str(files["native_business"]),
                verified_path=str(files["native_verified"]))
    matrix = tmp_path / "plan.json"
    matrix.write_text(json.dumps(plan))
    business = dict(case=case.name, execution_completed=True, source_hashes_unchanged=True,
                    qualified_native_operands=True, total_rank_steps=case.world * case.steps,
                    ranks=[{"rank": rank} for rank in range(case.world)],
                    configuration_report=str(args), configuration_report_sha256=digest)
    files["native_business"].write_text(json.dumps(business))
    receipt = dict(plan, name="native", matrix=str(matrix), matrix_sha256=modules.timing.sha256(matrix),
                   expected_nfs="test-nfs", terminal={"phase": "Succeeded"}, source_hashes_unchanged=True)
    resources = Resources(cpu=32, gpu=case.world, replica=1, image=plan["image"],
                          positive_tags=["H800"], mounts=["/mnt/codesign-exp"])
    job = {"metadata": {"uid": "fixture-native"}, "status": {"phase": "Succeeded"},
           "spec": Job("native", "codesign", resources, "native").to_k8s_template("shai-core")["spec"]}
    job["spec"]["nfs"] = receipt["expected_nfs"]
    replicas = [{"status": {"containerStatuses": [{"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}]}}]
    def reader(*args, **kwargs):
        return job, replicas
    modules.submit.release_operands(None, receipt, 0, reader)
    assert modules.timing.require_dense_recorder(case, files, receipt, json.loads(files["native_verified"].read_text())) == digest
    business["configuration_report_sha256"] = "0" * 64
    files["native_business"].write_text(json.dumps(business))
    with pytest.raises(ValueError, match="Dense worker arguments differ"):
        modules.submit.release_operands(None, receipt, 0, reader)
    assert receipt["freeze_released"] is False


def test_dense_overlap_qualification_plan_and_dry_run_are_cpu_only(modules, monkeypatch, tmp_path):
    case = modules.cases.get_case("dense_overlap")
    evidence = case.evidence(tmp_path)
    arguments = modules.cases.training_arguments(case, None)
    ranks = []
    for rank in range(case.world):
        group_ranks = [rank % 2, rank % 2 + 2]
        layout = [{"buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
            "param_dtype": "torch.float32", "grad_dtype": "torch.float32", "bucket_id": 0,
            "bucket_offset": 0, "bucket_numel": 4, "bucket_numel_unpadded": 4,
            "param_count": 1, "parameters": [f"rank{rank}.weight"], "group_ranks": group_ranks}]
        report = tmp_path / f"native-rank{rank}.json"
        report.write_text(json.dumps({"logical_rank": rank, "case": case.name,
            "execution_completed": True, "overlap_grad_reduce": True,
            "ddp_bucket_size": case.bucket_size,
            "bucket_layout_source": "native_grad_data_tensor_identity", "bucket_layout": layout}))
        ranks.append({"rank": rank, "report": str(report), "report_sha256": modules.timing.sha256(report),
            "bucket_layout": layout})
    business = {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "source_hashes_unchanged": True,
        "total_rank_steps": case.world * 15, "ranks": ranks,
        "commands": [{"case": case.name, "training_arguments": arguments}]}
    evidence["native_business"].write_text(json.dumps(business))
    prior = {"image": modules.cases.IMAGE, "freeze_released": True, "owner_exit_code": 0,
        "terminal": {"phase": "Succeeded"}, "source_sha256": {},
        "command": ["/bin/bash", "-c", "set -euo pipefail\numask 022\nexport TMPDIR=/tmp/native\nexec native"]}
    evidence["native_submission"].write_text(json.dumps(prior))
    evidence["native_verified"].write_text(json.dumps({"passed": True,
        "business_sha256": modules.timing.sha256(evidence["native_business"])}))
    evidence["cpu_qualification"].write_text(json.dumps({"case": case.name,
        "passed": True, "execution_completed": True, "target_source": str(modules.timing.TARGET),
        "arguments": arguments,
        "source_sha256": {str(case.configuration): modules.timing.sha256(case.configuration)}}))

    plan = modules.qualification_submit.prepare_plan(case.name, tmp_path)
    assert plan["gpu"] == 0 and plan["cpu"] == 16 and plan["memory_gb"] == 64
    assert plan["marker"] == case.operand_marker
    assert "--case" in plan["command"] and plan["command"][plan["command"].index("--case") + 1] == case.name
    assert "CUDA_VISIBLE_DEVICES=''" in plan["recipe"]
    accounting = {"requested_gpu": 0, "aggregate_task_gpu": 0, "blockers": []}
    observed = []
    monkeypatch.setattr(modules.qualification_submit, "account_gpus",
        lambda client, task, requested, reader: (observed.append((task, requested)) or accounting))
    forbidden = lambda *args, **kwargs: pytest.fail("Dry-run must not submit or wait")
    result = modules.qualification_submit.execute(plan, True, Resources, Job, Task, Workers,
        forbidden, None, reader)
    resources = result["resources"]
    assert observed == [(tmp_path, 0)]
    assert not result["job_created"]
    assert resources["requests"]["nvidia.com/gpu"] == 0
    assert resources["limits"]["nvidia.com/gpu"] == 0


@pytest.mark.parametrize('cp', [1, 2])
def test_marked_recorder_and_child_freeze_runtime(modules, tmp_path, monkeypatch, cp):
    import context_operands
    import run_fit_screen_child as worker
    import submit_fit_screen as route
    from memory_pilot import operand_identity
    from probe_target_model_constructors import expected_control
    base = modules.cases.get_case(f'dense_te_cp{cp}_s4096_pp4')
    case = base.operand_window(2, memory_marker='source-test')
    timing = modules.timing
    pkg = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    c10d = pkg / 'torch/distributed/distributed_c10d.py'
    extension, = (pkg / 'transformer_engine/wheel_lib').glob('transformer_engine_torch*.so')
    expected = {str(p): timing.sha256(p) for p in (c10d, extension.resolve())}
    q = qualification(modules, base, tmp_path, monkeypatch)
    prepared = json.loads(q.read_bytes())
    for row in prepared['prepared_ranks']:
        row.update(case=base.name, resolved_configuration=expected_control(base))
    timing.write_json(q, prepared)
    # Supply private CPU readiness/release fixtures; run both production plan builders and hash checks.
    e = case.evidence(tmp_path)
    copy = tmp_path / extension.name
    copy.write_bytes(extension.read_bytes())
    sources = list(context_operands.source_paths(base, timing.TARGET, pkg)) if cp == 2 else []
    timing.write_json(e['readiness'], dict(source_sha256={str(p): timing.sha256(p) for p in [*sources, copy]}))
    monkeypatch.setattr(modules.cases, 'fit_cpu_paths', lambda *a, **kw: (q, e['readiness']))
    monkeypatch.setattr(modules.submit, 'validate_control_readiness', lambda *a, **kw: None)
    recorder = modules.submit.prepare_plan(base, q, tmp_path, pilot_steps=2, memory_marker=case.memory_marker)
    assert expected.items() <= recorder['source_sha256'].items()
    timing.write_json(e['native_submission'], dict(recorder, command=['sh', '-c', recorder['recipe']]))
    timing.write_json(e['qualification_submission'], dict(**operand_identity(case), qualification_report=str(q),
                      qualification_sha256=timing.sha256(q), freeze_released=True, owner_exit_code=0, terminal=dict(phase='Succeeded')))
    monkeypatch.setattr(type(case), 'evidence', lambda self: e)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    class PlanBuilt(Exception):
        pass
    plans = []
    def intercept(plan, *a, **kw):
        plans.append(plan)
        raise PlanBuilt
    monkeypatch.setattr(route, 'execute', intercept)
    with pytest.raises(PlanBuilt):
        route.Workers((), 5).measure(case, ('memory-pilot', 0, 0), {'qualification': route.ref(q)})
    plan, = plans
    assert expected.items() <= plan['source_sha256'].items()
    assert plan['source_sha256'][str(copy)] == expected[str(extension.resolve())]
    timing.write_json(plan['plan_path'], plan)
    timing.write_json(plan['receipt_path'], dict(matrix_sha256=timing.sha256(plan['plan_path'])))
    copy.write_bytes(b'changed after preparation')
    monkeypatch.setattr(sys, 'argv', ['child', '--plan', plan['plan_path']])
    with pytest.raises(ValueError, match='Fit plan or sources changed'):
        worker.main()


@pytest.mark.parametrize('cp', [1, 2])
def test_deterministic_worker_recipes_and_allocations(modules, tmp_path, monkeypatch, cp):
    import context_operands as wire
    import submit_fit_screen as screen
    from probe_target_model_constructors import expected_control
    base = modules.cases.get_case(f'dense_te_cp{cp}_s4096_pp4_det')
    window, timing = base.operand_window(2), modules.timing
    cpu = qualification(modules, base, tmp_path, monkeypatch)
    args = json.loads(cpu.read_bytes())
    for r in args['prepared_ranks']:
        r.update(case=base.name, resolved_configuration=expected_control(base))
    timing.write_json(cpu, args)
    e = window.evidence(tmp_path)
    sources = {str(p):timing.sha256(p) for p in wire.source_paths(base, timing.TARGET,
        Path(timing.PYTHON).parents[1]/'lib/python3.12/site-packages')} if cp == 2 else {}
    timing.write_json(e['readiness'], dict(source_sha256=sources))
    monkeypatch.setattr(modules.cases, 'fit_cpu_paths', lambda *a, **kw: (cpu, e['readiness']))
    # The readiness admission itself has separate tests. Here all three real plan builders
    # run against the same private source inventory and synthetic terminal recorder.
    monkeypatch.setattr(modules.submit, 'validate_control_readiness', lambda *a, **kw: None)
    def check(plan, resources):
        assert [plan[k] for k in ('gpu', 'cpu', 'memory_gb')] == resources
        assert [line for line in plan['recipe'].splitlines() if line.startswith('export NVTE_ALLOW_NONDETERMINISTIC_ALGO=')] == [
            'export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0']
    rec = modules.submit.prepare_plan(base, cpu, tmp_path, pilot_steps=2)
    check(rec, [cp*4, cp*32, 256])
    assert rec['attention_environment'] == '0' and rec['commands'][0]['steps'] == 2
    released = dict(freeze_released=True, owner_exit_code=0, terminal={'phase':'Succeeded'})
    owner = rec | released | dict(command=['bash', '-c', rec['recipe']+'exec fixture'])
    timing.write_json(e['native_submission'], owner)
    setting = dict(environment='0', torch_deterministic=False)
    native = dict(case=base.name, commands=rec['commands'], pilot_steps=2, execution_completed=True,
                  qualified_native_operands=True, source_hashes_unchanged=True, total_rank_steps=2*base.world,
                  attention_setting=setting, ranks=[dict(rank=i, report_sha256='a'*64,
                  attention_setting=setting | {'modules':[True]*8}, steps=[dict(ordinal=j, context_sha256='b'*64)
                  for j in range(2)]) for i in range(base.world)])
    if cp == 2:
        native.update(context_registration=wire.protocol(window).registration, context_source_sha256=sources)
    timing.write_json(e['native_business'], native)
    timing.write_json(e['native_verified'], dict(pilot_steps=2, passed=True, business_sha256=timing.sha256(e['native_business'])))
    qual = modules.qualification_submit.prepare_plan(base, tmp_path, pilot_steps=2)
    check(qual, [0, 16, 64])
    assert qual['command'][qual['command'].index('--case')+1] == base.name
    timing.write_json(e['qualification_submission'], released | dict(case=base.name, pilot_steps=2,
            qualification_report=str(cpu), qualification_sha256=timing.sha256(cpu)))
    monkeypatch.setattr(type(window), 'evidence', lambda self: e)
    monkeypatch.setattr(timing, 'TASK', tmp_path)
    class Planned(Exception): pass
    plans = []
    def collect(plan, *args, **kwargs):
        plans.append(plan)
        raise Planned
    monkeypatch.setattr(screen, 'execute', collect)
    for mode, rank in [('off', None), ('nvtx', None), ('strict', window.strict_sample_ranks()[-1])]:
        with pytest.raises(Planned):
            screen.Workers((), 10).measure(window, (mode, 0, rank), {'qualification':screen.ref(cpu)})
        gpu = 1 if rank is not None else cp*4
        check(plans[-1], [gpu, 8*gpu, 256])


@pytest.mark.parametrize('exchanges', [False, True])
def test_recorder_preflight_preserves_exclusive_slot(modules, exchanges, tmp_path, monkeypatch):
    import sys
    import torch
    import fit_wire_preparation as structural
    worker, timing = modules.worker, modules.timing
    base = modules.cases.get_case('dense_te_cp2_s4096_pp4_det')
    case = base if exchanges else base.operand_window(2)
    cloud = tmp_path/'cloud'
    plan_path, owner, report = (tmp_path/(k+'.json') for k in ('plan','owner','report'))
    command = worker.capture_command(case, timing.TARGET, cloud, exchanges=exchanges)
    plan = dict(case=case.name, pilot_steps=case.pilot_steps, capture_exchanges=exchanges,
                cloud_directory=str(cloud), receipt_path=str(owner), target_source=str(timing.TARGET),
                source_sha256={}, cpu_qualification='fixture', qualification_sha256='1'*64,
                configuration_sha256=timing.sha256(case.configuration), target_commit='685fb8b',
                context_source_sha256={}, context_registration={}, commands=[{'command':command}], scope='fixture',
                attention_environment='0', local_report=str(report))
    def publish(changes=None):
        timing.write_json(plan_path, plan | (changes or {}))
        timing.write_json(owner, dict(matrix_sha256=timing.sha256(plan_path), excluded_nodes=[]))
    publish()
    monkeypatch.setattr(timing, 'CLOUD', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['recorder', '--plan', str(plan_path)])
    monkeypatch.setenv('KUBEBRAIN_NODE_NAME', 'fixture')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: case.world)
    monkeypatch.setattr(worker.subprocess, 'check_output', lambda *a, **kw: 'H800 fixture\n'*case.world)
    launches = []
    def launch(cmd, *, env, **kw):
        launches.append((cmd, env['NVTE_ALLOW_NONDETERMINISTIC_ALGO']))
        return SimpleNamespace(returncode=17)
    monkeypatch.setattr(worker.subprocess, 'run', launch)
    entry = structural.stage if exchanges else worker.main
    for value in (None, '1'):
        if value is None:
            monkeypatch.delenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', raising=False)
        else:
            monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', value)
        with pytest.raises(ValueError, match='Attention environment'):
            entry()
        assert not cloud.exists() and not report.exists() and not launches
    monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
    for change in ({'commands':[{'command':[]}]}, {'attention_environment':'1'}):
        publish(change)
        with pytest.raises(ValueError, match='command changed|Foreign recorder'):
            entry()
        assert not cloud.exists() and not report.exists() and not launches
    publish()
    with pytest.raises(ValueError, match='Native operand capture failed'):
        entry()
    assert launches == [(command,'0')] and not json.loads(report.read_bytes())['execution_completed']
    with pytest.raises(FileExistsError):
        entry()
