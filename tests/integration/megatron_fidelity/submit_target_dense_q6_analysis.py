"""Dry-run or submit a source-bound, zero-GPU target Dense Q6 CPU owner."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import stat

from analyze_target_dense_q6 import (CLOUD_BASE, PYTHON, ROOT, TASK, json_sha256, prediction_manifest,
                                     read_json, sha256, write_json)
import target_dense_timing_matrix as timing
from target_timing_release import MatrixRelease
from target_timing_cases import CASES, get_case


IMAGE = "hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4"
MOUNTS = ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
TERMINAL = {"Succeeded", "Stopped", "Failed"}


def verify_sources(hashes):
    for filename, expected in hashes.items():
        path = Path(filename)
        if sha256(path) != expected:
            raise ValueError("Bound analysis source changed: " + filename)
        if not path.stat().st_mode & stat.S_IROTH or any(not parent.stat().st_mode & stat.S_IXOTH for parent in path.parents):
            raise ValueError("CPU worker source is not world-readable/traversable: " + filename)


def require_prerequisites(kind, task=TASK, matrix_marker=timing.MARKER, case="dense", native_marker=None,
                          matrix=None, matrix_sha256=None):
    case = get_case(case)
    native_marker = native_marker or (case.marker if case.overlap_grad_reduce else None)
    if kind in ("formal", "predict", "admission"):
        timing.require(matrix_sha256, "Replay analysis needs the frozen matrix SHA-256")
        path = matrix or Path(task) / f"{case.prefix}_timing_plan_{matrix_marker}.json"
        release = MatrixRelease(path, matrix_sha256)
        timing.require(release.case == case and release.marker == matrix_marker, "Foreign matrix identity")
        return list(map(Path, release.resolve(kind, native_marker)["chain"]))
    filenames = [task / "target_dense_native_nvtx_submission_20261119dw.json"]
    if case.name != "dense":
        if not native_marker:
            raise ValueError("Case analysis needs the native timing marker")
        filenames = [task / f"{case.prefix}_native_timing_submission_{native_marker}.json"]
    if kind != "native":
        raise ValueError("CPU job kind must be native or formal")
    for filename in filenames:
        receipt = read_json(filename)
        if receipt.get("terminal", {}).get("phase") not in TERMINAL or receipt.get("freeze_released") is not True:
            raise ValueError("Capture reader is not terminal and released: " + str(filename))
        if receipt["terminal"]["phase"] != "Succeeded" or receipt.get("owner_exit_code") != 0:
            raise ValueError("Analysis requires successfully completed capture inputs: " + str(filename))
    return filenames


def source_files(kind, task, matrix, fake_policy=None, case="dense", native_marker=None):
    task = Path(task).resolve()
    matrix = Path(matrix).resolve()
    fake_policy = Path(fake_policy).resolve() if fake_policy else None
    case = get_case(case)
    native_marker = native_marker or (case.marker if case.overlap_grad_reduce else None)
    scripts = ROOT / "tests/integration/megatron_fidelity"
    files = {scripts / name for name in (
        "analyze_target_dense_q6.py", "submit_target_dense_q6_analysis.py", "target_dense_q6.py",
        "target_dense_residuals.py", "analyze_nsys_launches.py", "analyze_old_dense_native_controls.py",
        "build_active_compute_trace.py", "prepare_old_dense_simulation.py", "compare_old_dense_simulation.py",
        "analyze_old_dense_controls.py", "run_old_dense_native_controls.py", "simulate_trace_step.py",
        "target_dense_timing_matrix.py", "target_timing_release.py", "submit_qwen_parallel_capture.py", "target_timing_cases.py")}
    files.update((scripts / "context_budget_protocol.py", timing.DEFAULT_MATRIX))
    if case.context_operands:
        files.update(timing.task_module_sources([scripts / name for name in (
            'analyze_target_dense_q6.py', 'simulate_trace_step.py', 'context_budget.py')]))
    files.add(ROOT / "tests/performance/analyze_nsys_cmd_kernel_breakdown.py")
    simulator = ROOT / "megatron-sim-engine"
    for suffix in ("*.py", "*.json", "*.yaml", "*.yml", "*.csv"):
        files.update(path for path in simulator.rglob(suffix) if not any(
            part in ("__pycache__", ".pytest_cache", ".git", "tests", "examples") for part in path.relative_to(simulator).parts))
    case_options = {} if case.name == "dense" else {"case": case.name, "native_marker": native_marker}
    if kind == "native":
        files.update(require_prerequisites(kind, task, read_json(matrix)["marker"], **case_options))
    files.add(matrix)
    if kind == "admission":
        files.update(Path(filename) for filename in read_json(matrix)["source_sha256"])
        return sorted(files)
    if kind == "predict" and case.acceptance_contract is not None:
        if fake_policy:
            files.add(fake_policy)
            files.update(Path(filename).resolve() for filename in read_json(fake_policy)["source_sha256"])
        return sorted(files)
    if case.name != "dense" and not (kind == "predict" and case.acceptance_contract is not None):
        for suffix in ("plan", "business", "verified"):
            files.add(task / f"{case.prefix}_native_timing_{suffix}_{native_marker}.json")
        native_receipt = read_json(task / f"{case.prefix}_native_timing_submission_{native_marker}.json")
        files.update(Path(filename) for filename in native_receipt["source_sha256"] if Path(filename).is_relative_to(timing.TARGET))
        for policy in (*case.residual_policies.values(), fake_policy):
            if isinstance(policy, dict):
                files.update(Path(filename) for filename in policy["source_sha256"])
            elif isinstance(policy, Path):
                policy = policy.resolve()
                files.add(policy)
                files.update(Path(filename).resolve() for filename in read_json(policy)["source_sha256"])
        return sorted(files)
    files.add(task / "target_dense_native_nvtx_compute_submission_20261119dl.json")
    files.add(task / "test_report_2026-11-19_target_native_attribution.md")
    native_receipt = read_json(task / "target_dense_native_nvtx_submission_20261119dw.json")
    native_root = Path("/data/ycfeng/tmp/megatron-target-685fb8b")
    for relative in ("megatron/core/pipeline_parallel/schedules.py", "megatron/core/rerun_state_machine.py",
                     "megatron/training/training.py", "megatron/training/utils/common_utils.py"):
        path = native_root / relative
        if native_receipt["source_sha256"].get(str(path)) != sha256(path):
            raise ValueError("Native residual source no longer matches dw: " + str(path))
        files.add(path)
    for name in ("target_dense_native_unknown_20261119dm.json", "target_dense_native_unknown_20261119zzau.json",
                 "target_dense_native_unknown_selected_20261119zzbe.json"):
        if (task / name).is_file():
            files.add(task / name)
    if kind == "formal":
        files.update(task / name for name in ("target_dense_native_off_business_20261118ac.json", "target_dense_native_off_verified_20261118af.json"))
    if fake_policy:
        files.add(fake_policy)
        files.update(Path(filename).resolve() for filename in read_json(fake_policy)["source_sha256"])
    return sorted(files)


def prepare_plan(kind, marker, matrix, task=TASK, fake_policy=None, native_marker=None, matrix_sha256=None, *,
                 attention_budget=None, attention_budget_sha256=None,
                 prediction_manifest_path=None, prediction_manifest_sha256=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", marker):
        raise ValueError("Analysis marker must contain only letters, digits, underscores or hyphens")
    task = Path(task).resolve()
    matrix = Path(matrix).resolve()
    fake_policy = Path(fake_policy).resolve() if fake_policy else None
    matrix_data = read_json(matrix)
    case = get_case(matrix_data.get("case", "dense"))
    native_marker = native_marker or (case.marker if case.overlap_grad_reduce else None)
    case_options = {} if case.name == "dense" else {"case": case.name, "native_marker": native_marker}
    protocol = matrix_data["protocol"]
    if ((protocol["warmup_steps"], protocol["measured_steps"], protocol["repetitions"]) != (5, 10, 3)
            or protocol["compute_error_limit"] != 0.05 or protocol["simulated_step_error_limit"] != 0.10
            or protocol["trimming"] is not False or protocol["scaling"] is not False):
        raise ValueError("Analysis cannot change the accepted Q6 protocol")
    selection = None
    budget = {}
    if kind == 'predict':
        timing.require(case.acceptance_contract is not None,
                       'Freeze-before-open prediction is registered only for the empirical CP1/CP2 cases')
    if case.context_operands:
        timing.require(kind in ('admission', 'formal', 'predict'), 'CP numerical analysis requires a released replay and an independent price freeze')
    if kind in ("formal", "admission", "predict"):
        timing.require(matrix_sha256, "Replay analysis needs the frozen matrix SHA-256")
        release = MatrixRelease(matrix, matrix_sha256)
        selection = release.resolve(kind, native_marker)
        if case.context_operands:
            from analyze_target_dense_q6 import formal_budget
            budget['attention_budget'] = formal_budget(case, attention_budget, attention_budget_sha256,
                release.context_binding(0)['qualification_sha256'],
                set(release.plan['source_sha256'].values()) | set(selection['artifacts'].values()))
        prerequisites = list(map(Path, selection["chain"]))
    else:
        prerequisites = require_prerequisites(kind, task, matrix_data["marker"], **case_options)
    if kind == "predict" and case.acceptance_contract is not None:
        prior = {"image": IMAGE}
    else:
        prior_path = (task / "target_dense_native_nvtx_compute_submission_20261119dl.json" if case.name == "dense"
                      else task / f"{case.prefix}_native_timing_submission_{native_marker}.json")
        if kind == "admission" and case.name != "dense":
            prior_path = case.evidence(task)["native_submission"]
        prior = read_json(prior_path)
    if prior["image"] != IMAGE:
        raise ValueError("Analysis image differs from the company digest used by dl")
    stage_marker = f'predict_{marker}' if kind == 'predict' else marker
    output = CLOUD_BASE / (case.prefix + "_q6_" + stage_marker)
    plan_path = task / f"{case.prefix}_q6_plan_{stage_marker}.json"
    receipt_path = task / f"{case.prefix}_q6_submission_{stage_marker}.json"
    local_report = task / f"{case.prefix}_q6_analysis_{stage_marker}.json"
    for path in (plan_path, receipt_path, local_report):
        if path.exists():
            raise ValueError("Analysis marker already has local evidence; use a new marker: " + str(path))
    if output.exists():
        raise ValueError("Analysis output already exists; use a new marker: " + str(output))
    hashes = {str(path): sha256(path) for path in source_files(kind, task, matrix, fake_policy, **case_options)}
    if selection:
        hashes.update(selection["chain"])
        hashes.update(selection["artifacts"])
    if budget:
        hashes[budget['attention_budget']['path']] = budget['attention_budget']['sha256']
    prediction_binding = None
    prediction_sources = None
    if kind == 'predict':
        prediction_binding = {'path': str(output / 'prediction_manifest.json'), 'sha256': None}
    elif kind == 'formal' and case.acceptance_contract is not None:
        timing.require(prediction_manifest_path and prediction_manifest_sha256,
                       'Empirical comparison requires a sealed prediction manifest and digest')
        from analyze_target_dense_q6 import prediction_manifest as verify_prediction_manifest
        verify_prediction_manifest(prediction_manifest_path, prediction_manifest_sha256, case=case.name,
            matrix_sha256=matrix_sha256, replay_release_sha256=json_sha256(selection),
            source_sha256=None, attention_budget=(budget.get('attention_budget')))
        prediction_binding = {'path': str(Path(prediction_manifest_path).resolve()),
                              'sha256': prediction_manifest_sha256}
        prediction_sources = dict(json.loads(Path(prediction_manifest_path).read_text())['source_sha256'])
        timing.require(all(hashes.get(path) == digest for path, digest in prediction_sources.items()),
                       'Prediction source closure is not preserved by the formal comparison plan')
        hashes[prediction_binding['path']] = prediction_manifest_sha256
    verify_sources(hashes)
    return {**budget, "matrix_sha256": matrix_sha256, "replay_release": selection,"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "case": case.name, "native_marker": native_marker,
            "kind": kind, "marker": marker, "matrix": str(matrix), "matrix_marker": matrix_data["marker"],
            "task_directory": str(task), "data_root": str(CLOUD_BASE), "output_directory": str(output),
            "local_report": str(local_report), "plan_path": str(plan_path), "receipt_path": str(receipt_path),
            "image": IMAGE, "gpu": 0, "cpu": 4, "mem_gb": 64, "replicas": 1,
            "mounts": MOUNTS, "prerequisites": [str(path) for path in prerequisites],
            "fake_residual_policy": str(fake_policy.resolve()) if fake_policy else None,
            "prediction_manifest": prediction_binding,
            "prediction_source_sha256": prediction_sources,
            "acceptance_opening": str(output / 'acceptance-opening.json') if kind == 'formal' and case.acceptance_contract else None,
            "source_sha256": hashes,
            "scope": "CPU prediction or source-bound comparison only; no GPU allocation, trimming or scaling."}


def worker_command(plan, plan_hash):
    argv = [PYTHON, "-B", "-u", str(Path(__file__).with_name("analyze_target_dense_q6.py")),
            "--job-plan", plan["plan_path"], "--plan-sha256", plan_hash]
    recipe = ("set -euo pipefail\n"
              "umask 022\n"
              "export PYTHONDONTWRITEBYTECODE=1\nexport CUDA_VISIBLE_DEVICES=\n"
              "export SIMULATOR_HARDWARE_TYPE=H800_SXM\n"
              f"export TMPDIR=/workspace/tmp/target_dense_q6_{plan['marker']}\n"
              "mkdir -p \"$TMPDIR\"\n"
              "export MPLCONFIGDIR=\"$TMPDIR/matplotlib\"\n"
              f"export PYTHONPATH={shlex.quote(str(ROOT / 'megatron-sim-engine'))}\n"
              f"export PATH={shlex.quote(str(Path(PYTHON).parent))}:$PATH\n"
              "exec " + shlex.join(argv))
    return ["/bin/bash", "-c", recipe]


def resource_config(plan, resource_type):
    return resource_type(cpu=4, gpu=0, mem_gb=64, replica=1, image=plan["image"],
        positive_tags=[], extra_requirements=[], custom_resources=[], envs={}, command="{COMMAND}",
        mounts=plan["mounts"], pull_code=False, preemptible=False, task_specs={"default": {"is_critical": True}})


def serialize(job_type, config, command):
    job = job_type("target-dense-q6-analysis", "codesign", cfg=config, exp_id="target-dense-q6-analysis")
    job.add(shlex.join(command), task_name="default", cfg=config, charged_group="codesign")
    return job.job.to_k8s_template(namespace="shai-core")


def release_check(client, receipt, owner_exit_code, reader=None):
    if reader is None:
        from submit_qwen_parallel_capture import inspect

        reader = inspect
    job, replicas = reader(client, receipt["name"])
    if job["metadata"]["labels"].get("kubebrain.brainpp.cn/creator") != "i-fengyicheng":
        raise ValueError("CPU release requires the approved personal creator")
    phase = job["status"]["phase"]
    if phase not in TERMINAL:
        raise ValueError("CPU owner returned before the RJob became terminal")
    containers = [container for replica in replicas for container in replica["status"].get("containerStatuses", [])]
    if (len(containers) != 1 or any(container.get("restartCount") != 0 or "terminated" not in container.get("state", {}) for container in containers)):
        raise ValueError("CPU release requires exactly one terminal, unrestarted container")
    exits = [container["state"]["terminated"]["exitCode"] for container in containers]
    if (phase == "Succeeded") != (owner_exit_code == 0) or any((code == 0) != (owner_exit_code == 0) for code in exits):
        raise ValueError("CPU owner/platform/container exit evidence disagrees")
    serialized = json.dumps(job["spec"])
    if receipt["image"] not in serialized or receipt["expected_nfs"] not in serialized or "/mnt/codesign-exp" not in serialized:
        raise ValueError("CPU release did not verify the bound image/NFS/cloud mount")
    resources = job["spec"]["taskSpecs"]["default"]["template"]["spec"]["containers"][0]["resources"]
    if any(float(values.get("nvidia.com/gpu", 0)) != 0 for values in resources.values()):
        raise ValueError("CPU release observed a GPU allocation")
    verify_sources(receipt["source_sha256"])
    if sha256(receipt["plan_path"]) != receipt["plan_sha256"]:
        raise ValueError("CPU analysis plan changed while job active")
    if owner_exit_code == 0:
        result = read_json(receipt["local_report"])
        if not result.get("execution_completed") or not result.get("source_hashes_unchanged"):
            raise ValueError("CPU job did not publish completed, source-bound analysis")
    return {"phase": phase, "replicas": replicas, "container_exit_codes": exits,
            "owner_exit_code": owner_exit_code, "creator": "i-fengyicheng", "uid": job["metadata"]["uid"],
            "source_count": len(receipt["source_sha256"]), "source_hashes_unchanged": True,
            "image_mounts_and_zero_gpu_verified": True}


def execute(plan, dry_run, resource_type, job_type, spawn, workers_type, get_client, reader=None):
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise ValueError("Analysis requires the personal StepMind Python RJobBackend")
    plan_bytes = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    command = worker_command(plan, plan_hash)
    config = resource_config(plan, resource_type)
    payload = serialize(job_type, config, command)
    resources = payload["spec"]["taskSpecs"]["default"]
    serialized_resources = resources["template"]["spec"]["containers"][0]["resources"]
    if (resources["replicas"] != 1 or resources.get("positiveTags")
            or any(float(values.get("nvidia.com/gpu", 0)) != 0 or float(values.get("cpu", 0)) != 4
                   for values in serialized_resources.values())):
        raise ValueError("Serialized analysis job is not one four-CPU, zero-GPU worker")
    result = {"dry_run": dry_run, "job_created": False, "plan": plan,
              "serialized_task": resources, "command": command}
    if dry_run:
        return result
    verify_sources(plan["source_sha256"])
    case = get_case(plan.get("case", "dense"))
    case_options = {} if case.name == "dense" else {"case": case.name, "native_marker": plan["native_marker"]}
    require_prerequisites(plan['kind'], Path(plan["task_directory"]), plan["matrix_marker"], matrix=plan["matrix"],
                          matrix_sha256=plan["matrix_sha256"], **case_options)
    write_json(plan["plan_path"], plan)
    receipt = {**plan, "plan_sha256": plan_hash, "command": command,
               "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
               "freeze_released": False}
    write_json(plan["receipt_path"], receipt)

    def save():
        Path(plan["receipt_path"]).write_text(json.dumps(receipt, indent=2) + "\n")

    previous_wait = workers_type.wait

    def wait(workers):
        receipt["name"] = workers.rjob.meta.name
        save()
        print("TARGET_DENSE_Q6_ANALYSIS_SUBMITTED", receipt["name"], flush=True)
        return previous_wait(workers)

    workers_type.wait = wait
    previous_cwd = Path.cwd()
    previous_exp = os.environ.get("EXP_ID")
    owner_exit_code = 0
    try:
        os.chdir("/data/ycfeng")
        os.environ["EXP_ID"] = "target-dense-q6-analysis"
        spawned = spawn(config, command=shlex.join(command), charged_group="codesign", use_image=True, code_mount_point="/data/ycfeng")
        if isinstance(spawned, int) and spawned != 0:
            owner_exit_code = spawned
    except BaseException:
        owner_exit_code = 1
        raise
    finally:
        workers_type.wait = previous_wait
        os.chdir(previous_cwd)
        if previous_exp is None:
            os.environ.pop("EXP_ID", None)
        else:
            os.environ["EXP_ID"] = previous_exp
        receipt["owner_exit_code"] = owner_exit_code
        if "name" in receipt:
            try:
                evidence = release_check(get_client(), receipt, owner_exit_code, reader)
                receipt.update(terminal=evidence, source_hashes_unchanged=True,
                               freeze_released=True, release_verified_at=datetime.now(timezone.utc).isoformat())
            except Exception as failure:
                receipt["release_error"] = {"type": type(failure).__name__, "message": str(failure)}
        save()
    if not receipt["freeze_released"] or owner_exit_code != 0:
        raise RuntimeError("CPU owner/release failed; preserve receipt and investigate")
    return {"dry_run": False, "job_created": True, "receipt": plan["receipt_path"], "name": receipt["name"], "freeze_released": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("native", "formal", "predict", "admission"), required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--native-marker")
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--matrix-sha256")
    parser.add_argument("--attention-budget", type=Path)
    parser.add_argument("--attention-budget-sha256")
    parser.add_argument("--prediction-manifest", type=Path)
    parser.add_argument("--prediction-manifest-sha256")
    parser.add_argument("--fake-residual-policy", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    case = get_case(options.case)
    matrix = options.matrix or timing.TASK / f"{case.prefix}_timing_plan_{case.marker}.json"
    timing.require(read_json(matrix).get("case", "dense") == case.name, "Requested case differs from matrix")
    plan = prepare_plan(options.kind, options.marker, matrix, fake_policy=options.fake_residual_policy,
                        native_marker=options.native_marker, matrix_sha256=options.matrix_sha256,
                        attention_budget=options.attention_budget, attention_budget_sha256=options.attention_budget_sha256,
                        prediction_manifest_path=options.prediction_manifest,
                        prediction_manifest_sha256=options.prediction_manifest_sha256)
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers

    print(json.dumps(execute(plan, options.dry_run, ResourceConfig, RJob, spawn_tasks, RJobWorkers, get_rjob_client), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
