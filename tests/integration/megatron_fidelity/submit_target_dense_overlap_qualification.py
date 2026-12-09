"""Prepare, dry-run or submit CPU qualification of native Dense overlap operands."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import socket

from release_target_dense_timing_matrix import verify_release
from target_timing_admission import task_gpu_limit
from submit_target_dense_timing_matrix import (
    account_gpus, container_evidence, inspect_job, require_admission, serialize_job,
)
import target_dense_timing_matrix as timing
from target_timing_cases import IMAGE, get_case, recorded_window, training_arguments, worker_recipe


def prepare_plan(case_name="dense_overlap", task=None, ring_schedule=None, pilot_steps=None, memory_marker=None, recording_marker=None):
    base = get_case(case_name)
    case = base.operand_window(pilot_steps, memory_marker=memory_marker, recording_marker=recording_marker)
    timing.require(case.configuration is not None or case.name == "dense",
                   "Operand replay qualification requires a supported native operand case")
    qualification_program = Path(__file__).with_name(f"qualify_target_{case.family}_operands.py")
    if case.family == "qwen":
        timing.require((case.world // (case.tp * case.pp) == 4) == (ring_schedule is not None),
            "A four-member data-parallel group requires its fixed ring hypothesis")
    else:
        timing.require(ring_schedule is None, "Dense overlap qualification does not use a ring hypothesis")
    task = Path(task or timing.TASK).resolve()
    evidence = case.evidence(task)
    if case.dense_te:
        for key in ('native_submission', 'native_business', 'native_verified'):
            timing.require(evidence[key].is_file(), f'{case.name}: missing native operand {key}: {evidence[key]}')
    native_owner = json.loads(evidence["native_submission"].read_text())
    if case.name == "dense":
        timing.require_dense_release_owner(native_owner)
        # A new qualification can consume copies, but its frozen native inputs must identify the recorder.
        for key, field in (("native_submission", "receipt_path"), ("native_business", "local_report"),
                           ("native_verified", "verified_path"), ("cpu_qualification", "cpu_qualification")):
            timing.require(isinstance(native_owner.get(field), str), f"Missing Dense recorder path: {field}")
            original = Path(native_owner[field])
            timing.require(original.name == evidence[key].name and
                           timing.sha256(original) == timing.sha256(evidence[key]),
                           f"Selected Dense {key} differs from the original native recording")
            evidence[key] = original
    native = json.loads(evidence["native_business"].read_text())
    native_verified = json.loads(evidence["native_verified"].read_text())
    if case.name == "dense":
        timing.require_dense_recorder(case, evidence, native_owner, native_verified)
    if case.pilot_steps is not None:
        from target_timing_cases import check_operand_identity
        check_operand_identity(case, native, native_owner, native_verified)
    if case.is_memory_pilot:
        from memory_pilot import check_native_release
        check_native_release(case, evidence, native, native_owner, native_verified)
    if case.pilot_steps is not None and native_owner.get('cpu_qualification'):
        # Follow the very argument receipt that the released recorder used, including retry slots.
        evidence['cpu_qualification'] = Path(native_owner['cpu_qualification'])
        timing.require(timing.sha256(evidence['cpu_qualification']) == native_owner['qualification_sha256'],
                       'Pilot recorder CPU argument receipt changed')
    timing.require(evidence['cpu_qualification'].is_file(), f"{case.name}: missing native operand cpu_qualification")
    cpu = json.loads(evidence["cpu_qualification"].read_text())
    native_sources = timing.execution_source_hashes(native_owner.get("source_sha256", {}))
    if case.recording_marker is not None:
        from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, CheckoutBinding
        from operand_pilot_bounds import shared_pins
        from target_timing_cases import fit_cpu_paths
        check_operand_identity(case, cpu)
        argument, _ = fit_cpu_paths(case.name, recording_marker=case.recording_marker)
        timing.require(evidence["cpu_qualification"] == argument and native_owner.get("marker") == case.native_marker
                       and native_owner.get("cloud_directory") == str(case.native_directory())
                       and native_owner.get("receipt_path") == str(evidence["native_submission"])
                       and native_owner.get("local_report") == str(evidence["native_business"])
                       and native_owner.get("verified_path") == str(evidence["native_verified"])
                       and native_verified.get("release_evidence") == native_owner["source_release_evidence"],
                       "Foreign native operand measurement release")
        historical = case.recording_marker == 'op1128a'
        policy = dict(allow_historical=historical, allow_cuda_compat=not historical)
        checkout = CheckoutBinding.for_task(Path(native_owner['receipt_path']).parent, task)
        native_sources = checkout.local_sources(native_sources, **policy)
    if case.cp > 1:
        from context_operands import binding
        if case.pilot_steps is None and native.get('pilot_steps') is not None:
            raise ValueError('CP rank all exchange manifest binding: wrong case or pilot native receipt at formal qualification planner')
        binding(case, native, timing.sha256(evidence["native_business"]), "all")
    if case.dense_te:
        timing.require(native_owner.get("case") == case.name, f"{case.name}: foreign native operand release owner")
    if case.dense_te:
        timing.require(all(r.get('pilot_steps') == case.pilot_steps for r in (native, native_owner, native_verified)),
                       'Native operand release belongs to a different pilot window')
    timing.require(native_owner["freeze_released"] and native_owner["owner_exit_code"] == 0
        and native_owner["terminal"]["phase"] == "Succeeded" and native_owner["image"] == IMAGE,
        "Native overlap operands must be successfully released")
    timing.require(native["execution_completed"] and native["qualified_native_operands"]
        and native["source_hashes_unchanged"] and native["case"] == case.name
        and native["total_rank_steps"] == case.world * case.steps,
        "Native overlap capture is incomplete")
    timing.require(native_verified["passed"]
        and native_verified["business_sha256"] == timing.sha256(evidence["native_business"]),
        "Native overlap release verification is stale")
    timing.require(cpu["passed"] and cpu["execution_completed"] and cpu["case"] == case.name
        and cpu["target_source"] == str(timing.TARGET)
        and all(timing.verify_hashes(timing.execution_source_hashes(cpu["source_sha256"])).values())
        and cpu["arguments"] == training_arguments(base, native if base.configuration is None else None)
        and (case.configuration is None or training_arguments(case, native) == training_arguments(case, None)),
        "Native overlap CPU preparation is incomplete or differs from the frozen command")
    if case.dense_te:
        from probe_target_model_constructors import check_recorded_attention
        check_recorded_attention(case, native, modules=False)
    for rank in range(case.world):
        case.bucket_layout(rank, native)
    prior = native_owner
    cloud = case.qualification_directory()
    output = evidence["qualification"]
    receipt = evidence["qualification_submission"]
    plan_path = task / f"{case.operand_stem}_qualification_plan_{case.operand_marker}.json"
    command = [timing.PYTHON, "-B", str(qualification_program),
        "--target-source", str(timing.TARGET), "--native-directory", str(case.native_directory()),
        "--case", case.name, "--chunk-elements", "4194304", "--output", str(cloud / "qualification.json"),
        "--local-report", str(output)]
    if case.cp > 1:
        command.extend(("--submission-plan", str(plan_path)))
    if case.pilot_steps is not None:
        command.extend(("--pilot-steps", str(case.pilot_steps)))
    if case.is_memory_pilot:
        command.extend(("--memory-marker", case.memory_marker))
    if case.recording_marker is not None:
        command.extend(("--recording-marker", case.recording_marker))
    if case.family == "qwen":
        command.extend(("--threads", "16"))
    if ring_schedule is not None:
        ring_schedule = Path(ring_schedule).resolve()
        command.extend(("--ring-schedule", str(ring_schedule)))
    paths = timing.task_module_sources([
        Path(__file__), Path(__file__).with_name("run_target_dense_overlap_qualification.py"),
        qualification_program,
    ], include_memory=case.is_memory_pilot, include_operand_pilot=case.recording_marker is not None)
    paths.update(Path(__file__).with_name(name) for name in (
        "dense_reduction_replay.py", "target_work_audit.py", "target_timing_cases.py",
        "audit_old_dense_work.py", "compare_dense_work_audits.py"))
    if ring_schedule is not None:
        paths.add(ring_schedule)
    paths.update(timing.TARGET.rglob("*.py"))
    if case.configuration is not None:
        paths.add(case.configuration.resolve())
    paths.update(Path(name) for name in native_sources)
    paths.update(Path(name) for name in cpu["source_sha256"])
    paths.update((evidence["native_submission"], evidence["native_business"], evidence["native_verified"],
                  evidence["cpu_qualification"]))
    paths = sorted(timing.execution_source_paths(paths))
    timing.verify_readable(paths)
    recipe = worker_recipe(prior, "/tmp/b3-dense-overlap-qualification", cloud, cpu=16, case=case)
    recipe += "export CUDA_VISIBLE_DEVICES=''\n"
    plan = {**case.recording_identity, "case": case.name, "marker": case.operand_marker, "image": IMAGE,
        "gpu": 0, "cpu": 16, "memory_gb": 64, "replicas": 1,
        "cloud_directory": str(cloud), "native_directory": str(case.native_directory()),
        "native_submission": str(evidence["native_submission"]),
        "native_business": str(evidence["native_business"]),
        "native_business_sha256": timing.sha256(evidence["native_business"]),
        "native_verified": str(evidence["native_verified"]),
        "cpu_qualification": str(evidence["cpu_qualification"]),
        "cpu_qualification_sha256": timing.sha256(evidence["cpu_qualification"]),
        "qualification_report": str(output), "qualification_submission": str(receipt),
        "plan_path": str(plan_path), "command": command, "recipe": recipe,
        "source_sha256": {str(path): timing.sha256(path) for path in paths},
        "scope": "CPU-only input identity and local-plus-peer reduction reconstruction; no training or timing evidence."}
    if case.context_operands or case.pilot_steps is not None:
        plan.update(pilot_steps=case.pilot_steps)
    if case.is_memory_pilot:
        from memory_pilot import operand_identity
        plan.update(operand_identity(case))
    if case.recording_marker is not None:
        manifest = CheckoutBinding.for_task(task, task).local_sources(plan['source_sha256'], **policy)
        pins = shared_pins(native_sources, include_cuda_compat=not historical)
        timing.require(historical or str(CUDA_COMPAT_LIBRARY) in pins, 'Missing native CUDA compatibility pin')
        timing.require(all(any(Path(p).is_relative_to(root) for p in pins)
                           for root in (timing.TARGET, Path(timing.PYTHON).parents[1])) and
                       shared_pins(manifest, include_cuda_compat=not historical) == pins,
                       'Qualification target/runtime pins differ from native recorder source freeze')
        config = str(case.configuration)
        timing.require(config in native_sources and native_sources[config] == manifest.get(config) ==
                       native_owner.get('configuration_sha256') == native.get('configuration_sha256'),
                       'Qualification configuration differs from the native recording')
        for script in ('run_target_overlap_operands.py', 'capture_target_native.py'):
            path = str(Path(__file__).with_name(script))
            timing.require(path in native_sources and native_sources[path] == manifest.get(path),
                           f'Missing or changed native capture program: {path}')
        timing.require(str(qualification_program.resolve()) in manifest, 'Missing qualification program')
    for path in (plan_path, receipt, output):
        timing.require(not path.exists(), "Dense overlap qualification marker already exists: " + str(path))
    return plan


def execute(plan, dry_run, resource_type, job_type, task_type, workers_type, spawn, client, reader=inspect_job):
    timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Qualification sources changed")
    timing.verify_readable(plan["source_sha256"])
    for path, digest in ((plan["native_business"], plan["native_business_sha256"]),
                         (plan["cpu_qualification"], plan["cpu_qualification_sha256"])):
        timing.require(timing.sha256(path) == digest, "Qualification prerequisite changed: " + path)
    task = Path(plan["qualification_submission"]).parent
    audit = account_gpus(client, task, requested=0, reader=reader, limit=task_gpu_limit(plan["case"]))
    command = ["/bin/bash", "-c", plan["recipe"] + "exec " + shlex.join([
        timing.PYTHON, "-u", str(Path(__file__).with_name("run_target_dense_overlap_qualification.py")),
        "--plan", plan["plan_path"]])]
    config = resource_type(cpu=plan["cpu"], gpu=0, mem_gb=plan["memory_gb"], replica=1,
        image=plan["image"], positive_tags=[], extra_requirements=[], custom_resources=[],
        mounts=list(timing.phase_m_mounts()), envs={},
        command="{COMMAND}", pull_code=False, preemptible=False,
        task_specs={"default": {"is_critical": True}})
    serialized = serialize_job(job_type, config, command)
    payload = serialized["spec"]["taskSpecs"]["default"]
    resources = payload["template"]["spec"]["containers"][0]["resources"]
    timing.require(payload["replicas"] == 1 and all(
        float(values.get("nvidia.com/gpu", 0)) == 0 for values in resources.values()),
        "CPU qualification worker unexpectedly requests a GPU")
    if dry_run:
        return {"dry_run": True, "job_created": False, "resources": resources, "command": command,
            "serialized_task": payload, "gpu_admission": audit, "plan": plan}
    require_admission(audit)
    receipt_path = Path(plan["qualification_submission"])
    receipt = dict(plan, created_at=datetime.now(timezone.utc).isoformat(), command=command,
        matrix=plan["plan_path"], matrix_sha256=timing.sha256(plan["plan_path"]),
        gpu_admission=audit, excluded_nodes=[], workers=1,
        expected_nfs=f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng",
        freeze_released=False)
    receipt.pop("source_release_evidence", None)
    receipt.pop("source_release_checked_at", None)
    receipt.pop("release_error", None)
    timing.write_json(receipt_path, receipt, exclusive=True)
    previous_wait = workers_type.wait

    def record(workers):
        receipt["name"] = workers.rjob.meta.name
        timing.write_json(receipt_path, receipt)
        return previous_wait(workers)

    workers_type.wait = record
    previous_cwd, previous_exp = Path.cwd(), os.environ.get("EXP_ID")
    owner_exit_code = 0
    try:
        os.chdir("/data/ycfeng")
        os.environ["EXP_ID"] = "target-dense-overlap-qualification"
        result = spawn(config, command=shlex.join(command), charged_group="codesign", use_image=True,
                       code_mount_point="/data/ycfeng")
        if isinstance(result, int):
            owner_exit_code = result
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
        receipt["freeze_released"] = False
        receipt.pop("source_release_evidence", None)
        receipt.pop("source_release_checked_at", None)
        receipt.pop("qualification_sha256", None)
        receipt["owner_exit_code"] = owner_exit_code
        receipt["source_hashes_unchanged"] = all(timing.verify_hashes(receipt["source_sha256"]).values())
        release_validated = False
        if "name" in receipt:
            try:
                job, replicas = reader(client, receipt["name"], replicas=True)
                phase = job["status"]["phase"]
                if phase in timing.TERMINAL_PHASES:
                    receipt["terminal"] = {"phase": phase, "replicas": replicas, **container_evidence(replicas)}
                if phase in timing.TERMINAL_PHASES:
                    release_evidence = verify_release(client, receipt, owner_exit_code, reader)
                    if owner_exit_code == 0:
                        report = json.loads(Path(plan["qualification_report"]).read_text())
                        timing.require(report["passed"] and report["execution_completed"]
                            and report["native_business_sha256"] == plan["native_business_sha256"],
                            "CPU qualification report is incomplete or bound to different operands")
                        timing.require(report.get('case') == plan['case'], 'Foreign operand qualification release')
                        if plan.get('pilot_steps') is not None:
                            from target_timing_cases import check_operand_identity
                            window = recorded_window(plan)
                            check_operand_identity(window, plan, report)
                        if get_case(plan['case']).context_operands:
                            from context_operands import admit
                            case = recorded_window(plan)
                            business = json.loads(Path(plan['native_business']).read_text())
                            admit(case, business, report, plan['native_business_sha256'], 'all')
                        timing.require(Path(plan["qualification_report"]).is_file(),
                                       "CPU qualification report is missing")
                        receipt["qualification_sha256"] = timing.sha256(plan["qualification_report"])
                        receipt["qualification_report"] = plan["qualification_report"]
                        receipt["source_release_evidence"] = release_evidence
                        release_validated = True
                if not release_validated:
                    receipt.pop("source_release_evidence", None)
                receipt["freeze_released"] = release_validated and receipt["source_hashes_unchanged"]
            except Exception as error:
                receipt["release_error"] = {"type": type(error).__name__, "message": str(error)}
        elif not receipt.get("release_error"):
            receipt["release_error"] = {"type": "RuntimeError", "message": "Qualification owner name was not recorded"}
        timing.write_json(receipt_path, receipt)
    timing.require(owner_exit_code == 0 and receipt.get("freeze_released"),
                   "Qualification worker/release failed; inspect receipt")
    return {"job_created": True, "receipt": str(receipt_path), "name": receipt["name"], "freeze_released": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="dense_overlap")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--ring-schedule", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--recording-marker")
    options = parser.parse_args()
    if options.prepare:
        plan = prepare_plan(options.case, ring_schedule=options.ring_schedule, pilot_steps=options.pilot_steps, recording_marker=options.recording_marker)
        timing.write_json(Path(plan["plan_path"]), plan, exclusive=True)
        print(json.dumps({"plan": plan["plan_path"], "gpu": 0, "cpu": plan["cpu"],
                          "output": plan["qualification_report"]}, indent=2))
        return 0
    case = get_case(options.case).operand_window(options.pilot_steps, recording_marker=options.recording_marker)
    plan_path = (options.plan or Path(case.evidence()["qualification_submission"].parent
        / f"{case.operand_stem}_qualification_plan_{case.operand_marker}.json")).resolve()
    plan = json.loads(plan_path.read_text())
    timing.require(plan["plan_path"] == str(plan_path), "Qualification plan path changed")
    if options.recording_marker is not None or plan.get('recording_marker') is not None:
        timing.require(recorded_window(plan) == case and plan['marker'] == case.operand_marker,
                       'Qualification plan belongs to a different recording')
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    result = execute(plan, options.dry_run, ResourceConfig, RJob, Task, RJobWorkers,
                     spawn_tasks, get_rjob_client())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
