"""Prepare or submit source-bound native overlap operands using the Dense lifecycle."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from capture_target_native import rank_sources
from prepare_target_overlap_cpu import DENSE_ARGUMENT_SOURCE, native_arguments, prepared_rank_matches
from release_target_dense_timing_matrix import verify_release
from run_target_overlap_operands import capture_command
from submit_target_dense_timing_matrix import inspect_job, worktree_roots
from target_timing_admission import require_staged_budget
from submit_target_native_timing import MOUNTS, execute
import target_dense_timing_matrix as timing
from target_timing_cases import CASES, IMAGE, get_case, recorded_window, training_arguments, worker_recipe


TARGET_COMMIT = "685fb8bd970185e9ac3283fe32a5d6667bf4b268"
RECIPE_RECEIPT = timing.ORIGINAL / "target_dense_operand_submission_1115fk.json"


def validate_control_readiness(case, readiness, qualification_path, *, window=None):
    from target_timing_cases import check_operand_identity
    check_operand_identity(window or case, readiness)
    from probe_target_model_constructors import expected_control, te_stage_matches
    timing.require(readiness.get('case', case.name) == case.name, 'Foreign CPU readiness case')
    if window and window.recording_marker is not None:
        timing.require(readiness.get("pilot_steps") == window.steps, "Foreign measurement readiness window")
    if case.context_operands:
        expected_steps = window.steps if window and window.operand_purpose else None
        timing.require(readiness.get('pilot_steps') == expected_steps,
                       'CP rank all exchange readiness: wrong pilot window in CPU readiness')
        timing.require(readiness.get('context_operand_gates') == case.context_operands,
                       f'CP rank all exchange readiness: formal CPU gates required for {case.name} '
                       '(case-bound structural capture and BF16 wire qualification/replay checks)')
        from fit_wire_preparation import check_wire_proof
        check_wire_proof(case, readiness)
    if window and window.is_memory_pilot:
        from memory_pilot import check_argument_source
        check_argument_source(window, readiness, qualification_path)
    arguments = training_arguments(case, None)
    constructors = readiness["constructors"]
    stages = constructors["stages"]
    native = readiness["native_cpu_preparation"]
    timing.require(readiness["passed"] and readiness["execution_completed"] and readiness["case"] == case.name
        and readiness["target_commit"] == TARGET_COMMIT and Path(readiness["target_source"]).resolve() == timing.TARGET
        and native["passed"] and native["ranks"] == case.world and Path(native["report"]).resolve() == qualification_path
        and native["report_sha256"] == timing.sha256(qualification_path)
        and readiness["capture_fixture"]["passed"] and readiness["replay"]["passed"]
        and constructors["passed"] and constructors["execution_completed"] and constructors["case"] == case.name
        and constructors["arguments"] == arguments
        and constructors["resolved_configuration"] == expected_control(case)
        and [s["rank"] for s in stages] == list(range(case.world)) and all(
            te_stage_matches(s, case, s["rank"], arguments) for s in stages),
        "CPU readiness lacks case-bound Dense TE constructors, capture or replay")
    if case.pp > 2:
        timing.require(readiness['replay'].get('pipeline_receives_by_stage') == [
            2 * case.pipeline_receives_per_step(case.stage_ranks(i)[0]) for i in range(case.pp)],
            f'{case.name}: missing exact two-step CPU replay of both interior pipeline boundaries')
    hashes = timing.execution_source_hashes(readiness["source_sha256"])
    required = (qualification_path, case.configuration.resolve(), Path(__file__).with_name("probe_target_model_constructors.py"),
                timing.TARGET / "pretrain_gpt.py", timing.TARGET / "megatron/core/extensions/transformer_engine.py")
    timing.require(all(str(path) in hashes for path in required) and all(timing.verify_hashes(hashes).values()),
                   "CPU readiness sources missing or changed")


def validate_cpu_manifest(case, qualified, pinned):
    """Require the inventories the CPU writers emit, at their original checkout paths."""
    aggregate = timing.execution_source_hashes(qualified.get('source_sha256', {}))
    timing.require(isinstance(aggregate, dict) and aggregate, 'CPU aggregate source manifest missing or empty')
    relative = Path('tests/integration/megatron_fidelity')
    capture = relative / 'capture_target_native.py'
    roots = [timing.ROOT] if str(timing.ROOT / capture) in aggregate else worktree_roots()
    producers = [root for root in roots if str(root / capture) in aggregate]
    timing.require(len(producers) == 1, 'CPU aggregate source manifest lacks a unique capture checkout')
    root, = producers
    integration = root / relative
    frozen = (DENSE_ARGUMENT_SOURCE if case.name == "dense" else
              integration / case.configuration.parent.name / case.configuration.name)
    target = {path: digest for path, digest in pinned.items() if Path(path).is_relative_to(timing.TARGET)}
    extensions = [path for path in target if Path(path).parent == timing.TARGET / 'megatron/core/datasets'
                  and Path(path).match('helpers_cpp.*.so')]
    timing.require(len(extensions) == 1, 'CPU pinned dataset extension inventory missing or ambiguous')
    expected_rank = {str(path) for path in rank_sources(root, timing.TARGET, case)} | set(extensions)
    expected = expected_rank | set(target) | {str(frozen), str(integration / 'prepare_target_overlap_cpu.py'),
                                              str(integration / 'target_timing_cases.py')}
    timing.require(set(aggregate) == expected, f'CPU aggregate source manifest differs: {sorted(expected ^ set(aggregate))}')
    timing.require(aggregate[str(frozen)] == timing.sha256(DENSE_ARGUMENT_SOURCE if case.name == "dense" else case.configuration)
                   and all(aggregate[path] == digest for path, digest in target.items()),
                   'CPU aggregate source manifest differs from frozen arguments or pinned target')
    if case.name == "dense":
        for name, digest in aggregate.items():
            path = Path(name)
            if path.is_relative_to(root) and path.suffix == ".py":
                timing.require(timing.sha256(timing.ROOT / path.relative_to(root)) == digest,
                               f"Dense CPU argument source differs from the recorder: {path.relative_to(root)}")
    for rank, row in enumerate(qualified['prepared_ranks']):
        manifest = row.get('source_sha256')
        timing.require(isinstance(manifest, dict), f'CPU rank {rank} source manifest missing')
        timing.require(set(manifest) == expected_rank,
                       f'CPU rank {rank} source manifest differs: {sorted(expected_rank ^ set(manifest))}')
        timing.require(all(aggregate[path] == digest for path, digest in manifest.items()),
                       f'CPU rank {rank} source manifest disagrees with aggregate')


def prepare_plan(case, qualification_path, task=None, *, exchanges=False, pilot_steps=None, memory_marker=None, recording_marker=None):
    case = get_case(case)
    timing.require(case.name == "dense" or case.configuration is not None, "Native operands require a frozen configuration")
    if pilot_steps is not None and exchanges:
        raise ValueError("A structural trace cannot record pilot operands")
    window = case.operand_window(pilot_steps, memory_marker=memory_marker, recording_marker=recording_marker)
    if exchanges:
        timing.require(case.dense_te and case.cp > 1 and case.world == case.cp * case.pp
            and case.tp == case.ep == 1 and not case.overlap_grad_reduce,
            "Structural CP capture requires dense TE, TP1/DP1/EP1 without gradient overlap")
    task = Path(task or timing.TASK).resolve()
    qualification_path = Path(qualification_path).resolve()
    timing.require(qualification_path.is_file(), f"{case.name}: missing all-rank CPU argument qualification: {qualification_path}")
    if recording_marker is not None:
        from target_timing_cases import fit_cpu_paths
        expected_arg, _ = fit_cpu_paths(case.name, recording_marker=recording_marker)
        timing.require(qualification_path == expected_arg.resolve(), 'Foreign measurement argument receipt')
    if case.name == "dense":
        timing.require(qualification_path.name == case.evidence(task)["cpu_qualification"].name,
                       "Dense CPU argument receipt differs from the registered recorder filename")
    qualified = json.loads(qualification_path.read_text())
    if recording_marker is not None or "recording_marker" in qualified:
        from target_timing_cases import check_operand_identity
        check_operand_identity(window, qualified)
    if case.context_operands:
        timing.require(qualified.get('pilot_steps') is None, 'CP rank all exchange readiness: pilot input is not formal evidence')
    timing.require(qualified.get('case') == case.name, 'CPU qualification differs from the registered native operand case')
    arguments = native_arguments(case)
    timing.require(qualified["passed"] and qualified["execution_completed"]
        and qualified["target_commit"] == TARGET_COMMIT
        and Path(qualified["target_source"]).resolve() == timing.TARGET
        and qualified["world_size"] == case.world and qualified["arguments"] == arguments
        and qualified["bucket_size"] == case.bucket_size
        and qualified["native_deterministic_backward"] is case.deterministic_backward,
        "CPU qualification differs from the registered native operand case")
    ranks = qualified["prepared_ranks"]
    timing.require(len(ranks) == case.world and all(prepared_rank_matches(case, rank, row, arguments)
        for rank, row in enumerate(ranks)), "CPU qualification omits or changes a case rank")
    measurement = window.recording_marker is not None
    if measurement:
        from operand_pilot_bounds import shared_pins
        from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, CheckoutBinding, verify_cuda_compat_loader
        recipe_receipt = timing._checked_local_source(get_case('dense_te_cp1').evidence(timing.TASK)['native_submission'])
    else:
        recipe_receipt = RECIPE_RECEIPT
    prior = json.loads(recipe_receipt.read_text())
    validate_cpu_manifest(case, qualified, prior["source_sha256"])
    qualified_sources = timing.execution_source_hashes(qualified["source_sha256"])
    timing.require(qualified_sources and all(timing.verify_hashes(qualified_sources).values()),
                   "CPU qualified source changed")
    timing.require(prior["freeze_released"] and prior["owner_exit_code"] == 0
        and prior["terminal"]["phase"] == "Succeeded" and prior["image"] == IMAGE
        and prior["target_commit"] == TARGET_COMMIT, "Original Dense native recipe is not released/qualified")
    # Reuse the installed native runtime, not old operands or historical observer sources.
    prior_sources = timing.execution_source_hashes(prior["source_sha256"])
    runtime = {name: digest for name, digest in prior_sources.items()
               if Path(name).is_relative_to("/data/ycfeng/envs")}
    if measurement:
        verify_cuda_compat_loader()
        canonical = {}
        for name, digest in runtime.items():
            path = Path(name).resolve(strict=True)
            timing.require(path.is_file() and not path.is_symlink()
                           and (path.is_relative_to(Path(timing.PYTHON).parents[1]) or path == CUDA_COMPAT_LIBRARY),
                           f'Unsupported Dense runtime file: {path}')
            timing.require(str(path) not in canonical, f'Duplicate Dense runtime file: {path}')
            canonical[str(path)] = digest
        timing.require(str(CUDA_COMPAT_LIBRARY) in canonical, 'Missing Dense CUDA compatibility library')
        runtime = canonical
    timing.require(all(timing.verify_hashes(runtime).values()), "Qualified Dense runtime changed")
    paths = timing.task_module_sources([Path(__file__), Path(__file__).with_name("run_target_overlap_operands.py")],
                                      include_memory=window.is_memory_pilot,
                                      include_operand_pilot=window.recording_marker is not None)
    paths.update(timing.TARGET.rglob("*.py"))
    paths.update(timing.ROOT / "megatron/profiler" / name
                 for name in ("cmd.py", "core020_capture.py", "core020_process_groups.py"))
    paths.update(((DENSE_ARGUMENT_SOURCE if case.name == "dense" else case.configuration).resolve(), qualification_path))
    if measurement:
        paths.add(timing._checked_local_source(Path(__file__).with_name('operand_pilot_costs.py')))
    else:
        paths.add(RECIPE_RECEIPT)
    paths.update(Path(name) for name in qualified_sources)
    paths.update(Path(name) for name in runtime)
    if window.requires_attention_readback:
        packages = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
        extensions = list((packages / 'transformer_engine/wheel_lib').glob('transformer_engine_torch*.so'))
        timing.require(len(extensions) == 1 and extensions[0].is_file(), 'Missing or ambiguous TE optimizer extension')
        paths.add(extensions[0].resolve(strict=True))
        paths.update(packages / name for name in (
            'torch/distributed/distributed_c10d.py',
            'transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py',
            'transformer_engine/pytorch/optimizers/fused_adam.py',
            'transformer_engine/pytorch/optimizers/multi_tensor_apply.py'))
    if exchanges:
        from probe_target_model_constructors import expected_control
        paths.update(timing.ROOT / 'megatron-sim-engine/src/core' / name for name in
                     ('context_trace.py', 'context_attention.py', 'megatron_trace.py', 'static_graphs/parallel_group_manager.py',
                      'static_graphs/rank_manager.py', 'static_graphs/sim_parallel_state.py'))
        paths.add(timing.ROOT / 'megatron-sim-engine/src/utils/message_size_calculator.py')
        expected = expected_control(case)
        timing.require(expected["bf16"] and not (expected["fp16"] or expected["sequence_parallel"]
            or expected["use_distributed_optimizer"]) and expected["seq_length"] % (2 * case.cp) == 0
            and all(row["context_attention"]["cp_comm_type"] == "p2p" for row in ranks),
            "Structural CP capture requires BF16 p2p and a sequence divisible by twice CP")
        # The installed TE and Torch primitives are actual sources of this measurement.
        packages = Path(timing.PYTHON).parents[1] / "lib/python3.12/site-packages"
        paths.update(packages / name for name in (
            "transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py",
            "torch/distributed/distributed_c10d.py"))
        paths.add(Path(__file__).with_name("capture_target_native.py"))
    elif case.dense_te:
        readiness_path = window.evidence(task)["readiness"]
        if pilot_steps is not None and not case.context_operands:
            from target_timing_cases import fit_cpu_paths
            _, readiness_path = fit_cpu_paths(case.name, memory_marker=memory_marker, recording_marker=recording_marker)
        timing.require(readiness_path.is_file(), f"{case.name}: missing case-bound CPU operand readiness: {readiness_path}")
        readiness = json.loads(readiness_path.read_text())
        validate_control_readiness(case, readiness, qualification_path, window=window if window.operand_purpose else None)
        paths.update([readiness_path, *(Path(name) for name in readiness["source_sha256"])])
    cp_sources = None
    if case.cp > 1 and not exchanges:
        from context_operands import protocol, source_paths
        cp_paths = source_paths(case, timing.TARGET, Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages')
        cp_sources = {str(p): timing.sha256(p) for p in cp_paths}
        timing.require(all(readiness['source_sha256'].get(p) == d for p, d in cp_sources.items()),
                       'CP operand CPU gates exercised different sources')
        paths.update(cp_paths)
    case = window
    arguments = native_arguments(case)
    paths = timing.execution_source_paths(paths)
    timing.verify_readable(paths)
    native_stem = f"{case.prefix}_exchanges" if exchanges else case.native_stem
    stem = f"{native_stem}_{case.native_marker}"
    cloud = timing.CLOUD / (f"target_dense_operands_{case.native_marker}" if case.name == "dense" else stem)
    recipe = worker_recipe(prior, f"/tmp/b3-{case.world}", cloud, 8, case=case)
    if exchanges or case.cp > 1:
        timing.require("export CUDA_DEVICE_MAX_CONNECTIONS=1" in recipe.splitlines(),
                       "Native H800 CP recipe requires CUDA_DEVICE_MAX_CONNECTIONS=1")
    if case.deterministic_backward:
        # Preserve the established Qwen deterministic train_step runtime.
        recipe += "export CUBLAS_WORKSPACE_CONFIG=:4096:8\n"
    resource_stage = ("structural_exchange_capture" if exchanges else
                      "operand_diagnostic" if (pilot_steps is not None or window.recording_marker is not None
                          or window.is_memory_pilot or window.operand_purpose) else "formal_operands")
    plan = {**case.recording_identity, "case": case.name, "marker": case.native_marker, "target_commit": TARGET_COMMIT,
        "resource_stage": resource_stage, "resource_allocation_id": "whole",
        "target_source": str(timing.TARGET), "image": IMAGE, "gpu": case.world, "cpu": 8 * case.world,
        "memory_gb": 256, "mounts": MOUNTS, "cloud_directory": str(cloud),
        "cpu_qualification": str(qualification_path), "qualification_sha256": timing.sha256(qualification_path),
        "configuration_sha256": None if case.name == "dense" else timing.sha256(case.configuration),
        "commands": [{"case": case.name, "world_size": case.world, "steps": int(arguments[arguments.index("--train-iters") + 1]),
            "microbatches": case.microbatches, "directory": str(cloud),
            "training_arguments": arguments, "command": capture_command(case, timing.TARGET, cloud, exchanges=exchanges)}],
        "source_sha256": {str(path): timing.sha256(path) for path in sorted(paths)},
        "plan_path": str(task / f"{stem}_plan.json"),
        "receipt_path": str(task / f"{native_stem}_submission_{case.native_marker}.json"),
        "local_report": str(task / f"{native_stem}_business_{case.native_marker}.json"),
        "verified_path": str(task / f"{stem}_verified.json"),
        "recipe": recipe,
        "scope": "Native initialization, RNG, PP/reduction and applicable TP/EP/MoE operands; native DDP layout authority. Diagnostic copies/waits; no timing or replay qualification."}
    if exchanges:
        plan.update(capture_exchanges=True, scope="One native training run, final step traced. "
                    "CP launch endpoints and dense bucket membership; no operand qualification or timing claim.")
    elif case.dense_te:
        plan.update(readiness=str(readiness_path), readiness_sha256=timing.sha256(readiness_path),
                    scope="Diagnostic native Dense TE initialization, work/state, PP and reduction operands; no timing.")
    if case.pilot_steps is not None:
        plan["pilot_steps"] = case.pilot_steps
    if case.is_memory_pilot:
        from memory_pilot import operand_identity
        plan.update(operand_identity(case))
    if case.requires_attention_readback:
        plan['attention_environment'] = case.attention_environment
    if cp_sources is not None:
        plan.update(pilot_steps=case.pilot_steps, context_registration=protocol(case).registration,
                    context_source_sha256=cp_sources,
                    scope='Native CP operand pilot; strict replay only.' if case.pilot_steps else
                          'Formal native CP operand recording; CPU wire qualification required before replay.')
    if measurement:
        manifest = plan['source_sha256']
        CheckoutBinding.for_task(task, task).local_sources(manifest, allow_cuda_compat=True)
        pins = shared_pins(manifest, include_cuda_compat=True)
        timing.require(str(CUDA_COMPAT_LIBRARY) in pins and all(timing.verify_hashes(pins).values()),
                       'Incomplete or changed recording runtime')
        plan.update(formal_eligible=False, scope='Two-step deterministic operand recording for strict replay and '
                    'cold cost probes only; no formal timing or replay qualification.')
    for key in ("plan_path", "receipt_path", "local_report", "verified_path"):
        timing.require(not Path(plan[key]).exists(), "Native operand marker already exists: " + plan[key])
    return plan


def release_operands(client, receipt, owner_exit_code, reader=inspect_job):
    receipt["freeze_released"] = False
    receipt.pop("source_release_evidence", None)
    receipt.pop("source_release_checked_at", None)
    receipt.pop("release_error", None)
    evidence = verify_release(client, receipt, owner_exit_code, reader)
    job, _ = reader(client, receipt["name"], replicas=True)
    payload = job["spec"]["taskSpecs"]["default"]
    resources = payload["template"]["spec"]["containers"][0]["resources"]
    timing.require(payload["replicas"] == 1 and all(
        float(values.get("nvidia.com/gpu", 0)) == receipt["gpu"] for values in resources.values()),
        "Native operand GPU allocation changed")
    timing.require("/mnt/codesign-exp" in json.dumps(job["spec"]), "Native operand cloud mount absent")
    if owner_exit_code == 0:
        business = json.loads(Path(receipt["local_report"]).read_text())
        case = recorded_window(receipt)
        if case.name == "dense":
            plan = json.loads(Path(receipt["matrix"]).read_bytes())
            arguments = plan["cpu_qualification"]
            timing.require(plan["marker"] == receipt["marker"] == case.native_marker
                           and Path(arguments).name == case.evidence()["cpu_qualification"].name
                           and arguments == receipt["cpu_qualification"] == business.get("configuration_report")
                           and plan["qualification_sha256"] == plan["source_sha256"].get(arguments)
                           == receipt.get("qualification_sha256") == business.get("configuration_report_sha256")
                           == timing.sha256(arguments), "Dense worker arguments differ from the frozen recording plan")
        if receipt.get("capture_exchanges"):
            timing.require(not business["qualified_native_operands"] and business["exchanges"]["matched_transfers"] > 0,
                           "Native CP trace lacks matched transfers")
        else:
            timing.require(business["qualified_native_operands"], "Native operands not qualified")
        timing.require(business["execution_completed"]
            and business["source_hashes_unchanged"] and business["case"] == case.name
            and business["total_rank_steps"] == case.world * receipt["commands"][0]["steps"]
            and [row["rank"] for row in business["ranks"]] == list(range(case.world)),
            "Native operand release requires all case rank-steps")
        for rank in range(case.world):
            case.bucket_layout(rank, business)
        verified = {"passed": True, "business_sha256": timing.sha256(receipt["local_report"]),
            "release_evidence": evidence}
        if case.dense_te:
            from probe_target_model_constructors import check_recorded_attention
            check_recorded_attention(case, business, modules=False)
            for row in business['ranks']:
                check_recorded_attention(case, row)
        if case.pilot_steps is not None:
            timing.require(business.get("pilot_steps") == case.pilot_steps, "Native operand pilot window changed")
            verified["pilot_steps"] = case.pilot_steps
        if case.recording_marker is not None:
            from target_timing_cases import check_operand_identity
            check_operand_identity(case, receipt, business)
            verified.update(case.recording_identity)
        if case.is_memory_pilot:
            from memory_pilot import check_operand_identity, operand_identity
            check_operand_identity(case, receipt, business)
            verified.update(operand_identity(case))
        if case.context_operands and not receipt.get('capture_exchanges'):
            from context_operands import binding, need
            binding(case, business, verified['business_sha256'], 'all')
            need(business['context_source_sha256'] == receipt.get('context_source_sha256'), 'all',
                 'manifest binding', 'native sources differ from plan')
            verified['pilot_steps'] = case.pilot_steps
        if case.overlap_grad_reduce:
            verified["bucket_layout_source"] = "native_grad_data_tensor_identity"
        destination = Path(receipt["verified_path"])
        if destination.exists():
            timing.require(json.loads(destination.read_text()) == verified, "Native operand verification changed")
        else:
            timing.write_json(destination, verified, exclusive=True)
    if owner_exit_code == 0:
        receipt.update(freeze_released=True, owner_exit_code=owner_exit_code, source_release_evidence=evidence,
                       source_release_checked_at=datetime.now(timezone.utc).isoformat())
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[name for name, case in CASES.items() if name == "dense" or case.configuration is not None], required=True)
    parser.add_argument("--cpu-qualification", type=Path, required=True)
    parser.add_argument("--capture-exchanges", action="store_true")
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--recording-marker")
    parser.add_argument("--plan-only", action="store_true", help="Build the source-bound plan without a platform client")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--release-owner-exit-code", type=int)
    options = parser.parse_args()
    if options.plan_only:
        plan = prepare_plan(options.case, options.cpu_qualification, exchanges=options.capture_exchanges, pilot_steps=options.pilot_steps, recording_marker=options.recording_marker)
        print(json.dumps(plan, indent=2))
        return 0
    if options.release_owner_exit_code is not None:
        timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
        from steptron.utils.stepmind import get_rjob_client
        case = get_case(options.case).operand_window(options.pilot_steps, recording_marker=options.recording_marker)
        path = (timing.TASK / f"{case.prefix}_exchanges_submission_{case.native_marker}.json"
                if options.capture_exchanges else case.evidence()["native_submission"])
        receipt = json.loads(path.read_text())
        try:
            result = release_operands(get_rjob_client(), receipt, options.release_owner_exit_code)
        except Exception as error:
            receipt["freeze_released"] = False
            receipt.pop("source_release_evidence", None)
            receipt.pop("source_release_checked_at", None)
            receipt["release_error"] = {"type": type(error).__name__, "message": str(error)}
            timing.write_json(path, receipt)
            raise
        timing.write_json(path, receipt)
    else:
        plan = prepare_plan(options.case, options.cpu_qualification, exchanges=options.capture_exchanges,
                            pilot_steps=options.pilot_steps, recording_marker=options.recording_marker)
        authorization = None if options.dry_run else require_staged_budget(
            plan, plan["resource_stage"], plan["resource_allocation_id"], 0, timing.TASK)
        timing.require(os.environ.get("STEPMIND_BACKEND") == "rjob", "Use personal StepMind RJobBackend")
        from brainpp.rjob.struct import Task
        from steptron.exp.base_exp import ResourceConfig
        from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
        from steptron.utils.stepmind_control import RJobWorkers
        result = execute(plan, options.dry_run, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks,
            get_rjob_client(), worker_entry="run_target_overlap_operands.py", release=release_operands,
            staged_authorization=authorization)
    print(json.dumps(result, indent=2))
    return 2 if result.get("gpu_admission", {}).get("blockers") else 0


if __name__ == "__main__":
    raise SystemExit(main())
