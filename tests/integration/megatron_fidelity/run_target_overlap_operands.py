"""Publish native overlap operands and authoritative per-rank DDP bucket layouts."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_target_overlap_cpu import native_arguments
from run_target_qwen_native_work import inspect_case as inspect_qwen_case
import target_dense_timing_matrix as timing
from target_timing_cases import get_case, recorded_window, check_operand_identity, training_arguments


def capture_command(case, target, directory, *, exchanges=False):
    """Reuse Dense's torchrun/native audit and Qwen's existing parallel wrapper."""
    case = get_case(case)
    entry = Path(__file__).with_name("capture_target_native.py")
    extra = []
    if case.family == "qwen":
        entry = entry.with_name("capture_target_qwen_parallel_inputs.py")
        extra = ["--parallel-input-directory", str(Path(directory) / "parallel")]
        if case.deterministic_backward:
            extra.append("--deterministic-backward")
    if case.pilot_steps is not None:
        extra.extend(("--pilot-steps", str(case.pilot_steps)))
    if case.is_memory_pilot:
        extra.extend(('--memory-marker', case.memory_marker))
    if case.recording_marker is not None:
        extra.extend(('--recording-marker', case.recording_marker))
    argv = native_arguments(case)
    steps = int(argv[argv.index("--train-iters") + 1])
    observation = (["--warmup-steps", str(steps - 1), "--timing-mode", "on"] if exchanges else
                   ["--warmup-steps", "5", "--timing-mode", "off", "--audit-work"])
    return [timing.PYTHON, "-B", "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node", str(case.world), str(entry), *extra,
        "--target-source", str(target), "--output-directory", str(Path(directory) / "samples"),
        *observation, *(["--case", case.name] if case.configuration is not None else []), *argv]


def inspect_rank(case, directory, rank):
    """Validate complete native work and one exact reduction for every bucket/step."""
    case = get_case(case)
    directory = Path(directory)
    path = directory / "samples/audit" / f"rank{rank}.json"
    audit = json.loads(path.read_text())
    timing.require(audit["execution_completed"] and audit["optimizer_norms_finite"]
        and audit["logical_rank"] == rank
        and len(audit["steps"]) == case.steps and audit["parameter_shapes"] and audit["initial_rng_state"],
        "Incomplete native overlap rank work: " + str(path))
    if case.name == "dense":
        from target_dataloader_flags import native_record
        native_record(rank, audit)
    else:
        timing.require(audit["case"] == case.name and audit["overlap_grad_reduce"] is case.overlap_grad_reduce
            and audit["ddp_bucket_size"] == case.bucket_size, "Native rank belongs to another configuration")
    layout = audit.get("bucket_layout", [])
    if case.overlap_grad_reduce:
        timing.require(audit["bucket_layout_source"] == "native_grad_data_tensor_identity" and layout
                       and all(rank in row["group_ranks"] for row in layout),
                       "Native bucket layout is empty or has incorrect participants")
    if case.dense_te:
        from probe_target_model_constructors import expected_control, te_stage_matches
        timing.require(not layout and audit["resolved_configuration"] == expected_control(case)
            and te_stage_matches(audit["model_stage"] | {"attention_setting": audit["attention_setting"]},
                                 case, rank, training_arguments(case, None)),
            "Native training did not observe the registered Dense TE configuration and stage")
    identity = lambda row: json.dumps(row, sort_keys=True)
    expected_buckets = Counter(map(identity, layout))
    timing.require(all(count == 1 for count in expected_buckets.values()), "Duplicate native layout bucket")
    initial = Path(audit["initial_state"]["path"])
    timing.require(initial.stat().st_size == audit["initial_state"]["bytes"], "Incomplete native initialization")
    steps = []
    if case.cp > 1:
        from context_operands import check_step, protocol, expected_sends, send_inventory
        cp = protocol(case)
    for ordinal, step in enumerate(audit["steps"]):
        timing.require([step[name] for name in ("forward_count", "backward_count", "finalization_count", "optimizer_count")]
            == [case.microbatches, case.microbatches, 1, 1]
            and len(step["pipeline"]) == len(step["batches"]) == case.microbatches,
            "Incomplete native overlap step")
        timing.require(step["optimizer"]["update_successful"] and step["optimizer"]["grad_norm_finite"],
                       "Native overlap optimizer did not complete a finite update")
        if case.family == "dense" and not case.dense_te:
            timing.require(step["optimizer"]["unscale_calls_total"] == ordinal + 1
                and step["optimizer"]["scaler_updates"] == [False] * (ordinal + 1),
                "Native Dense loss scaling differs from the original operand capture")
        elif case.dense_te:
            timing.require(step["optimizer"]["unscale_calls_total"] == 0 and step["optimizer"]["scaler_updates"] == []
                           and step["optimizer"]["loss_scale"] == 1.0, "BF16 control unexpectedly used loss scaling")
        for field in ("pre_dp_grads", "post_dp_grads", "grads_before_optimizer", "optimizer_state",
                      "model_weights_after_optimizer", "rng_before_step", "rng_after_step"):
            timing.require(step[field], "Missing native state boundary: " + field)
        reduction = json.loads(Path(step["native_reduction_inputs"]).read_text())
        timing.require(reduction["completed"] and (reduction["rank"], reduction["step"]) == (rank, ordinal)
            and len(reduction["records"]) == step["collective_count"] and reduction["records"],
            "Incomplete native reduction manifest")
        buckets = []
        for index, record in enumerate(reduction["records"]):
            timing.require((record["ordinal"], record["rank"], record["step"]) == (index, rank, ordinal)
                and rank in record["members"] and record["input_identity"] and record["output_identity"]
                and Path(record["path"]).stat().st_size == record["bytes"], "Incomplete native reduction operand")
            if record.get("ddp_bucket"):
                metadata = record["ddp_bucket_metadata"]
                timing.require(record["members"] == metadata["group_ranks"], "Bucket collective participants differ")
                buckets.append(identity(metadata))
        timing.require(Counter(buckets) == expected_buckets
            and step.get("ddp_bucket_collectives", 0) == len(layout), "Missing, duplicate or changed native bucket reduction")
        pipeline_count = pipeline_bytes = 0
        for microbatch, boundary in enumerate(step["pipeline"]):
            timing.require(boundary["microbatch"] == microbatch and boundary["output"] is not None,
                           "Incomplete native pipeline boundary")
            for prefix, field in (("activation", "input"), ("grad", "output_gradient")):
                operand = directory / "samples/audit/pipeline" / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
                timing.require(operand.is_file() == (boundary[field] is not None), "Missing native pipeline operand")
                pipeline_count += int(operand.is_file())
                if (case.context_operands or case.recording_marker is not None) and operand.is_file():
                    pipeline_bytes += operand.stat().st_size
        steps.append({"ordinal": ordinal, **({"step": ordinal} if case.name == "dense" else {}),
            "reductions": len(reduction["records"]),
            "ddp_bucket_collectives": len(buckets), "pipeline_operands": pipeline_count})
        if case.recording_marker is not None:
            steps[-1]['reduction_operand_bytes'] = [r['bytes'] for r in reduction['records']]
            steps[-1]['operand_file_bytes'] = dict(cp=0, pipeline=pipeline_bytes,
                                                   reduction=sum(r['bytes'] for r in reduction['records']))
        if case.cp > 1:
            writer = step['context_writer']
            counts = send_inventory(expected_sends(cp, rank, ordinal))
            timing.require(all(writer.get(k) == v for k, v in counts.items()), 'Incorrect CP writer bytes or handles')
            steps[-1].update(context_writer=writer, operand_file_bytes={
                'cp': writer['bytes'], 'pipeline': pipeline_bytes,
                'reduction': sum(record['bytes'] for record in reduction['records'])})
            steps[-1]['context_sha256'] = check_step(cp, rank, ordinal, step.get('context_exchanges', []))
            timing.require(isinstance(step.get('returned_loss'), dict) and bool(step['returned_loss']) ==
                           (rank in case.stage_ranks(case.pp - 1)), f'CP rank {rank} step {ordinal} missing returned loss')
    return {"rank": rank, "report": str(path), "report_sha256": timing.sha256(path),
        **({"attention_setting": audit["attention_setting"]} if case.dense_te else {}),
        **({'operand_writes': audit['operand_writes'], 'model_stage': audit['model_stage'], 'audit_bytes': path.stat().st_size}
           if case.recording_marker is not None else {}),
        "bucket_layout": layout, "initial_state": audit["initial_state"], "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    options = parser.parse_args()
    plan = json.loads(options.plan.read_text())
    receipt = json.loads(Path(plan["receipt_path"]).read_text())
    timing.require(timing.sha256(options.plan) == receipt["matrix_sha256"], "Operand plan/receipt binding changed")
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Native operand source changed")
    case = recorded_window(plan)
    check_operand_identity(case, plan, receipt)
    cloud = Path(plan["cloud_directory"])
    cloud.relative_to(timing.CLOUD)
    if case.name == "dense":
        timing.require(plan["marker"] == receipt["marker"] == case.native_marker and cloud == case.native_directory(),
                       "Dense operand store differs from the registered recorder")
    if case.recording_marker is not None:
        from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, verify_cuda_compat_loader
        timing.require(cloud == case.native_directory(), "Foreign measurement store")
        timing.require(str(CUDA_COMPAT_LIBRARY) in plan['source_sha256'], 'Missing worker CUDA compatibility pin')
        verify_cuda_compat_loader()
    import torch
    devices = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
    timing.require(torch.cuda.device_count() == case.world and len(devices) == case.world
        and all("H800" in device for device in devices), "Native operand worker needs every case H800")
    node = os.environ.get("KUBEBRAIN_NODE_NAME")
    timing.require(node and node not in receipt["excluded_nodes"], "Native worker node missing/excluded")
    exchanges = plan.get("capture_exchanges", False)
    command = capture_command(case, plan["target_source"], cloud, exchanges=exchanges)
    timing.require(len(plan["commands"]) == 1 and command == plan["commands"][0]["command"], "Native operand command changed")
    report = {**case.recording_identity, "case": case.name, "execution_completed": False, "qualified_native_operands": False,
        "configuration_report": plan["cpu_qualification"], "configuration_report_sha256": plan["qualification_sha256"],
        "configuration_sha256": plan["configuration_sha256"], "target_commit": plan["target_commit"],
        "deterministic_backward": case.deterministic_backward, "worker_node": node,
        "python": sys.version, "torch": torch.__version__, "worker_h800": devices,
        "commands": [dict(plan["commands"][0])], "scope": plan["scope"]}

    if case.name == "dense":
        report["command"] = command
    if case.pilot_steps is not None:
        report["pilot_steps"] = case.pilot_steps
        if case.recording_marker is not None and not exchanges:
            report['formal_eligible'] = False
    if case.cp > 1 and not exchanges:
        report.update(context_source_sha256=plan['context_source_sha256'], context_registration=plan['context_registration'],
                      pilot_steps=case.pilot_steps)

    environment = os.environ.copy()
    if case.is_memory_pilot:
        from memory_pilot import operand_identity
        report.update(operand_identity(case))
    if case.requires_attention_readback or 'attention_environment' in plan:
        timing.require(plan.get('attention_environment') == case.attention_environment, 'Foreign recorder attention setting')
    if case.dense_te:
        from probe_target_model_constructors import checked_attention
        report['attention_setting'] = checked_attention(case)
        observed = report['attention_setting']['environment']
        timing.require(environment.get('NVTE_ALLOW_NONDETERMINISTIC_ALGO') == observed and
                       plan.get('attention_environment', observed) == observed,
                       'Child attention environment differs from recorder')

    def save(*, exclusive=False):
        for destination in (cloud / "business.json", Path(plan["local_report"])):
            timing.write_json(destination, report, exclusive=exclusive)

    cloud.mkdir(parents=True, exist_ok=False)
    save(exclusive=True)
    try:
        with (cloud / "native.log").open("x") as log:
            result = subprocess.run(command, env=environment, cwd=plan["target_source"], stdout=log, stderr=subprocess.STDOUT)
        report["commands"][0]["returncode"] = result.returncode
        if case.name == "dense":
            report["returncode"] = result.returncode
        timing.require(result.returncode == 0, "Native operand capture failed; inspect native.log")
        if exchanges:
            from context_exchanges import inspect_capture
            ranks, report["exchanges"] = inspect_capture(case, cloud)
        else:
            ranks = [inspect_rank(case, cloud, rank) for rank in range(case.world)]
        if case.name == "dense":
            from target_dataloader_flags import qualify_dataloader_flags
            qualify_dataloader_flags({row["rank"]: json.loads(Path(row["report"]).read_text()) for row in ranks})
        if case.family == "qwen":
            # Existing Qwen checks also qualify MoE snapshots, TP/EP operands and determinism.
            inspect_qwen_case(plan["commands"][0], case.deterministic_backward)
        if case.recording_marker is not None:
            from operand_pilot_bounds import volume_snapshot
            report['volume_snapshot'] = volume_snapshot()
        report["commands"][0]["ranks"] = ranks
        report.update(ranks=ranks, execution_completed=True, qualified_native_operands=not exchanges,
                      total_rank_steps=case.world * plan["commands"][0]["steps"])
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
        if not report["source_hashes_unchanged"]:
            report.update(execution_completed=False, qualified_native_operands=False)
        save()
    timing.require(report["execution_completed"], "Native operand sources changed")
    print("TARGET_CP_EXCHANGES_PASS" if exchanges else "TARGET_OVERLAP_NATIVE_OPERANDS_PASS", case.name, report["total_rank_steps"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
