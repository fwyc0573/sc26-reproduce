"""Capture target Qwen native work from the CPU-qualified original configurations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def prepare(configuration_report, cloud_directory, warmup_steps, case_name=None):
    configuration = json.loads(Path(configuration_report).read_text())
    if not configuration["passed"] or not configuration["execution_completed"]:
        raise ValueError("Target Qwen configurations have not passed CPU qualification")
    cloud = Path(cloud_directory).resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    capture = Path(__file__).with_name("capture_target_qwen_parallel_inputs.py")
    commands = []
    for case in configuration["cases"]:
        if case_name is not None and case["case"] != case_name:
            continue
        arguments = case["arguments"]
        steps = int(arguments[arguments.index("--train-iters") + 1])
        if warmup_steps <= 0 or warmup_steps >= steps:
            raise ValueError("Native warmup must leave a nonempty measured interval")
        microbatches = {rank["microbatches"] for rank in case["ranks"]}
        if len(microbatches) != 1:
            raise ValueError("Target Qwen ranks have different microbatch counts")
        directory = cloud / case["case"]
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node", str(case["world_size"]), str(capture),
            "--target-source", configuration["target_source"],
            "--parallel-input-directory", str(directory / "parallel"),
            "--output-directory", str(directory / "samples"),
            "--warmup-steps", str(warmup_steps), "--timing-mode", "off", "--audit-work"]
        if configuration["native_deterministic_backward"]:
            command.append("--deterministic-backward")
        command.extend(arguments)
        commands.append({"case": case["case"], "world_size": case["world_size"],
            "steps": steps, "microbatches": next(iter(microbatches)),
            "directory": str(directory), "command": command})
    if not commands:
        raise ValueError("Requested Qwen case is absent from the qualified configuration")
    return {"execution_completed": False, "configuration_report": str(configuration_report),
        "configuration_report_sha256": hashlib.sha256(Path(configuration_report).read_bytes()).hexdigest(),
        "target_source": configuration["target_source"], "commands": commands,
        "deterministic_backward": configuration["native_deterministic_backward"],
        "deterministic_graph_scope": "train_step" if configuration["native_deterministic_backward"] else None,
        "scope": "Native target Qwen original operands and initialized work/state; diagnostic copies/waits, no timing acceptance."}


def inspect_case(row, deterministic):
    directory = Path(row["directory"])
    ranks = []
    for rank in range(row["world_size"]):
        path = directory / "samples" / "audit" / f"rank{rank}.json"
        audit = json.loads(path.read_text())
        if (not audit["execution_completed"] or not audit["optimizer_norms_finite"]
                or audit["logical_rank"] != rank or len(audit["steps"]) != row["steps"]):
            raise ValueError("Native target Qwen has incomplete rank work: " + str(path))
        initial = Path(audit["initial_state"]["path"])
        if initial.stat().st_size != audit["initial_state"]["bytes"]:
            raise ValueError("Native target Qwen initialization is incomplete")
        steps = []
        layers = int(row["command"][row["command"].index("--num-layers") + 1]) // int(
            row["command"][row["command"].index("--pipeline-model-parallel-size") + 1])
        for ordinal, step in enumerate(audit["steps"]):
            if [step[name] for name in ("forward_count", "backward_count", "finalization_count", "optimizer_count")] != [row["microbatches"], row["microbatches"], 1, 1]:
                raise ValueError("Native target Qwen step has incomplete work")
            if not step["optimizer"]["update_successful"] or not step["optimizer"]["grad_norm_finite"]:
                raise ValueError("Native target Qwen optimizer did not complete a finite update")
            for field in ("batches", "pipeline", "pre_dp_grads", "post_dp_grads", "grads_before_optimizer",
                          "optimizer_state", "model_weights_after_optimizer", "rng_before_step", "rng_after_step"):
                if not step[field]:
                    raise ValueError("Native target Qwen has a missing state boundary: " + field)
            snapshot = step["native_moe_snapshot"]
            expected_records = row["microbatches"] * layers
            if snapshot["record_count"] != expected_records or snapshot["backward_record_count"] != expected_records:
                raise ValueError("Native target Qwen has incomplete MoE values or backward operands")
            if Path(snapshot["path"]).stat().st_size != snapshot["bytes"]:
                raise ValueError("Native target Qwen MoE snapshot is incomplete")
            reduction = json.loads(Path(step["native_reduction_inputs"]).read_text())
            parallel_path = directory / "parallel" / f"rank{rank}" / f"step{ordinal}" / "collectives.json"
            parallel = json.loads(parallel_path.read_text())
            for manifest in (reduction, parallel):
                if (not manifest["completed"] or (manifest["rank"], manifest["step"]) != (rank, ordinal)
                        or not manifest["records"]):
                    raise ValueError("Native target Qwen collective manifest is incomplete")
                for index, record in enumerate(manifest["records"]):
                    if record["ordinal"] != index or record["rank"] != rank or record["step"] != ordinal:
                        raise ValueError("Native target Qwen collective order differs")
                    if Path(record["path"]).stat().st_size != record["bytes"]:
                        raise ValueError("Native target Qwen collective payload is incomplete")
            if (parallel["backward_deterministic_modes"] != [deterministic] * row["microbatches"]
                    or parallel["deterministic_graph_scope"] != ("train_step" if deterministic else None)):
                raise ValueError("Native target Qwen graph determinism differs from its reference")
            pipeline_count = 0
            for microbatch, boundary in enumerate(step["pipeline"]):
                for prefix, field in (("activation", "input"), ("grad", "output_gradient")):
                    operand = directory / "samples" / "audit" / "pipeline" / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
                    if operand.is_file() != (boundary[field] is not None):
                        raise ValueError("Native target Qwen pipeline operands are incomplete")
                    pipeline_count += int(operand.is_file())
            steps.append({"ordinal": ordinal, "moe_records": expected_records,
                "reductions": len(reduction["records"]), "parallel_collectives": len(parallel["records"]),
                "pipeline_operands": pipeline_count, "optimizer_successful_finite": True})
        ranks.append({"rank": rank, "report": str(path), "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "initial_state": audit["initial_state"], "steps": steps})
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--case", choices=("expert_replicas", "tensor_parallel"))
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    report = prepare(options.configuration_report, options.cloud_directory, options.warmup_steps, options.case)
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    receipt = json.loads(options.submission_report.read_text())
    for name, digest in receipt["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Prepared native Qwen source changed: " + name)
    import torch
    if torch.cuda.device_count() != max(row["world_size"] for row in report["commands"]):
        raise ValueError("Native Qwen worker GPU count differs from the qualified topology")
    options.cloud_directory.mkdir(parents=True, exist_ok=False)
    report.update(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        nvidia_smi=subprocess.check_output(["nvidia-smi", "-L"], text=True))

    def save():
        for path in (options.cloud_directory / "business.json", options.local_report):
            path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    for row in report["commands"]:
        with (options.cloud_directory / (row["case"] + ".log")).open("x") as output:
            result = subprocess.run(row["command"], cwd=report["target_source"], stdout=output, stderr=subprocess.STDOUT)
        row["returncode"] = result.returncode
        save()
        if result.returncode:
            return result.returncode
        row["ranks"] = inspect_case(row, report["deterministic_backward"])
        save()
        print("TARGET_QWEN_NATIVE_CASE_COMPLETE", row["case"], flush=True)
    report.update(execution_completed=True, qualified_native_operands=True,
        total_rank_steps=sum(row["world_size"] * row["steps"] for row in report["commands"]))
    save()
    print("TARGET_QWEN_NATIVE_WORK_COMPLETE", report["total_rank_steps"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
