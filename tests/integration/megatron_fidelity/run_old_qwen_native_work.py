"""Capture native Qwen work and pipeline operands before accepting fake timing."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--deterministic-backward", action="store_true")
    parser.add_argument("--reduction-input-directory", type=Path)
    parser.add_argument("--reduction-output-directory", type=Path)
    parser.add_argument("--parallel-input-directory", type=Path)
    options = parser.parse_args()
    if options.reduction_output_directory is not None and options.reduction_input_directory is None:
        parser.error("reduction output capture requires reduction input capture")
    if options.parallel_input_directory is not None and options.reduction_input_directory is None:
        parser.error("parallel operand capture also requires native DP reduction capture")
    if min(options.warmup_steps, options.measured_steps) <= 0:
        parser.error("warmup and measured step counts must be positive")
    cases = json.loads(options.native_command_report.read_text())["cases"]
    names = {case["case"] for case in cases}
    if not set(options.cases) <= names or len(options.cases) != len(set(options.cases)):
        parser.error("cases must be unique names in the native command report")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.reduction_input_directory is not None:
        options.reduction_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.reduction_output_directory is not None:
        options.reduction_output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.parallel_input_directory is not None:
        options.parallel_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    commands = []
    steps = options.warmup_steps + options.measured_steps
    for case in cases:
        if case["case"] not in options.cases:
            continue
        saved = case["resolved_argv"]
        entry = next(index for index, value in enumerate(saved) if Path(value).name == "pretrain_llama.py")
        arguments = list(saved[entry + 1:])
        for flag, value in (("--train-iters", steps), ("--lr-decay-iters", steps),
                            ("--trace-start", options.warmup_steps + 1)):
            arguments[arguments.index(flag) + 1] = str(value)
        if arguments[arguments.index("--do-trace") + 1] != "False" or "--overlap-grad-reduce" in arguments:
            parser.error("native work capture requires the retained trace-off, overlap-off case")
        if options.parallel_input_directory is not None:
            if (case["expected_options"]["--tensor-model-parallel-size"] != "2"
                    or case["expected_options"]["--expert-model-parallel-size"] != "2"):
                parser.error("parallel operand capture requires the recorded TP2/EP2 case")
            capture_script = "capture_qwen_parallel_inputs.py"
        elif options.reduction_input_directory is not None:
            capture_script = "capture_old_dense_reduction_inputs.py"
        else:
            capture_script = "audit_old_dense_work.py"
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node", str(case["world_size"]), str(scripts / capture_script),
                   *arguments, "--output-directory", str(cloud / case["case"] / "audit"),
                   "--native-replay-directory", str(cloud / case["case"] / "pipeline_replay"),
                   "--optimizer-state-fingerprints"]
        if options.deterministic_backward:
            command.append("--deterministic-backward")
        if options.reduction_input_directory is not None:
            command.extend(["--reduction-input-directory", str(options.reduction_input_directory / case["case"])])
        if options.reduction_output_directory is not None:
            command.extend(["--reduction-output-directory", str(options.reduction_output_directory / case["case"])])
        if options.parallel_input_directory is not None:
            command.extend(["--parallel-input-directory", str(options.parallel_input_directory / case["case"])])
        commands.append({"case": case["case"], "world_size": case["world_size"],
                         "microbatches": case["microbatches"], "command": command})
    report = {"scope": "Native module/routing/state observation and pipeline operands; not timing acceptance.",
              "python": sys.version, "source": str(scripts.parents[2]), "commands": commands,
              "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
              "deterministic_backward": options.deterministic_backward,
              "parallel_input_directory": str(options.parallel_input_directory) if options.parallel_input_directory is not None else None,
              "reduction_input_directory": str(options.reduction_input_directory) if options.reduction_input_directory is not None else None,
              "reduction_output_directory": str(options.reduction_output_directory) if options.reduction_output_directory is not None else None}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    if options.reduction_output_directory is not None:
        import torch

        report["reduction_runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
            "nccl": list(torch.cuda.nccl.version()), "environment": {name: os.environ.get(name) for name in
                ("NCCL_ALGO", "NCCL_PROTO", "NCCL_BUFFSIZE", "NCCL_LL_BUFFSIZE", "NCCL_NTHREADS",
                 "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_DEBUG")}}
    env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "native_work.json").write_text(text)
        options.local_report.write_text(text)

    for item in commands:
        with (cloud / (item["case"] + ".log")).open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        save()
        if result.returncode:
            return result.returncode
        ranks = []
        for rank in range(item["world_size"]):
            audit_path = cloud / item["case"] / "audit" / ("rank" + str(rank) + ".json")
            audit = json.loads(audit_path.read_text())
            complete = (audit.get("execution_completed") and audit["logical_rank"] == rank
                        and audit["deterministic_backward"] == options.deterministic_backward)
            complete = complete and len(audit["steps"]) == steps
            complete = complete and all(
                row["forward_count"] == row["backward_count"] == item["microbatches"]
                and row["backward_deterministic_modes"] == [options.deterministic_backward] * item["microbatches"]
                and row["finalization_count"] == row["optimizer_count"] == 1
                and row["optimizer"]["update_successful"] and row["optimizer"]["grad_norm_finite"]
                and row.get("optimizer_state") and row.get("moe")
                and row.get("native_moe_snapshot", {}).get("record_count") == len(row["moe"])
                and row["native_moe_snapshot"]["backward_record_count"] == len(row["moe"])
                and Path(row["native_moe_snapshot"]["path"]).is_file()
                for row in audit["steps"])
            if not complete:
                raise ValueError("Native Qwen work is incomplete or unsuccessful: " + item["case"] + "/rank" + str(rank))
            reductions = []
            if options.reduction_input_directory is not None:
                for ordinal in range(steps):
                    manifest_path = options.reduction_input_directory / item["case"] / f"rank{rank}" / f"step{ordinal}" / "collectives.json"
                    manifest = json.loads(manifest_path.read_text())
                    if not manifest["completed"] or manifest["rank"] != rank or manifest["step"] != ordinal or not manifest["records"]:
                        raise ValueError("Native Qwen collective capture is incomplete: " + str(manifest_path))
                    if options.reduction_output_directory is not None:
                        for record in manifest["records"]:
                            output_path = Path(record["output_path"])
                            if not output_path.is_file() or output_path.stat().st_size != record["output_bytes"]:
                                raise ValueError("Native reduced tensor capture is missing: " + str(output_path))
                    reductions.append({"step": ordinal, "manifest": str(manifest_path), "collective_count": len(manifest["records"])})
            parallel_collectives = []
            if options.parallel_input_directory is not None:
                for ordinal in range(steps):
                    manifest_path = options.parallel_input_directory / item["case"] / f"rank{rank}" / f"step{ordinal}" / "collectives.json"
                    manifest = json.loads(manifest_path.read_text())
                    if not manifest["completed"] or manifest["rank"] != rank or manifest["step"] != ordinal or not manifest["records"]:
                        raise ValueError("Native TP/EP collective capture is incomplete: " + str(manifest_path))
                    parallel_collectives.append({"step": ordinal, "manifest": str(manifest_path), "collective_count": len(manifest["records"])})
            ranks.append({"rank": rank, "parallel_collectives": parallel_collectives, "reduction_collectives": reductions, "raw_audit": str(audit_path), "source_sha256": audit["source_sha256"],
                          "complete_steps": len(audit["steps"]), "steps": [{
                              "ordinal": ordinal, "measured": ordinal >= options.warmup_steps,
                              "forward_count": row["forward_count"], "backward_count": row["backward_count"],
                              "finalization_count": row["finalization_count"], "optimizer_count": row["optimizer_count"],
                              "optimizer": row["optimizer"], "module_calls": len(row.get("module_calls", [])),
                              "moe_records": len(row.get("moe", [])),
                              "native_moe_snapshot": row["native_moe_snapshot"],
                          } for ordinal, row in enumerate(audit["steps"])]})
        item["ranks"] = ranks
        save()
    report["execution_completed"] = True
    save()
    print("QWEN_NATIVE_WORK_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
