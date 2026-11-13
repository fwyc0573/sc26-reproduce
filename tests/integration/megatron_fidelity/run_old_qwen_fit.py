"""Check complete fake Qwen steps before allocating the eight-GPU native reference."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from qwen_pipeline_replay import replay_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", help="Select affected cases from the native command report")
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--native-pipeline-ready", type=Path,
                        help="Replay CPU-validated native pipeline operands in a work audit")
    parser.add_argument("--audit-work", action="store_true",
                        help="Observe actual module, MoE and optimizer work; excludes timing acceptance")
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps) <= 0:
        parser.error("warmup and measured steps must be positive")
    if len(set(options.ranks)) != len(options.ranks):
        parser.error("ranks must be unique")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    native = json.loads(options.native_command_report.read_text())
    case_names = {case["case"] for case in native["cases"]}
    selected = set(options.cases) if options.cases is not None else case_names
    if not selected <= case_names:
        parser.error("cases must exist in the native command report")
    if options.cases is not None and len(selected) != len(options.cases):
        parser.error("cases must be unique")
    if options.native_pipeline_ready is not None and not options.audit_work:
        parser.error("native pipeline replay requires a work audit")
    ready = (json.loads(options.native_pipeline_ready.read_text())
             if options.native_pipeline_ready is not None else None)
    commands = []
    for case in native["cases"]:
        if case["case"] not in selected:
            continue
        if any(rank < 0 or rank >= case["world_size"] for rank in options.ranks):
            parser.error("a selected rank is outside the native topology")
        for rank in options.ranks:
            tag = case["case"] + "_rank" + str(rank)
            with tempfile.TemporaryDirectory(prefix="qwen-fit-command-") as temporary:
                temporary = Path(temporary)
                stub = temporary / "torchrun"
                stub.write_text('#!/bin/bash\nset -euo pipefail\nprintf "%s\\n" "$@" > "$TORCHRUN_LOG"\n')
                stub.chmod(0o700)
                argv_path = temporary / "argv.txt"
                env = dict(os.environ, **case["environment"])
                env.update(PATH=str(temporary) + os.pathsep + env["PATH"],
                    TORCHRUN_LOG=str(argv_path), MODE="scaling", SCALE_GPU="0",
                    FAKE_WORLD_SIZE=str(case["world_size"]),
                    FAKE_TP=case["environment"]["TP"], FAKE_PP=case["environment"]["PP"],
                    FAKE_EXP=case["environment"]["EP"], FAKE_DP=str(case["data_parallel_size"]),
                    FAKE_RANK_ORDER=str(rank), DDP_BUCKET_SIZE="",
                    TRACE_START=str(options.warmup_steps + 1),
                    TRAIN_ITERS=str(options.warmup_steps + options.measured_steps))
                subprocess.run(["bash", str(root / "examples/pretrain_qwen3_30b_a3b_moe.sh")],
                    cwd=root, env=env, check=True, capture_output=True, text=True)
                argv = argv_path.read_text().splitlines()
            entry = argv.index(str(root / "pretrain_llama.py"))
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc-per-node", "1", str(Path(__file__).with_name("capture_old_dense_controls.py")),
                *argv[entry + 1:], "--scaling-min-warmup-iters", str(options.warmup_steps),
                "--scaling-profile-iters", str(options.measured_steps),
                "--scaling-replay-cache-tag", cloud.name + "_" + tag,
                "--output", str(cloud / tag / "samples.json")]
            if options.audit_work:
                entry = command.index(str(Path(__file__).with_name("capture_old_dense_controls.py")))
                command[entry] = str(Path(__file__).with_name("audit_old_dense_work.py"))
                output = command.index("--output")
                command[output:output + 2] = ["--output-directory", str(cloud / tag),
                                             "--optimizer-state-fingerprints"]
                if ready is not None:
                    directory = replay_directory(ready, case["case"], rank,
                        options.warmup_steps + options.measured_steps, case["microbatches"],
                        check_files=not options.dry_run)
                    command.extend(["--native-replay-directory", str(directory)])
            commands.append({"tag": tag, "rank": rank, "case": case["case"],
                "expected_microbatches": case["microbatches"], "command": command})
    report = {"scope": "Fake runtime and complete-step fit only; native work, routing identity and accuracy are unqualified.",
        "python": sys.version, "source": str(root), "commands": commands,
        "native_command_report": str(options.native_command_report),
        "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps,
        "audit_work": options.audit_work,
        "native_pipeline_ready": str(options.native_pipeline_ready) if ready is not None else None}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "fit.json").write_text(text)
        options.local_report.write_text(text)

    for item in commands:
        with (cloud / (item["tag"] + ".log")).open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        save()
        if result.returncode:
            return result.returncode
        if options.audit_work:
            capture = json.loads((cloud / item["tag"] / "rank0.json").read_text())
            item["audit"] = capture
            samples = capture["steps"]
            complete = capture.get("execution_completed") and capture["logical_rank"] == item["rank"]
        else:
            capture = json.loads((cloud / item["tag"] / "samples.json").read_text())
            item["samples"] = capture["samples"]
            item["resolved_arguments"] = capture["arguments"]
            samples = capture["samples"]
            complete = capture.get("execution_completed") and all(
                row["ordinal"] == ordinal and row["measured"] == (ordinal >= options.warmup_steps)
                for ordinal, row in enumerate(samples))
        item["source_sha256"] = capture["source_sha256"]
        complete = complete and len(samples) == options.warmup_steps + options.measured_steps
        complete = complete and all(
            row["forward_count"] == row["backward_count"] == item["expected_microbatches"]
            and row["finalization_count"] == row["optimizer_count"] == 1
            and row["optimizer"]["update_successful"] and row["optimizer"]["grad_norm_finite"]
            for row in samples)
        item["functional_fit_pass"] = bool(complete)
        save()
        if not complete:
            raise ValueError("Qwen fake steps are incomplete or unsuccessful: " + item["tag"])
    report["execution_completed"] = True
    save()
    print("QWEN_FAKE_FIT_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
