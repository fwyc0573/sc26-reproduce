"""Check the approved dense B dimensions before matched timing measurements."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-work", action="store_true")
    parser.add_argument("--native-pipeline-replay", action="store_true")
    parser.add_argument("--initial-loss-scale", type=float)
    parser.add_argument("--native-replay-source", type=Path)
    args = parser.parse_args()
    if args.native_pipeline_replay and not args.audit_work:
        parser.error("--native-pipeline-replay requires --audit-work")
    cloud = args.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if args.native_replay_source is not None and not args.native_pipeline_replay:
        parser.error("--native-replay-source requires --native-pipeline-replay")
    replay_source = (args.native_replay_source or cloud).resolve()
    replay_source.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    common = [
        str(root / "pretrain_llama.py"), "--use-mcore-models", "--transformer-impl", "local",
        "--num-layers", "32", "--hidden-size", "4096", "--ffn-hidden-size", "16384",
        "--num-attention-heads", "32", "--seq-length", "256", "--max-position-embeddings", "2048",
        "--micro-batch-size", "1", "--global-batch-size", "8", "--train-iters", "2",
        "--lr", "0.00015", "--min-lr", "0.00001", "--lr-decay-iters", "320000",
        "--lr-decay-style", "cosine", "--weight-decay", "0.01", "--lr-warmup-fraction", "0.01",
        "--clip-grad", "1.0", "--fp16", "--mock-data", "--dataloader-type", "cyclic",
        "--tokenizer-type", "NullTokenizer", "--main-tokenizer-type", "NullTokenizer",
        "--vocab-size", "51200", "--make-vocab-size-divisible-by", "128",
        "--log-interval", "1", "--eval-iters", "1", "--eval-interval", "100000",
        "--do-trace", "False", "--trace-start", "2",
    ]
    if args.initial_loss_scale is not None:
        common.extend(["--initial-loss-scale", str(args.initial_loss_scale)])
    native = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "4",
              *common, "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "2"]
    fake = [sys.executable,
            *common, "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "1",
            "--is-scaling-mode", "--fake-world-size", "4", "--fake-pp", "2", "--fake-tp", "1",
            "--fake-dp", "2", "--fake-exp", "1", "--fake-gpus-per-node", "4", "--fake-local-rank", "0",
            "--fake-current-rank-id", "0", "--scaling-min-warmup-iters", "1", "--scaling-profile-iters", "1",
            "--scaling-replay-cache-tag", cloud.name]
    workloads = [("native", native), ("fake_rank0", fake)]
    if args.audit_work:
        audit = str(root / "tests/integration/megatron_fidelity/audit_old_dense_work.py")
        native[native.index(str(root / "pretrain_llama.py"))] = audit
        native.extend(["--output-directory", str(cloud / "native_audit")])
        fake[fake.index(str(root / "pretrain_llama.py"))] = audit
        if args.native_pipeline_replay:
            native.extend(["--native-replay-directory", str(cloud / "native_pipeline_replay")])
            fake.extend(["--native-replay-directory", str(replay_source / "native_pipeline_replay")])
            fake.append("--scaling-strict-grad-replay")
        workloads = [] if args.native_replay_source is not None else [("native", native)]
        for rank in range(4):
            rank_command = list(fake)
            rank_command[rank_command.index("--fake-current-rank-id") + 1] = str(rank)
            rank_command.extend(["--output-directory", str(cloud / ("fake_rank" + str(rank) + "_audit"))])
            workloads.append(("fake_rank" + str(rank), rank_command))
    regressions = [sys.executable, "-m", "pytest", "-q", "tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py",
                   "tests/unit_tests/profiler/test_cmd_trace_controls.py",
                   "tests/unit_tests/distributed/test_ddp_overlap_trace.py",
                   "tests/unit_tests/distributed/test_ddp_bucketing_scaling_mode.py",
                   "tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py",
                   "tests/unit_tests/test_training_optimizer_microphase.py",
                   "tests/unit_tests/test_mixed_precision_update.py",
                   "tests/unit_tests/test_scaling_shared_embeddings.py",
                   "tests/unit_tests/test_scaling_loss.py",
                   "tests/unit_tests/profiler/test_scaling_replay_cache_paths.py",
                   "--junitxml=" + str(cloud / "scaling_regressions.xml")]
    report = {
        "scope": "Two-step fit and execution qualification; not accuracy or throughput acceptance.",
        "source": str(root), "python": sys.version, "executable": sys.executable,
        "bucket_sha256": hashlib.sha256((root / "megatron/core/distributed/param_and_grad_buffer.py").read_bytes()).hexdigest(),
        "commands": [], "native_replay_source": str(replay_source) if args.native_pipeline_replay else None,
        "fake_distributed_environment": {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "0",
            "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "TORCHELASTIC_USE_AGENT_STORE": "False"},
    }
    if args.dry_run:
        print(json.dumps(dict(report, commands=[regressions, *[command for _, command in workloads]]), indent=2))
        return 0
    if args.native_replay_source is not None:
        for rank in range(4):
            audit = json.loads((replay_source / "native_audit" / f"rank{rank}.json").read_text())
            if not audit.get("execution_completed") or not audit.get("optimizer_norms_finite"):
                raise RuntimeError(f"Native rank{rank} replay source is incomplete or nonfinite")
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    env = os.environ.copy()
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    report["build_interpreters"] = {
        name: shutil.which(name, path=env["PATH"]) for name in ("python3", "python3-config")
    }
    for name, command in [("scaling_regressions", regressions), *workloads]:
        stage_env = env.copy()
        if name.startswith("fake_rank"):
            stage_env["CUDA_VISIBLE_DEVICES"] = "0"
            stage_env.update(report["fake_distributed_environment"])
        with (cloud / (name + ".log")).open("w") as output:
            result = subprocess.run(command, cwd=root if name == "scaling_regressions" else cloud, env=stage_env, stdout=output, stderr=subprocess.STDOUT)
        report["commands"].append({"stage": name, "command": command, "returncode": result.returncode, "log": str(cloud / (name + ".log"))})
        for path in (cloud / "fit.json", args.local_report):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print("OLD_DENSE_FIT_FAIL", name, flush=True)
            return result.returncode
    print("OLD_DENSE_FIT_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
