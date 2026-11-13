"""Verify the actual TP2 embedding reduction and strict peer-operand replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--worker-mode", choices=("native", "fake"))
    parser.add_argument("--logical-rank", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--native-directory", type=Path)
    parser.add_argument("--native-ready", type=Path)
    options = parser.parse_args()
    if (options.native_directory is None) != (options.native_ready is None):
        parser.error("Existing native operands require their CPU qualification report")
    configuration = json.loads(options.configuration.read_text())
    dimensions = configuration["dimensions"]
    tp = dimensions["tp"]
    if tp != 2 or dimensions["vocab"] % tp or dimensions["micro_batch_size"] != 1:
        raise ValueError("This diagnostic requires the recorded Qwen TP2 vocabulary and batch")
    output = options.output_directory.resolve()
    output.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native_directory = output if options.native_directory is None else options.native_directory.resolve()
    native_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.native_ready is not None:
        ready = json.loads(options.native_ready.read_text())
        if (not ready["passed"] or ready["native_directory"] != str(native_directory)
                or ready["configuration_sha256"] != hashlib.sha256(options.configuration.read_bytes()).hexdigest()):
            raise ValueError("Native operands are not qualified for this configuration")
        if not options.dry_run:
            for name, expected in ready["files"].items():
                if hashlib.sha256((native_directory / name).read_bytes()).hexdigest() != expected:
                    raise ValueError("Native operand or metadata changed since CPU qualification: " + name)
    if options.worker_mode is None:
        commands = []
        common = [str(Path(__file__).resolve()), "--configuration", str(options.configuration.resolve()),
                  "--output-directory", str(output), "--local-report", str(options.local_report.resolve())]
        if options.native_ready is None:
            commands.append({"mode": "native", "command": [sys.executable, "-m", "torch.distributed.run",
                             "--standalone", "--nproc-per-node", str(tp), *common, "--worker-mode", "native"]})
        else:
            common.extend(["--native-directory", str(native_directory), "--native-ready", str(options.native_ready.resolve())])
        for rank in range(tp):
            commands.append({"mode": "fake", "rank": rank, "command": [sys.executable, "-u", *common,
                             "--worker-mode", "fake", "--logical-rank", str(rank)]})
        report = {"scope": "Isolated TP2 embedding with explicit synthetic token profiles; no full-model or timing pass.",
                  "configuration": configuration, "commands": commands,
                  "native_directory": str(native_directory),
                  "native_ready": None if options.native_ready is None else str(options.native_ready.resolve())}
        if options.dry_run:
            print(json.dumps(report, indent=2))
            return 0
        output.mkdir(parents=True, exist_ok=False)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        for ordinal, row in enumerate(commands):
            with (output / ("command" + str(ordinal) + ".log")).open("x") as log:
                result = subprocess.run(row["command"], cwd=output, env=env, stdout=log,
                                        stderr=subprocess.STDOUT)
            row["returncode"] = result.returncode
            if result.returncode:
                break
        report["execution_completed"] = all(row.get("returncode") == 0 for row in commands)
        report["ranks"] = []
        if report["execution_completed"]:
            for rank in range(tp):
                native = json.loads((native_directory / ("native_rank" + str(rank) + ".json")).read_text())
                fake = json.loads((output / ("fake_rank" + str(rank) + ".json")).read_text())
                exact = native["weight_identity"] == fake["weight_identity"]
                exact = exact and [row["name"] for row in native["profiles"]] == ["lower_vocab", "both_vocab_shards"]
                exact = exact and len(native["profiles"]) == len(fake["profiles"]) == 2
                exact = exact and all(left["name"] == right["name"] and left["input_identity"] == right["input_identity"]
                                      and left["output_identity"] == right["replayed_output_identity"]
                                      for left, right in zip(native["profiles"], fake["profiles"]))
                report["ranks"].append({"rank": rank, "initial_weight_exact": native["weight_identity"] == fake["weight_identity"],
                                        "native": native, "fake": fake, "exact": exact})
        report["raw_missing_peer_reproduced"] = len(report["ranks"]) == tp and all(
            not row["fake"]["profiles"][1]["raw_matches_replayed"] for row in report["ranks"])
        if report["raw_missing_peer_reproduced"]:
            report["raw_missing_peer_reproduced"] = report["ranks"][1]["fake"]["profiles"][0]["raw_zero"] and not (
                report["ranks"][1]["fake"]["profiles"][0]["raw_matches_replayed"])
        report["qualified_embedding_replay"] = report["raw_missing_peer_reproduced"] and report["execution_completed"] and len(report["ranks"]) == tp and all(
            row["exact"] and row["fake"]["strict_replay_complete"] for row in report["ranks"])
        text = json.dumps(report, indent=2) + "\n"
        (output / "embedding_replay.json").write_text(text)
        options.local_report.write_text(text)
        print("QWEN_TP_EMBEDDING_REPLAY", report["qualified_embedding_replay"], flush=True)
        return 0 if report["qualified_embedding_replay"] else 1

    sys.path.insert(0, str(ROOT))
    import torch
    from types import SimpleNamespace
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from megatron.core.tensor_parallel.layers import VocabParallelEmbedding
    from megatron.core.transformer.transformer_config import TransformerConfig
    import megatron.profiler as profiler
    from megatron.training.global_vars import set_args
    from audit_old_dense_work import tensor_identity
    from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay

    fake = options.worker_mode == "fake"
    rank = options.logical_rank if fake else int(os.environ["RANK"])
    if rank not in range(tp):
        raise ValueError("The selected logical rank is outside the recorded TP group")
    if fake:
        os.environ.update(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="0")
        import tempfile
        with tempfile.NamedTemporaryFile(dir="/data/ycfeng/tmp", delete=False) as rendezvous:
            rendezvous_path = rendezvous.name
        torch.cuda.set_device(0)
        torch.distributed.init_process_group("nccl", init_method="file://" + rendezvous_path, rank=0, world_size=1)
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl")
    set_args(SimpleNamespace(is_scaling_mode=fake, fake_tp=tp, tp_rank=rank, exp_rank=0, do_trace=False))
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1 if fake else tp)
    model_parallel_cuda_manual_seed(configuration["seed"])
    config = TransformerConfig(num_layers=dimensions["layers"], hidden_size=dimensions["hidden"],
        num_attention_heads=dimensions["heads"], tensor_model_parallel_size=tp, params_dtype=torch.bfloat16,
        bf16=True, is_scaling_mode=fake, fake_tp=tp, init_method_std=configuration["init_method_std"])
    config.tp_rank = rank
    embedding = VocabParallelEmbedding(dimensions["vocab"], dimensions["hidden"],
                                      init_method=config.init_method, config=config)
    original_reduce = torch.distributed.all_reduce
    original_wrapper = profiler.reduce_wrapper
    capture = DenseReductionCapture(output / "operands", rank, 0) if not fake else None
    replay = DenseReductionReplay(native_directory / "operands", rank, 0) if fake else None

    def native_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if group is not parallel_state.get_tensor_model_parallel_group() or async_op:
            raise ValueError("Embedding observation requires its actual synchronous TP reduction")
        members = torch.distributed.get_process_group_ranks(group)
        return capture.all_reduce(tensor, str(op).split(".")[-1], members,
            lambda: original_reduce(tensor, op=op, group=group, async_op=False))

    def fake_reduce(tensor, func=None, op=torch.distributed.ReduceOp.SUM, async_op=False, tp_group=None):
        local = original_wrapper(tensor, func=func, op=op, async_op=async_op, tp_group=tp_group)
        replay.all_reduce(local, str(op).split(".")[-1], list(range(tp)))
        return local

    report = {"mode": options.worker_mode, "rank": rank, "python": sys.version, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(), "weight_identity": tensor_identity(embedding.weight), "profiles": []}
    profiles = {
        "lower_vocab": torch.arange(dimensions["sequence"], device="cuda").unsqueeze(0),
        "both_vocab_shards": (torch.arange(dimensions["sequence"], device="cuda") +
                              dimensions["vocab"] // tp - dimensions["sequence"] // tp).unsqueeze(0),
    }
    for name, tokens in profiles.items():
        if fake:
            with torch.no_grad():
                raw = embedding(tokens)
            profiler.reduce_wrapper = fake_reduce
            with torch.no_grad():
                actual = embedding(tokens)
            profiler.reduce_wrapper = original_wrapper
            report["profiles"].append({"name": name, "input_identity": tensor_identity(tokens),
                "raw_output_identity": tensor_identity(raw), "raw_zero": bool((raw == 0).all()),
                "replayed_output_identity": tensor_identity(actual), "raw_matches_replayed": torch.equal(raw, actual)})
        else:
            torch.distributed.all_reduce = native_reduce
            with torch.no_grad():
                actual = embedding(tokens)
            torch.distributed.all_reduce = original_reduce
            report["profiles"].append({"name": name, "input_identity": tensor_identity(tokens),
                                       "output_identity": tensor_identity(actual)})
    if fake:
        report["strict_replay_complete"] = len(replay.finish()) == len(profiles)
    else:
        capture.finish()
    torch.cuda.synchronize()
    (output / (options.worker_mode + "_rank" + str(rank) + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
