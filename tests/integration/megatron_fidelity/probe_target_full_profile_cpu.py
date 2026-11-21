"""Qualify pinned full-profile arguments and runtime services on a CPU host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-capability", type=int, nargs=2, required=True)
    options = parser.parse_args()

    target = options.target_source.resolve()
    configuration_path = options.configuration.resolve()
    configuration = json.loads(configuration_path.read_text())
    require(configuration["target_commit"] == "685fb8bd970185e9ac3283fe32a5d6667bf4b268",
            "Full-profile configuration does not name the pinned target commit")
    require(len(configuration["cases"]) == 2, "Expected GPT-175B and Qwen3-A30B profiles")
    target_hashes = configuration["target_source_sha256"]
    for name, expected in target_hashes.items():
        path = Path(name).resolve()
        path.relative_to(target)
        require(sha256(path) == expected, "Pinned target source changed: " + str(path))

    sys.path.insert(0, str(target))
    import torch
    import pretrain_gpt as entry
    from megatron.training.argument_utils import (
        gpt_config_from_args,
        pretrain_cfg_container_from_args,
        resolve_tokenizer_vocab_size,
    )
    from megatron.training.global_vars import (
        initialize_runtime_services,
        set_run_config,
        unset_global_variables,
    )
    from megatron.training.training import pretrain, setup_model_and_optimizer, train_step
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    require(Path(entry.__file__).resolve().is_relative_to(target),
            "Training entry was imported outside the pinned target source")
    require(torch.cuda.device_count() == 0, "This probe is intended for a CPU-only host")
    expected_source_paths = sorted(target_hashes)
    runtime_sources = [
        Path(entry.__file__).resolve(),
        target / "megatron/training/arguments.py",
        target / "megatron/training/argument_utils.py",
        target / "megatron/training/global_vars.py",
        target / "megatron/training/training.py",
        target / "megatron/core/num_microbatches_calculator.py",
        Path(__file__).resolve(),
        configuration_path,
    ]
    runtime_hashes = {str(path): sha256(path) for path in runtime_sources}

    report = {
        "scope": "CPU full-profile argument, config, runtime-service, and entry-callable admission only; no model construction or training execution.",
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_device_count": torch.cuda.device_count(),
        "device_capability_fixture": options.device_capability,
        "target_source": str(target),
        "target_commit": configuration["target_commit"],
        "configuration_sha256": sha256(configuration_path),
        "target_source_sha256": {name: sha256(name) for name in expected_source_paths},
        "entry_callables": {
            "pretrain": callable(pretrain),
            "setup_model_and_optimizer": callable(setup_model_and_optimizer),
            "train_step": callable(train_step),
        },
        "cases": [],
        "execution_completed": False,
        "passed": False,
    }

    def device_properties(device=None):
        return SimpleNamespace(major=options.device_capability[0], minor=options.device_capability[1])

    try:
        for name, profile in configuration["cases"].items():
            expected = profile["expected"]
            original_argv = profile["target_sample_argv"]
            require(Path(original_argv[0]).resolve() == target / "pretrain_gpt.py",
                    "Recorded training entry differs from the pinned target")
            arguments = [*original_argv[1:], "--eval-iters", "0"]
            ranks = expected["ranks"]
            case_result = {"case": name, "ranks": [], "all_ranks_passed": False}

            for rank in ranks:
                with patch.object(torch.cuda, "get_device_properties", device_properties), \
                        patch.object(sys, "argv", [str(target / "pretrain_gpt.py"), *arguments]), \
                        patch.dict(os.environ, {
                            "RANK": str(rank),
                            "WORLD_SIZE": str(expected["world_size"]),
                            "LOCAL_RANK": "0",
                            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                        }):
                    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
                    require(args.rank == rank and args.world_size == expected["world_size"],
                            "Parsed rank/world identity differs from the full profile")
                    require(args.train_iters == 1 and args.eval_iters == 0 and args.mock_data,
                            "Full-profile functional-run iteration or mock-data settings differ")
                    require(args.fake_process_group and args.overlap_grad_reduce,
                            "Full-profile run requires fake groups and overlap-grad-reduce enabled")

                    model_config = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
                    full_config = pretrain_cfg_container_from_args(args, model_config)
                    set_run_config(full_config)
                    try:
                        initialize_runtime_services(args, training=True)
                        resolve_tokenizer_vocab_size(full_config, args.padded_vocab_size)
                        full_config.validate()
                        core_config = model_config
                        actual = {
                            "rank": args.rank,
                            "world_size": args.world_size,
                            "dp": args.world_size // args.tensor_model_parallel_size // args.pipeline_model_parallel_size // args.context_parallel_size,
                            "tp": args.tensor_model_parallel_size,
                            "pp": args.pipeline_model_parallel_size,
                            "ep": args.expert_model_parallel_size,
                            "layers": args.num_layers,
                            "hidden": args.hidden_size,
                            "experts": getattr(core_config, "num_moe_experts", None),
                            "seq": args.seq_length,
                            "batch": args.global_batch_size,
                            "microbatches": get_num_microbatches(),
                            "padded_vocab": args.padded_vocab_size,
                            "sequence_parallel": args.sequence_parallel,
                            "bf16": args.bf16,
                            "train_iters": args.train_iters,
                            "eval_iters": args.eval_iters,
                            "mock_data": args.mock_data,
                            "fake_process_group": args.fake_process_group,
                            "overlap_grad_reduce": args.overlap_grad_reduce,
                            "recompute_granularity": args.recompute_granularity,
                            "recompute_method": args.recompute_method,
                            "recompute_num_layers": args.recompute_num_layers,
                        }
                        for field in ("world_size", "dp", "tp", "pp", "ep", "layers", "hidden",
                                      "experts", "seq", "batch", "microbatches",
                                      "recompute_granularity", "recompute_method",
                                      "recompute_num_layers"):
                            require(actual[field] == expected[field],
                                    f"{name} rank {rank} {field}: {actual[field]} != {expected[field]}")
                        case_result["ranks"].append(actual)
                    finally:
                        unset_global_variables()

            case_result["all_ranks_passed"] = len(case_result["ranks"]) == len(ranks)
            require(len(case_result["ranks"]) == len(ranks),
                    "Full-profile representative rank set is incomplete")
            case_result["all_ranks_passed"] = True
            report["cases"].append(case_result)

        require(all(report["entry_callables"].values()), "Pinned training entry callables are unavailable")
        require(all(sha256(name) == digest for name, digest in target_hashes.items()),
                "Pinned target source changed during CPU admission")
        require(all(sha256(name) == digest for name, digest in runtime_hashes.items()),
                "CPU admission source changed during execution")
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x") as output:
            json.dump(report, output, indent=2)
            output.write("\n")

    total = sum(len(row["ranks"]) for row in report["cases"])
    print("TARGET_FULL_PROFILE_CPU_PASS", total, flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
