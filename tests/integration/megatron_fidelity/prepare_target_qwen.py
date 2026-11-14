"""Prepare pinned target Qwen arguments/configs from the completed native workload."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch


OBSERVER_ARGUMENTS = {
    "--do-trace": 1, "--trace-start": 1, "--trace-subop-sync-mode": 1,
    "--output-directory": 1, "--native-replay-directory": 1,
    "--optimizer-state-fingerprints": 0, "--deterministic-backward": 0,
    "--reduction-input-directory": 1, "--reduction-output-directory": 1,
    "--parallel-input-directory": 1,
}


def training_arguments(command):
    """Remove only the previous observer's arguments, preserving native training options."""
    entry = next(index for index, value in enumerate(command) if Path(value).suffix == ".py")
    values = command[entry + 1:]
    result = []
    index = 0
    while index < len(values):
        argument = values[index]
        if argument in OBSERVER_ARGUMENTS:
            index += OBSERVER_ARGUMENTS[argument] + 1
        else:
            result.append(argument)
            index += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-capability", type=int, nargs=2,
                        help="CPU metadata fixture for native GroupedGEMM argument validation")
    options = parser.parse_args()
    target = options.target_source.resolve()
    sys.path.insert(0, str(target))
    import torch
    import pretrain_gpt as entry
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    from megatron.training.global_vars import set_run_config, initialize_runtime_services, unset_global_variables
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    native = json.loads(options.native_report.read_text())
    if not native["execution_completed"]:
        raise ValueError("Original native Qwen workload is incomplete")
    cases = {}
    for row in native["commands"]:
        cases.setdefault(row["case"], row)
    report = {"scope": "CPU actual target Qwen argument/config/runtime-service preparation; capability is a declared CPU fixture. No model constructor, CUDA routing/expert arithmetic, native training, fake/state or timing acceptance.",
              "python": sys.version, "torch": torch.__version__, "device_capability_fixture": options.device_capability,
              "native_report_sha256": hashlib.sha256(options.native_report.read_bytes()).hexdigest(),
              "native_deterministic_backward": native["deterministic_backward"],
              "target_source": str(target), "cases": [], "execution_completed": False}
    fields = ("num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads", "kv_channels",
              "num_query_groups", "num_moe_experts", "moe_ffn_hidden_size", "moe_router_topk",
              "moe_grouped_gemm", "moe_router_load_balancing_type", "moe_aux_loss_coeff",
              "moe_token_dispatcher_type", "moe_router_force_load_balancing", "moe_router_force_biased",
              "normalization", "layernorm_epsilon", "gated_linear_unit", "add_bias_linear", "qk_layernorm",
              "tensor_model_parallel_size", "pipeline_model_parallel_size", "expert_model_parallel_size",
              "expert_tensor_parallel_size", "sequence_parallel", "params_dtype")
    try:
        for name, row in cases.items():
            arguments = training_arguments(row["native_command"])
            prepared = {"case": name, "arguments": arguments, "world_size": row["world_size"], "ranks": []}
            for rank in range(row["world_size"]):
                sys.argv = [str(target / "pretrain_gpt.py"), *arguments]
                with patch.dict(os.environ, RANK=str(rank), WORLD_SIZE=str(row["world_size"]), LOCAL_RANK="0"):
                    capability = patch.object(torch.cuda, "get_device_properties", lambda device=None: SimpleNamespace(
                        major=options.device_capability[0], minor=options.device_capability[1])) \
                        if options.device_capability is not None else nullcontext()
                    with capability:
                        args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
                    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
                    full_cfg = pretrain_cfg_container_from_args(args, model_cfg)
                    set_run_config(full_cfg)
                    initialize_runtime_services(args, training=True)
                    resolve_tokenizer_vocab_size(full_cfg, args.padded_vocab_size)
                    full_cfg.validate()
                    core = core_transformer_config_from_args(args)
                    topk = int(arguments[arguments.index("--moe-router-topk") + 1])
                    if (core.moe_router_force_load_balancing or core.moe_router_force_biased
                            or core.moe_router_topk != topk):
                        raise ValueError("Target Qwen requires the original ordinary model top-k configuration")
                    if get_num_microbatches() != row["microbatches"]:
                        raise ValueError("Target Qwen microbatch count differs from the native workload")
                    prepared["ranks"].append({"rank": rank, "microbatches": get_num_microbatches(),
                        "core_fields": {field: str(getattr(core, field)) if field == "params_dtype" else getattr(core, field)
                                        for field in fields}})
                    unset_global_variables()
            report["cases"].append(prepared)
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__), target / "pretrain_gpt.py", target / "megatron/training/arguments.py",
             target / "megatron/core/transformer/moe/router.py")}
        with options.output.open("x") as output:
            json.dump(report, output, indent=2)
    print("TARGET_QWEN_NATIVE_CONFIGS_CPU_PASS", sum(len(row["ranks"]) for row in report["cases"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
