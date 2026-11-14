"""Construct actual target Qwen stages on one GPU using native logical groups."""

import argparse
from contextlib import redirect_stdout
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration-report", type=Path, required=True)
    parser.add_argument("--dataset-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    configuration = json.loads(options.configuration_report.read_text())
    datasets = json.loads(options.dataset_report.read_text())
    assert configuration["passed"] and configuration["execution_completed"]
    assert datasets["passed"] and datasets["execution_completed"]
    assert datasets["configuration_report_sha256"] == hashlib.sha256(options.configuration_report.read_bytes()).hexdigest()
    for name, digest in configuration["source_sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    for case in datasets["cases"]:
        prepared = Path(case["prepared"])
        assert hashlib.sha256(prepared.read_bytes()).hexdigest() == case["prepared_sha256"]
    sys.path.insert(0, configuration["target_source"])
    import torch
    import torch.distributed as distributed
    import pretrain_gpt as entry
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    from megatron.training.global_vars import set_run_config, initialize_runtime_services, unset_global_variables
    from megatron.training.initialize import _set_random_seed
    from megatron.training.models.gpt import GPTModelBuilder
    from torch.testing._internal.distributed.fake_pg import FakeStore

    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    report = {"execution_completed": False, "python": sys.version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "nvidia_smi": subprocess.check_output(["nvidia-smi", "-L"], text=True),
        "device_capability": list(torch.cuda.get_device_capability()), "stages": [],
        "scope": "Actual H800 native Qwen model/RNG/TEGroupedMLP/AlltoAll stream construction, "
                 "using native fake groups for the original logical ranks. No expert arithmetic, "
                 "real remote transport, native training, fake state or timing acceptance."}
    try:
        for case in configuration["cases"]:
            for rank in (0, case["world_size"] - 1):
                os.environ.update(RANK=str(rank), WORLD_SIZE=str(case["world_size"]), LOCAL_RANK="0")
                sys.argv = [str(Path(configuration["target_source"]) / "pretrain_gpt.py"), *case["arguments"]]
                with redirect_stdout(io.StringIO()):
                    native = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
                    expected_nan = native.check_for_nan_in_loss_and_grad
                    unset_global_variables()
                    sys.argv.append("--fake-process-group")
                    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
                    admitted_nan = args.check_for_nan_in_loss_and_grad
                    args.check_for_nan_in_loss_and_grad = expected_nan
                    cfg = core_transformer_config_from_args(args)
                    expected = case["ranks"][rank]["core_fields"]
                    for name, value in expected.items():
                        actual = str(getattr(cfg, name)) if name == "params_dtype" else getattr(cfg, name)
                        assert actual == value, (case["case"], rank, name, actual, value)
                    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
                    full_cfg = pretrain_cfg_container_from_args(args, model_cfg)
                    set_run_config(full_cfg)
                    initialize_runtime_services(args, training=True)
                    resolve_tokenizer_vocab_size(full_cfg, args.padded_vocab_size)
                    full_cfg.validate()
                distributed.init_process_group("fake", store=FakeStore(), rank=rank, world_size=case["world_size"])
                try:
                    parallel_state.initialize_model_parallel(
                        tensor_model_parallel_size=args.tensor_model_parallel_size,
                        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
                        expert_model_parallel_size=args.expert_model_parallel_size,
                        expert_tensor_parallel_size=cfg.expert_tensor_parallel_size,
                        context_parallel_size=args.context_parallel_size,
                        create_gloo_process_groups=False, get_embedding_ranks=entry.get_embedding_ranks)
                    groups = ProcessGroupCollection.use_mpu_process_groups()
                    _set_random_seed(args.seed)
                    models = GPTModelBuilder(model_cfg).build_distributed_models(groups,
                        wrap_with_ddp=False, mixed_precision_wrapper=None)
                    assert len(models) == 1
                    model = models[0]
                    assert len(model.decoder.layers) == args.num_layers // args.pipeline_model_parallel_size
                    moe_layers = [module for module in model.modules() if isinstance(module, MoELayer)]
                    assert len(moe_layers) == len(model.decoder.layers) == 6
                    for layer in moe_layers:
                        assert isinstance(layer.router, TopKRouter)
                        assert isinstance(layer.experts, TEGroupedMLP)
                        assert layer.num_local_experts == 16
                        assert layer.router.topk == 4
                        assert not layer.config.moe_router_force_load_balancing
                        assert layer.config.moe_router_force_biased is None
                        assert type(layer.token_dispatcher).__name__ == "MoEAlltoAllTokenDispatcher"
                        assert layer.token_dispatcher.cuda_dtoh_stream is not None
                    parameters = list(model.parameters())
                    assert all(value.device.type == "cuda" and value.dtype == torch.bfloat16 for value in parameters)
                    assert all(bool(torch.isfinite(value).all()) for value in parameters)
                    torch.cuda.synchronize()
                    row = {"case": case["case"], "rank": rank, "pp_rank": groups.pp.rank(),
                        "tp": groups.tp.size(), "ep": groups.ep.size(), "expert_tp": groups.expt_tp.size(),
                        "layers": 6, "local_experts_per_layer": 16, "router": "TopKRouter", "experts": "TEGroupedMLP",
                        "dispatcher": "MoEAlltoAllTokenDispatcher", "dispatcher_cuda_stream_constructed": True,
                        "parameters": sum(value.numel() for value in parameters), "all_parameters_cuda_bf16_finite": True,
                        "native_nan_check": expected_nan, "fake_admission_nan_check": admitted_nan,
                        "restored_nan_check": args.check_for_nan_in_loss_and_grad,
                        "native_configuration_fields_equal": len(expected), "pre_process": model.pre_process,
                        "post_process": model.post_process}
                    report["stages"].append(row)
                    print("TARGET_QWEN_GPU_STAGE_CONSTRUCTOR_PASS", json.dumps(row), flush=True)
                    del parameters, moe_layers, model, models
                    gc.collect()
                    torch.cuda.empty_cache()
                finally:
                    parallel_state.destroy_model_parallel()
                    distributed.destroy_process_group()
                    unset_global_variables()
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__), options.configuration_report, options.dataset_report,
             Path(configuration["target_source"]) / "megatron/training/models/gpt.py")}
        with options.output.open("x") as output:
            json.dump(report, output, indent=2)
    print("TARGET_QWEN_GPU_CONSTRUCTORS_PASS", len(report["stages"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
