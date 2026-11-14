"""Qualify actual Dense constructors before allocating target training GPUs."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import gc
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--ready-report", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    invocation = list(sys.argv)
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
    target = options.target_source.resolve()
    ready = json.loads(options.ready_report.read_text())
    sys.path.insert(0, str(target))
    import pretrain_gpt as entry
    import torch
    import torch.distributed as distributed
    import megatron.core.optimizer as optimizer
    from megatron.core.optimizer import clip_grads
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm
    from megatron.training.argument_utils import gpt_config_from_args
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.training.global_vars import unset_global_variables
    from megatron.training.models.gpt import GPTModelBuilder

    os.environ.update(RANK="0", WORLD_SIZE=str(options.world_size))
    sys.argv = [str(target / "pretrain_gpt.py"), *ready["arguments"], "--initial-loss-scale", "128"]
    with redirect_stdout(io.StringIO()):
        args = entry.parse_and_validate_args()
    native_config = core_transformer_config_from_args(args)
    assert args.transformer_impl == "local" and args.num_experts is None
    assert native_config.persist_layer_norm and native_config.gradient_accumulation_fusion
    assert native_config.pipeline_model_parallel_size == 2 and native_config.tensor_model_parallel_size == 1
    norm_type = LocalSpecProvider().layer_norm()
    assert norm_type is FusedLayerNorm
    norm = norm_type(config=native_config, hidden_size=native_config.hidden_size,
                     eps=native_config.layernorm_epsilon)
    assert norm.persist_layer_norm and norm.weight.device.type == "cpu"
    assert torch.equal(norm.weight, torch.ones_like(norm.weight))
    assert torch.equal(norm.bias, torch.zeros_like(norm.bias))
    del norm
    assert optimizer.Adam.__module__.startswith("transformer_engine.")
    assert clip_grads.l2_norm_impl.__module__ == "transformer_engine_torch"
    assert clip_grads.multi_tensor_scale_impl.__module__ == "transformer_engine_torch"

    adapter_source = Path(__file__).resolve().parents[3] / "megatron/profiler/core020_process_groups.py"
    spec = importlib.util.spec_from_file_location("constructor_logical_groups", adapter_source)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    sources = {Path(__file__).resolve(), adapter_source, options.ready_report.resolve(),
               Path(entry.__file__).resolve(), Path(optimizer.__file__).resolve(),
               Path(clip_grads.__file__).resolve()}
    extensions = []
    for name in ("fused_weight_gradient_mlp_cuda", "fused_layer_norm_cuda", "fast_layer_norm"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        sources.add(path)
        extensions.append({"name": name, "path": str(path),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    stages = []
    options.temporary_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="target-constructors-", dir=options.temporary_directory) as scratch:
        distributed.init_process_group("gloo", init_method=Path(scratch, "rendezvous").as_uri(),
                                       rank=0, world_size=1)
        try:
            # Native meta initialization defers the required CUDA embedding synchronization.
            config = replace(native_config, use_cpu_initialization=True, init_model_with_meta_device=True)
            model_config = gpt_config_from_args(args, config=config, vocab_size_from_tokenizer=False)
            for rank in (0, args.world_size - 1):
                with adapter.logical_model_parallel(rank, args.world_size,
                        args.tensor_model_parallel_size, args.pipeline_model_parallel_size,
                        args.expert_model_parallel_size, get_embedding_ranks=entry.get_embedding_ranks) as groups:
                    with torch.device("meta"):
                        model = GPTModelBuilder(model_config).build_model(groups)
                    assert len(model.decoder.layers) == args.num_layers // args.pipeline_model_parallel_size
                    assert model.pre_process == (groups.pp.rank() == 0)
                    assert model.post_process == (groups.pp.rank() == groups.pp.size() - 1)
                    norms = [module for module in model.modules() if isinstance(module, FusedLayerNorm)]
                    assert len(norms) == 2 * len(model.decoder.layers)
                    assert (model.decoder.final_layernorm is not None) == model.post_process
                    if model.post_process:
                        assert type(model.decoder.final_layernorm).__module__.startswith("transformer_engine.")
                    assert all(module.persist_layer_norm for module in norms)
                    cpu_parameters = [name for name, parameter in model.named_parameters()
                                      if parameter.device.type == "cpu"]
                    assert all(name.startswith("decoder.final_layernorm.") for name in cpu_parameters)
                    assert all(parameter.device.type in ("cpu", "meta") for parameter in model.parameters())
                    stages.append({"rank": rank, "pp_rank": groups.pp.rank(), "pre_process": model.pre_process,
                        "post_process": model.post_process, "layers": len(model.decoder.layers),
                        "persistent_norms": len(norms), "parameters": sum(p.numel() for p in model.parameters()),
                        "parameter_dtype": str(config.params_dtype), "allocation": "native meta with CPU TE final norm",
                        "cpu_parameters": cpu_parameters,
                        "final_norm": (type(model.decoder.final_layernorm).__module__ + "."
                                       + type(model.decoder.final_layernorm).__name__ if model.post_process else None)})
                    print("TARGET_NATIVE_STAGE_CONSTRUCTOR_PASS", json.dumps(stages[-1]), flush=True)
                    del model
                    gc.collect()
        finally:
            distributed.destroy_process_group()
            unset_global_variables()
    report = {"execution_completed": True, "passed": True, "python": sys.version, "torch": torch.__version__,
        "command": invocation, "arguments": list(sys.argv), "norm": norm_type.__name__, "persist_layer_norm": True,
        "gradient_accumulation_fusion": True, "hidden_size": native_config.hidden_size,
        "optimizer": optimizer.Adam.__module__ + "." + optimizer.Adam.__name__,
        "optimizer_l2norm": clip_grads.l2_norm_impl.__module__, "extensions": extensions, "stages": stages,
        "cpu_constructor_overrides": {"use_cpu_initialization": True, "init_model_with_meta_device": True},
        "scope": "Actual parsed Dense persistent norm constructor on CPU and complete first/last stage constructors "
                 "at actual dimensions on native meta initialization. GPU embedding synchronization, optimizer "
                 "construction/arithmetic, distributed training, remote operands and timing are unqualified.",
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)}}
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("TARGET_MODEL_CONSTRUCTORS_CPU_PASS", len(stages), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
