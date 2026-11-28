"""Qualify actual Dense constructors before allocating target training GPUs."""

import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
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


def attention_setting(chunk=None):
    import os
    import torch
    setting = dict(environment=os.environ.get('NVTE_ALLOW_NONDETERMINISTIC_ALGO'),
                   torch_deterministic=torch.are_deterministic_algorithms_enabled())
    if chunk is not None:
        setting['modules'] = [layer.self_attention.core_attention.deterministic for layer in chunk.decoder.layers]
    return setting


def check_attention(case, setting, *, modules=True):
    from target_dense_timing_matrix import require
    from target_timing_cases import training_arguments
    allowed = (case.attention_environment,) if case.requires_attention_readback else (None, '1')
    require(isinstance(setting, dict) and 'environment' in setting and setting['environment'] in allowed
            and setting.get('torch_deterministic') is False,
            'Attention environment differs from the case')
    if modules:
        argv = training_arguments(case, None)
        layers = int(argv[argv.index('--num-layers') + 1]) // case.pp
        values = setting.get('modules', [])
        require(isinstance(values, list) and len(values) == layers and all(v is case.attention_deterministic for v in values),
                'Resolved attention modules differ from the case')


def checked_attention(case, chunk=None):
    setting = attention_setting(chunk)
    check_attention(case, setting, modules=chunk is not None)
    return setting


def check_recorded_attention(case, report, *, modules=True):
    # Older default-kernel receipts predate this field. Never ignore a supplied readback.
    if case.requires_attention_readback or 'attention_setting' in report:
        check_attention(case, report.get('attention_setting'), modules=modules)


MARKED_V1_RECORDER_SHA256 = '138bbf3d301a810b47880a62203740e6642f293e867fe48d515a666a0f56dd0b'


PRE_READBACK_RECORDER_SHA256 = frozenset({
    '0ce2ede4f4c0f9af7987a79aa5057573105998245aa527d4e3a620f8b455c729',
    '3d6d25527e63699eab4274fa3163d0c313d64745ea0515837a16b2bd963dc8a6',
    'fa3bbb6e06950fea15ec8ff7f290db83565a03e93e21651518fc15933d1d7e1c',
})


def recorder_pins(sources):
    from target_dense_timing_matrix import require
    require(isinstance(sources, dict), 'Invalid recorder source manifest')
    pins = [v for p, v in sources.items() if Path(p).name == 'run_target_overlap_operands.py']
    require(all(isinstance(pin, str) for pin in pins), 'Invalid recorder SHA pin')
    return pins


def check_qualified_attention(case, native, qualified, *, native_owner=None, native_verified=None, submitted=None, read=Path.read_bytes):
    """Apply the same rank policy to a freshly qualified report and to released bytes."""
    from target_dense_timing_matrix import require
    check_recorded_attention(case, native, modules=False)
    ranks = native.get('ranks', [])
    present = ['attention_setting' in row for row in ranks]
    if not (case.requires_attention_readback or any(present) or 'attention_setting' in native or 'attention_settings' in qualified):
        from target_timing_cases import check_operand_identity
        evidence = case.evidence()
        if native_owner is None:
            path = evidence['native_submission']
            native_owner = json.loads(read(path)) if path.is_file() else {}
        if native_verified is None:
            path = evidence['native_verified']
            native_verified = json.loads(read(path)) if path.is_file() else {}
        require(isinstance(native_owner, dict) and isinstance(native_verified, dict), 'Invalid historical native release')
        check_operand_identity(case, native_owner, native_verified)
        directory = qualified.get('native_directory')
        checksum = qualified.get('native_business_sha256')
        require(native_owner.get('case') == native.get('case') == case.name and
                native_verified.get('case', case.name) == case.name and
                all(r.get('pilot_steps') == case.pilot_steps for r in (native, native_owner, native_verified)) and
                isinstance(directory, str) and native_owner.get('cloud_directory') == directory and
                native.get('native_directory', directory) == directory and
                native_owner.get('freeze_released') is True and native_owner.get('owner_exit_code') == 0 and
                native_owner.get('terminal', {}).get('phase') == 'Succeeded' and native_verified.get('passed') is True and
                isinstance(checksum, str) and native_verified.get('business_sha256') == checksum and
                native_verified.get('release_evidence') == native_owner.get('source_release_evidence'),
                'Missing attention readbacks without authenticated pre-readback recorder and verified native business')
        pins = recorder_pins(native_owner.get('source_sha256', {}))
        require(pins, 'Missing attention readbacks without authenticated pre-readback recorder')
        if case.context_operands:
            pins.extend(recorder_pins(native.get('context_source_sha256', {})))
        if isinstance(submitted, dict):
            pins.extend(recorder_pins(submitted.get('source_sha256', submitted)))
        require(pins and all(pin in PRE_READBACK_RECORDER_SHA256 for pin in pins),
                'Missing attention readbacks without authenticated pre-readback recorder')
        return
    settings = qualified.get('attention_settings')
    require(isinstance(settings, list) and len(settings) == case.world, 'Missing qualified rank attention settings')
    require([row['rank'] for row in ranks] == list(range(case.world)), 'Missing recorded rank attention settings')
    if case.is_memory_pilot and not any(present):
        from memory_pilot import digest, require_header
        for report in (native, qualified):
            require_header(case, report)
        if native_owner is None:
            native_owner = json.loads(read(case.evidence()['native_submission']))
        from target_timing_cases import check_operand_identity
        check_operand_identity(case, native_owner)
        # CP2 also embeds the recorder hash in its native wire inventory.
        sources = [native_owner['source_sha256']]
        if case.context_operands:
            sources.append(native['context_source_sha256'])
        for source in sources:
            pins = recorder_pins(source)
            require(pins == [MARKED_V1_RECORDER_SHA256], 'Foreign historical marked-v1 recorder')
        require(native['attention_setting'] == {
            'environment': '1', 'torch_deterministic': False} and all(
            row.get('report') == str(Path(native['native_directory']) / 'samples/audit' / f'rank{i}.json') and
            digest(row.get('report_sha256')) for i, row in enumerate(ranks)), 'Foreign historical marked-v1 recorder or rank audits')
    else:
        require('attention_setting' in native and all(present) and all(row['attention_setting'] == setting for row, setting in zip(ranks, settings)),
                'Wrong qualified attention setting for recorded rank')
    for setting in settings:
        check_attention(case, setting)


@contextmanager
def observe_model_attention(case, report):
    """Inspect the constructed stage once, before the measured training loop starts."""
    from functools import wraps
    from unittest.mock import patch
    from megatron.core.utils import unwrap_model
    import megatron.training.training as training
    original = training.setup_model_and_optimizer

    @wraps(original)
    def setup(*args, **kwargs):
        result = original(*args, **kwargs)
        chunk, = unwrap_model(result[0])
        report['attention_setting'] = checked_attention(case, chunk)
        return result

    with patch.object(training, 'setup_model_and_optimizer', setup):
        yield
    if 'attention_setting' not in report:
        raise ValueError('Missing constructed attention stage')


def check_attention_pair(case, reference, candidate):
    from target_dense_timing_matrix import require
    for audit in (reference, candidate):
        check_attention(case, audit.get('attention_setting'))
    require(reference['attention_setting'] == candidate['attention_setting'], 'Attention recorder/replay readback differs')


def resolved_control(args, config):
    """Values returned by the target parser and GPT configuration builder."""
    return {"world_size": args.world_size, "tp": config.tensor_model_parallel_size,
            "pp": config.pipeline_model_parallel_size, "ep": config.expert_model_parallel_size,
            "cp": config.context_parallel_size, "dp": args.data_parallel_size,
            "transformer_impl": config.transformer_impl, "sequence_parallel": config.sequence_parallel,
            "bf16": args.bf16, "fp16": args.fp16, "params_dtype": str(config.params_dtype),
            "num_experts": args.num_experts, "use_distributed_optimizer": args.use_distributed_optimizer,
            "overlap_grad_reduce": args.overlap_grad_reduce, "ddp_bucket_size": args.ddp_bucket_size,
            "seq_length": args.seq_length, "micro_batch_size": args.micro_batch_size,
            "global_batch_size": args.global_batch_size, "train_iters": args.train_iters}


def expected_control(case):
    from target_timing_cases import training_arguments
    argv = training_arguments(case, None)

    def number(option):
        return int(argv[argv.index(option) + 1])

    return {"world_size": case.world, "tp": case.tp, "pp": case.pp, "ep": case.ep,
            "cp": case.cp, "dp": case.world // (case.tp * case.pp * case.cp),
            "transformer_impl": case.transformer_impl, "sequence_parallel": "--sequence-parallel" in argv,
            "bf16": "--bf16" in argv, "fp16": "--fp16" in argv,
            "params_dtype": ("torch.bfloat16" if "--bf16" in argv else "torch.float16" if "--fp16" in argv else "torch.float32"),
            "num_experts": number("--num-experts") if "--num-experts" in argv else None,
            "use_distributed_optimizer": "--use-distributed-optimizer" in argv,
            "overlap_grad_reduce": case.overlap_grad_reduce, "ddp_bucket_size": case.bucket_size,
            "seq_length": number("--seq-length"), "micro_batch_size": number("--micro-batch-size"),
            "global_batch_size": case.global_batch, "train_iters": number("--train-iters")}


def fit_argument_readback(case, args):
    """Read scalar frozen options from the pinned parser, never from an argv echo."""
    from target_timing_cases import training_arguments
    argv = training_arguments(case, None)
    observed = {}
    i = 0
    while i < len(argv):
        flag = argv[i]
        key = flag.removeprefix("--").replace("-", "_")
        if not flag.startswith("--") or flag in observed or not hasattr(args, key):
            raise ValueError(f"{case.name}: cannot read back frozen argument {flag}")
        actual = getattr(args, key)
        i += 1
        raw = argv[i] if i < len(argv) and not argv[i].startswith("--") else None
        if raw is None:
            matches = actual is True
        else:
            matches = type(actual) in (str, float, int) and type(actual)(raw) == actual
            i += 1
        if not matches:
            raise ValueError(f"{case.name}: resolved {flag}={actual!r} differs from frozen {raw!r}")
        observed[flag] = actual
    return observed


def te_stage_matches(stage, case, rank, arguments):
    layers = int(arguments[arguments.index("--num-layers") + 1])
    pp_rank = rank // (case.world // case.pp)
    check_recorded_attention(case, stage)
    return (stage.get("pp_rank") == pp_rank and stage.get("layers") == layers // case.pp
            and stage.get("pre_process") is (pp_rank == 0) and stage.get("post_process") is (pp_rank == case.pp - 1)
            and stage.get("mask") == "causal" and stage.get("core_attention") ==
            "megatron.core.extensions.transformer_engine.TEDotProductAttention")


def inspect_te_stage(model, pp_rank, config):
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch import DotProductAttention

    attention = [layer.self_attention.core_attention for layer in model.decoder.layers]
    if not (len(attention) == config.num_layers // config.pipeline_model_parallel_size
            and all(isinstance(core, TEDotProductAttention) and isinstance(core, DotProductAttention)
                    and core.attn_mask_type == "causal" and not core.config.sequence_parallel
                    and core.config.context_parallel_size == 1 for core in attention)
            and model.pre_process == (pp_rank == 0)
            and model.post_process == (pp_rank == config.pipeline_model_parallel_size - 1)):
        raise ValueError("Constructed GPT stage differs from the registered dense causal TE control")
    return {"pp_rank": pp_rank, "layers": len(attention), "core_attention": type(attention[0]).__module__
            + "." + type(attention[0]).__name__, "mask": attention[0].attn_mask_type,
            "pre_process": model.pre_process, "post_process": model.post_process}


def probe_te_control(options, ready, case):
    """Run real target/TE constructors without parameter storage or a CUDA context."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from target_timing_cases import training_arguments
    from capture_target_native import load_module

    target = options.target_source.resolve()
    if not (ready["passed"] and ready["execution_completed"] and ready["target_source"] == str(target)
            and ready["arguments"] == training_arguments(case, None) and options.world_size == case.world):
        raise ValueError("Constructor input differs from the CPU-qualified frozen control")
    sys.path.insert(0, str(target))
    import torch
    import torch.distributed as dist
    import pretrain_gpt as entry
    import inspect
    import transformer_engine as te
    from torch._subclasses.fake_tensor import FakeTensorMode
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.training.argument_utils import gpt_config_from_args
    from megatron.training.global_vars import unset_global_variables
    from megatron.training.models.gpt import GPTModelBuilder

    if torch.cuda.device_count() or Path(entry.__file__).resolve() != target / "pretrain_gpt.py":
        raise ValueError("The meta probe needs a CPU-only process and the pinned training entry")
    adapter_source = Path(__file__).resolve().parents[3] / "megatron/profiler/core020_process_groups.py"
    adapter = load_module("constructor_logical_groups", adapter_source)
    sources = {Path(__file__).resolve(), options.ready_report.resolve(), case.configuration, adapter_source,
               Path(entry.__file__), *(Path(inspect.getfile(cls)) for cls in TEDotProductAttention.__mro__[:3])}
    stages = []
    os.environ.update(RANK="0", WORLD_SIZE=str(case.world))
    sys.argv = [str(target / "pretrain_gpt.py"), *ready["arguments"]]
    with patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(major=9, minor=0)), \
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), redirect_stdout(io.StringIO()):
        args = entry.parse_and_validate_args()
        model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=False)
        resolved = resolved_control(args, model_cfg.transformer)
        if options.fit_readback:
            readback = fit_argument_readback(case, args)
        if resolved != expected_control(case):
            raise ValueError(f"Pinned constructor resolved a different configuration: {resolved}")
        overrides = dict(use_cpu_initialization=True, init_model_with_meta_device=True, perform_initialization=False)
        config = replace(model_cfg.transformer, **overrides)
        model_cfg = replace(model_cfg, transformer=config)
        with tempfile.TemporaryDirectory(dir=options.temporary_directory) as scratch:
            dist.init_process_group("gloo", init_method=Path(scratch, "rdv").as_uri(), rank=0, world_size=1)
            try:
                for rank in range(case.world):
                    with adapter.logical_model_parallel(rank, case.world, case.tp, case.pp, case.ep,
                            get_embedding_ranks=entry.get_embedding_ranks, context_parallel_size=case.cp) as groups:
                        # TE's base constructor checks availability even for CPU/meta parameters.
                        # No TE class, module constructor, allocation kernel or attention op is replaced.
                        # The CP constructor caches a stream for later attention calls. No kernels run here.
                        stream = patch.object(TEDotProductAttention, "cp_stream", object()) if case.cp > 1 else nullcontext()
                        with stream, FakeTensorMode(), torch.device("meta"), patch.object(torch.cuda, "is_available", return_value=True):
                            model = GPTModelBuilder(model_cfg).build_model(groups)
                            if case.context_operands:
                                from context_operands import inspect_te_stage as inspect_context_stage
                                stage = inspect_context_stage(model, groups.pp.rank(), config, case)
                            else:
                                stage = inspect_te_stage(model, groups.pp.rank(), config)
                            stage['attention_setting'] = checked_attention(case, model)
                            if any(p.untyped_storage().device.type != "meta" for p in model.parameters()):
                                raise ValueError("The CPU constructor probe allocated parameter storage")
                            stages.append(dict(stage, rank=rank, parameters=sum(p.numel() for p in model.parameters())))
                            del model
            finally:
                dist.destroy_process_group()
                unset_global_variables()
    report = {"passed": True, "execution_completed": True, "case": case.name, "arguments": ready["arguments"],
              "resolved_configuration": resolved, "stages": stages, "torch": torch.__version__, "te": te.__version__,
              "constructor_overrides": overrides, "scope": "Real GPT/TE module tree, meta storage; Gloo singleton, "
              "logical groups, SM90 properties and CUDA availability metadata only. No forward, backward or CUDA kernels.",
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}}
    if options.fit_readback:
        report["resolved_fit_arguments"] = readback
    if case.cp > 1:
        report["cp_stream_fixture"] = "opaque constructor-only stream; no execution"
    with options.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_TE_META_CONSTRUCTORS_PASS", case.name, [(s["rank"], s["layers"], s["core_attention"]) for s in stages])
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--ready-report", type=Path, required=True)
    parser.add_argument("--fit-readback", action="store_true", help="Check every scalar frozen option on the pinned parser")
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    invocation = list(sys.argv)
    target = options.target_source.resolve()
    ready = json.loads(options.ready_report.read_text())
    from target_timing_cases import get_case
    if ready.get("case") and get_case(ready["case"]).dense_te:
        return probe_te_control(options, ready, get_case(ready["case"]))
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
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
