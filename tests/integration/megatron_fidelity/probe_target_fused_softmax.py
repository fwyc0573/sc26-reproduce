"""Qualify the configured native fused softmax dependency and kernel selection."""

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--constructor-report", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    invocation = list(sys.argv)
    sys.path.insert(0, str(options.target_source.resolve()))
    report = json.loads(options.constructor_report.read_text())
    assert report["passed"] and report["execution_completed"]
    os.environ.update(RANK="0", WORLD_SIZE=str(options.world_size))
    sys.argv = report["arguments"]
    import pretrain_gpt as entry
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.utils import attention_mask_func
    with redirect_stdout(io.StringIO()):
        args = entry.parse_and_validate_args()
    config = core_transformer_config_from_args(args)
    assert config.masked_softmax_fusion and config.fp16
    assert not config.apply_query_key_layer_scaling
    softmax = FusedScaleMaskSoftmax(input_in_fp16=config.fp16, input_in_bf16=config.bf16,
        attn_mask_type=AttnMaskType.causal, scaled_masked_softmax_fusion=config.masked_softmax_fusion,
        mask_func=attention_mask_func, softmax_in_fp32=config.attention_softmax_in_fp32, scale=None)
    shape = (args.micro_batch_size, config.num_attention_heads // config.tensor_model_parallel_size,
             args.seq_length, args.seq_length)
    available = softmax.is_kernel_available(None, *shape)
    assert available
    batch_per_block = softmax.get_batch_per_block(shape[2], shape[3], shape[0], shape[1])
    extensions = []
    for name in ("scaled_masked_softmax_cuda", "scaled_upper_triang_masked_softmax_cuda"):
        module = importlib.import_module(name)
        assert callable(module.forward) and callable(module.backward)
        path = Path(module.__file__).resolve()
        extensions.append({"name": name, "path": str(path),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    source_paths = [Path(__file__).resolve(), options.constructor_report.resolve(),
                    Path(entry.__file__).resolve(), options.target_source / "megatron/core/fusions/fused_softmax.py"]
    source_paths += [Path(row["path"]) for row in extensions]
    result = {"execution_completed": True, "passed": True, "command": invocation,
        "python": sys.version, "shape": shape, "dtype": str(config.params_dtype),
        "masked_softmax_fusion": config.masked_softmax_fusion, "causal_kernel_available": available,
        "batch_per_block": batch_per_block, "extensions": extensions,
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        "scope": "Actual configured native CPU kernel-availability branch and extension imports. "
                 "GPU softmax forward/backward arithmetic and native training are unqualified."}
    with options.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print("TARGET_FUSED_SOFTMAX_CPU_PASS", shape, batch_per_block, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
