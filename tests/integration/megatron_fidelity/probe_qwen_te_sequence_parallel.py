"""Compare real and fake TE sequence-parallel boundaries at retained Qwen dimensions."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--worker-mode", choices=("native", "fake"))
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    output = options.output_directory.resolve()
    output.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    cases = json.loads(options.native_command_report.read_text())["cases"]
    case = next(item for item in cases if item["case"] == options.case)
    argv = case["resolved_argv"]

    def integer(flag):
        return int(argv[argv.index(flag) + 1])

    tp = integer("--tensor-model-parallel-size")
    sequence = integer("--seq-length")
    dimensions = {"tp": tp, "sequence": sequence, "micro_batch_size": integer("--micro-batch-size"),
                  "hidden_size": integer("--hidden-size"), "kv_channels": integer("--kv-channels"),
                  "heads": integer("--num-attention-heads"), "query_groups": integer("--num-query-groups"),
                  "layers": integer("--num-layers"), "ffn_hidden_size": integer("--ffn-hidden-size")}
    if tp <= 1 or sequence % tp:
        raise ValueError("The selected case must use divisible sequence parallelism with TP > 1")
    if options.worker_mode is None:
        commands = []
        for mode, world_size in (("native", tp), ("fake", 1)):
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       "--nproc-per-node", str(world_size), str(Path(__file__).resolve()),
                       "--native-command-report", str(options.native_command_report.resolve()),
                       "--case", options.case, "--seed", str(options.seed), "--output-directory", str(output),
                       "--local-report", str(options.local_report.resolve()), "--worker-mode", mode]
            commands.append({"mode": mode, "world_size": world_size, "command": command})
        report = {"scope": "Isolated TE forward boundary diagnostic; not full Qwen work or timing acceptance.",
                  "dimensions": dimensions, "commands": commands}
        if options.dry_run:
            print(json.dumps(report, indent=2))
            return 0
        output.mkdir(parents=True, exist_ok=False)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        env = dict(os.environ)
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        for item in commands:
            with (output / (item["mode"] + ".log")).open("w") as log:
                result = subprocess.run(item["command"], cwd=output, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            item["returncode"] = result.returncode
            if result.returncode:
                report["execution_completed"] = False
                break
            item["ranks"] = [json.loads((output / (item["mode"] + "_rank" + str(rank) + ".json")).read_text())
                             for rank in range(item["world_size"])]
        else:
            report["execution_completed"] = True
            native, fake = commands[0]["ranks"][0], commands[1]["ranks"][0]
            report["qkv_output_layout_matches"] = native["qkv_output"] == fake["qkv_output"]
            report["qkv_weight_layout_matches"] = native["qkv_weight"] == fake["qkv_weight"]
            report["projection_input_layout_matches"] = native["projection_input"] == fake["projection_input"]
            report["projection_output_layout_matches"] = native["projection_output"] == fake["projection_output"]
        text = json.dumps(report, indent=2) + "\n"
        (output / "comparison.json").write_text(text)
        options.local_report.write_text(text)
        print("QWEN_TE_BOUNDARIES", report.get("qkv_output_layout_matches"), flush=True)
        return 0 if report["execution_completed"] else 1

    sys.path.insert(0, str(ROOT))
    import torch
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.custom_layers.transformer_engine import (
        TELayerNormColumnParallelLinear, TERowParallelLinear)
    from audit_old_dense_work import tensor_layout
    from megatron.training.global_vars import set_args
    from types import SimpleNamespace

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    fake = options.worker_mode == "fake"
    set_args(SimpleNamespace(is_scaling_mode=fake, fake_tp=tp, tp_rank=rank, do_trace=False))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl")
    assert torch.distributed.get_world_size() == (1 if fake else tp)
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1 if fake else tp)
    model_parallel_cuda_manual_seed(options.seed)
    config = TransformerConfig(
        num_layers=dimensions["layers"], hidden_size=dimensions["hidden_size"],
        num_attention_heads=dimensions["heads"], num_query_groups=dimensions["query_groups"],
        kv_channels=dimensions["kv_channels"], ffn_hidden_size=dimensions["ffn_hidden_size"],
        tensor_model_parallel_size=tp, sequence_parallel=True, params_dtype=torch.bfloat16,
        bf16=True, gradient_accumulation_fusion=True, normalization="RMSNorm", is_scaling_mode=fake,
        fake_tp=tp, layernorm_epsilon=float(argv[argv.index("--norm-epsilon") + 1]))
    qkv_width = (dimensions["heads"] + 2 * dimensions["query_groups"]) * dimensions["kv_channels"]
    qkv = TELayerNormColumnParallelLinear(
        input_size=dimensions["hidden_size"], output_size=qkv_width, config=config,
        init_method=config.init_method, gather_output=False, bias=False, skip_bias_add=False,
        is_expert=False)
    projection_width = dimensions["heads"] * dimensions["kv_channels"]
    projection = TERowParallelLinear(
        input_size=projection_width, output_size=dimensions["hidden_size"], config=config,
        init_method=config.output_layer_init_method, bias=False, input_is_parallel=True,
        skip_bias_add=False, is_expert=False)
    local_sequence = sequence // tp
    inputs = torch.ones(local_sequence, dimensions["micro_batch_size"], dimensions["hidden_size"],
                        device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        qkv_output, _ = qkv(inputs)
        projection_input = torch.ones(qkv_output.shape[0], dimensions["micro_batch_size"],
                                      projection_width // tp, device="cuda", dtype=torch.bfloat16)
        projection_output, _ = projection(projection_input)
    torch.cuda.synchronize()
    te_sources = {}
    for name in ("transformer_engine.pytorch.module.base", "transformer_engine.pytorch.module.linear",
                 "transformer_engine.pytorch.module.layernorm_linear"):
        path = Path(importlib.import_module(name).__file__)
        te_sources[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    report = {"mode": options.worker_mode, "rank": rank, "dimensions": dimensions,
              "physical_world_size": torch.distributed.get_world_size(), "python": sys.version,
              "torch": torch.__version__, "te_version": importlib.metadata.version("transformer-engine"),
              "te_sources": te_sources, "qkv_input": tensor_layout(inputs),
              "qkv_weight": tensor_layout(qkv.weight), "qkv_output": tensor_layout(qkv_output),
              "projection_weight": tensor_layout(projection.weight),
              "projection_input": tensor_layout(projection_input),
              "projection_output": tensor_layout(projection_output),
              "outputs_finite": bool(torch.isfinite(qkv_output).all() and torch.isfinite(projection_output).all()),
              "device": torch.cuda.get_device_name()}
    assert report["outputs_finite"], "TE forward outputs must remain finite"
    (output / (options.worker_mode + "_rank" + str(rank) + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
