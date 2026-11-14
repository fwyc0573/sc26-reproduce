"""Qualify the pinned target imports and actual H800 Torch/TE dense and expert kernels."""

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def qualify_triton_driver():
    """Load the native driver extension using the configured CUDA library."""
    from triton.backends.nvidia.driver import CudaUtils, libcuda_dirs

    library_path = os.environ.get("TRITON_LIBCUDA_PATH")
    if not library_path:
        raise ValueError("Set TRITON_LIBCUDA_PATH to the qualified CUDA driver library directory")
    directories = libcuda_dirs()
    if directories != [library_path]:
        raise ValueError("Triton selected a different CUDA driver library directory")
    CudaUtils()
    return {"library_directories": directories, "native_extension_import_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud-output", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--tokens-per-expert", type=int, required=True)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--output-size", type=int, required=True)
    args = parser.parse_args()
    if args.cloud_output is not None:
        args.cloud_output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    source = args.target_source.resolve()
    sys.path.insert(0, str(source))
    report = {"scope": "Runtime imports and exact kernel arithmetic; not model timing acceptance.",
              "python": sys.version, "executable": sys.executable, "target_source": str(source),
              "imports": {}, "kernels": [], "cpu_only": args.cpu_only,
              "dimensions": {name: getattr(args, name) for name in
                             ("experts", "tokens_per_expert", "hidden_size", "output_size")}}
    try:
        import torch
        import transformer_engine.pytorch as te
        report["packages"] = {name: importlib.metadata.version(name) for name in
                              ("torch", "transformer_engine", "transformer_engine_torch")}
        report["cuda_build"] = torch.version.cuda
        report["cudnn"] = torch.backends.cudnn.version()
        report["triton_driver"] = qualify_triton_driver()
        for name in ("megatron.core", "megatron.core.models.gpt.gpt_model",
                     "megatron.core.transformer.moe.experts", "megatron.training.arguments",
                     "megatron.training.training"):
            module = importlib.import_module(name)
            Path(module.__file__).resolve().relative_to(source)
            report["imports"][name] = str(module.__file__)
        if not args.cpu_only:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True, check=True)
            report["nvidia_smi"] = result.stdout
            torch.cuda.init()
            report["gpu"] = torch.cuda.get_device_name()
            report["loaded_libcuda"] = [line.strip() for line in Path("/proc/self/maps").read_text().splitlines()
                                       if "/libcuda.so" in line]
            tokens = args.tokens_per_expert * args.experts
            for dtype in (torch.float16, torch.bfloat16):
                left = torch.ones(tokens, args.hidden_size, device="cuda", dtype=dtype)
                right = torch.ones(args.hidden_size, args.output_size, device="cuda", dtype=dtype)
                output = left @ right
                assert torch.equal(output, torch.full_like(output, args.hidden_size))
                report["kernels"].append({"operator": "torch_mm", "dtype": str(dtype), "exact": True})
                for operator, groups in (("te_linear", 1), ("te_grouped_linear", args.experts)):
                    module = (te.Linear(args.hidden_size, args.output_size, bias=False, params_dtype=dtype)
                              if groups == 1 else te.GroupedLinear(groups, args.hidden_size,
                                                                 args.output_size, bias=False, params_dtype=dtype))
                    with torch.no_grad():
                        for parameter in module.parameters():
                            parameter.fill_(1)
                    inputs = left.clone().requires_grad_(True)
                    output = (module(inputs) if groups == 1 else
                              module(inputs, [args.tokens_per_expert] * groups))
                    assert torch.equal(output, torch.full_like(output, args.hidden_size))
                    output.float().sum().backward()
                    assert torch.equal(inputs.grad, torch.full_like(inputs, args.output_size))
                    expected_weight_grad = tokens if groups == 1 else args.tokens_per_expert
                    for parameter in module.parameters():
                        assert torch.equal(parameter.grad, torch.full_like(parameter, expected_weight_grad))
                    report["kernels"].append({"operator": operator, "dtype": str(dtype),
                                              "output_exact": True, "input_gradient_exact": True,
                                              "weight_gradient_exact": True})
            torch.cuda.synchronize()
        report["pass"] = True
    except Exception:
        report["pass"] = False
        report["traceback"] = traceback.format_exc()
    for destination in (args.output, args.cloud_output):
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("TARGET_RUNTIME_PROBE_PASS" if report["pass"] else "TARGET_RUNTIME_PROBE_FAIL", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
