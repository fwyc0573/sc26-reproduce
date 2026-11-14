"""Build the required native Apex weight-gradient extension on the CPU host."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apex-source", type=Path, required=True)
    parser.add_argument("--build-directory", type=Path, required=True)
    parser.add_argument("--cuda-arch", required=True)
    parser.add_argument("--build-jobs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    source = options.apex_source.resolve()
    runtime = Path(sys.prefix)
    site = runtime / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    cuda = site / "nvidia/cu13"
    if not (cuda / "bin/nvcc").is_file():
        raise ValueError("Qualified CUDA13 compiler must exist before building the extension")
    setup = source / "setup.py"
    expressions = [node for node in ast.walk(ast.parse(setup.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "CUDAExtension"
        and any(keyword.arg == "name" and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == "fused_weight_gradient_mlp_cuda" for keyword in node.keywords)]
    if len(expressions) != 1:
        raise ValueError("Expected one native weight-gradient CUDAExtension declaration")
    declaration = ast.unparse(expressions[0])
    options.build_directory.mkdir(parents=True, exist_ok=True)
    link_directory = options.build_directory / "libraries"
    link_directory.mkdir(exist_ok=True)
    cudart = cuda / "lib/libcudart.so.13"
    if not cudart.is_file():
        raise ValueError("Qualified CUDA13 runtime library is missing")
    link = link_directory / "libcudart.so"
    if not link.is_symlink():
        link.symlink_to(cudart)
    selected_setup = options.build_directory / "setup.py"
    selected_setup.write_text(
        "import os\nfrom setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n"
        f"this_dir = {str(source)!r}\n"
        f"extension = {declaration}\n"
        f"extension.library_dirs.append({str(link_directory.resolve())!r})\n"
        "setup(name='megatron-native-weight-gradient', ext_modules=[extension], "
        "cmdclass={'build_ext': BuildExtension})\n")
    env = dict(os.environ, CUDA_HOME=str(cuda), TORCH_CUDA_ARCH_LIST=options.cuda_arch,
        MAX_JOBS=str(options.build_jobs), TMPDIR="/data/ycfeng/tmp", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = str(runtime / "bin") + os.pathsep + str(cuda / "bin") + os.pathsep + env["PATH"]
    env["CPATH"] = os.pathsep.join(str(p) for p in (site / "nvidia").glob("*/include"))
    env["LIBRARY_PATH"] = os.pathsep.join(str(p) for p in (site / "nvidia").glob("*/lib"))
    env["LD_LIBRARY_PATH"] = env["LIBRARY_PATH"] + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    command = [sys.executable, str(selected_setup), "build_ext", "--build-temp",
        str(options.build_directory / "objects"), "--build-lib", str(site)]
    print("TARGET_WEIGHT_GRADIENT_BUILD", json.dumps(command), flush=True)
    subprocess.run(command, cwd=source, env=env, check=True)
    verification = [sys.executable, "-c", "import torch, fused_weight_gradient_mlp_cuda as ext; "
        "print(ext.__file__); assert all(hasattr(ext, name) for name in "
        "('wgrad_gemm_accum_fp32','wgrad_gemm_accum_fp16'))"]
    result = subprocess.check_output(verification, env=env, text=True)
    extension = Path(result.strip().splitlines()[-1])
    sources = [setup, selected_setup, source / "csrc/type_shim.h"]
    sources.extend(source / "csrc/megatron" / name for name in (
        "fused_weight_gradient_dense.cpp", "fused_weight_gradient_dense_cuda.cu",
        "fused_weight_gradient_dense_16bit_prec_cuda.cu"))
    report = {"scope": "CPU build and runtime import of the unchanged native weight-gradient extension. GPU arithmetic is unqualified.",
        "python": sys.version, "runtime": str(runtime), "apex_source": str(source), "command": command,
        "cuda_arch": options.cuda_arch, "extension": str(extension), "extension_bytes": extension.stat().st_size,
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(), "execution_completed": True,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    with options.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_WEIGHT_GRADIENT_CPU_PASS", extension, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
