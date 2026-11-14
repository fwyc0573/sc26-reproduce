"""Build selected native Apex extensions on the CPU host."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


EXTENSION_SYMBOLS = {
    "fused_weight_gradient_mlp_cuda": ("wgrad_gemm_accum_fp32", "wgrad_gemm_accum_fp16"),
    "fused_layer_norm_cuda": ("forward_affine", "backward_affine"),
    "fast_layer_norm": ("ln_fwd", "ln_bwd"),
    "scaled_masked_softmax_cuda": ("forward", "backward", "get_batch_per_block"),
    "scaled_upper_triang_masked_softmax_cuda": ("forward", "backward"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apex-source", type=Path, required=True)
    parser.add_argument("--build-directory", type=Path, required=True)
    parser.add_argument("--cuda-arch", required=True)
    parser.add_argument("--build-jobs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extensions", nargs="+",
        choices=tuple(EXTENSION_SYMBOLS),
        default=["fused_weight_gradient_mlp_cuda"])
    options = parser.parse_args()
    source = options.apex_source.resolve()
    runtime = Path(sys.prefix)
    site = runtime / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    cuda = site / "nvidia/cu13"
    if not (cuda / "bin/nvcc").is_file():
        raise ValueError("Qualified CUDA13 compiler must exist before building the extension")
    setup = source / "setup.py"
    native_setup = ast.parse(setup.read_text())
    declarations = {}
    for name in options.extensions:
        expressions = [node for node in ast.walk(native_setup)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "CUDAExtension"
            and any(keyword.arg == "name" and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value == name for keyword in node.keywords)]
        if len(expressions) != 1:
            raise ValueError(f"Expected one native CUDAExtension declaration for {name}")
        declarations[name] = ast.unparse(expressions[0])
    generator_setup = []
    if "fast_layer_norm" in declarations:
        for node in native_setup.body:
            if (isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name)
                            and target.id in ("generator_flag", "torch_dir") for target in node.targets)):
                generator_setup.append(ast.unparse(node))
            if isinstance(node, ast.If) and any(
                    isinstance(item, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "generator_flag"
                            for target in item.targets) for item in node.body):
                generator_setup.append(ast.unparse(node))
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
        "import os\nimport torch\nfrom setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n"
        f"this_dir = {str(source)!r}\n"
        + "\n".join(generator_setup) + "\n"
        + "extensions = [" + ",\n".join(declarations.values()) + "]\n"
        + "for extension in extensions:\n"
        + f"    extension.library_dirs.append({str(link_directory.resolve())!r})\n"
        + "setup(name='megatron-native-apex', ext_modules=extensions, "
        + "cmdclass={'build_ext': BuildExtension})\n")
    env = dict(os.environ, CUDA_HOME=str(cuda), TORCH_CUDA_ARCH_LIST=options.cuda_arch,
        MAX_JOBS=str(options.build_jobs), TMPDIR="/data/ycfeng/tmp", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = str(runtime / "bin") + os.pathsep + str(cuda / "bin") + os.pathsep + env["PATH"]
    env["CPATH"] = os.pathsep.join(str(p) for p in (site / "nvidia").glob("*/include"))
    env["LIBRARY_PATH"] = os.pathsep.join(str(p) for p in (site / "nvidia").glob("*/lib"))
    env["LD_LIBRARY_PATH"] = env["LIBRARY_PATH"] + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    command = [sys.executable, str(selected_setup), "build_ext", "--build-temp",
        str(options.build_directory / "objects"), "--build-lib", str(site)]
    print("TARGET_APEX_EXTENSIONS_BUILD", json.dumps(command), flush=True)
    subprocess.run(command, cwd=source, env=env, check=True)
    extensions = []
    sources = {setup, selected_setup}
    for name in declarations:
        verification = [sys.executable, "-c",
            "import importlib, torch; " + f"ext = importlib.import_module({name!r}); "
            + f"assert all(hasattr(ext, name) for name in {EXTENSION_SYMBOLS[name]!r}); print(ext.__file__)"]
        result = subprocess.check_output(verification, env=env, text=True)
        extension = Path(result.strip().splitlines()[-1])
        extensions.append({"name": name, "extension": str(extension),
            "extension_bytes": extension.stat().st_size,
            "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
            "symbols": list(EXTENSION_SYMBOLS[name])})
    for extension_source in (source / "csrc", source / "apex/contrib/csrc/layer_norm"):
        sources.update(path for path in extension_source.rglob("*") if path.is_file())
    report = {"scope": "CPU build and runtime import of unchanged native Apex extensions. GPU arithmetic is unqualified.",
        "python": sys.version, "runtime": str(runtime), "apex_source": str(source), "command": command,
        "cuda_arch": options.cuda_arch, "extensions": extensions, "execution_completed": True,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}}
    if len(extensions) == 1:
        report.update({key: value for key, value in extensions[0].items()
                       if key in ("extension", "extension_bytes", "extension_sha256")})
    with options.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_APEX_EXTENSIONS_CPU_PASS", options.extensions, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
