"""Record the baseline image, mounted source, and actual GPU runtime."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback


def command_output(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud-output", type=Path, required=True)
    args = parser.parse_args()
    args.cloud_output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    report = {
        "host": socket.gethostname(),
        "python": sys.version,
        "executable": sys.executable,
        "source": str(root),
        "cmd_sha256": hashlib.sha256((root / "megatron/profiler/cmd.py").read_bytes()).hexdigest(),
        "imports": {},
        "tools": {},
    }
    for name in ("torch", "transformer_engine.pytorch", "apex", "grouped_gemm", "pytest", "megatron.training.training"):
        try:
            module = importlib.import_module(name)
            report["imports"][name] = {
                "ok": True, "version": getattr(module, "__version__", None),
                "file": getattr(module, "__file__", None),
            }
        except Exception:
            report["imports"][name] = {"ok": False, "traceback": traceback.format_exc()}
    for name in ("torch", "transformer-engine", "grouped-gemm", "apex", "pytest"):
        try:
            report.setdefault("packages", {})[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report.setdefault("packages", {})[name] = None
    for name, arguments in (("nvidia-smi", ["-L"]), ("nsys", ["--version"]), ("ncu", ["--version"]), ("nvcc", ["--version"])):
        path = shutil.which(name)
        report["tools"][name] = {"path": path}
        if path:
            report["tools"][name].update(command_output([path] + arguments))
    try:
        import torch
        report["cuda"] = {
            "build": torch.version.cuda,
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "cudnn": torch.backends.cudnn.version(),
        }
        if torch.cuda.is_available():
            report["cuda"]["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            inputs = torch.ones((16, 64), device="cuda")
            weights = torch.ones((64, 16), device="cuda")
            output = inputs @ weights
            torch.cuda.synchronize()
            report["cuda"]["gemm_exact"] = bool(torch.equal(output, torch.full_like(output, 64)))
    except Exception:
        report["cuda_error"] = traceback.format_exc()
    report["pass"] = bool(
        report.get("cuda", {}).get("gemm_exact")
        and report["imports"]["megatron.training.training"]["ok"]
        and report["tools"]["nsys"]["path"]
    )
    for destination in (args.output, args.cloud_output):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("BASELINE_RUNTIME_PROBE_PASS" if report["pass"] else "BASELINE_RUNTIME_PROBE_FAIL", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
