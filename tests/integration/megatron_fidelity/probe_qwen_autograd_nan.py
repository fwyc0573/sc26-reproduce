"""Identify the first NaN backward operation in a recorded Qwen fake command."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


if len(sys.argv) > 1 and sys.argv[1] == "--anomaly-worker":
    del sys.argv[1]
    sys.path.insert(0, str(ROOT))
    import torch

    torch.autograd.set_detect_anomaly(True, check_nan=True)
    runpy.run_path(str(Path(__file__).with_name("capture_old_dense_controls.py")), run_name="__main__")
else:
    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--command-report", type=Path, required=True)
        parser.add_argument("--tag", required=True)
        parser.add_argument("--cloud-directory", type=Path, required=True)
        parser.add_argument("--local-report", type=Path, required=True)
        parser.add_argument("--dry-run", action="store_true")
        options = parser.parse_args()
        cloud = options.cloud_directory.resolve()
        cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        source = json.loads(options.command_report.read_text())
        item = next(row for row in source["commands"] if row["tag"] == options.tag)
        command = list(item["command"])
        entry = next(index for index, value in enumerate(command)
                     if Path(value).name == "capture_old_dense_controls.py")
        command[entry:entry + 1] = [str(Path(__file__).resolve()), "--anomaly-worker"]
        command[0] = sys.executable
        command[command.index("--output") + 1] = str(cloud / "samples.json")
        command[command.index("--scaling-replay-cache-tag") + 1] = cloud.name
        report = {
            "scope": "Expected-failure autograd diagnosis; this is not a functional or timing pass.",
            "command": command, "source_command_report": str(options.command_report),
            "tag": options.tag, "source": str(ROOT), "python": sys.version,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                "megatron/core/transformer/moe/moe_layer.py", "megatron/core/tensor_parallel/mappings.py",
                "tests/integration/megatron_fidelity/capture_old_dense_controls.py")},
            "functional_fit_pass": False,
        }
        if options.dry_run:
            print(json.dumps(report, indent=2))
            return 0
        cloud.mkdir(parents=True, exist_ok=False)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        env = os.environ.copy()
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
        log = cloud / "anomaly.log"
        with log.open("w") as output:
            result = subprocess.run(command, cwd=cloud, env=env, stdout=output, stderr=subprocess.STDOUT)
        text = log.read_text()
        matches = re.findall(r"Function '([^']+)' returned nan values", text)
        report.update(model_returncode=result.returncode, log=str(log), nan_backward_operations=matches,
                      anomaly_identified=result.returncode != 0 and bool(matches))
        payload = json.dumps(report, indent=2) + "\n"
        (cloud / "diagnosis.json").write_text(payload)
        options.local_report.write_text(payload)
        print("QWEN_AUTOGRAD_NAN", json.dumps(matches), flush=True)
        return 0 if report["anomaly_identified"] else 1

    if __name__ == "__main__":
        raise SystemExit(main())
