"""Capture native post-reduction tensors and optimizer state with the existing B workload."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    fit = subprocess.run([sys.executable, str(Path(__file__).with_name("old_dense_fit.py")),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--audit-work", "--native-pipeline-replay", "--initial-loss-scale", "128", "--dry-run"],
        check=True, capture_output=True, text=True)
    command = json.loads(fit.stdout)["commands"][1]
    command.extend(["--native-reduction-directory", str(cloud / "native_reductions"),
                    "--optimizer-state-fingerprints"])
    report = {"scope": "Two-step native numerical audit with tensor copies; not timing acceptance.",
              "source": str(root), "python": sys.version, "command": command}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    with (cloud / "native.log").open("w") as output:
        result = subprocess.run(command, cwd=cloud, env=env,
                                stdout=output, stderr=subprocess.STDOUT)
    report["returncode"] = result.returncode
    if result.returncode:
        for destination in (cloud / "state_capture.json", options.local_report):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2) + "\n")
        return result.returncode
    report["ranks"] = [json.loads((cloud / "native_audit" / f"rank{rank}.json").read_text())
                       for rank in range(4)]
    report["execution_completed"] = result.returncode == 0 and all(
        rank.get("execution_completed") and rank.get("optimizer_norms_finite")
        and len(rank["steps"]) == 2 and all(step.get("reduction_snapshot")
            and step.get("optimizer_state") for step in rank["steps"])
        for rank in report["ranks"])
    (cloud / "state_capture.json").write_text(json.dumps(report, indent=2) + "\n")
    selected = dict(report, ranks=[{
        "rank": rank["logical_rank"], "source_sha256": rank["source_sha256"],
        "execution_completed": rank.get("execution_completed"),
        "optimizer_norms_finite": rank.get("optimizer_norms_finite"),
        "steps": [{key: step.get(key) for key in
            ("iteration", "forward_count", "backward_count", "optimizer", "reduction_snapshot",
             "model_parallel_scalar_reductions")} for step in rank["steps"]],
        "raw_audit": str(cloud / "native_audit" / f"rank{rank['logical_rank']}.json")
    } for rank in report["ranks"]], cloud_report=str(cloud / "state_capture.json"))
    options.local_report.parent.mkdir(parents=True, exist_ok=True)
    options.local_report.write_text(json.dumps(selected, indent=2) + "\n")
    print("DENSE_NATIVE_STATE_CAPTURE", report["execution_completed"], flush=True)
    return 0 if report["execution_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
