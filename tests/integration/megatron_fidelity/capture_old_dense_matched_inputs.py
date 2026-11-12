"""Capture actual native operands for the accepted complete fake measurement window."""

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
    parser.add_argument("--native-controls-report", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if min(options.warmup_steps, options.measured_steps) <= 0:
        parser.error("warmup and measured step counts must be positive")
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    reference = json.loads(options.native_controls_report.read_text())
    if not reference.get("execution_completed") or reference["warmup_steps"] != options.warmup_steps or reference["measured_steps"] != options.measured_steps:
        raise ValueError("Matched inputs require completed native controls with the same step window")
    references = [item["results"]["ranks"] for item in reference["commands"] if item["mode"] == "off"]
    expected_norms = {rank["rank"]: [step["optimizer"]["grad_norm"] for step in rank["samples"]]
                      for rank in references[0]}
    if not all([step["optimizer"]["grad_norm"] for step in rank["samples"]] == expected_norms[rank["rank"]]
               for ranks in references for rank in ranks):
        raise ValueError("Native reference norm sequences differ across repetitions")
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[2]
    fit = json.loads(subprocess.check_output([sys.executable, str(scripts / "old_dense_fit.py"),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--audit-work", "--native-pipeline-replay", "--initial-loss-scale", "128", "--dry-run"], text=True))
    command = fit["commands"][1]
    command[command.index(str(scripts / "audit_old_dense_work.py"))] = str(
        scripts / "capture_old_dense_reduction_inputs.py")
    steps = options.warmup_steps + options.measured_steps
    command[command.index("--train-iters") + 1] = str(steps)
    command[command.index("--trace-start") + 1] = str(options.warmup_steps + 1)
    command.extend(["--reduction-input-directory", str(cloud / "native_reduction_inputs")])
    report = {"scope": "Native operand capture with tensor transfers/hashes; not timing acceptance.",
        "source": str(root), "python": sys.version, "command": command,
        "native_controls_report": str(options.native_controls_report.resolve()),
        "warmup_steps": options.warmup_steps, "measured_steps": options.measured_steps}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    log = cloud / "native.log"
    with log.open("x") as output:
        result = subprocess.run(command, cwd=cloud, env=env, stdout=output, stderr=subprocess.STDOUT)
    report.update(returncode=result.returncode, log=str(log))
    if result.returncode == 0:
        ranks = []
        for rank in range(4):
            audit = json.loads((cloud / "native_audit" / f"rank{rank}.json").read_text())
            if not audit.get("execution_completed") or len(audit["steps"]) != steps:
                raise ValueError(f"Native rank{rank} did not capture every required step")
            collectives = []
            for ordinal, step in enumerate(audit["steps"]):
                if step["forward_count"] != 4 or step["backward_count"] != 4:
                    raise ValueError(f"Native rank{rank} step{ordinal} has incomplete microbatch work")
                if not step["optimizer"]["update_successful"] or not step["optimizer"]["grad_norm_finite"]:
                    raise ValueError(f"Native rank{rank} step{ordinal} has an unsuccessful optimizer")
                if step["optimizer"]["grad_norm"] != expected_norms[rank][ordinal]:
                    raise ValueError(f"Native rank{rank} step{ordinal} norm differs from the measured reference")
                capture = json.loads((cloud / "native_reduction_inputs" / f"rank{rank}" /
                                      f"step{ordinal}" / "collectives.json").read_text())
                if not capture["completed"] or len(capture["records"]) != 4:
                    raise ValueError(f"Native rank{rank} step{ordinal} has incomplete reduction operands")
                collectives.append({"step": ordinal, "count": len(capture["records"]),
                    "bytes": sum(item["bytes"] for item in capture["records"]),
                    "optimizer_norm": step["optimizer"]["grad_norm"]})
            ranks.append({"rank": rank, "steps": collectives})
        report.update(execution_completed=True, qualified_inputs=True, ranks=ranks)
    for path in (cloud / "matched_inputs.json", options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print("DENSE_MATCHED_INPUTS", "qualified=" + str(report.get("qualified_inputs", False)), flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
