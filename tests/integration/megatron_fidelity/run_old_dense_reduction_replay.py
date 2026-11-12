"""Capture real collective inputs, then verify four fake ranks with strict remote replay."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_dense_state import compare_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[2]
    fit = json.loads(subprocess.check_output([sys.executable, str(scripts / "old_dense_fit.py"),
        "--cloud-directory", str(cloud), "--local-report", str(options.local_report),
        "--audit-work", "--native-pipeline-replay", "--initial-loss-scale", "128", "--dry-run"], text=True))
    commands = []
    for index, command in enumerate(fit["commands"][1:]):
        command = list(command)
        audit_index = command.index(str(scripts / "audit_old_dense_work.py"))
        name = "native" if index == 0 else f"fake_rank{index - 1}"
        command[audit_index] = str(scripts / ("capture_old_dense_reduction_inputs.py"
            if index == 0 else "replay_old_dense_reductions.py"))
        command.extend(["--optimizer-state-fingerprints", "--reduction-input-directory" if index == 0
            else "--native-reduction-input-directory", str(cloud / "native_reduction_inputs")])
        commands.append({"stage": name, "command": command})
    report = {"scope": "Two-step numerical Dense state/reduction audit; not timing acceptance.",
              "commands": commands, "python": sys.version, "source": str(root)}
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    cloud.mkdir(parents=True, exist_ok=False)
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    for item in commands:
        stage_env = env.copy()
        if item["stage"].startswith("fake_rank"):
            stage_env["CUDA_VISIBLE_DEVICES"] = "0"
            stage_env.update(fit["fake_distributed_environment"])
        log = cloud / (item["stage"] + ".log")
        with log.open("w") as output:
            result = subprocess.run(item["command"], cwd=cloud, env=stage_env,
                                    stdout=output, stderr=subprocess.STDOUT)
        item.update(returncode=result.returncode, log=str(log))
        for destination in (cloud / "reduction_state.json", options.local_report):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print("DENSE_REDUCTION_STATE_FAIL", item["stage"], flush=True)
            return result.returncode
    report["execution_completed"] = True
    report["state_comparisons"] = [compare_state(
        json.loads((cloud / "native_audit" / f"rank{rank}.json").read_text()),
        json.loads((cloud / f"fake_rank{rank}_audit" / "rank0.json").read_text()),
        json.loads((cloud / f"fake_rank{rank}_audit" / "reduction_replay.json").read_text()))
        for rank in range(4)]
    report["state_exact"] = all(row["exact"] for row in report["state_comparisons"])
    for destination in (cloud / "reduction_state.json", options.local_report):
        destination.write_text(json.dumps(report, indent=2) + "\n")
    print("DENSE_REDUCTION_STATE_EXACT", report["state_exact"], flush=True)
    return 0 if report["state_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
