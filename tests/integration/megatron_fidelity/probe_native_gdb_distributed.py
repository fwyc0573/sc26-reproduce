"""Qualify actual torchrun rank launch and abort propagation without using GPUs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    wrapper = Path(__file__).with_name("native_gdb_rank.py")
    cases = [("normal", "import sys; sys.exit(0)", 0),
             ("abort_rank1", "import os,signal; os.kill(os.getpid(),signal.SIGABRT) if int(os.environ['RANK']) == 1 else None", 1)]
    report = {"scope": "Two-rank CPU launch and abort propagation; no CUDA initialization or timing.",
              "python": sys.version, "checks": []}
    for name, program, expected in cases:
        directory = cloud / name
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2",
                   "--no-python", sys.executable, str(wrapper), "--runtime", str(options.runtime),
                   "--log-directory", str(directory), "--inferior", sys.executable, "-c", program]
        row = {"name": name, "command": command, "expected_returncode": expected}
        report["checks"].append(row)
        if options.dry_run:
            continue
        cloud.mkdir(parents=True, exist_ok=True)
        with (cloud / (name + ".launcher.log")).open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        row["returncode"] = result.returncode
        row["passed"] = result.returncode == expected
        if name == "abort_rank1":
            text = (directory / "rank1.gdb.log").read_text()
            row["abort_stack_seen"] = "SIGABRT" in text and "#0" in text
            row["passed"] = row["passed"] and row["abort_stack_seen"]
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    report["execution_completed"] = all(row["passed"] for row in report["checks"])
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    print("NATIVE_GDB_DISTRIBUTED_CPU_QUALIFICATION", report["execution_completed"], flush=True)
    return 0 if report["execution_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
