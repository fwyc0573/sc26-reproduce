"""Qualify a mounted debugger before allocating GPUs to a native exit diagnosis."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def gdb_command(runtime, inferior):
    return [str(runtime / "lib/ld-linux-x86-64.so.2"), "--library-path",
            str(runtime / "lib"), str(runtime / "bin/gdb"), "--batch", "--nx",
            "--return-child-result", "--data-directory=" + str(runtime / "share/gdb"),
            "-ex", "set pagination off", "-ex", "set print thread-events off",
            "-ex", "unset environment PYTHONHOME", "-ex", "handle SIGABRT stop print nopass",
            "-ex", "run", "-ex", "thread apply all bt", "-ex", "info sharedlibrary",
            "--args", *inferior]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    env = os.environ.copy()
    env["PYTHONHOME"] = str(options.runtime)
    report = {"scope": "CPU debugger and inferior exit-code qualification only; no GPU or timing.",
              "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "runtime": str(options.runtime), "checks": []}
    for name, program, expected in (
        ("normal_exit", "import sys; sys.exit(0)", 0),
        ("nonzero_exit", "import sys; sys.exit(7)", 7),
        ("abort", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)", 255),
    ):
        command = gdb_command(options.runtime, [sys.executable, "-c", program])
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=45)
        log = result.stdout + result.stderr
        passed = result.returncode == expected
        if name == "abort":
            passed = passed and "SIGABRT" in log and "#0" in log
        report["checks"].append({"name": name, "command": command, "expected_returncode": expected,
                                 "returncode": result.returncode, "passed": passed, "log": log})
    report["execution_completed"] = all(row["passed"] for row in report["checks"])
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    print("NATIVE_GDB_CPU_QUALIFICATION", report["execution_completed"], flush=True)
    return 0 if report["execution_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
