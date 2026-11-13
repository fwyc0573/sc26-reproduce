"""Capture a distributed native rank's abort stack and preserve debugger failure."""

import argparse
import os
from pathlib import Path
import subprocess

from probe_native_gdb import gdb_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--log-directory", type=Path, required=True)
    parser.add_argument("--inferior", nargs=argparse.REMAINDER, required=True)
    options = parser.parse_args()
    options.log_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.log_directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONHOME"] = str(options.runtime)
    rank = int(os.environ["RANK"])
    with (options.log_directory / ("rank" + str(rank) + ".gdb.log")).open("x") as log:
        result = subprocess.run(gdb_command(options.runtime, options.inferior), env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    print("QWEN_NATIVE_GDB_RANK_EXIT", rank, result.returncode, flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
