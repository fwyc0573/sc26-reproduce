"""Qualify every original native TP2/EP2 send before any fake GPU replay."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from parallel_collective_replay import qualify_parallel_collectives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    native = json.loads(options.native_work_report.read_text())
    if not native["execution_completed"] or len(native["commands"]) != 1:
        raise ValueError("Parallel qualification requires one complete native TP2 case")
    command = native["commands"][0]
    directory = Path(native["parallel_input_directory"]) / command["case"]
    directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    steps = native["warmup_steps"] + native["measured_steps"]
    if any(row["complete_steps"] != steps for row in command["ranks"]):
        raise ValueError("Native work is missing a rank step")
    report = qualify_parallel_collectives(directory, range(command["world_size"]), steps)
    report.update(observed_at=datetime.now(timezone.utc).isoformat(), python=sys.version,
                  native_directory=str(directory), native_work_report=str(options.native_work_report),
                  native_work_sha256=hashlib.sha256(options.native_work_report.read_bytes()).hexdigest(),
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                      for name in ("qualify_qwen_parallel_inputs.py", "parallel_collective_replay.py")})
    required = {"all_reduce", "all_gather", "reduce_scatter", "all_to_all"}
    report["passed"] = report["passed"] and required <= report["operation_counts"].keys()
    report["execution_completed"] = True
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_PARALLEL_INPUTS_QUALIFIED", report["passed"], report["collective_count"], flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
