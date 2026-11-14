"""Run disjoint strict Dense captures from one fully prepared formal command plan."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from inspect_cmd_subop_compute import inspect
from run_old_dense_controls import summarize_strict_samples


def partition(prepared, worker_index, worker_count):
    """Reject incomplete formal plans before selecting independent capture commands."""
    if not prepared.get("strict_reductions"):
        raise ValueError("Dense partitions require strict native reductions")
    commands = prepared["commands"]
    expected = {(repetition, rank, "on") for repetition in range(prepared["repetitions"])
                for rank in range(4)}
    identities = [(row["repetition"], row["rank"], row["mode"]) for row in commands]
    outputs = [row["command"][row["command"].index("--output") + 1] for row in commands]
    if (len(identities) != len(expected) or set(identities) != expected
            or len(set(outputs)) != len(outputs)
            or len({row["tag"] for row in commands}) != len(commands)):
        raise ValueError("Dense partitions require every unique repetition/rank and output")
    if not 0 <= worker_index < worker_count <= len(commands):
        raise ValueError("Dense partition index/count is outside the prepared command range")
    return commands[worker_index::worker_count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-report", type=Path, required=True)
    parser.add_argument("--worker-count", type=int, required=True)
    parser.add_argument("--worker-index", type=int,
                        help="Explicit index for CPU qualification; platform index is used during GPU execution.")
    parser.add_argument("--local-report-directory", type=Path, required=True)
    parser.add_argument("--scratch-directory", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    index = (options.worker_index if options.worker_index is not None
             else int(os.environ["KUBEBRAIN_REPLICA"]))
    prepared = json.loads(options.prepared_report.read_text())
    selected = partition(prepared, index, options.worker_count)
    cloud = Path(prepared["cloud_directory"]).resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    scratch = options.scratch_directory / ("worker" + str(index))
    env = dict(os.environ, **prepared["fake_distributed_environment"],
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               PYTHONPATH=prepared["source"], TMPDIR=str(scratch), CUDA_DEVICE_MAX_CONNECTIONS="1")
    report = {key: prepared[key] for key in ("scope", "source", "repetitions", "warmup_steps",
                                            "measured_steps", "strict_reductions")}
    report.update(worker_index=index, worker_count=options.worker_count,
                  commands=selected, scratch_directory=str(scratch),
                  singleton_environment=prepared["fake_distributed_environment"])
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    if options.worker_index is not None or int(os.environ["KUBEBRAIN_REPLICA_TOTAL"]) != options.worker_count:
        raise ValueError("GPU capture must use the actual platform replica index and count")
    native = json.loads((Path(prepared["native_replay_source"]) / "matched_inputs.json").read_text())
    if (not native.get("qualified_inputs")
            or native["warmup_steps"] != prepared["warmup_steps"]
            or native["measured_steps"] != prepared["measured_steps"]):
        raise ValueError("Dense native inputs have a different measurement window")
    scratch.mkdir(parents=True, exist_ok=False)
    options.local_report_directory.mkdir(parents=True, exist_ok=True)
    report_path = options.local_report_directory / ("worker" + str(index) + ".json")
    report["python"] = sys.version
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    print("DENSE_CAPTURE_PARTITION_STARTED", index, report["nvidia_smi"], flush=True)

    def save():
        for path in (report_path, cloud / ("worker" + str(index) + ".json")):
            path.write_text(json.dumps(report, indent=2) + "\n")

    for row in selected:
        command = row["command"]
        capture_path = Path(command[command.index("--output") + 1])
        capture_path.resolve().relative_to(cloud)
        with (cloud / (row["tag"] + ".log")).open("x") as output:
            result = subprocess.run(command, cwd=scratch, env=env, stdout=output,
                                    stderr=subprocess.STDOUT)
        row["returncode"] = result.returncode
        if result.returncode:
            save()
            raise RuntimeError("Dense capture failed: " + row["tag"])
        capture = json.loads(capture_path.read_text())
        replay = json.loads((capture_path.parent / "reduction_replay.json").read_text())
        native_rank = next(rank for rank in native["ranks"] if rank["rank"] == row["rank"])
        row["results"] = summarize_strict_samples(capture["samples"], replay, native_rank["steps"],
                                                  prepared["warmup_steps"], prepared["measured_steps"])
        with redirect_stdout(io.StringIO()):
            conservation = inspect(capture)
        row["compute_conservation"] = conservation
        save()
        optimizer_commands = [row for row in conservation["observations"]
                              if row["name"] == "optimizer_step"]
        if (not conservation["compute_conserved"]
                or len(optimizer_commands) != prepared["measured_steps"]):
            raise ValueError("Dense optimizer compute conservation failed: " + row["tag"])
        print("DENSE_CAPTURE_PARTITION_COMMAND_COMPLETE", index, row["tag"], flush=True)
    report.update(execution_completed=True, strict_work_qualified=True)
    save()
    print("DENSE_CAPTURE_PARTITION_COMPLETE", index, len(selected), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
