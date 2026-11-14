"""Capture matched Dense timing controls with activity for the measured CMD itself."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from analyze_old_dense_controls import MODES
from inspect_cmd_subop_compute import inspect
from run_dense_capture_partition import partition
from run_old_dense_controls import summarize_strict_samples


def commands_for_rank(prepared, rank, cloud):
    """Reuse the qualified strict commands and vary only their observation mode."""
    commands = []
    for original in partition(prepared, 0, 1):
        if original["rank"] != rank:
            continue
        for mode in MODES:
            repetition = original["repetition"]
            tag = f"repetition{repetition}_rank{rank}_{mode}"
            command = list(original["command"])
            command[command.index("--do-trace") + 1] = str(mode in ("on", "on_nvtx"))
            command[command.index("--output") + 1] = str(cloud / tag / "samples.json")
            command[command.index("--scaling-replay-cache-tag") + 1] = cloud.name + "_" + tag
            if mode in ("nvtx", "on_nvtx"):
                command.extend(["--trace-kernel-ground-truth", "--trace-kernel-ground-truth-phase"])
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
                           "--cpuctxsw=process-tree", "--output=" + str(cloud / tag), *command]
            commands.append({"tag": tag, "command": command, "rank": rank,
                             "repetition": repetition, "mode": mode})
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-report", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--scratch-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    prepared_bytes = options.prepared_report.read_bytes()
    prepared = json.loads(prepared_bytes)
    if not prepared.get("shared_initial_weights_qualified"):
        raise ValueError("Dense diagnostics require native-exact shared initial weights")
    commands = commands_for_rank(prepared, options.rank, cloud)
    report = {key: prepared[key] for key in ("source", "repetitions", "warmup_steps",
                                            "measured_steps", "strict_reductions")}
    report.update(scope="Strict Dense observation controls; activity belongs to each captured CMD. "
                  "Compute and simulator accuracy require independent comparisons.",
                  prepared_report=str(options.prepared_report),
                  prepared_sha256=hashlib.sha256(prepared_bytes).hexdigest(),
                  rank=options.rank, commands=commands, execution_completed=False)
    if options.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    native = json.loads((Path(prepared["native_replay_source"]) / "matched_inputs.json").read_text())
    if (not native.get("qualified_inputs") or native["warmup_steps"] != prepared["warmup_steps"]
            or native["measured_steps"] != prepared["measured_steps"]):
        raise ValueError("Dense diagnostics require the qualified native measurement window")
    native_rank = next(row for row in native["ranks"] if row["rank"] == options.rank)
    cloud.mkdir(parents=True, exist_ok=False)
    options.scratch_directory.mkdir(parents=True, exist_ok=False)
    report["python"] = sys.version
    report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    env = dict(os.environ, **prepared["fake_distributed_environment"],
               PYTHONPATH=prepared["source"], TMPDIR=str(options.scratch_directory),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               CUDA_DEVICE_MAX_CONNECTIONS="1", PYTHONDONTWRITEBYTECODE="1")

    def save():
        text = json.dumps(report, indent=2) + "\n"
        (cloud / "controls.json").write_text(text)
        options.local_report.write_text(text)

    save()
    for row in commands:
        with (cloud / (row["tag"] + ".log")).open("x") as output:
            result = subprocess.run(row["command"], cwd=options.scratch_directory, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
        row["returncode"] = result.returncode
        save()
        if result.returncode:
            raise RuntimeError("Dense CMD diagnostic failed: " + row["tag"])
        command = row["command"]
        capture_path = Path(command[command.index("--output") + 1])
        capture = json.loads(capture_path.read_text())
        replay = json.loads((capture_path.parent / "reduction_replay.json").read_text())
        row["results"] = summarize_strict_samples(capture["samples"], replay, native_rank["steps"],
                                                 prepared["warmup_steps"], prepared["measured_steps"])
        row["capture_sha256"] = hashlib.sha256(capture_path.read_bytes()).hexdigest()
        if row["mode"] in ("on", "on_nvtx"):
            with redirect_stdout(io.StringIO()):
                conservation = inspect(capture)
            optimizer = [item for item in conservation["observations"]
                         if item["name"] == "optimizer_step"]
            if not conservation["compute_conserved"] or len(optimizer) != prepared["measured_steps"]:
                raise ValueError("Dense CMD diagnostic violates optimizer conservation")
            row["compute_conservation"] = conservation
        if row["mode"] in ("nvtx", "on_nvtx"):
            database = cloud / (row["tag"] + ".sqlite")
            export = ["nsys", "export", "--type=sqlite", "--output=" + str(database),
                      str(cloud / (row["tag"] + ".nsys-rep"))]
            with (cloud / (row["tag"] + "_export.log")).open("x") as output:
                result = subprocess.run(export, env=env, stdout=output, stderr=subprocess.STDOUT)
            row["export_command"] = export
            row["export_returncode"] = result.returncode
            save()
            if result.returncode:
                raise RuntimeError("Dense CMD diagnostic export failed: " + row["tag"])
        save()
        print("DENSE_CMD_DIAGNOSTIC_CAPTURE", row["tag"], flush=True)
    report.update(execution_completed=True, strict_work_qualified=True)
    save()
    print("DENSE_CMD_DIAGNOSTIC_COMPLETE", options.rank, len(commands), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
