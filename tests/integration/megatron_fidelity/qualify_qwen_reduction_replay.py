"""Verify an existing Qwen TP1 reduction schedule on a complete new native window."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from audit_old_dense_work import tensor_identity
from dense_reduction_replay import DenseReductionReplay


def qualify(native, native_path, schedule, schedule_path, threads):
    """Replay all captured local operands with fixed arithmetic and exact output checks."""
    import torch

    if threads <= 0:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(threads)
    if not native.get("execution_completed") or len(native["commands"]) != 1:
        raise ValueError("Reduction qualification requires one complete native window")
    command = native["commands"][0]
    steps = native["warmup_steps"] + native["measured_steps"]
    ranks = command["ranks"]
    if (command["case"] != "expert_replicas" or command["returncode"] != 0
            or sorted(row["rank"] for row in ranks) != list(range(command["world_size"]))
            or any(row["complete_steps"] != steps or len(row["reduction_collectives"]) != steps
                   for row in ranks)):
        raise ValueError("Every rank and step of the native expert-replicas case must complete")
    directory = (Path(native["reduction_input_directory"]) / command["case"]).resolve()
    directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    fixed = dict(schedule, native_input_directory=str(directory))
    report = {"scope": "Exact new native operands under the previously verified fixed schedule; no tree selection, copied outputs, GPU state or timing acceptance.",
              "python": sys.version, "torch": torch.__version__, "threads": threads,
              "native_work_report": str(native_path),
              "native_work_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
              "source_ring_schedule": str(schedule_path),
              "source_ring_schedule_sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
              "native_input_directory": str(directory), "steps": steps, "results": [],
              "parameters": schedule["parameters"], "groups": schedule["groups"],
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in (Path(__file__).name, "dense_reduction_replay.py", "audit_old_dense_work.py")},
              "execution_completed": False, "passed": False}
    for rank in ranks:
        for step, entry in enumerate(rank["reduction_collectives"]):
            path = directory / f"rank{rank['rank']}" / f"step{step}" / "collectives.json"
            if entry["step"] != step or Path(entry["manifest"]).resolve() != path:
                raise ValueError("Native reduction entry has a different step or directory")
            raw = path.read_bytes()
            replay = DenseReductionReplay(directory, rank["rank"], step, ring_schedule=fixed)
            if len(replay.records) != entry["collective_count"] or not replay.records:
                raise ValueError("Native reduction count differs from its complete work report")
            payloads = []
            for ordinal, record in enumerate(replay.records):
                operand = Path(record["path"]).resolve()
                operand.relative_to(directory)
                if operand.parent != path.parent or operand.stat().st_size != record["bytes"]:
                    raise ValueError("Native reduction operand path or size differs from its manifest")
                payload = torch.load(operand, map_location="cpu", weights_only=True)
                expected = dict(rank=rank["rank"], step=step, ordinal=ordinal)
                if any(record[key] != value for key, value in expected.items()):
                    raise ValueError("Native reduction manifest has a different rank, step or ordinal")
                if any(payload[key] != record[key] for key in
                       ("rank", "step", "ordinal", "op", "members", "input_identity")):
                    raise ValueError("Native reduction payload metadata differs from its manifest")
                tensor = payload["input"]
                if tensor_identity(tensor) != record["input_identity"] or not torch.isfinite(tensor).all():
                    raise ValueError("Native reduction input identity or finiteness differs from its manifest")
                replay.all_reduce(tensor, record["op"], record["members"])
                stat = operand.stat()
                payloads.append({"path": str(operand), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
                del tensor, payload
            report["results"].append({"rank": rank["rank"], "step": step,
                "manifest": str(path), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "payloads": payloads, "comparisons": replay.finish()})
            print("QWEN_FIXED_REDUCTION_STEP", rank["rank"], step, len(replay.results), flush=True)
    report.update(execution_completed=True, passed=True,
                  payload_count=sum(len(row["comparisons"]) for row in report["results"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualified-ring-schedule", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    options = parser.parse_args()
    for path in (options.native_work_report, options.output, options.qualified_ring_schedule):
        path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native = json.loads(options.native_work_report.read_text())
    schedule = json.loads(options.ring_schedule.read_text())
    report = qualify(native, options.native_work_report, schedule, options.ring_schedule, options.threads)
    text = json.dumps(report, indent=2) + "\n"
    with options.output.open("x") as output:
        output.write(text)
    qualified = {"scope": report["scope"], "native_input_directory": report["native_input_directory"],
                 "ready_sha256": hashlib.sha256(text.encode()).hexdigest(),
                 "parameters": report["parameters"], "groups": report["groups"]}
    with options.qualified_ring_schedule.open("x") as output:
        output.write(json.dumps(qualified, indent=2) + "\n")
    print("QWEN_FIXED_REDUCTIONS_QUALIFIED", report["payload_count"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
