"""Diagnose one captured Qwen reduction under its unchanged historical schedule."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from audit_old_dense_work import tensor_identity
from dense_reduction_replay import DenseReductionReplay


def cloud_path(path):
    """Keep every operand and report inside the user's personal cloud volume."""
    path = Path(path).resolve()
    path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    return path


def inspect(native_path, schedule_path, rank, step, ordinal, threads):
    import torch

    torch.set_num_threads(threads)
    native = json.loads(native_path.read_text())
    schedule = json.loads(schedule_path.read_text())
    if not native["execution_completed"] or len(native["commands"]) != 1:
        raise ValueError("Diagnosis requires one immutable complete native window")
    command = native["commands"][0]
    if command["returncode"] or command["case"] != "expert_replicas":
        raise ValueError("Diagnosis requires the completed TP1 Qwen case")
    directory = cloud_path(Path(native["reduction_input_directory"]) / command["case"])
    fixed = dict(schedule, native_input_directory=str(directory))
    replay = DenseReductionReplay(directory, rank, step, ring_schedule=fixed)
    record = replay.records[ordinal]
    replay.ordinal = ordinal
    inputs = []
    for member in record["members"]:
        manifest_path = directory / f"rank{member}" / f"step{step}" / "collectives.json"
        manifest = json.loads(manifest_path.read_text())
        peer = manifest["records"][ordinal]
        operand = cloud_path(peer["path"])
        payload = torch.load(operand, map_location="cpu", weights_only=True)
        if (not manifest["completed"] or peer["rank"] != member
                or any(peer[key] != record[key] for key in ("step", "ordinal", "op", "members"))
                or any(payload[key] != peer[key] for key in
                       ("rank", "step", "ordinal", "op", "members", "input_identity"))
                or operand.stat().st_size != peer["bytes"]
                or tensor_identity(payload["input"]) != peer["input_identity"]):
            raise ValueError("Captured peer operand differs from its native manifest")
        historical_path = cloud_path(Path(schedule["native_input_directory"])
                                     / f"rank{member}" / f"step{step}" / "collectives.json")
        historical = json.loads(historical_path.read_text())["records"][ordinal]
        inputs.append({"rank": member, "path": str(operand), "bytes": peer["bytes"],
                       "identity": peer["input_identity"], "historical_identity": historical["input_identity"],
                       "historical_input_exact": peer["input_identity"] == historical["input_identity"]})
        if member == rank:
            tensor = payload["input"].clone()
        del payload
    caught = None
    try:
        replay.all_reduce(tensor, record["op"], record["members"])
    except ValueError as error:
        if str(error) != "Replayed local-plus-remote reduction differs from native":
            raise
        caught = str(error)
    output_path = cloud_path(record["output_path"])
    output_payload = torch.load(output_path, map_location="cpu", weights_only=True)
    expected = output_payload["output"]
    if (output_path.stat().st_size != record["output_bytes"]
            or tensor_identity(expected) != record["output_identity"]
            or any(output_payload[key] != record[key] for key in
                   ("rank", "step", "ordinal", "op", "members", "output_identity"))):
        raise ValueError("Saved native output differs from its manifest")
    if not torch.isfinite(tensor).all() or not torch.isfinite(expected).all():
        raise ValueError("Numerical mismatch diagnosis requires finite tensors")
    actual_identity = tensor_identity(tensor)
    difference = tensor - expected
    mismatch = tensor != expected
    mismatch_indices = mismatch.nonzero().reshape(-1)
    maximum_absolute = difference.abs().max().item()
    nonzero = expected != 0
    relative = difference[nonzero].abs() / expected[nonzero].abs()
    examples = [{"index": index, "predicted": tensor[index].item(), "actual": expected[index].item(),
                 "absolute_error": abs(difference[index].item()),
                 "relative_error": (abs(difference[index].item() / expected[index].item())
                                    if expected[index].item() else None)}
                for index in mismatch_indices[:8].tolist()]
    historical_manifest = cloud_path(Path(schedule["native_input_directory"])
                                    / f"rank{rank}" / f"step{step}" / "collectives.json")
    historical_record = json.loads(historical_manifest.read_text())["records"][ordinal]
    return {"scope": "One native collective under unchanged historical arithmetic; diagnostic only, no schedule selection or readiness publication.",
            "observed_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "torch": torch.__version__, "threads": threads, "rank": rank, "step": step,
            "ordinal": ordinal, "op": record["op"], "members": record["members"],
            "native_work_report": str(native_path), "native_work_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
            "schedule": str(schedule_path), "schedule_sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
            "parameters": schedule["parameters"], "groups": schedule["groups"],
            "runtime": native["reduction_runtime"], "peer_operands": inputs,
            "predicted_identity": actual_identity, "native_output_identity": record["output_identity"],
            "historical_output_identity": historical_record["output_identity"],
            "native_output_matches_historical": record["output_identity"] == historical_record["output_identity"],
            "output_exact": torch.equal(tensor, expected), "error": caught,
            "elements": tensor.numel(), "mismatched_elements": mismatch_indices.numel(),
            "maximum_absolute_error": maximum_absolute,
            "maximum_relative_error_nonzero_actual": relative.max().item() if relative.numel() else None,
            "zero_actual_mismatches": int((mismatch & ~nonzero).sum().item()),
            "examples": examples, "relative_error_at_zero_actual": "undefined",
            "execution_completed": True, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--ordinal", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if min(options.rank, options.step, options.ordinal) < 0 or options.threads <= 0:
        parser.error("rank, step and ordinal must be nonnegative; threads must be positive")
    result = inspect(cloud_path(options.native_work_report), options.ring_schedule,
                     options.rank, options.step, options.ordinal, options.threads)
    with cloud_path(options.output).open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print("QWEN_REDUCTION_DIAGNOSED", result["rank"], result["step"], result["ordinal"],
          result["output_exact"], result["mismatched_elements"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
