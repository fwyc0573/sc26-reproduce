"""Qualify TP2 Qwen gradient reductions and one fixed scalar sum tree per MP group."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from inspect_qwen_reduction_inputs import inspect


def scalar_schedule(inspection, directory, steps):
    """Qualify one fixed tree against every captured scalar in the group."""
    groups = {}
    complete = inspection["execution_completed"] and bool(inspection["groups"])
    sizes = set()
    for row in inspection["groups"]:
        members = row["members"]
        sizes.add(len(members))
        if len(members) in (1, 2):
            complete = complete and row["exact_reconstruction"]
            continue
        if (len(members) != 4 or row["op"] != "SUM" or row["dtype"] != "torch.float32"
                or math.prod(row["shape"]) != 1):
            raise ValueError("TP2 optimizer qualification requires singleton/DP2 buffers and MP4 FP32 scalar SUM")
        key = tuple(members)
        matching = [candidate["tree"] for candidate in row["candidates"] if candidate["output_exact"]]
        if key not in groups:
            if row["step"] != 0:
                raise ValueError("Scalar schedule must be selected from native step zero")
            groups[key] = {"members": members, "tree": None, "steps": [], "checks": []}
        group = groups[key]
        group["checks"].append({"step": row["step"], "ordinal": row["ordinal"],
                                "matching_trees": matching})
        if row["step"] not in group["steps"]:
            group["steps"].append(row["step"])
    for group in groups.values():
        group["tree"] = next((tree for tree in group["checks"][0]["matching_trees"]
            if all(tree in check["matching_trees"] for check in group["checks"])), None)
        for check in group["checks"]:
            check["fixed_tree_exact"] = group["tree"] is not None and group["tree"] in check["matching_trees"]
        complete = complete and group["tree"] is not None
    complete = complete and sizes == {1, 2, 4} and bool(groups) and all(
        group["steps"] == list(range(steps)) for group in groups.values())
    return {"scope": "Exact captured optimizer operands; a fixed arithmetic match does not identify the NCCL protocol.",
            "native_input_directory": str(directory), "steps": steps,
            "groups": list(groups.values()), "passed": bool(complete), "execution_completed": True}


def load_qualified_inputs(path, check_files=True):
    """Check published CPU qualification without rereading large operand tensors."""
    report = json.loads(Path(path).read_text())
    if not report["passed"] or not report["execution_completed"]:
        raise ValueError("Native optimizer operands have not passed CPU qualification")
    work = Path(report["native_work_report"])
    if hashlib.sha256(work.read_bytes()).hexdigest() != report["native_work_sha256"]:
        raise ValueError("Native optimizer work report changed after qualification")
    for name in ("qualify_qwen_optimizer_inputs.py", "inspect_qwen_reduction_inputs.py",
                 "dense_reduction_replay.py"):
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != report["source_sha256"][name]:
            raise ValueError("Native optimizer reconstruction source changed after qualification: " + name)
    if check_files:
        manifests = {}
        for row in report["inspection"]["payloads"]:
            operand = Path(row["path"])
            stat = operand.stat()
            if (stat.st_size, stat.st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
                raise ValueError("Native optimizer operand changed after CPU qualification")
            manifest = operand.parent / "collectives.json"
            if manifest not in manifests:
                manifests[manifest] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if manifests[manifest] != row["manifest_sha256"]:
                raise ValueError("Native optimizer manifest changed after CPU qualification")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    options = parser.parse_args()
    native = json.loads(options.native_work_report.read_text())
    steps = native["warmup_steps"] + native["measured_steps"]
    if (not native["execution_completed"] or len(native["commands"]) != 1
            or native["commands"][0]["case"] != "tensor_parallel"):
        raise ValueError("Optimizer qualification requires the complete approved native TP2 case")
    case = native["commands"][0]
    if (sorted(row["rank"] for row in case["ranks"]) != list(range(case["world_size"]))
            or any(row["complete_steps"] != steps for row in case["ranks"])):
        raise ValueError("Optimizer qualification requires every native rank and complete step")
    directory = Path(native["reduction_input_directory"]) / case["case"]
    directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    inspection = inspect(native, options.threads)
    if any(Path(row["path"]).resolve().parents[2] != directory.resolve() for row in inspection["payloads"]):
        raise ValueError("Native optimizer payloads differ from the selected input directory")
    report = scalar_schedule(inspection, directory, steps)
    report.update(inspection=inspection, native_work_report=str(options.native_work_report),
        native_work_sha256=hashlib.sha256(options.native_work_report.read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("qualify_qwen_optimizer_inputs.py", "inspect_qwen_reduction_inputs.py",
                         "dense_reduction_replay.py")})
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_OPTIMIZER_INPUTS_QUALIFIED", report["passed"], inspection["payload_count"], flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
