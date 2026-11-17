"""Inspect native NCCL arithmetic on CPU-verified original expert operands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as distributed

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--diagnosis-report", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-summary", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    native = options.native_directory.resolve()
    output = options.output_directory.resolve()
    for path in (native, output):
        path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    diagnosis = json.loads(options.diagnosis_report.read_text())
    if not diagnosis["execution_completed"]:
        raise ValueError("Original expert inputs require completed CPU diagnosis")
    prepared = next(row for row in diagnosis["cases"] if row["case"] == "expert_replicas")["layout"]
    if [row["members"] for row in prepared] != [[0, 1, 2, 3], [4, 5, 6, 7]]:
        raise ValueError("CPU diagnosis does not cover both original expert buffer groups")
    if options.dry_run:
        print(json.dumps({"python": sys.version, "torch": torch.__version__, "physical_gpus": 4,
            "groups": [row["members"] for row in prepared], "modes": ["standalone", "coalesced"],
            "scope": "Argument/import preparation only; no GPU arithmetic verdict."}, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    distributed.init_process_group("nccl")
    if distributed.get_world_size() != 4:
        raise ValueError("Selected original expert buffers require exactly four physical peers")
    report = {"rank": rank, "python": sys.version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version(), "execution_completed": False,
        "diagnosis_sha256": hashlib.sha256(options.diagnosis_report.read_bytes()).hexdigest(),
        "native_directory": str(native), "cases": [],
        "scope": "Original-operand communication diagnostic; physical topology may differ; no model/state/timing acceptance."}
    if rank == 0:
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        report["topology"] = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
        report["nccl_environment"] = {key: value for key, value in os.environ.items() if key.startswith("NCCL_")}
    for selected in prepared:
        original_rank = selected["members"][rank]
        audit = json.loads((native / "expert_replicas/samples/audit" / f"rank{original_rank}.json").read_text())
        manifest = json.loads(Path(audit["steps"][0]["native_reduction_inputs"]).read_text())
        record = next(row for row in manifest["records"] if row["members"] == selected["members"]
            and row["op"] == "SUM" and row["input_identity"]["shape"] == selected["expected"]["shape"])
        path = Path(record["path"]).resolve()
        path.relative_to(native)
        if path.stat().st_size != record["bytes"]:
            raise ValueError("CPU-verified expert input size changed")
        payload = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        if identity(tensor_identity(payload["input"])) != identity(record["input_identity"]):
            raise ValueError("CPU-verified expert input identity changed")
        if identity(record["output_identity"]) != selected["expected"]:
            raise ValueError("Native expert output identity differs from CPU diagnosis")
        for mode in ("standalone", "coalesced"):
            tensor = payload["input"].to(device="cuda")
            if mode == "coalesced":
                with distributed._coalescing_manager(group=distributed.group.WORLD, async_ops=True) as work:
                    distributed.all_reduce(tensor, async_op=True)
                work.wait()
            else:
                distributed.all_reduce(tensor)
            actual_tensor = tensor.cpu()
            actual = identity(tensor_identity(actual_tensor))
            entry = {"original_members": selected["members"], "original_rank": original_rank,
                "mode": mode, "step": 0, "ordinal": record["ordinal"], "input_path": str(path),
                "actual": actual, "expected": selected["expected"], "native_output_exact": actual == selected["expected"]}
            if rank == 0:
                destination = output / f"group{selected['members'][0]}_{mode}.pt"
                with destination.open("xb") as stream:
                    torch.save(actual_tensor, stream)
                entry["output_path"] = str(destination)
            report["cases"].append(entry)
            print("TARGET_REDUCTION_PROBE", rank, selected["members"], mode, entry["native_output_exact"], flush=True)
            del tensor, actual_tensor
        del payload
    report["execution_completed"] = True
    with (output / f"rank{rank}.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    peers = [None] * 4
    distributed.all_gather_object(peers, report)
    if rank == 0:
        summary = {"execution_completed": True, "ranks": peers,
            "scope": report["scope"], "all_native_outputs_exact": all(
                row["native_output_exact"] for peer in peers for row in peer["cases"])}
        for path in (output / "summary.json", options.local_summary):
            with path.open("x") as stream:
                json.dump(summary, stream, indent=2)
    distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
