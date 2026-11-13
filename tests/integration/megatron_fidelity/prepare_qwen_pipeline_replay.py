"""Validate and stage the existing native pipeline replay before GPU allocation."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


def pipeline_tensors(audit):
    """Select the actual received forward/backward tensors for every microbatch."""
    for step, sample in enumerate(audit["steps"]):
        for record in sample["pipeline"]:
            for name, prefix in (("input", "activation"), ("output_gradient", "grad")):
                if record[name] is not None:
                    yield (f"{prefix}_to_rank{audit['logical_rank']}_iter{step}_mb{record['microbatch']}.pt",
                           record[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native = json.loads(options.native_work_report.read_text())
    if not native.get("execution_completed"):
        raise ValueError("Native pipeline replay requires a completed work audit")
    import torch

    source = Path(__file__).with_name("audit_old_dense_work.py")
    spec = importlib.util.spec_from_file_location("native_pipeline_identity", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cloud.mkdir(parents=True, exist_ok=False)
    report = {"scope": "CPU validation of immutable native pipeline tensors; no GPU timing acceptance.",
              "created_at": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "torch": torch.__version__, "case_ranks": [],
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "native_work_sha256": hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()}
    for command in native["commands"]:
        argv = command["command"]
        original = Path(argv[argv.index("--native-replay-directory") + 1]).resolve()
        original.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        for rank in command["ranks"]:
            audit_path = Path(rank["raw_audit"]).resolve()
            audit_path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
            raw = audit_path.read_bytes()
            audit = json.loads(raw)
            if not audit["execution_completed"] or audit["logical_rank"] != rank["rank"]:
                raise ValueError("Native pipeline rank identity does not match its manifest")
            directory = cloud / command["case"] / ("rank" + str(rank["rank"]))
            directory.mkdir(parents=True, exist_ok=False)
            tensors = []
            for filename, expected in pipeline_tensors(audit):
                path = original / filename
                tensor = torch.load(path, map_location="cpu", weights_only=True)
                if module.tensor_identity(tensor) != expected:
                    raise ValueError("Native pipeline tensor identity differs from its work audit: " + str(path))
                destination = directory / filename
                shutil.copyfile(path, destination)
                tensors.append({"filename": filename, "identity": expected,
                                "bytes": destination.stat().st_size,
                                "mtime_ns": destination.stat().st_mtime_ns,
                                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
            report["case_ranks"].append({"case": command["case"], "rank": rank["rank"],
                "native_audit": str(audit_path), "native_audit_sha256": hashlib.sha256(raw).hexdigest(),
                "directory": str(directory), "tensors": tensors})
    report["tensor_count"] = sum(len(row["tensors"]) for row in report["case_ranks"])
    report["bytes"] = sum(item["bytes"] for row in report["case_ranks"] for item in row["tensors"])
    report["native_debug_tools"] = {"gdb": shutil.which("gdb"),
        "core_pattern": Path("/proc/sys/kernel/core_pattern").read_text().strip()}
    if report["native_debug_tools"]["gdb"]:
        report["native_debug_tools"]["gdb_version"] = subprocess.check_output(
            [report["native_debug_tools"]["gdb"], "--version"], text=True).splitlines()[0]
    report["execution_completed"] = True
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(report, indent=2) + "\n"
    (cloud / "READY.json").write_text(text)
    options.local_report.write_text(text)
    print("QWEN_PIPELINE_REPLAY_READY", report["tensor_count"], "tensors", report["bytes"], "bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
