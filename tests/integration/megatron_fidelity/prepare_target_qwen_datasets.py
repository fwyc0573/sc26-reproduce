"""Validate native target Qwen mock datasets before allocating training GPUs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration-report", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    invocation = list(sys.argv)
    configuration = json.loads(options.configuration_report.read_text())
    if not configuration["passed"] or not configuration["execution_completed"]:
        raise ValueError("Target Qwen configurations have not completed qualification")
    for name, digest in configuration["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Target Qwen configuration source changed: " + name)
    sys.path.insert(0, configuration["target_source"])
    import torch
    import capture_target_native as capture

    capability = configuration["device_capability_fixture"]
    cases = []
    for case in configuration["cases"]:
        directory = options.output_directory / case["case"]
        sys.argv = [str(Path(capture.__file__).resolve()),
            "--target-source", configuration["target_source"],
            "--output-directory", str(directory), "--warmup-steps", "5",
            "--timing-mode", "off", "--prepare-only", *case["arguments"]]
        with patch.dict("os.environ", RANK="0", WORLD_SIZE=str(case["world_size"]), LOCAL_RANK="0"), \
                patch.object(torch.cuda, "get_device_properties", lambda device=None: SimpleNamespace(
                    major=capability[0], minor=capability[1])):
            capture.main()
        prepared_path = directory / "prepared.json"
        prepared = json.loads(prepared_path.read_text())
        if not prepared["execution_completed"] or prepared["microbatches"] != 8:
            raise ValueError("Target Qwen native dataset preparation is incomplete")
        if prepared["arguments"] != case["arguments"]:
            raise ValueError("Target Qwen dataset training arguments changed")
        for name, digest in prepared["source_sha256"].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError("Target Qwen dataset source changed: " + name)
        cases.append({"case": case["case"], "prepared": str(prepared_path),
            "prepared_sha256": hashlib.sha256(prepared_path.read_bytes()).hexdigest(),
            "datasets": prepared["datasets"], "helper_calls_exact": prepared["helper_calls_exact"],
            "microbatches": prepared["microbatches"]})
    report = {"execution_completed": True, "passed": True, "command": invocation,
        "python": sys.version, "torch": torch.__version__, "cases": cases,
        "configuration_report_sha256": hashlib.sha256(options.configuration_report.read_bytes()).hexdigest(),
        "source_sha256": {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            str(Path(capture.__file__).resolve()): hashlib.sha256(Path(capture.__file__).read_bytes()).hexdigest()},
        "scope": "Actual native CPU dataset/helper preparation at the qualified Qwen dimensions. "
                 "Device properties are CPU metadata fixtures; no model, CUDA, routing, state or timing acceptance."}
    with options.output.open("x") as output:
        json.dump(report, output, indent=2)
    print("TARGET_QWEN_DATASETS_CPU_PASS", len(cases), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
