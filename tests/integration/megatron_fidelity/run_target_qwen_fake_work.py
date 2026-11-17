"""Execute one strict target Qwen fake rank from CPU-qualified cloud inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-report", type=Path, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    receipt = json.loads(options.submission_report.read_text())
    for name, expected in receipt["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Qualified fake source changed: " + name)
    native = Path(receipt["native_directory"])
    qualification = Path(receipt["qualification_directory"]) / "qualification.json"
    routing = Path(receipt["routing_directory"]) / "qualification.json"
    for path, expected in ((native / "business.json", receipt["native_business_sha256"]),
                           (qualification, receipt["qualification_sha256"]), (routing, receipt["routing_sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Published Qwen input qualification changed: " + str(path))
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    cloud.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    if len(gpu.splitlines()) != 1 or "H800" not in gpu:
        raise ValueError("Strict fake worker requires one visible H800")
    command = [sys.executable, "-u", str(Path(__file__).with_name("target_qwen_fake_work.py")),
        "--target-source", receipt["target_source"], "--native-directory", str(native),
        "--qualification-report", str(qualification), "--routing-report", str(routing),
        "--output-directory", str(cloud / ("rank" + str(receipt["rank"]))),
        "--case", receipt["case"], "--rank", str(receipt["rank"])]
    with (cloud / "fake.log").open("x") as output:
        result = subprocess.run(command, cwd=receipt["target_source"], stdout=output, stderr=subprocess.STDOUT)
    report = {"execution_completed": result.returncode == 0, "passed": False, "returncode": result.returncode,
        "case": receipt["case"], "rank": receipt["rank"], "gpu": gpu, "command": command,
        "python": sys.version, "scope": "Actual target Qwen strict fake work/state; no timing acceptance."}
    if result.returncode == 0:
        business = cloud / ("rank" + str(receipt["rank"])) / "business.json"
        verdict = json.loads(business.read_text())
        if not (verdict["passed"] and verdict["comparison"]["exact"]
                and verdict["recorded_state_steps"] == receipt["expected_steps"]
                and all(row["exact"] for row in verdict["moe_operand_checks"])):
            raise ValueError("Completed target Qwen fake business does not qualify strict work/state")
        report.update(passed=True, rank_business=str(business),
            rank_business_sha256=hashlib.sha256(business.read_bytes()).hexdigest(),
            state_steps=verdict["recorded_state_steps"])
    for path in (cloud / "business.json", options.local_report):
        with path.open("x") as output:
            json.dump(report, output, indent=2)
    if result.returncode:
        raise RuntimeError("Target Qwen strict fake failed: " + str(result.returncode))
    print("TARGET_QWEN_STRICT_FAKE_WORKER_PASS", receipt["case"], receipt["rank"], receipt["expected_steps"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
