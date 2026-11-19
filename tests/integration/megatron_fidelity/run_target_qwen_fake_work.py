"""Execute one target Qwen audit or timing rank from qualified cloud inputs."""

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
    for path, expected in ((native / "business.json", receipt["native_business_sha256"]),
                           (qualification, receipt["qualification_sha256"])):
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
        "--qualification-report", str(qualification), "--output-directory", str(cloud / ("rank" + str(receipt["rank"]))),
        "--case", receipt["case"], "--rank", str(receipt["rank"])]
    timing_mode = receipt.get("timing_mode")
    if timing_mode is not None:
        command.extend(("--timing-mode", timing_mode, "--warmup-steps", str(receipt["warmup_steps"])))
        if timing_mode in ("nvtx", "on_nvtx"):
            command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--output=" + str(cloud / ("rank" + str(receipt["rank"]))), *command]
    with (cloud / "fake.log").open("x") as output:
        result = subprocess.run(command, cwd=receipt["target_source"], stdout=output, stderr=subprocess.STDOUT)
    report = {"execution_completed": result.returncode == 0, "passed": False, "returncode": result.returncode,
        "case": receipt["case"], "rank": receipt["rank"], "gpu": gpu, "command": command,
        "python": sys.version, "scope": "Actual target Qwen strict fake work/state; no timing acceptance."}
    if timing_mode is not None:
        report.update(timing_mode=timing_mode, warmup_steps=receipt["warmup_steps"],
            scope="Actual target Qwen timing with original operands; formal accuracy is separate.")
    if result.returncode == 0:
        business = cloud / ("rank" + str(receipt["rank"])) / "business.json"
        verdict = json.loads(business.read_text())
        if timing_mode is None:
            if not (verdict["passed"] and verdict["comparison"]["exact"]
                    and verdict["recorded_state_steps"] == receipt["expected_steps"]
                    and all(row["exact"] for row in verdict["moe_operand_checks"])):
                raise ValueError("Completed target Qwen fake business does not qualify strict work/state")
            report["state_steps"] = verdict["recorded_state_steps"]
        else:
            if not (verdict["passed"] and verdict["execution_completed"]
                    and verdict["recorded_steps"] == receipt["expected_steps"]
                    and len(verdict["parallel_replay"]) == receipt["expected_steps"]
                    and len(verdict["reductions"]) == receipt["expected_steps"]
                    and all(c["local_input_exact"] and c["output_exact"]
                            for row in verdict["reductions"] for c in row["collectives"])):
                raise ValueError("Completed Qwen timing did not consume exact native operands")
            report.update(recorded_steps=verdict["recorded_steps"],
                measured_steps=sum(row["measured"] for row in verdict["samples"]),
                coarse_records=sum(len(row["commands"]) for row in verdict["samples"]))
            if timing_mode in ("nvtx", "on_nvtx"):
                profile = cloud / ("rank" + str(receipt["rank"]) + ".nsys-rep")
                if profile.stat().st_size == 0:
                    raise ValueError("Qwen timing profile is empty")
                report.update(profile=str(profile), profile_bytes=profile.stat().st_size)
        report.update(passed=True, rank_business=str(business),
            rank_business_sha256=hashlib.sha256(business.read_bytes()).hexdigest())
    for path in (cloud / "business.json", options.local_report):
        with path.open("x") as output:
            json.dump(report, output, indent=2)
    if result.returncode:
        raise RuntimeError("Target Qwen strict fake failed: " + str(result.returncode))
    marker = "TARGET_QWEN_STRICT_FAKE_WORKER_PASS" if timing_mode is None else "TARGET_QWEN_TIMING_WORKER_PASS"
    print(marker, receipt["case"], receipt["rank"], receipt["expected_steps"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
