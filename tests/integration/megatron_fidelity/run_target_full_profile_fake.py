"""Execute one pinned full-profile fake-process-group training step."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from simulate_trace_step import simulate_replicated_stage_smoke


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--cpu-qualification", type=Path, required=True)
    parser.add_argument("--case", choices=("gpt175b", "qwen3_a30b"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--submission-report", type=Path, required=True)
    options = parser.parse_args()

    configuration_path = options.configuration.resolve()
    qualification_path = options.cpu_qualification.resolve()
    output = options.output_directory.resolve()
    output.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    configuration = json.loads(configuration_path.read_text())
    qualification = json.loads(qualification_path.read_text())
    submission = json.loads(options.submission_report.read_text())
    target_identity_path = Path(submission["target_identity"]).resolve()
    target_identity = json.loads(target_identity_path.read_text())
    target_source = Path(target_identity["extracted_path"]).resolve()
    profile = configuration["cases"][options.case]
    expected = profile["expected"]
    qualified_case = next((row for row in qualification["cases"]
                           if row["case"] == options.case), None)
    qualified_rank = next((row for row in qualified_case["ranks"]
                           if row["rank"] == options.rank), None) if qualified_case else None
    require(configuration["target_commit"] == "685fb8bd970185e9ac3283fe32a5d6667bf4b268",
            "Full-profile target commit changed")
    require(qualification["passed"] and qualification["execution_completed"],
            "Full-profile CPU admission did not pass")
    require(qualification["target_commit"] == configuration["target_commit"]
            and Path(qualification["target_source"]).resolve()
            == target_source,
            "CPU admission target identity differs from the full-profile configuration")
    require(qualification["target_source_sha256"] == configuration["target_source_sha256"],
            "CPU admission source hashes differ from the full-profile configuration")
    require(target_identity["commit"] == configuration["target_commit"]
            and Path(target_identity["extracted_path"]).resolve()
            == Path(qualification["target_source"]).resolve(),
            "Worker target identity differs from the pinned source manifest")
    require(submission["target_identity_sha256"] == sha256(target_identity_path),
            "Target identity changed after GPU admission")
    require(qualification["configuration_sha256"] == sha256(configuration_path),
            "Full-profile configuration changed after CPU admission")
    require(submission["configuration_sha256"] == sha256(configuration_path)
            and submission["qualification_sha256"] == sha256(qualification_path)
            and submission["target_commit"] == configuration["target_commit"],
            "Submission inputs changed after GPU admission")
    require(submission["case"] == options.case and submission["rank"] == options.rank
            and submission["world_size"] == expected["world_size"]
            and Path(submission["output_directory"]).resolve() == output
            and Path(submission["submission_report"]).resolve()
            == options.submission_report.resolve(),
            "Worker arguments differ from the source-bound submission receipt")
    require(submission["source_sha256"].get(str(target_identity_path))
            == submission["target_identity_sha256"],
            "Target identity is missing from the source-bound receipt")
    require(qualified_case is not None and qualified_case["all_ranks_passed"]
            and qualified_rank is not None,
            "Selected case/rank is not covered by the completed CPU admission")
    for field in ("world_size", "dp", "tp", "pp", "ep", "layers", "hidden", "experts",
                  "seq", "batch", "microbatches", "recompute_granularity",
                  "recompute_method", "recompute_num_layers"):
        require(qualified_rank[field] == expected[field],
                "CPU admission differs from configuration for " + field)
    require(expected["world_size"] == expected["tp"] * expected["dp"] * expected["pp"],
            "Pipeline stage check requires a context-parallel size of one")
    for name, digest in submission["source_sha256"].items():
        require(sha256(name) == digest, "Source changed before model startup: " + name)

    require(options.rank in expected["ranks"], "Rank is outside the admitted profile")
    arguments = list(profile["target_sample_argv"])
    arguments.extend(("--eval-iters", "0"))
    target = Path(arguments.pop(0)).resolve()
    require(target == target_source / "pretrain_gpt.py",
            "Training entry differs from the pinned target")
    require("--fake-process-group" in arguments and "--overlap-grad-reduce" in arguments,
            "Full-profile fake execution requires fake groups and overlap-grad-reduce")
    output.mkdir(parents=True, exist_ok=False)

    environment = os.environ.copy()
    environment.update(RANK=str(options.rank), WORLD_SIZE=str(expected["world_size"]),
                       LOCAL_RANK="0", CUDA_DEVICE_MAX_CONNECTIONS="1")
    rank_report = output / f"rank{options.rank}.json"
    business = {
        "execution_completed": False,
        "passed": False,
        "case": options.case,
        "rank": options.rank,
        "world_size": expected["world_size"],
        "target_commit": configuration["target_commit"],
        "configuration_sha256": sha256(configuration_path),
        "qualification_sha256": sha256(qualification_path),
        "worker_returncode": None,
        "rank_report": str(rank_report),
        "worker_runtime": None,
        "scope": "single_gpu_fake_capture_stage_replicated_offline_sim_smoke",
        "formal_timing_fidelity": False,
    }
    try:
        runtime = collect_worker_runtime(target_source)
        business["worker_runtime"] = runtime
        validate_worker_runtime(runtime, qualification, target_source)
        command = [sys.executable, "-u", str(Path(__file__).with_name("capture_target_native.py")),
                   "--target-source", str(target_source),
                   "--output-directory", str(output), "--warmup-steps", "0", "--timing-mode", "on",
                   *arguments]
        result = subprocess.run(command, env=environment, check=False)
        business["worker_returncode"] = result.returncode
        require(result.returncode == 0, "Pinned pretrain entry returned nonzero")
        report = json.loads(rank_report.read_text())
        trace_path = output / f"rank{options.rank}.txt"
        validate_capture(report, trace_path, expected, options.rank, business)
        offline_directory = output / "offline_sim"
        offline = simulate_replicated_stage_smoke(
            trace_path, offline_directory, source_rank=options.rank, replica_world_size=2,
            microbatches=expected["microbatches"])
        require(offline["scope"] == "single_gpu_fake_capture_stage_replicated_offline_sim_smoke",
                "Offline simulator scope label changed")
        require(offline["formal_timing_fidelity"] is False,
                "Offline simulator smoke cannot claim formal timing fidelity")
        require(offline["overlap_mode"] == "on",
                "Full-profile overlap capture did not retain its gradient bucket overlay")
        business["offline_simulation"] = offline
        business.update(execution_completed=True, passed=True)
    except Exception as error:
        business.update(error_type=type(error).__name__, error=str(error))
    finally:
        business["source_sha256"] = {
            name: sha256(name) for name in submission["source_sha256"]
        }
        business["source_hashes_unchanged"] = all(
            business["source_sha256"][name] == digest
            for name, digest in submission["source_sha256"].items())
        with (output / "business.json").open("x") as stream:
            json.dump(business, stream, indent=2)
            stream.write("\n")
    require(business["passed"] and business["source_hashes_unchanged"],
            business.get("error", "Full-profile fake verification failed"))
    print("TARGET_FULL_PROFILE_FAKE_PASS", options.case, options.rank,
          business["step_counts"], flush=True)
    return 0


def validate_capture(report, trace_path, expected, rank, business=None):
    """Validate functional work while keeping fake gradient values observational."""
    if business is None:
        business = {}
    samples = report["samples"]
    require(report["execution_completed"] and report["rank"] == rank,
            "Pinned pretrain report is incomplete or has the wrong rank")
    require(len(samples) == 1, "Expected exactly one full-profile training step")
    sample = samples[0]
    require((sample["forward_count"], sample["backward_count"])
            == (expected["microbatches"], expected["microbatches"]),
            "Full-profile step did not execute every admitted forward/backward microbatch")
    require(sample["optimizer_count"] == 1 and sample.get("optimizer", {}).get("update_successful") is True,
            "Full-profile optimizer update did not complete successfully")
    require(sample["optimizer"].get("grad_norm") is not None,
            "Full-profile optimizer did not produce a gradient norm")
    # Fake P2P/collectives leave receive/output buffers uninitialized, so gradient values are meaningless.
    business.update(grad_norm=sample["optimizer"]["grad_norm"],
                    grad_norm_finite=sample["optimizer"].get("grad_norm_finite"))
    trace_counts = Counter(
        match.group(2) for line in trace_path.read_text().splitlines()
        if (match := re.match(r"rank:(\d+):([a-z_]+)\(", line))
        and int(match.group(1)) == rank
    )
    require(report["timing_mode"] == "on", "Functional capture did not enable operation recording")
    pipeline_stage = rank // (expected["tp"] * expected["dp"]) % expected["pp"]
    if pipeline_stage == 0:
        expected_pipeline = Counter(send_forward=expected["microbatches"],
                                    recv_backward=expected["microbatches"])
    elif pipeline_stage == expected["pp"] - 1:
        expected_pipeline = Counter(recv_forward=expected["microbatches"],
                                    send_backward=expected["microbatches"])
    else:
        expected_pipeline = Counter(recv_forward=expected["microbatches"],
                                    send_forward=expected["microbatches"],
                                    recv_backward=expected["microbatches"],
                                    send_backward=expected["microbatches"])
    observed_pipeline = Counter({name: trace_counts[name] for name in expected_pipeline})
    require(observed_pipeline == expected_pipeline,
            "Pipeline communication trace counts differ from the selected stage schedule")

    bucket_events = sample.get("gradient_bucket_events", [])
    require(bucket_events and all(
        event["status"] == "completed"
        and event["completion_observed_timestamp_ms"] is not None
        and event["wait_end_timestamp_ms"] is not None
        for event in bucket_events),
        "Full-profile overlap gradient buckets did not all complete")
    # These profiles use one model chunk: buffer reset, optimizer zero_grad and update.
    expected_coarse = Counter(get_batch=expected["microbatches"], forward_step=expected["microbatches"],
                              backward_step=expected["microbatches"], dp_allreduce=1, optimizer_step=3)
    if pipeline_stage == expected["pp"] - 1:
        expected_coarse["loss_func"] = expected["microbatches"]
    observed_coarse = Counter({name: trace_counts[name] for name in (*expected_coarse, "loss_func")})
    require(observed_coarse == expected_coarse,
            "Full-profile coarse trace counts differ from the single-chunk capture schedule")
    require(Counter(command["name"] for command in sample["commands"]) == expected_coarse,
            "Full-profile coarse report counts differ from the captured trace")
    business.update(coarse_records=sum(observed_coarse.values()),
                    coarse_trace_counts=dict(observed_coarse))
    business.update(training_report=report,
                    step_counts={key: sample[key] for key in
                                 ("forward_count", "backward_count", "optimizer_count")},
                    optimizer=sample["optimizer"],
                    pipeline_stage=pipeline_stage,
                    pipeline_trace_counts={name: observed_pipeline[name]
                                           for name in expected_pipeline},
                    gradient_bucket_count=len(bucket_events),
                    gradient_bucket_world_sizes=sorted({
                        event["data_parallel_world_size"] for event in bucket_events}))
    return business


def collect_worker_runtime(target_source):
    import torch

    sys.path.insert(0, str(target_source))
    parallel_state = importlib.import_module("megatron.core.parallel_state")
    runtime = {
        "python": sys.version,
        "python_executable": str(Path(sys.executable).resolve()),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count(),
        "nvidia_smi": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
            text=True).strip(),
        "nvidia_smi_list": subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
        "target_parallel_state": str(Path(parallel_state.__file__).resolve()),
    }
    if runtime["visible_gpu_count"] == 1:
        properties = torch.cuda.get_device_properties(0)
        runtime["gpu"] = {"name": torch.cuda.get_device_name(0),
                          "capability": [properties.major, properties.minor]}
    return runtime


def validate_worker_runtime(runtime, qualification, target_source):
    require(runtime["python"].split()[0] == qualification["python"].split()[0],
            "Worker Python version differs from CPU qualification")
    require(runtime["torch"] == qualification["torch"],
            "Worker Torch version differs from CPU qualification")
    require(runtime["cuda_available"] and runtime["visible_gpu_count"] == 1,
            "Full-profile fake worker requires one available visible GPU")
    require("H800" in runtime["gpu"]["name"] and "H800" in runtime["nvidia_smi_list"],
            "Full-profile fake worker requires an H800")
    require(Path(runtime["target_parallel_state"]).is_relative_to(target_source),
            "Megatron parallel_state import did not resolve from the pinned target")


if __name__ == "__main__":
    raise SystemExit(main())
