"""Run all native timing windows without changing the frozen capture entry."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_old_dense_native_controls import summarize_ranks
import target_dense_timing_matrix as timing
from target_timing_cases import get_case, socket_path


def validate_native_overlap_rank(rank, command, layout, collective_order, trace_path):
    timing.require(rank.get("rank") == command["rank"] if "rank" in command else True,
                   "Native overlap rank report belongs to another rank")
    samples = rank.get("samples", [])
    timing.require(len(samples) == 15, "Native overlap timing window must contain 15 steps")
    keys = ("bucket_id", "bucket_offset", "bucket_numel", "bucket_numel_unpadded",
            "param_count", "grad_dtype", "group_ranks")
    for ordinal, sample in enumerate(samples):
        timing.require(sample.get("ordinal") == ordinal, "Native overlap sample order changed")
        expected = collective_order[str(ordinal)]
        events = sample.get("gradient_bucket_events", [])
        # Capture emits each group at finish_grad_sync; the operand audit records launches.
        starts = [event.get("launch_timestamp_ms") for event in events]
        timing.require(all(type(start) in (int, float) and math.isfinite(start) for start in starts)
                       and len(set(starts)) == len(starts),
                       "Native bucket launch order needs distinct finite timestamps")
        launches = sorted(events, key=lambda event: event["launch_timestamp_ms"])
        timing.require([tuple(event.get(key) for key in keys) for event in launches]
            == [tuple(bucket.get(key) for key in keys) for bucket in expected],
            "Native overlap bucket events changed identity or collective order")
        for event in events:
            timing.require(event.get("timing_domain") == "actual" and event.get("metadata_only") is False
                and event.get("status") == "completed" and event.get("completion_observed_timestamp_ms") is not None
                and event.get("wait_start_timestamp_ms") is not None and event.get("wait_end_timestamp_ms") is not None,
                "Native DDP bucket event is not a completed actual-domain observation")
    trace = Path(trace_path).read_text().splitlines()
    observed = [line for line in trace if ":ddp_grad_comm(" in line]
    expected_count = sum(len(collective_order[str(ordinal)]) for ordinal in range(15))
    timing.require(len(observed) == expected_count,
                   "Native overlap raw trace omits or duplicates a DDP bucket event")
    return expected_count


def run_windows(plan, report, save, runner=subprocess.run):
    case = get_case(plan["case"])
    for index, command in enumerate(plan["commands"]):
        row = dict(command, started_at=datetime.now(timezone.utc).isoformat())
        report["commands"].append(row)
        temporary = Path(os.environ["TMPDIR"]) / f"{index:02d}"
        timing.require(len(socket_path(temporary).encode()) <= 107, "Native AF_UNIX socket path too long")
        temporary.mkdir(parents=True, exist_ok=False)
        try:
            env = dict(os.environ, TMPDIR=str(temporary), TRITON_CACHE_DIR=str(temporary / "triton"),
                TORCHINDUCTOR_CACHE_DIR=str(temporary / "inductor"), PYTHONDONTWRITEBYTECODE="1")
            if case.dense_te:
                env['FIDELITY_NATIVE_TIMING_CASE'] = case.name
            local_log = temporary / (row["tag"] + ".log")
            cloud_log = Path(plan["cloud_directory"]) / (row["tag"] + ".log")
            command_args = list(row["command"])
            local_profile = None
            if row["profile"]:
                local_profile_prefix = temporary / row["tag"]
                local_profile = Path(str(local_profile_prefix) + ".nsys-rep")
                row["worker_local_profile"] = str(local_profile)
                command_args = [
                    f"--output={local_profile_prefix}" if argument.startswith("--output=") else argument
                    for argument in command_args
                ]
            with local_log.open("x") as stream:
                row["returncode"] = runner(
                    command_args, cwd=timing.TARGET, env=env, stdout=stream, stderr=subprocess.STDOUT
                ).returncode
            timing.require(not cloud_log.exists(), "Native log already exists: " + str(cloud_log))
            shutil.copyfile(local_log, cloud_log)
            os.chmod(cloud_log, 0o644)
            save()
            timing.require(row["returncode"] == 0, "Native training failed: " + row["tag"])
            paths = [Path(row["directory"]) / f"rank{rank}.json" for rank in range(case.world)]
            ranks = [json.loads(path.read_text()) for path in paths]
            if case.dense_te:
                from probe_target_model_constructors import check_recorded_attention
                for rank in ranks:
                    timing.require(rank.get('case', None if case.attention_deterministic else case.name) == case.name,
                                   'Foreign native timing rank')
                    check_recorded_attention(case, rank)
            arguments = plan["configuration_matching"]["training_arguments"]
            expected_scope = "train_step" if case.deterministic_backward else None
            timing.require(all(rank["timing_mode"] == row["mode"] and rank["arguments"] == arguments
                and rank.get("timing_deterministic_backward", False) is case.deterministic_backward
                and rank.get("deterministic_graph_scope") == expected_scope
                and all(not sample["commands"] and math.isfinite(sample["wall_ms"]) and sample["wall_ms"] >= 0
                        for sample in rank["samples"]) for rank in ranks), "Native algorithm/mode/time differs from plan")
            if case.overlap_grad_reduce:
                orders = plan["configuration_matching"]["bucket_collective_orders"]
                event_count = 0
                for rank_id, rank_report in enumerate(ranks):
                    event_count += validate_native_overlap_rank(rank_report,
                        {"rank": rank_id}, plan["configuration_matching"]["bucket_layouts"][str(rank_id)],
                        orders[str(rank_id)], Path(row["directory"]) / f"rank{rank_id}.txt")
                row["ddp_grad_comm_event_count"] = event_count
                row["ddp_grad_comm_timing_domain"] = "actual"
            row["results"] = summarize_ranks(ranks, 5, 10, case.world, case.microbatches)
            row["distributed_step_ms"] = row["results"]["distributed_step_ms"]
            del row["results"]["ranks"]
            row["rank_report_sha256"] = {str(path): timing.sha256(path) for path in paths}
            if row["profile"]:
                cloud_profile = Path(row["profile"])
                timing.require(
                    local_profile.is_file() and local_profile.stat().st_size > 0,
                    "Native Nsight profile missing/empty",
                )
                timing.require(not cloud_profile.exists(), "Native Nsight profile already exists: " + str(cloud_profile))
                shutil.copyfile(local_profile, cloud_profile)
                os.chmod(cloud_profile, 0o644)
                row["profile_bytes"] = cloud_profile.stat().st_size
            row["finished_at"] = datetime.now(timezone.utc).isoformat()
            save()
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
    report.update(execution_completed=True, total_rank_steps=case.world * 15 * 6,
        measured_rank_steps=case.world * 10 * 6)
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    options = parser.parse_args()
    plan = json.loads(options.plan.read_text())
    receipt = json.loads(Path(plan["receipt_path"]).read_text())
    timing.require(timing.sha256(options.plan) == receipt["matrix_sha256"], "Native plan/receipt binding changed")
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Native worker source changed")
    case = get_case(plan["case"])
    if case.dense_te:
        from probe_target_model_constructors import checked_attention
        checked_attention(case)
    gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
    node = os.environ.get("KUBEBRAIN_NODE_NAME")
    timing.require(len(gpu) == case.world and all("H800" in line for line in gpu), "Native worker needs all case H800s")
    timing.require(node and node not in receipt["excluded_nodes"], "Native worker node missing/excluded")
    cloud = Path(plan["cloud_directory"])
    cloud.relative_to(timing.CLOUD)
    cloud.mkdir(parents=True, exist_ok=False)
    report = {"execution_completed": False, "case": case.name, "cases": [case.name], "commands": [],
        "python": sys.version, "warmup_steps": 5, "measured_steps": 10, "repetitions": 3,
        "worker_node": node, "worker_h800": gpu, "timing_deterministic_backward": case.deterministic_backward,
        "routing_observability": plan["routing_observability"] if "routing_observability" in plan else None}
    if case.overlap_grad_reduce:
        report.pop("routing_observability")
        report["bucket_event_observability"] = plan["bucket_event_observability"]

    def save():
        timing.write_json(cloud / "native_controls.json", report)
        timing.write_json(plan["local_report"], report)

    try:
        run_windows(plan, report, save)
    except Exception as failure:
        report.update(execution_completed=False, failure={"type": type(failure).__name__, "message": str(failure)})
        raise
    finally:
        report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
        if not report["source_hashes_unchanged"]:
            report["execution_completed"] = False
        save()
    timing.require(report["execution_completed"], "Native worker source freeze changed")
    print("TARGET_NATIVE_TIMING_COMPLETED", case.name, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
