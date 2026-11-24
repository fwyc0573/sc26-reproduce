"""Run one complete trace step through the existing scheduler and communication backend."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))

from src.core.comm_sim import nccl_comm
from src.core.simu_engine import MODE_SIMULATE, SimulatorEngine
from src.core.simulator_config import OverlapConfig, SlowdownConfig
from src.core.static_graphs.parallel_group_manager import ParallelGroupManager
from src.core.static_graphs.rank_manager import RankManager

from target_timing_cases import CASES, get_case


def exact_measured_configuration(gpu_num, across_comm_type, comm_func):
    profiles = nccl_comm.NCCL_COMM_DB.get(across_comm_type, {}).get(comm_func, {})
    if gpu_num not in profiles or not profiles[gpu_num]:
        raise ValueError(f"No measured collective profile for {across_comm_type}, {comm_func}, group size {gpu_num}; configuration adaptation is forbidden")
    return gpu_num, 1.0


@contextmanager
def measured_profiles(required):
    original = nccl_comm._find_best_matching_config
    if required:
        nccl_comm._find_best_matching_config = exact_measured_configuration
        nccl_comm._comm_time_cache.clear()
    try:
        yield
    finally:
        if required:
            nccl_comm._find_best_matching_config = original
            nccl_comm._comm_time_cache.clear()


def operation_record(operation):
    """Retain the actual timeline boundaries and communication metadata."""
    record = {field: getattr(operation, field, None) for field in (
        "name", "op_kind", "batch_id", "mg_state", "cmd_uid", "duration",
        "join_time", "finish_time", "trace_src_func", "tensor_shape",
        "tensor_dtype", "group_kind", "comm_func",
    )}
    for field in ("duration", "join_time", "finish_time"):
        value = record[field]
        if value is None or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid simulated {field}: {record}")
    if record["finish_time"] < record["join_time"]:
        raise ValueError(f"Reversed simulated interval: {record}")
    metadata = getattr(operation, "trace_metadata", {}) or {}
    if metadata.get("trace_event_type") == "ddp_grad_comm":
        record["trace_metadata"] = dict(metadata)
    return record


def simulate(trace_directory, schedule_directory, *, world_size, local_size,
             pp_size, tp_size, exp_size, microbatches, case="dense"):
    """Execute every rank with the registry's strict overlap assertion."""
    case = get_case(case)
    overlap_mode = "on" if case.overlap_grad_reduce else "off"
    nccl_comm.set_gpus_per_machine(local_size)
    groups = ParallelGroupManager(local_size=local_size, world_size=world_size,
                                  pp_size=pp_size, tp_size=tp_size, exp_size=exp_size)
    mpu = groups.get_mpu_info()
    ranks = RankManager(mpu, local_size, groups.get_all_groups()).get_rank_zoos()
    engine = SimulatorEngine(
        trace_filepath=str(trace_directory), framwork="megatron-lm",
        strategy="1F1B-none_interleaved", running_mode=MODE_SIMULATE,
        torchgraph_filepath=str(trace_directory),
        stages_scheduling_filepath=str(schedule_directory),
        cc_backend_name="analytical",
    )
    engine.optimization_enabled = False
    engine.simulator_config.overlap = OverlapConfig(mode=overlap_mode)
    engine.simulator_config.slowdown = SlowdownConfig(enabled=False)
    engine._set_mpu_info_and_init_key_relationship(mpu)
    engine._init_tmp_stages_dataset_and_timeline_manager(ranks, mpu)
    engine.validate_global_placement_requirements()
    engine.start_running()
    timelines = engine.timeline_manager.stages_timeline_process_dict
    if set(timelines) != set(range(world_size)):
        raise ValueError("The simulation did not retain every required rank")
    result = []
    for rank, timeline in sorted(timelines.items()):
        counts = Counter(operation.name for operation in timeline.comp_timeline)
        if (counts["get_batch"] != microbatches or counts["forward_step"] != microbatches
                or counts["backward_step"] != microbatches
                or counts["optimizer_step"] != 1 or timeline.waiting_queue):
            raise ValueError(f"Incomplete simulated step for rank {rank}: {counts}")
        complete = [operation_record(operation) for operation in timeline.final_merge_timeline]
        compute = [operation_record(operation) for operation in timeline.comp_timeline]
        communication = [operation_record(operation) for operation in timeline.comm_timeline]
        result.append({
            "rank": rank, "counts": dict(counts),
            "start_ms": min(operation["join_time"] for operation in complete),
            "finish_ms": max(operation["finish_time"] for operation in complete),
            "compute_ms": sum(operation["duration"] for operation in compute),
            "compute": compute, "communication": communication,
        })
    start = min(rank["start_ms"] for rank in result)
    finish = max(rank["finish_ms"] for rank in result)
    return {
        "scope": f"All-rank overlap-{overlap_mode} simulation; accuracy requires a separately matched native reference.",
        "case": case.name, "overlap_mode": overlap_mode, "slowdown_enabled": False,
        "python": sys.version, "backend": "analytical", "ranks": result,
        "trace_directory": str(trace_directory), "schedule_directory": str(schedule_directory),
        "topology": {"world_size": world_size, "local_size": local_size,
                     "pp_size": pp_size, "tp_size": tp_size, "exp_size": exp_size},
        "microbatches": microbatches, "distributed_step_ms": finish - start,
        "execution_completed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--trace-directory", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--require-measured-collectives", action="store_true")
    for name in ("world-size", "local-size", "pp-size", "tp-size", "exp-size", "microbatches"):
        parser.add_argument("--" + name, type=int, required=True)
    options = parser.parse_args()
    with measured_profiles(options.require_measured_collectives):
        result = simulate(options.trace_directory, options.schedule_directory,
            world_size=options.world_size, local_size=options.local_size,
            pp_size=options.pp_size, tp_size=options.tp_size, exp_size=options.exp_size,
            microbatches=options.microbatches, case=options.case)
    if options.require_measured_collectives:
        result["require_measured_collectives"] = True
    options.report.parent.mkdir(parents=True, exist_ok=True)
    with options.report.open("x") as output:
        output.write(json.dumps(result, indent=2, default=str) + "\n")
    print("TRACE_STEP_SIMULATED", result["distributed_step_ms"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
