"""Run one complete trace step through the existing scheduler and communication backend."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))

from src.core.comm_sim import nccl_comm
from src.core.context_attention import AttentionReplay, CP_PASSES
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


def operation_record(operation, *, attention=False):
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
    if attention:
        if hasattr(operation, "prediction_bytes"):
            record.update(prediction_bytes=operation.prediction_bytes, prediction_group=operation.prediction_group)
        if "bucket_id" in metadata:
            record["trace_metadata"] = dict(metadata)
        if hasattr(operation, "transfer_id"):
            record["transfer_id"] = operation.transfer_id
        if hasattr(operation, "attention_node_id"):
            record["attention_node_id"] = operation.attention_node_id
    return record


def context_parents(timelines, case, spec):
    from context_exchanges import PARENT_BASIS, is_exchange, paired_exchanges, trace_fields

    replay = AttentionReplay(spec)
    grid = {}
    buckets = {}
    for rank, timeline in timelines.stages_timeline_process_dict.items():
        inventory = []
        parents = {}
        for op in timeline.waiting_queue:
            if 'bucket_id' in op.trace_metadata:
                inventory.append((op.trace_metadata['bucket_id'], op.trace_metadata['bucket_offset'],
                                  op.trace_metadata['bucket_numel_unpadded'], op.tensor_shape, op.tensor_dtype,
                                  op.trace_metadata['reduce_op']))
            if op.name in CP_PASSES:
                key = (CP_PASSES[op.name], op.batch_id)
                if key in parents or op.trace_metadata.get('timing_basis') != PARENT_BASIS:
                    raise ValueError(f'CP rank {rank} parent {key}: duplicate or missing inclusive timing basis')
                parents[key] = op
        if not inventory:
            raise ValueError(f'CP rank {rank} dp_allreduce: no dense bucket in trace')
        buckets[rank] = inventory
        grid[rank] = parents
    for members in timelines.mpu_info.cp_groups:
        for rank in members:
            if buckets[rank] != buckets[members[0]]:
                raise ValueError(f'CP rank {rank} dense bucket inventory {buckets[rank]} differs from rank {members[0]}: {buckets[members[0]]}')
        for phase in CP_PASSES.values():
            for batch in range(case.microbatches):
                parents, rows = {}, {}
                for rank in members:
                    if (phase, batch) not in grid[rank]:
                        raise ValueError(f'CP rank {rank} missing {phase} parent for microbatch {batch}')
                    parent = parents[rank] = grid[rank].pop((phase, batch))
                    rows[rank] = []
                    for child in parent.trace_metadata['sub_operations']:
                        row = trace_fields(child)
                        if is_exchange(row):
                            rows[rank].append(row)
                        elif not (row.get('group') in ('tp', 'exp') and row.get('group_ranks') == [rank]):
                            raise ValueError(f'CP rank {rank} {phase} microbatch {batch}: unsupported child {row}')
                        # A singleton TP/EP call (e.g. vocabulary cross entropy) has no remote edge.
                pairs = paired_exchanges(rows, members, phase, spec['context_attention']['cp_comm_type'],
                                         spec['invocations'], spec['kv_bytes'], spec['dtype'])
                replay.bind(members, phase, batch, parents, pairs)
    if any(grid.values()):
        raise ValueError(f'Unexpected CP parents: {grid}')
    return replay


def attention_report(timelines):
    replay = timelines.attention
    views = Counter((op.transfer_id, rank, op.name, op.join_time, op.finish_time)
                    for rank, timeline in timelines.stages_timeline_process_dict.items()
                    for op in timeline.comm_timeline if op.group_kind == 'cp')
    completed = [rank for rank, timeline in timelines.stages_timeline_process_dict.items()
                 if not (timeline.waiting_queue or timeline.attention_pending or timeline.is_comm_blocked)]
    pending = sorted(replay.pending)
    if pending or timelines.global_waiting_pool or len(completed) != len(timelines.stages_timeline_process_dict):
        raise ValueError(f'Incomplete CP replay: completed ranks {completed}, pending joins {pending}, '
                         f'unmatched communication {list(timelines.global_waiting_pool)}')
    nodes, transfers, parents = [], [], []
    for graph in replay.graphs:
        for rank, op in graph.parents.items():
            finish = graph.nodes[graph.joins[rank]]['finish_ms']
            if op.finish_time != finish:
                raise ValueError(f'CP rank {rank} parent {op.cmd_uid}: join {finish} did not complete the command')
            duration = op.trace_metadata['duration']
            parents.append(dict(rank=rank, cmd_uid=op.cmd_uid, phase=op.attention_phase, microbatch=op.batch_id,
                                reference_ms=[op.end_timestamp - duration, op.end_timestamp],
                                observed_inclusive_ms=duration, predicted_start_ms=graph.arrivals[rank],
                                predicted_elapsed_ms=finish - graph.arrivals[rank], join_id=graph.joins[rank]))
        for key, node in graph.nodes.items():
            if key in graph.transfers:
                edge = graph.transfers[key]
                for endpoint in (edge.send, edge.recv):
                    view = (key, endpoint.rank, endpoint.name, node['ready_ms'], node['finish_ms'])
                    if views.pop(view, 0) != 1:
                        raise ValueError(f'CP rank {endpoint.rank} transfer {key}: missing or duplicate timeline view')
                transfers.append(dict(**node, endpoints=[asdict(edge.send), asdict(edge.recv)],
                                      prediction_group=[edge.send.rank, edge.recv.rank],
                                      prediction_bytes=edge.send.launch['payload_bytes'],
                                      timing_provenance='analytical/send_recv', status='completed'))
            else:
                nodes.append(node)
    if views:
        raise ValueError(f'Unmatched CP timeline endpoints: {views}')
    return dict(strategy=replay.spec['context_attention']['cp_comm_type'],
                dependency_provenance=replay.provenance,
                compute_provenance="explicit structural assumptions, milliseconds per parent remainder, block partial and correction",
                compute_costs=replay.spec['compute_costs'], rank_bindings=replay.spec['ranks'],
                nodes=nodes, parents=parents, transfers=transfers, completed_ranks=sorted(completed),
                pending_joins=pending, unmatched_transfers=len(views), no_pending_work=True)


def simulate(trace_directory, schedule_directory, *, world_size, local_size,
             pp_size, tp_size, exp_size, microbatches, case="dense", context_sample=None):
    """Execute every rank with the registry's strict overlap assertion."""
    case = get_case(case)
    overlap_mode = "on" if case.overlap_grad_reduce else "off"
    nccl_comm.set_gpus_per_machine(local_size)
    groups = ParallelGroupManager(local_size=local_size, world_size=world_size,
                                  pp_size=pp_size, tp_size=tp_size, exp_size=exp_size, cp_size=case.cp)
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
    if case.cp > 1:
        if (world_size, tp_size, pp_size, exp_size, microbatches) != (case.world, case.tp, case.pp, case.ep, case.microbatches) or context_sample is None:
            raise ValueError("Structural context replay needs its registered topology and bound sample")
        spec = json.loads(context_sample.read_text())
        if spec['case'] != case.name or [r['rank'] for r in spec['ranks']] != list(range(case.world)):
            raise ValueError("Context sample does not belong to the selected case/ranks")
        for row in spec['ranks']:
            rank = row['rank']
            if sha256((Path(trace_directory) / f'rank{rank}.txt').read_bytes()).hexdigest() != row['prepared_sha256']:
                raise ValueError(f'CP rank {rank}: prepared trace differs from bound structural sample')
        engine.timeline_manager.attention = context_parents(engine.timeline_manager, case, spec)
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
        complete = [operation_record(operation, attention=case.cp > 1) for operation in timeline.final_merge_timeline]
        compute = [operation_record(operation, attention=case.cp > 1) for operation in timeline.comp_timeline]
        communication = [operation_record(operation, attention=case.cp > 1) for operation in timeline.comm_timeline]
        result.append({
            "rank": rank, "counts": dict(counts),
            "start_ms": min(operation["join_time"] for operation in complete),
            "finish_ms": max(operation["finish_time"] for operation in complete),
            "compute_ms": sum(operation["duration"] for operation in compute),
            "compute": compute, "communication": communication,
        })
    start = min(rank["start_ms"] for rank in result)
    finish = max(rank["finish_ms"] for rank in result)
    extra = {}
    if case.cp > 1:
        extra['attention'] = attention_report(engine.timeline_manager)
        extra['parallel_groups'] = {name: groups.get_all_groups()[name]
                                    for name in ('cp_groups', 'dp_groups', 'dp_cp_groups', 'pp_groups')}
    return {**extra,
        "scope": f"All-rank overlap-{overlap_mode} simulation; accuracy requires a separately matched native reference.",
        "case": case.name, "overlap_mode": overlap_mode, "slowdown_enabled": False,
        "python": sys.version, "backend": "analytical", "ranks": result,
        "trace_directory": str(trace_directory), "schedule_directory": str(schedule_directory),
        "topology": {"world_size": world_size, "local_size": local_size,
                     "pp_size": pp_size, "tp_size": tp_size, "exp_size": exp_size,
                     "cp_size": mpu.cp_size, "dp_size": mpu.dp_size},
        "microbatches": microbatches, "distributed_step_ms": finish - start,
        "execution_completed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--trace-directory", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--context-sample", type=Path)
    parser.add_argument("--require-measured-collectives", action="store_true")
    for name in ("world-size", "local-size", "pp-size", "tp-size", "exp-size", "microbatches"):
        parser.add_argument("--" + name, type=int, required=True)
    options = parser.parse_args()
    with measured_profiles(options.require_measured_collectives):
        result = simulate(options.trace_directory, options.schedule_directory,
            world_size=options.world_size, local_size=options.local_size,
            pp_size=options.pp_size, tp_size=options.tp_size, exp_size=options.exp_size,
            microbatches=options.microbatches, case=options.case, context_sample=options.context_sample)
    if options.require_measured_collectives:
        result["require_measured_collectives"] = True
    options.report.parent.mkdir(parents=True, exist_ok=True)
    with options.report.open("x") as output:
        output.write(json.dumps(result, indent=2, default=str) + "\n")
    print("TRACE_STEP_SIMULATED", result["distributed_step_ms"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
