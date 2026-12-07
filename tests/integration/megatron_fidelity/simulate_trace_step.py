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
from src.core.context_trace import AttentionReplay
from src.core.megatron_trace import parse_megatron_cmd
from src.core.simu_engine import DDP_OVERLAP_WAIT_SEMANTICS, MODE_SIMULATE, SimulatorEngine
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


OFFLINE_SIM_SCOPE = "single_gpu_fake_capture_stage_replicated_offline_sim_smoke"


def _trace_parent(line, source_rank):
    """Parse one source trace parent and reject foreign rank records."""
    prefix, owner, payload = line.rstrip("\n").split(":", 2)
    if prefix != "rank" or int(owner) != source_rank:
        raise ValueError(f"Offline simulator source must contain rank:{source_rank} records")
    name, fields = parse_megatron_cmd(payload, source_rank)
    return name, fields


def _replicated_trace_line(line, source_rank, replica_rank, batch_mapping):
    name, source_fields = _trace_parent(line, source_rank)
    fields = dict(source_fields)
    fields["stage_id"] = 0
    # This projection keeps coarse parent durations, excluding original-topology collectives.
    fields["sub_operations"] = []
    if name == "dp_allreduce":
        fields["batch_id"] = 0
    elif name != "optimizer_step" and "batch_id" in fields:
        fields["batch_id"] = batch_mapping[fields["batch_id"]]
    if name == "ddp_grad_comm":
        # The trigger UID stays unchanged; its batch follows that command's ID domain.
        fields["trigger_batch_id"] = (0 if fields["trigger_op"] == "dp_allreduce"
                                      else batch_mapping[fields["trigger_batch_id"]])
        fields["group_ranks"] = [0, 1]
        fields["data_parallel_world_size"] = 2
    serialized = ",".join(f"{key}={value!r}" for key, value in fields.items())
    return f"rank:{replica_rank}:{name}({serialized})"


def _schedule_line(line, source_rank, batch_mapping):
    name, fields = _trace_parent(_replicated_trace_line(line, source_rank, source_rank, batch_mapping), source_rank)
    keys = (
        "batch_id", "mg_state", "description", "group_kind", "input__shape", "input__dtype",
        "cmd_uid", "op_semantics", "finalize_base_duration_ms",
    )
    selected = ",".join(f"{key}={fields.get(key)!r}" for key in keys)
    return f"stage:0:{name}({selected},duration=None)"


def _select_stage_compute_lines(source_trace, source_rank, microbatches):
    if type(microbatches) is not int or microbatches < 1:
        raise ValueError("Offline simulator microbatches must be a positive integer")
    # Consume the first complete step. Truncation could orphan a final-backward bucket.
    parsed = []
    finalized = False
    for raw in Path(source_trace).read_text().splitlines():
        if not raw.strip():
            continue
        name, fields = _trace_parent(raw, source_rank)
        parsed.append((raw, name, fields))
        if name == "dp_allreduce":
            finalized = True
        if name == "optimizer_step" and finalized:
            break
    if not parsed or parsed[-1][1] != "optimizer_step":
        raise ValueError("Offline simulator source has no complete optimizer_step")
    batches = {}
    for name in ("get_batch", "forward_step", "backward_step"):
        ids = [fields.get("batch_id") for _, command, fields in parsed if command == name]
        if len(ids) != microbatches or len(set(ids)) != microbatches or any(type(i) is not int for i in ids):
            raise ValueError(f"Offline simulator {name} microbatch count/IDs {ids}; expected {microbatches}")
        batches[name] = ids
    if any(set(ids) != set(batches["forward_step"]) for ids in batches.values()):
        raise ValueError("Offline simulator get_batch/forward/backward microbatch IDs differ")
    batch_mapping = {batch: index for index, batch in enumerate(batches["forward_step"])}
    waits = [fields for _, name, fields in parsed if name == "dp_allreduce"]
    if len(waits) != 1 or not waits[0].get("cmd_uid"):
        raise ValueError("Offline simulator needs one dp_allreduce with cmd_uid per step")
    if (not any(name == "ddp_grad_comm" for _, name, _ in parsed)
            and waits[0].get("op_semantics") not in DDP_OVERLAP_WAIT_SEMANTICS
            and (waits[0].get("group_kind") != "dp" or waits[0].get("input__shape") is None
                 or waits[0].get("input__dtype") is None)):
        raise ValueError("Offline simulator dp_allreduce lacks collective metadata; "
                         "historical finalize semantics cannot be inferred")
    retained_names = {"get_batch", "forward_step", "loss_func", "backward_step",
                      "dp_allreduce", "optimizer_step", "ddp_grad_comm"}
    selected = [(raw, name, fields) for raw, name, fields in parsed if name in retained_names]
    parents = {fields.get("cmd_uid"): (name, fields) for _, name, fields in selected
               if name != "ddp_grad_comm"}
    parent_uids = [fields.get("cmd_uid") for _, name, fields in selected if name != "ddp_grad_comm"]
    if not all(parent_uids) or len(parents) != len(parent_uids):
        raise ValueError("Offline simulator needs unique parent cmd_uid values")
    for _, name, fields in selected:
        if name != "ddp_grad_comm":
            continue
        trigger = parents.get(fields.get("trigger_cmd_uid"))
        if trigger is None or trigger[0] not in {"backward_step", "dp_allreduce"}:
            raise ValueError("Offline simulator bucket has an unselected trigger_cmd_uid")
        if fields.get("trigger_op") != trigger[0] or fields.get("trigger_batch_id") != trigger[1]["batch_id"]:
            raise ValueError("Offline simulator bucket trigger identity differs from its parent")
        if fields.get("wait_cmd_uid") not in (None, waits[0]["cmd_uid"]):
            raise ValueError("Offline simulator bucket has an unselected wait_cmd_uid")
    return [raw for raw, _, _ in selected], batch_mapping


def simulator_source_hashes():
    """Bind modules imported by the analytical simulator, including lazy registry imports."""
    from src.core.cc_backend import list_cc_backends
    from src.core.static_graphs import sim_parallel_state

    list_cc_backends()  # All builtins are imported for registration even with the analytical backend.
    simulator_root = ROOT / "megatron-sim-engine"
    paths = {Path(__file__).resolve(), Path(__file__).with_name("target_timing_cases.py").resolve(),
             Path(sim_parallel_state.__file__).resolve()}
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if (name == "src" or name.startswith("src.")) and filename:
            path = Path(filename).resolve()
            if path.is_relative_to(simulator_root):
                paths.add(path)
    return {str(path): sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def simulate_replicated_stage_smoke(source_trace, output_directory, *, source_rank,
                                     replica_world_size=2, microbatches):
    """Consume one captured stage through the existing no-pipelining simulator path.

    Compute parents and DDP bucket overlays are copied to two symmetric logical replicas.
    Pipeline and original full-size collective topology are outside this smoke's scope.
    """
    source_trace = Path(source_trace).resolve()
    output_directory = Path(output_directory).resolve()
    if not source_trace.is_file():
        raise ValueError(f"Offline simulator source trace does not exist: {source_trace}")
    if replica_world_size != 2:
        raise ValueError("Offline simulator smoke is bounded to two symmetric replicas")
    selected, batch_mapping = _select_stage_compute_lines(source_trace, source_rank, microbatches)
    traces = output_directory / "traces"
    schedule = output_directory / "schedule"
    report_path = output_directory / "simulation.json"
    traces.mkdir(parents=True, exist_ok=False)
    schedule.mkdir(exist_ok=False)
    for rank in range(replica_world_size):
        replicated = [_replicated_trace_line(line, source_rank, rank, batch_mapping) for line in selected]
        (traces / f"rank{rank}.txt").write_text("\n".join(replicated) + "\n")
    schedule_lines = [
        _schedule_line(line, source_rank, batch_mapping)
        for line in selected
        if _trace_parent(line, source_rank)[0] != "ddp_grad_comm"
    ]
    (schedule / "stage0_scheduling_plan.txt").write_text("\n".join(schedule_lines) + "\n")
    has_overlap = any(name == "ddp_grad_comm" or fields.get("op_semantics") in DDP_OVERLAP_WAIT_SEMANTICS
        for name, fields in (_trace_parent(line, source_rank) for line in selected))
    result = simulate(traces, schedule, world_size=replica_world_size, local_size=replica_world_size,
                      pp_size=1, tp_size=1, exp_size=1, microbatches=microbatches,
                      case="dense_overlap" if has_overlap else "dense",
                      strategy="no-pipelining")
    if not result.get("execution_completed") or {row["rank"] for row in result.get("ranks", [])} != set(range(replica_world_size)):
        raise ValueError("Offline simulator did not complete every replicated logical rank")
    result.update({
        "scope": OFFLINE_SIM_SCOPE,
        "formal_timing_fidelity": False,
        "source_trace": str(source_trace),
        "source_trace_sha256": sha256(source_trace.read_bytes()).hexdigest(),
        "simulator_source_sha256": simulator_source_hashes(),
        "prepared_input_sha256": {str(path): sha256(path.read_bytes()).hexdigest()
                                  for path in sorted([*traces.glob("rank*.txt"),
                                                      schedule / "stage0_scheduling_plan.txt"])},
        "trace_overlap_evidence": "bucket_overlay" if has_overlap else "legacy_coarse_only",
        "source_rank": source_rank,
        "source_parent_count": len(selected),
        "retained_parent_names": sorted({name for line in selected for name, _ in [_trace_parent(line, source_rank)]}),
        "replica_world_size": replica_world_size,
        "omitted_source_domains": ["pipeline_communication", "full_size_data_parallel_collectives",
                                   "tensor_parallel_collectives", "expert_parallel_collectives",
                                   "model_parallel_collectives"],
        "timing_claim": "none; this is an offline functional simulator-consumption smoke",
    })
    report_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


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
        if hasattr(operation, 'local_calls'):
            record['local_calls'] = [dict(parent=c.parent, parent_uid=c.parent_uid, ordinal=c.ordinal,
                                          group=c.fields['group'], comm_func=c.fields['comm_func'])
                                     for c in operation.local_calls]
        if hasattr(operation, 'parent_uid'):
            record.update(parent_name=operation.parent_name, parent_uid=operation.parent_uid)
            if hasattr(operation, 'attention_phase'):
                record['phase'] = operation.attention_phase
            if hasattr(operation, 'child_ordinal'):
                record['child_ordinal'] = operation.child_ordinal
        if hasattr(operation, "prediction_bytes"):
            record.update(prediction_bytes=operation.prediction_bytes, prediction_group=operation.prediction_group)
        if "bucket_id" in metadata:
            record["trace_metadata"] = dict(metadata)
        if hasattr(operation, "transfer_id"):
            record["transfer_id"] = operation.transfer_id
        if hasattr(operation, "attention_node_id"):
            record["attention_node_id"] = operation.attention_node_id
    return record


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
                                      prediction_group=graph.requests[key].comm_group,
                                      prediction_bytes=graph.requests[key].data_size_bytes,
                                      timing_provenance=('separate directed service trial' if graph.transport_service else
                                                         'analytical/send_recv'), status='completed'))
            else:
                nodes.append(node)
    if views:
        raise ValueError(f'Unmatched CP timeline endpoints: {views}')
    return dict(strategy=replay.spec['context_attention']['cp_comm_type'],
                dependency_provenance=replay.strategy.description,
                reconciliation=replay.reconcile(timelines.stages_timeline_process_dict),
                context_mode=replay.spec['context_mode'],
                **(dict(compute_provenance="explicit structural assumptions, no timing claim",
                        compute_costs=replay.spec['compute_costs']) if replay.spec['context_mode'] == 'structural' else dict(
                        compute_provenance=('wait-free local readiness from independent held-out-qualified replay' if replay.spec['context_mode'] == 'formal'
                                            else 'frozen diagnostic replay role unions, no timing claim'),
                        budget_ref=replay.spec['budget_ref'], budget_cells=replay.spec['budget_cells'])),
                rank_bindings=replay.spec['ranks'],
                nodes=nodes, parents=parents, transfers=transfers, completed_ranks=sorted(completed),
                pending_joins=pending, unmatched_transfers=len(views), no_pending_work=True)


def context_prices(case, spec, *, price_domain='H800_SXM'):
    """Only the declared purpose determines whether placeholders or diagnostic prices may run."""
    if 'budget_cells' in spec:
        raise ValueError('Inline CP budget cells are not a frozen budget file')
    mode = spec.get('context_mode')
    if mode == 'structural':
        if 'budget_ref' in spec or not spec.get('compute_costs'):
            raise ValueError('Structural CP replay requires explicit compute_costs only')
        return None
    if mode not in ('formal', 'budget_diagnostic'):
        raise ValueError('Declare CP context_mode: structural, formal or budget_diagnostic')
    ref = spec.get('budget_ref')
    if ('compute_costs' in spec or not isinstance(ref, dict)
            or set(ref) not in ({'path', 'sha256', 'qualification_sha256'},
                               {'path', 'sha256', 'qualification_sha256', 'candidate'})):
        raise ValueError('CP budget replay requires independently frozen prices; placeholders refused')
    if mode == 'formal':
        from analyze_target_dense_q6 import read_formal_budget
        return read_formal_budget(case, ref['path'], ref['sha256'], ref['qualification_sha256'],
                                  forbidden={v for row in spec.get('ranks', []) for k,v in row.items() if k.endswith('_sha256')},
                                  price_domain=price_domain, candidate=ref.get('candidate'))
    from context_budget import bound_budget
    return bound_budget(case, ref['path'], ref['sha256'], qualification=ref['qualification_sha256'], formal=False)


def simulate(trace_directory, schedule_directory, *, world_size, local_size,
             pp_size, tp_size, exp_size, microbatches, case="dense", context_sample=None,
             price_domain="H800_SXM", strategy="1F1B-none_interleaved"):
    """Execute every rank with the registry's strict overlap assertion."""
    return _run_scheduler(trace_directory, schedule_directory, world_size=world_size, local_size=local_size,
                          pp_size=pp_size, tp_size=tp_size, exp_size=exp_size, microbatches=microbatches,
                          case=case, context_sample=context_sample, price_domain=price_domain,
                          prices=context_prices, strategy=strategy)


def _run_scheduler(trace_directory, schedule_directory, *, world_size, local_size, pp_size, tp_size, exp_size,
                   microbatches, case, context_sample, price_domain, prices, strategy="1F1B-none_interleaved"):
    """Shared scheduler; the numerical entry point above always uses the ordinary evidence reader."""
    case = get_case(case)
    overlap_mode = "on" if case.overlap_grad_reduce else "off"
    nccl_comm.set_gpus_per_machine(local_size)
    groups = ParallelGroupManager(local_size=local_size, world_size=world_size,
                                  pp_size=pp_size, tp_size=tp_size, exp_size=exp_size, cp_size=case.cp)
    mpu = groups.get_mpu_info()
    ranks = RankManager(mpu, local_size, groups.get_all_groups()).get_rank_zoos()
    engine = SimulatorEngine(
        trace_filepath=str(trace_directory), framwork="megatron-lm",
        strategy=strategy, running_mode=MODE_SIMULATE,
        torchgraph_filepath=str(trace_directory),
        stages_scheduling_filepath=str(schedule_directory),
        cc_backend_name="analytical",
    )
    engine.optimization_enabled = False
    engine.simulator_config.overlap = OverlapConfig(mode=overlap_mode)
    engine.simulator_config.slowdown = SlowdownConfig(enabled=False)
    engine._set_mpu_info_and_init_key_relationship(mpu)
    replay = None
    bound = None
    if case.cp > 1:
        if (world_size, tp_size, pp_size, exp_size, microbatches) != (case.world, case.tp, case.pp, case.ep, case.microbatches) or context_sample is None:
            raise ValueError("Structural context replay needs its registered topology and bound sample")
        spec = json.loads(context_sample.read_text())
        if spec['case'] != case.name or [r['rank'] for r in spec['ranks']] != list(range(case.world)):
            raise ValueError("Context sample does not belong to the selected case/ranks")
        bound = prices(case, spec, price_domain=price_domain)
        if bound is not None:
            spec['budget_cells'] = bound.cells
        traces = {}
        for row in spec['ranks']:
            rank = row['rank']
            raw = (Path(trace_directory) / f'rank{rank}.txt').read_bytes()
            if sha256(raw).hexdigest() != row['prepared_sha256']:
                raise ValueError(f'CP rank {rank}: prepared trace differs from bound structural sample')
            traces[rank] = raw.decode()
        replay = AttentionReplay.from_rank_traces(traces, ranks, microbatches, spec)
    engine._init_tmp_stages_dataset_and_timeline_manager(ranks, mpu)
    if replay is not None:
        if bound is not None:
            replay.strategy = bound.bind_strategy(replay.strategy)
        engine.timeline_manager.attention = replay.bind(op for tl in engine.timeline_manager.stages_timeline_process_dict.values()
                                                      for op in tl.waiting_queue if hasattr(op, 'attention_phase'))
    optimizer_commands = {
        rank: Counter(op.cmd_uid for op in timeline.waiting_queue if op.name == "optimizer_step")
        for rank, timeline in engine.timeline_manager.stages_timeline_process_dict.items()
    }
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
                or not optimizer_commands[rank]
                or Counter(op.cmd_uid for op in timeline.comp_timeline if op.name == "optimizer_step")
                != optimizer_commands[rank]
                or timeline.waiting_queue
                or timeline.attention_pending or timeline.is_comm_blocked):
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
    if engine.timeline_manager.global_waiting_pool or engine.timeline_manager.pending_ddp_buckets_by_wait:
        raise ValueError("Incomplete simulated step: unmatched communication remains")
    start = min(rank["start_ms"] for rank in result)
    finish = max(rank["finish_ms"] for rank in result)
    extra = {}
    if case.cp > 1:
        extra['attention'] = attention_report(engine.timeline_manager)
        if bound is not None and spec['context_mode'] == 'formal':
            extra['attention']['price_domain'] = bound.domain
        if bound is not None:
            extra['attention']['lane_regime'] = bound.lane_regime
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
        "execution_completed": True, "completed_ranks": sorted(timelines), "no_pending_work": True,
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
