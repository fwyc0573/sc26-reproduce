"""Replay measured get_batch broadcasts through the trace-step simulator engine."""

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))

from src.core.comm_sim import nccl_comm
from src.core.simu_engine import MODE_SIMULATE, SimulatorEngine, parse_megatron_cmd
from src.core.simulator_config import OverlapConfig
from src.core.static_graphs.parallel_group_manager import ParallelGroupManager
from src.core.static_graphs.rank_manager import RankManager


def build_capture_format_trace(directory, microbatches, cases):
    specification = importlib.util.spec_from_file_location("broadcast_profile_cmd", ROOT / "megatron/profiler/cmd.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    trace_directory = directory / "traces"
    schedule_directory = directory / "schedule"
    trace_directory.mkdir()
    schedule_directory.mkdir()
    durations = {"get_batch": 5.0, "forward_step": 3.0, "backward_step": 4.0, "optimizer_step": 2.0}
    for rank in (0, 1):
        lines = []
        timestamp = 1000.0
        operations = [(name, batch) for batch in range(microbatches)
                      for name in ("get_batch", "forward_step", "backward_step")]
        operations.append(("optimizer_step", 0))
        for name, batch in operations:
            command = module.CMD(rank_id=rank, stage_id=0, name_cmd=name,
                mg_state="finalize" if name == "optimizer_step" else "steady",
                duration=durations[name], time_stamp=timestamp + durations[name],
                cmd_uid=f"cmd-{rank}-{name}-{batch}", use_cuda=False,
                simu_start=True, trace_start=1, current_iter=1,
                args=SimpleNamespace(do_trace=True, is_scaling_mode=False))
            command.batch_id = batch
            if name == "get_batch":
                for index, case in enumerate(cases):
                    command.add_sub_operation("broadcast", 0.0, {
                        "input__shape": case["tensor_shape"], "input__dtype": case["tensor_dtype"],
                        "group": "tp", "group_ranks": [0, 1], "async_op": False,
                        "reduce_op": None, "source_rank": case["source_rank"],
                        "input_split_sizes": None, "output_split_sizes": None,
                        "comm_func": "broadcast",
                    }, timestamp_ms=timestamp + index + 1)
            lines.append(str(command))
            timestamp += durations[name]
        (trace_directory / f"rank{rank}.txt").write_text("\n".join(lines) + "\n")
    schedule = []
    for line in lines:
        name, fields = parse_megatron_cmd(line.split(":", 2)[2])
        keys = ("batch_id", "mg_state", "description", "group_kind", "input__shape", "input__dtype")
        attributes = ",".join(f"{key}={fields[key]}" for key in keys)
        schedule.append(f"stage:0:{name}({attributes},duration=None)")
    (schedule_directory / "stage0_scheduling_plan.txt").write_text("\n".join(schedule) + "\n")
    return trace_directory, schedule_directory


def test_tp2_get_batch_broadcasts_use_measured_analytical_backend(tmp_path, monkeypatch):
    """Use the trace-step scheduler with an explicit two-rank SingleStage dependency fixture."""
    monkeypatch.setenv("SIMULATOR_HARDWARE_TYPE", "H800_SXM")
    monkeypatch.setattr(nccl_comm, "GPUS_PER_MACHINE", 2)
    monkeypatch.setattr(nccl_comm, "_comm_time_cache", {})
    task_directory = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
    cases = json.loads((task_directory / "target_qwen_tp_broadcast_cases_20261119ds.json").read_text())["cases"]
    measurements = json.loads((task_directory / "target_qwen_tp_broadcast_business_20261119ds.json").read_text())["profile_table"]
    expected_durations = [round(measurements[f"broadcast|TP|2|{case['data_size_bytes']}"], 2) for case in cases]
    microbatches = 2
    trace_directory, schedule_directory = build_capture_format_trace(tmp_path, microbatches, cases)
    groups = ParallelGroupManager(local_size=2, world_size=2, pp_size=1, tp_size=2, exp_size=1)
    mpu = groups.get_mpu_info()
    ranks = RankManager(mpu, 2, groups.get_all_groups()).get_rank_zoos()
    engine = SimulatorEngine(trace_filepath=str(trace_directory), framwork="megatron-lm",
        strategy="1F1B-none_interleaved", running_mode=MODE_SIMULATE,
        torchgraph_filepath=str(trace_directory), stages_scheduling_filepath=str(schedule_directory),
        cc_backend_name="analytical")
    engine.optimization_enabled = False
    engine.simulator_config.overlap = OverlapConfig(mode="off")
    requests = []
    predict = engine.cc_backend.predict

    def observed_prediction(request):
        requests.append(request)
        return predict(request)

    monkeypatch.setattr(engine.cc_backend, "predict", observed_prediction)
    engine.mpu = mpu
    engine.dependency_relationship = {"SingleStage": {"forward_step": ["get_batch", 0]}}
    engine.comm_matching_relationship = engine._get_comm_matching_relationship(engine.framwork, engine.strategy)
    engine._init_tmp_stages_dataset_and_timeline_manager(ranks, mpu)
    engine.validate_global_placement_requirements()
    engine.start_running()
    timelines = engine.timeline_manager.stages_timeline_process_dict
    assert set(timelines) == {0, 1}
    assert len(requests) == microbatches * len(cases)
    assert all(request.comm_group == (0, 1) and request.op_name == "tp_broadcast"
               and request.metadata["source_rank"] == 0 for request in requests)
    assert [request.data_size_bytes for request in requests] == [case["data_size_bytes"] for case in cases] * microbatches
    report = {"backend": engine.cc_backend.backend_name, "ranks": []}
    for rank, timeline in sorted(timelines.items()):
        counts = Counter(operation.name for operation in timeline.comp_timeline)
        assert counts == {"get_batch": microbatches, "forward_step": microbatches,
                          "backward_step": microbatches, "optimizer_step": 1,
                          "sub_comp": microbatches * (len(cases) + 1)}
        assert not timeline.waiting_queue and not timeline.is_comm_blocked
        broadcasts = timeline.comm_timeline
        assert all(operation.name == "tp_broadcast" for operation in broadcasts)
        assert [operation.batch_id for operation in broadcasts] == [batch for batch in range(microbatches) for case in cases]
        assert [operation.duration for operation in broadcasts] == expected_durations * microbatches
        compute_ms = sum(operation.duration for operation in timeline.comp_timeline)
        communication_ms = sum(operation.duration for operation in broadcasts)
        finish_ms = max(operation.finish_time for operation in timeline.final_merge_timeline)
        assert compute_ms == pytest.approx(26.0)
        assert communication_ms == pytest.approx(microbatches * sum(expected_durations))
        assert finish_ms == pytest.approx(compute_ms + communication_ms)
        report["ranks"].append({"rank": rank, "counts": dict(counts), "compute_ms": compute_ms,
            "get_batch_communication_ms": communication_ms, "finish_ms": finish_ms,
            "broadcasts": [{"batch_id": operation.batch_id, "duration_ms": operation.duration,
                "tensor_shape": operation.tensor_shape, "tensor_dtype": operation.tensor_dtype,
                "join_ms": operation.join_time, "finish_ms": operation.finish_time} for operation in broadcasts]})
    (tmp_path / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
