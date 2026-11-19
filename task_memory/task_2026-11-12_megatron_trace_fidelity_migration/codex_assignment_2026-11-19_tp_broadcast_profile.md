# Task: Price TP2 get_batch broadcasts in the analytical simulator from the H800 measurement

## Goal
The target Qwen tensor-parallel case (TP2) broadcasts each microbatch's batch tensors inside the TP group (`get_batch_on_this_tp_rank`); the capture records these as `broadcast` sub-operations of `get_batch` (`megatron/profiler/core020_capture.py`). The analytical communication backend used by `tests/integration/megatron_fidelity/simulate_trace_step.py` prices collectives from the measured table `NCCL_COMM_DB` in `megatron-sim-engine/src/core/comm_sim/nccl_comm.py`. That table has no broadcast entry and `get_across_comm_type_and_comm_func` rejects broadcast, so a Qwen TP2 trace cannot be simulated with its real get_batch communication.

A target-runtime measurement now exists: job exp-1119-183117-874688, 2 H800 on one node, Torch 2.11 / NCCL 2.28.9, protocol 3 repetitions x (5 warmup + 10 measured), the three actual TP2 payloads (int64 [1,256] 2048 B, bool [1,1,256,256] 65536 B, float32 [1,256] 1024 B, source rank 0). Its result is in the task directory: `target_qwen_tp_broadcast_business_20261119ds.json` (`profile_table` in milliseconds keyed `broadcast|TP|2|<bytes>`, plus the cloud `measurements_path` and `measurements_sha256`), receipt `target_qwen_tp_broadcast_submission_20261119ds.json`. Values are the median over repetitions of each repetition's median over measured samples of the slower rank's synchronized event span.

Target behavior:
1. The analytical backend prices an intra-node two-rank broadcast from a new measured `broadcast` entry in `NCCL_COMM_DB` (`INTRA_COMM`, group size 2, the three measured sizes in microseconds, as the table stores), with an evidence comment in the style of the existing measured all-reduce rows (hardware/runtime, protocol, evidence file name).
2. Broadcast sub-operations recorded under `get_batch` reach that entry through the existing routing in `get_across_comm_type_and_comm_func` / `get_comm_op_exc_time` and through whatever path `simulate_trace_step.py` and `simu_engine` use for get_batch sub-operations, so a TP2 rank trace with get_batch broadcasts simulates with these measured durations.
3. The accepted rule stays: broadcast cost must come from a measurement. A broadcast in a group size or communication type that has no measured broadcast row must fail with a clear error, rather than inheriting the generic group-size adaptation factor in `_find_best_matching_config`, another collective's table, a scaling factor or zero duration. Sizes between measured points follow the table's existing interpolation.

## Approach
- Reuse the existing measured-table mechanism and routing; add the one table entry and the routing case. Do not add a second pricing path or options for other collectives, and leave all other collectives' behavior unchanged.
- `collective_sim_backend.py` (the alternative collective-sim backend) is not used by `simulate_trace_step.py`; leave its `NotImplementedError` unless your investigation shows the analytical path depends on it.
- Read the measured values from the business file; do not retype or round them beyond what the table already does.

## Acceptance
- A regression shows: the TP2 lookup at each measured size returns the measured value (within the module's existing millisecond rounding); a broadcast in an unmeasured group size and a cross-node broadcast fail clearly; existing all-reduce/send-recv/reduce-scatter lookups are unchanged.
- A CPU check runs `simulate_trace_step.py` (or the same simulator entry it uses) on a small two-rank TP2 trace whose get_batch records carry broadcast sub-operations in the actual capture format, and shows the get_batch communication priced from the new entry. Build the trace from the capture code's real output format; report how you built it.
- Existing related regressions still pass, including `tests/unit_tests/profiler/test_dense_collective_measurement.py`, `tests/unit_tests/profiler/test_scaling_tp_batch.py` and any simulator/comm tests your change touches.

## Scope and context
- Working root: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions (branch trace-fidelity-target-reductions).
- Task records: task_memory/task_2026-11-12_megatron_trace_fidelity_migration/{requirements.md,plan.md,progress.md}. Leave task records, Git and commits to the lead.
- Frozen sources: a running GPU job binds sha256 hashes of `megatron/profiler/core020_capture.py`, `megatron/profiler/cmd.py`, `tests/integration/megatron_fidelity/run_old_dense_native_controls.py`, `tests/integration/megatron_fidelity/target_runtime_probe.py`, `tests/integration/megatron_fidelity/capture_target_native.py` and everything under `/data/ycfeng/tmp/megatron-target-685fb8b`; a finished job also binds `tests/integration/megatron_fidelity/measure_dense_allreduce.py` and the two broadcast case files. Do not modify any of them.
- Writable: files under `megatron-sim-engine/src/core/` needed for the routing, `tests/integration/megatron_fidelity/simulate_trace_step.py` only if the simulator entry itself must change, and new or existing test files under `tests/unit_tests/` or `megatron-sim-engine/tests/`.
- No GPU jobs, no platform operations.
- Environment: target runtime `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12, Torch 2.11). Simulator scripts set `SIMULATOR_HARDWARE_TYPE=H800_SXM` (see /data/ycfeng/tmp/sc26-admit-dense-all-ranks-20261119do.py for how the four-rank Dense admission invokes `simulate_trace_step.py`). Temporary files go in /data/ycfeng/tmp.

## Expected return
- Report language: English.
- Changed and new paths with behavior, the inserted table values and their source, checks with expected and actual results, and remaining limitations (for example group sizes still unmeasured).
