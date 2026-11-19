# Task: Complete the native get_batch capture slice so actual 1F1B pipeline traces run through the simulator

## Goal

The target Megatron capture (fixed upstream `core_v0.20.0`, commit `685fb8b`) now records native `get_batch` calls, but the simulator deadlocks when it replays a pipeline trace that contains them. Make the uncommitted get_batch slice complete and correct so that:

1. The CPU pipeline fixture `tests/integration/megatron_fidelity/probe_target_pipeline_schedule.py` passes for `--pipeline-stages 2` (world 4, 4 microbatches) and `--pipeline-stages 8` (world 8, 8 microbatches).
2. Those exact traces then run through `tests/integration/megatron_fidelity/simulate_trace_step.py` (overlap off, `--tp-size 1 --exp-size 1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`) to completion with no deadlock. Every rank's report shows `get_batch` count == microbatches, and complete forward/backward/optimizer counts. Pipeline send/receive pairs must still match their actual native partners.
3. The 39 existing regression checks still pass. Run them with this command from the worktree root:
   `SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py`
   The existing CPU probes `probe_target_capture.py`, `probe_target_parallel_metadata.py`, `probe_target_qwen_parallel_replay.py` and `probe_target_dense_replay.py` should keep passing if they can run in your environment.
4. Add a persistent regression test that fails before your fix and passes after it. It must reproduce the deadlock pattern: a last-stage and a middle-stage native order with `get_batch` between `recv_forward` and `forward_step`.

## Evidence and approach

- Reproduction: `/data/ycfeng/tmp/sc26-pp-deadlock-repro/repro.py <new-output-dir>` runs both fixtures and the simulator exactly as company CPU job `exp-1119-153017-957543` did. Run it with `/data/ycfeng/envs/megatron-core020-cu130/bin/python -I`. Copy the script into scratch if needed. In that job the PP2 simulation failed with `ValueError: Deadlock detected in schedule replay`. Ranks 2 and 3 (LastStage) were stuck at `forward_step(batch=0)` because its dependency was unmet. Their pending queue was `forward_step(0), loss_func(0), backward_step(0), send_backward(0), recv_forward(1), get_batch(1)`. Ranks 0 and 1 were waiting on `backward_step(0)` behind a fused `send_forward(1)`/`recv_backward(0)`. Inside Claude's sandbox, Gloo `init_process_group` fails with `Operation not permitted`; your host environment may allow it. If it does not, report that and build traces another way that exercises the same simulator path.
- Native fact: in the target, `pretrain_gpt.forward_step` calls `get_batch` inside the forward step, so a non-first stage runs `recv_forward(b) -> get_batch(b) -> forward_step(b)`. The simulator dependency table (`_get_dependency_relationship`) already encodes LastStage `forward_step` <- `recv_forward` + `get_batch`.
- Hypothesis to test first, not established: `_get_comm_operation_kind_and_parallel_dimension` labels every steady-state P2P op `p2p_fused`. The steady-state handling in the scheduling step then pops the next queued op as the fused partner. The first steady `recv_forward` on a non-first stage is a standalone native call, and its next op is now `get_batch`, not a P2P partner. Diagnose the real cause from the reproduction before changing anything.
- Fix the cause in the existing scheduling mechanism so the replay follows the actual native order. Do not reorder or drop trace records, remove the `get_batch` dependency, give `get_batch` a fake zero cost, add a fallback that suppresses the deadlock check, or apply scaling factors. Keep the change small; this is a core simulator module, so every hunk must be needed for this behavior.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `52a6f4b`.
- Task records (read-only for you): `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/requirements.md`, `plan.md`, `test_report_2026-11-19_target_batch_capture.md`. Claude owns task records and commits.
- Existing uncommitted work to preserve and complete: the get_batch slice in `megatron/profiler/core020_capture.py` (entry `get_batch` observation, `broadcast` in `PARALLEL_COLLECTIVES`, `source_rank` metadata) and `megatron-sim-engine/src/core/simu_engine.py` (`get_batch` TP sub-operations, broadcast matching, integer `source_rank`). It also covers the new `megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py` and changes under `tests/integration/megatron_fidelity/`. You may revise these where needed.
- Constraints: no new config schema, trace format or public interface. The existing CMD/sub-operation vocabulary covers this. Leave numerical TP2 broadcast cost prediction unqualified; do not substitute another collective's cost. DeepSpeed paths and unrelated simulator behavior stay unchanged. No GPU or RJob operations, git commits or task-record edits.
- Writable paths: `megatron/profiler`, `megatron-sim-engine`, `tests`. Use your scratch directory for fixture outputs, logs and caches.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, Torch 2.11.0+cu130). Target source: `/data/ycfeng/tmp/megatron-target-685fb8b` (read-only). Set `SIMULATOR_HARDWARE_TYPE=H800_SXM`; without it the simulator calls `nvidia-smi`.

## Expected return

- Report language: English.
- The root cause with evidence (what the reproduction showed before the fix), every changed path and behavior, and why each simulator hunk is needed.
- Exact commands with expected and actual results: the reproduction before and after the fix, PP2/PP8 per-rank simulator counts, the 39-test command plus your new regression, and the other CPU probes or why they could not run.
- Remaining limitations, such as broadcast cost prediction, plus anything Claude must check before rerunning the company CPU admission.
