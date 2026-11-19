# Task: Label the late loss-scale autograd root and explain the remaining unattributed native GPU work

## Goal

The native Dense reference run (fixed upstream Megatron `core_v0.20.0`, commit `685fb8b`, 4×H800, nsys with our NVTX labels) still has activities that no capture label (CMD) covers. Per measured sample: ranks 0/1 have 5 unlabeled kernels each, ranks 2/3 (last pipeline stage) have 16 each, and every rank has 32 unlabeled memcpy. Complete attribution means zero unlabeled activities; this check currently FAILS. The goal has two parts.

1. **Implement:** the backward provenance labels must also cover autograd nodes that the native `backward_step` creates after our graph traversal starts. Confirmed case: `schedules.backward_step` (target `megatron/core/pipeline_parallel/schedules.py:573-574`) calls `config.grad_scale_func(output_tensor[0])` on the last stage. This creates a new `MulBackward0` root after `CMD.autograd_provenance` (`megatron/profiler/cmd.py:341`) has already walked the graph from the unscaled output. That node runs with no CMD label (CPU evidence: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_native_loss_scale_provenance_20261119zzdc.json`, probe `/data/ycfeng/tmp/sc26-native-loss-scale-provenance-20261119zzdc.py`). Acceptance:
   - With the pinned target `backward_step` and a real `grad_scale_func`, every autograd node that runs during the backward step carries the backward_step CMD label and the compute phase label. This includes the late `MulBackward0`. Check it by recording NVTX push/pop calls, as the zzdc probe does.
   - Input gradients stay exact: the probe case gives [32, 48]. NVTX pushes and pops stay balanced. Hooks are removed afterwards. Nothing is registered when kernel ground-truth phase labelling is off.
   - A persistent regression test fails before the fix and passes after it.
   - Existing profiler tests that cover this path still pass (for example `tests/unit_tests/profiler/test_cmd_trace_controls.py`, `test_cmd_kernel_ground_truth_nvtx.py`, `test_native_compute_scopes.py`). So does this 41-test command from the working root:
     `SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py`
2. **Diagnose; change code only where the native work already belongs to an existing CMD scope:** explain each remaining unlabeled kernel and memcpy with file:line evidence in the pinned target source and in our capture/observer code. Cover:
   - ranks 0/1: one `FillFunctor<int>` plus four `CUDAFunctorOnSelf_add<int>`;
   - ranks 2/3: the 16 kernels (int fill, int add, float mul, float sum-reduce, cat and others);
   - the 32 memcpy on every rank.

   For each group, state:
   - which native call creates it;
   - whether that call runs inside an existing CMD scope natively (for example get_batch, forward_step, loss_func or backward_step);
   - why the label is missing (for example, a different thread, a late node, or work outside every CMD);
   - how much of the ranks 2/3 excess the late-root fix in part 1 explains.

   If the native work runs inside an existing CMD scope but loses its label because of an observer defect, fix it like part 1, with CPU evidence and a regression test. If the native work runs outside every CMD scope (for example, schedule-level `total_num_tokens` accumulation between microbatches), do not attribute it to a neighbouring CMD and do not add a new CMD. Report the evidence, its expected cost scale, and options with a recommendation; Claude will decide.

## Approach

- The residual evidence is local: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_native_unknown_20261119zzau.json`. It covers repetition 0, sample 5, all 4 ranks, with each unlabeled activity's kernel name, launch thread, stream, correlation ID and enclosing NVTX/aten ranges. A shorter summary is in `target_dense_native_unknown_selected_20261119zzbe.json`. The full nsys SQLite files are on a cloud volume that is not mounted on this host; do not try to fetch them.
- Backward kernels are launched from the autograd engine thread, so per-node pre/post hooks emit the CMD label on the thread that runs each node. The native capture wraps `backward_step` in `megatron/profiler/core020_capture.py` (`installed()`, the `backward` wrapper). Codex chooses the mechanism. Keep the native call order, arguments, return values and gradients unchanged. Do not add sleeps, synchronizations or a kernel-name classifier.
- The earlier `total_num_tokens` hypothesis (target schedules allocate one int scalar and add four returned microbatch token counts) is consistent with the rank 0/1 kernels but unproven. The memcpy sources are unproven; candidates include batch host-to-device copies and scalar reads. Establish the actual sources from evidence.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `d077820` (clean for code paths).
- Task records (read-only): `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/requirements.md`, `plan.md`, `test_report_2026-11-19_target_native_attribution.md`. Claude owns task records and commits.
- Constraints:
  - No new CMD names, trace format, config schema or public interface.
  - No scaling factors, event-gap subtraction or output substitution.
  - DeepSpeed paths and simulator behavior stay unchanged.
  - No GPU or RJob operations, git commits or task-record edits.
  - CUDA-level confirmation will come later from a company GPU run that Claude submits. Your evidence is CPU and source evidence; label it that way.
- Writable paths: `megatron/profiler`, `tests`. Use your private scratch for probes and logs.
- Target source (read-only): `/data/ycfeng/tmp/megatron-target-685fb8b`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, Torch 2.11.0+cu130, CPU only). Set `SIMULATOR_HARDWARE_TYPE=H800_SXM` for simulator tests.

## Expected return

- Report language: English.
- Part 1:
  - the changed paths and behavior;
  - why each hunk is needed;
  - before/after results of the new regression;
  - exact test commands with expected and actual results.
- Part 2: a table per rank group with these columns: activity group, count, native source file:line, enclosing CMD natively (or none), cause of the missing label, fixed now (yes/no), recommendation.
- Anything Claude must check in the next company CPU readiness run and the GPU recapture. This includes which source files changed, because the GPU launcher pins the hashes of `core020_capture.py` and `cmd.py`.
