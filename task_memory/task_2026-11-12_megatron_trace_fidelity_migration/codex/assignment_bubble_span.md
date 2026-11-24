# Task: give the pipeline-bubble gradient reduction a real command span, and teach the simulator to consume it

## Goal

On pipeline stages after the first, the target launches the whole data-parallel gradient reduction in
the pipeline bubble, inside no profiler command. The current uncommitted change in this worktree
attributes that launch to a CMD that is **constructed but never entered**. That is wrong and must be
replaced. The released bucket record must reference a command that the released stream actually
contains, and the kernels the bubble launch issues must sit inside a command's NVTX range.

## Context and decisions

Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`
(git worktree, branch `trace-fidelity-target-reductions`, HEAD `84a7661`).
Pinned read-only TARGET checkout: `/data/ycfeng/tmp/megatron-target-685fb8b`
(Megatron-LM at `685fb8bd970185e9ac3283fe32a5d6667bf4b268`).
Python: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. Always run CPU-only with
`CUDA_VISIBLE_DEVICES=`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp/<your scratch>`.
No GPU is available to you and none is authorized.

### Existing changes to preserve

Four files are already modified and uncommitted; do not revert unrelated parts of them:
`megatron/profiler/core020_capture.py`,
`tests/integration/megatron_fidelity/probe_target_gradient_buckets.py`,
`tests/integration/megatron_fidelity/probe_target_capture.py`,
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/progress.md`.
Baseline for review: `git diff` against `84a7661`.

### Established facts (verified; treat as given)

1. `training.py:4844-4847` sets `config.grad_sync_func = model_chunk.start_grad_sync` when
   `overlap_grad_reduce` and `align_grad_reduce` are both on.
2. `schedules.py:2300` sets `grad_sync_first_stage = p2p_communicator.is_pp_first_stage`. Both
   `enable_grad_sync()` call sites (`2473-2474`, `2503-2504`) are guarded by
   `config.grad_sync_func is None or grad_sync_first_stage`.
3. `enable_grad_sync()` (`schedules.py:2292-2296`) sets `no_sync_context = None`. The bubble block at
   `schedules.py:2520-2523` runs only `if no_sync_context is not None`. **Therefore
   `config.grad_sync_func` is called only on stages after the first**; on the first stage it is never
   called at all. Do not add stage checks of your own — this condition already selects the stage.
4. `finalize_model_grads_func` is called right after, at `schedules.py:2536`, and
   `core020_capture.py` already wraps it with `self.timed(..., "dp_allreduce", "finalize")`.
5. On stages after the first, `is_first_batch` never clears, so each step launches every bucket group
   exactly once from the bubble and waits in the finalize.
6. Consumers that the current un-entered CMD breaks, all confirmed by reading the source:
   - `megatron-sim-engine/src/core/simu_engine.py:5731-5746` collects DDP overlap overlays **only** when
     `operation.name == 'backward_step'`, and `simu_engine.py::SimulatorEngine._validate_trace_overlay_state_consumed`
     (`_validate_trace_overlay_state_consumed`) then raises
     `Unconsumed DDP overlap trace overlay remains for rank <r>`.
   - `simu_engine.py::TimelinesManager._add_trace_driven_async_ddp_overlap_comm` requires the overlay's `trigger_cmd_uid` to resolve to a completed CMD
     operation, requires `launch_offset_ms >= -0.05`, and requires
     `launch_offset_ms - trigger.duration <= 0.05`.
   - `tests/integration/megatron_fidelity/analyze_target_dense_q6.py:219-222` and
     `tests/integration/megatron_fidelity/target_dense_q6.py:159-162` both require the bucket's
     `trigger_cmd_uid` to match **exactly one** emitted command.
   - `tests/integration/megatron_fidelity/analyze_nsys_launches.py:128-158` gives a NCCL/c10d
     collective `phase="comm"` only when exactly one enclosing `cmd_trace` range with
     `op in ("get_batch","forward_step","backward_step","loss_func","dp_allreduce","optimizer_step")`
     contains it. With no entered command, the bubble launch's coalesced collective and the
     `bucket.grad_data *= gradient_scaling_factor` kernel land unattributed and
     `qualified_compute` fails.
7. Exactly one `dp_allreduce` command per step is required by
   `tests/integration/megatron_fidelity/target_dense_timing_matrix.py:54` and asserted by
   `tests/integration/megatron_fidelity/probe_target_capture.py:241`. Adding a second `dp_allreduce`
   command, or a new command name, is **not** acceptable.

### Chosen design (decided; implement this, do not re-open it)

Replace the un-entered CMD with **one shared, really entered `dp_allreduce` / `finalize` command per
step**, opened by whichever of `config.grad_sync_func` or `config.finalize_model_grads_func` is
reached first in that step, and closed when `finalize_model_grads_func` returns.

- On the first stage, `grad_sync_func` is never called, so the command opens at
  `finalize_model_grads_func` and behaves exactly as the current `self.timed(...)` wrapper does. This
  path must stay byte-for-byte equivalent in behaviour.
- On later stages, the command opens at the bubble launch and spans the launch and the finalize wait.
  The bucket record then gets `trigger_cmd_uid == wait_cmd_uid`, a non-`None` `trigger_batch_id`, a
  `launch_offset_ms` inside the trigger's duration, and an enclosing NVTX `cmd_trace` range for its
  scaling and coalesced-collective kernels.
- The span must be closed even if the step raises between the two call sites; the existing per-step
  `ExitStack` in `step()` is the natural owner.
- Delete `pipeline_bubble_grad_sync` and its `isinstance(function, list)` guard. If you conclude a
  virtual-pipeline refusal is still worth having, put **one** check at `step()` entry on
  `len(bound.arguments["model"])` with a unit test, after confirming no registered case in
  `tests/integration/megatron_fidelity/target_timing_cases.py` or `overlap_cases/*.json` uses virtual
  pipeline parallelism. If that confirmation fails, report instead of guessing.

Also extend the simulator so it consumes the overlay the new span produces:
`simu_engine.py` must collect DDP overlap overlay operations for the finalize `dp_allreduce`
command as well as for `backward_step`, with the ordering needed for the trigger command to be
registered in `completed_cmd_operations_by_uid` before the overlay is replayed. Keep the existing
`backward_step` behaviour unchanged. Do not weaken or delete
`_validate_trace_overlay_state_consumed` or the launch-offset checks — they must still pass, now for
the right reason.

## Scope and authority

Writable: the worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.
Expected files: `megatron/profiler/core020_capture.py`,
`megatron-sim-engine/src/core/simu_engine.py`,
`tests/integration/megatron_fidelity/probe_target_gradient_buckets.py`,
`tests/integration/megatron_fidelity/probe_target_capture.py`,
`tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py`,
and unit tests under `tests/unit_tests/` or `megatron-sim-engine/tests/unit/` as needed.
Reads: the whole worktree plus the pinned target checkout (read-only).

- Do not change released record schemas, case registries, markers, or frozen source-hash receipts.
- Do not refresh or regenerate any `*_residuals*` expected hashes; the 20 existing
  `tests/unit_tests/profiler/test_target_dense_residuals.py` failures are a known, accepted baseline.
- Do not run GPU work, submit jobs, touch cloud storage, or make any external call.
- No `git` mutations: no commit, no branch, no stash, no worktree changes. I commit.
- Routine implementation choices inside this assignment are yours. Return scope, data-format, or
  authorization questions to me.

## Required test strengthening

The current CPU fixtures pass while the released artefacts are unusable, so they are not a gate yet.
Fix that:

1. In `probe_target_gradient_buckets.py::check_pipeline_bubble_launch` (rename it if the span design
   makes the name wrong), additionally assert referential integrity:
   `trigger_cmd_uid` is present among the `cmd_uid` values of the commands actually emitted into
   `meter.traces`, `trigger_cmd_uid == wait_cmd_uid`, and `trigger_batch_id` is not `None`.
2. Exercise a non-unit `gradient_scaling_factor` so the in-place gradient scaling actually runs inside
   the span, as it does on `dense_overlap` where the data-parallel size is 2.
3. Feed the stage-after-first trace through the real consumers and require success:
   `tests/integration/megatron_fidelity/simulate_trace_step.py::simulate` with `case="dense_overlap"`,
   and `analyze_target_dense_q6.py::native_overlap_timeline` for a stage-1 rank. A control with the
   span removed must fail. Put these where they gate CPU readiness; add a unit test if the probe is
   the wrong home.
4. In `probe_target_capture.py`, restore coverage of both `record_overlap_events` values instead of
   tying it to `mode == "off"`, and make the `grad_sync` stub actually drive
   `_ParamAndGradBucketGroup.start_grad_sync` so the mode assertions stop passing vacuously.
   Production sets `--record-overlap-events` on both the `off` and the `nvtx` windows.
5. `prepare_target_dense_overlap_timing_cpu.py` does not run `probe_target_capture.py` at all, so the
   installation is ungated, and for the Qwen family it runs neither bucket nor capture probe. Wire the
   capture probe into that readiness entry point for both families, following the existing
   `run_probe` / `timing.require` pattern. Keep the report keys additive.

## Investigate and report, do not change blind

`core020_capture.py::CoarseCapture.reduction_phase` emits `dp_allreduce` with `op_semantics=None`, while
`simu_engine.py:1761-1769` drains `pending_ddp_wait_finish_times_by_uid` (which makes
`optimizer_step` wait for the asynchronous bucket reduction) only when `op_semantics` is
`wait_flush_only` or `metadata_placeholder`. On stages after the first the entire reduction is
asynchronous and must delay `optimizer_step`. Determine from the source whether the simulated step
time currently loses that wait, and report your finding with file:line evidence and a recommended
change. Do not change `op_semantics` in this assignment.

## Actions and checkpoints

1. Replace the un-entered CMD with the shared span in `core020_capture.py`; keep the first-stage path
   behaviourally identical.
2. Extend the simulator overlay collection and ordering.
3. Strengthen the fixtures and readiness wiring per the section above.
4. Run the acceptance commands and fix what they surface.
5. Carry out the investigation item and write it into your report.

Print `TASK <n> DONE: <result>` only after that step's acceptance check passes, and
`TASK <n> FAILED: <evidence>` or `TASK <n> BLOCKED: <missing input or decision>` otherwise.

## Acceptance

Run all of these from the worktree root with
`CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=<your scratch>` and
`/data/ycfeng/envs/megatron-core020-cu130/bin/python`:

1. `probe_target_gradient_buckets.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b
   --output <scratch>/buckets.json` -> prints `TARGET_GRADIENT_BUCKETS_PASS` and exits 0.
2. `probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b
   --output <scratch>/capture.json` -> prints `TARGET_CAPTURE_CPU_PASS` and exits 0, with
   `assert names.count("dp_allreduce") == names.count("optimizer_step") == 1` still holding.
3. A stage-after-first trace replays successfully through `simulate_trace_step.simulate` with
   `case="dense_overlap"` and through `analyze_target_dense_q6.native_overlap_timeline`, and the
   matching control without the span fails. Report the exact commands and both outputs.
4. `python -m pytest -q tests/unit_tests/profiler/ -p no:randomly --continue-on-collection-errors`
   -> no failure outside the known baseline of 20 `test_target_dense_residuals.py`, 2 gloo tests
   (`test_parallel_collective_capture.py::test_actual_gloo_collectives_preserve_results_and_qualify_all_sends`,
   `test_qwen_parallel_replay.py::test_actual_gloo_sends_reconstruct_with_current_local_inputs`),
   1 `test_target_timing_cases.py::test_native_capture_shutdown_releases_target_process_groups`,
   and the 1 pre-existing `test_scaling_replay_cache_paths.py` collection error. All four classes are
   pre-existing at `84a7661` and must not be "fixed" here.
5. `python -m pytest -q megatron-sim-engine/tests/unit/ -p no:randomly` -> report the exact
   pass/fail counts, and establish the same counts at `84a7661` if anything fails, so we can tell a
   regression from a pre-existing failure.

## Report

Status; changed files with exact paths and the reason for each; the acceptance commands with expected
versus actual results and PASS/FAIL; the investigation finding with file:line evidence; any deviation
from the chosen design and why; and questions for me, or none.
