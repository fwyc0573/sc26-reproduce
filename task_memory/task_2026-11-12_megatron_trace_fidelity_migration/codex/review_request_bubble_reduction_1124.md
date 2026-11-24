# Review request: the pipeline-bubble gradient-reduction fix, three commits

Review three commits in the worktree
`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`: `HEAD~2..HEAD`, that is
`d84844c`, `280f340`, `e31d0ab`, plus `84f3115` (HEAD, a registry marker bump and a generated receipt;
review only that the bump is consistent, not the 285 KB receipt's contents).

**Findings only. Do not edit, stage, or commit any file in the worktree.** Every `.py` source here is
hash-frozen for a GPU submission that is waiting on this review: a submitter records 1,690 digests and
the remote worker re-verifies them, so any edit invalidates the pending run. Write only your report.
Report in English.

## What the system does

The project compares a native Megatron-LM training step against a simulator replay of the same step, and
gates that comparison on hash-bound receipts so neither side can drift. The pinned target is Megatron-LM
commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, checked out read-only at
`/data/ycfeng/tmp/megatron-target-685fb8b`. The acceptance thresholds are 5% per total and per phase
compute time and 10% whole-step.

The frontier case is `dense_overlap`, registered in
`tests/integration/megatron_fidelity/target_timing_cases.py`: world 4, tp 1, pp 2, ep 1, 4 microbatches,
`--overlap-grad-reduce`, bucket size 10,000,000. The other registered overlap case is
`expert_replicas_overlap` (world 8, tp 1, pp 2, ep 2). No registered case uses virtual pipeline
parallelism.

## The defect these commits fix

In the pinned target, `megatron/training/training.py` sets
`config.grad_sync_func = model_chunk.start_grad_sync` only when `overlap_grad_reduce and
align_grad_reduce`. In `megatron/core/pipeline_parallel/schedules.py`, `grad_sync_first_stage` is set
from `p2p_communicator.is_pp_first_stage`, and both `enable_grad_sync()` call sites are guarded by
`config.grad_sync_func is None or grad_sync_first_stage`.

Consequence on pipeline stages after the first: gradient sync stays disabled for the entire backward
pass, so no per-bucket hook ever dispatches. The schedule instead launches every gradient bucket in the
pipeline bubble, in a block guarded by `if no_sync_context is not None:`, immediately before
`finalize_model_grads_func`. Stage 0 never reaches that block because `enable_grad_sync()` sets
`no_sync_context = None`.

The capture had no command open at the point where stage-1 buckets are launched, so those bucket records
carried a `trigger_cmd_uid` that resolved to nothing, and the simulator either rejected them or dropped
them silently.

## The three commits

`d84844c` — capture. `megatron/profiler/core020_capture.py` gained `reduction_phase(self, config, model)`
(around line 226), a context manager that patches both `config.grad_sync_func` and
`config.finalize_model_grads_func` and shares one `dp_allreduce`/`finalize` command between them, using
an `ExitStack` and an `entered` latch. It labels that command
`op_semantics="wait_flush_only" if model[0].ddp_config.overlap_grad_reduce else None`. Install site is
around line 601. The commit also adds two CPU probes,
`tests/integration/megatron_fidelity/probe_target_capture.py` and `probe_target_gradient_buckets.py`.

`280f340` — simulator, `megatron-sim-engine/src/core/simu_engine.py`. A reduction command that both
launches and waits for its own buckets now carries them on a new `Operation.self_launched_ddp_overlay`
list, and `TimelinesManager._replay_self_launched_ddp_overlap_comm` replays them inside the wait: it
assigns `operation.join_time = join_time`, records the command as completed so each bucket can resolve it
as its own trigger, then calls `_add_trace_driven_async_ddp_overlap_comm` per bucket. Collection is gated
on a new module-level predicate `is_ddp_overlap_wait_operation(operation)`, true when
`operation.name == 'dp_allreduce'` and `op_semantics` is in
`DDP_OVERLAP_WAIT_SEMANTICS = {'wait_flush_only', 'metadata_placeholder'}`. Two `metadata_only` guards
were removed: one in `_add_trace_driven_async_ddp_overlap_comm` that raised
`MODE_SIMULATE expects metadata-only ddp_grad_comm overlay records`, and an early return in
`_apply_trace_driven_ddp_overlap_calibration`. Tests added in
`tests/unit_tests/profiler/test_target_overlap_simulation.py`.

`e31d0ab` — readiness wiring.
`tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py` now executes both new
probes for both registered overlap families and asserts the capture fixture covers both reduction
configurations; `tests/integration/megatron_fidelity/target_dense_timing_matrix.py`'s `prerequisites()`
refuses a readiness receipt lacking `capture_fixture` / `bucket_fixture`.

## What I need judged, in priority order

1. **Fidelity of the replayed timing.** Does the simulated step on stages after the first now reflect
   what the native run does, or does the new path introduce an artificial timing? Specifically: the
   `join_time` assigned to the wait operation before replay; whether the command's trace-recorded
   duration is correctly used as the bound on bucket launch offsets and then replaced by the measured
   wait; whether `_add_trace_driven_ddp_overlap_wait`'s
   `finish = max(join + base_duration, max(paired_finish_times))` is the right composition here; and
   whether applying `_apply_trace_driven_ddp_overlap_calibration` to native (`timing_domain == "actual"`)
   records biases the native-versus-simulated comparison that this experiment measures.
2. **Whether removing the two `metadata_only` guards changes any pre-existing result.** The scaling-mode
   path emits `metadata_only` records (`megatron/profiler/core020_capture.py` around lines 309-310 sets
   `"timing_domain": "metadata_only" if is_scaling_mode else "actual"`). I claim both removals are
   behaviour-preserving for that path and only admit native records. Verify or refute.
3. **Correctness and shape of the capture seam.** Is one shared command across `grad_sync_func` and
   `finalize_model_grads_func` right, including: when only one of the two is ever called; when
   `model` has more than one chunk (virtual pipeline parallelism — no registered case uses it, and I
   deliberately deleted an earlier guard, so tell me whether that was wrong); on exception paths; and
   across consecutive steps, where state left behind would corrupt the next step.
4. **Failure loudness.** The design intends that an unlabelled or unconsumed bucket overlay fails loudly
   with `Unconsumed DDP overlap trace overlay remains for rank {rank_id}` from
   `_validate_trace_overlay_state_consumed`, rather than being silently dropped. I introduced a
   silent-drop regression here once already and fixed it by gating collection on
   `is_ddp_overlap_wait_operation`. Verify loudness holds on every reachable path, including the
   non-overlap path and the scaling-mode path.
5. **Dead or unreachable code, and any second way to do what the codebase already does.** In particular:
   is `'metadata_placeholder'` in `DDP_OVERLAP_WAIT_SEMANTICS` reachable; and does
   `_replay_self_launched_ddp_overlap_comm` duplicate machinery that
   `_collect_ddp_overlap_overlay_operations` or the existing hook-triggered path already provides.
6. **Evidence quality.** Do the new tests and the two probes actually constrain the behaviour they claim,
   or would they still pass with the fix reverted? The two new simulator tests are
   `test_reduction_command_waits_for_the_buckets_it_launched_itself[False|True]` and
   `test_unlabelled_reduction_leaves_its_own_bucket_records_unconsumed`.

## Verification notes

- Run read-only checks freely, but do not modify tracked files. If you want to run a negative control,
  copy the file to `/data/ycfeng/tmp` and mutate the copy.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, with `CUDA_VISIBLE_DEVICES=`,
  `PYTHONDONTWRITEBYTECODE=1`, and `TMPDIR` under `/data/ycfeng/tmp` (the host `/tmp` is memory-backed).
  The simulator needs `SIMULATOR_HARDWARE_TYPE=H800_SXM`.
- Known-red baseline, not caused by these commits: `pytest tests/unit_tests/profiler` gives
  `23 failed, 776 passed, 1 error` — 20 stale residual-policy cases in `test_target_dense_residuals.py`,
  2 gloo tests this namespace's network refuses, 1 order-sensitive process-group test that passes in
  isolation, and 1 pre-existing collection error in `test_scaling_replay_cache_paths.py` from
  `sys.modules` pollution in `test_interception_comm_scaling_mode.py`.
- A scratch harness that drives eight trace shapes through the real scheduler is at
  `/data/ycfeng/tmp/b3m2-span-1124/roundtrip/probe_roundtrip.py`; it takes an output directory argument.
  Feel free to use or distrust it.

Cite exact `file:line` for every finding. Separate checks you executed from code you only inspected.
Give each finding a severity and a confidence, and state plainly if a finding would change my decision
to spend a 4-GPU window on the native timing run that is waiting on this review.
