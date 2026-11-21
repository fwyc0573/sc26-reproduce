# Task: B.3 milestone 1 (Dense overlap native operand capture ready for GPU) plus the two B.4 fixes

## Why this assignment is narrow

The previous request (`111c5888`, brief `codex_assignment_2026-11-21_b3_overlap_cases.md`) covered all of B.3 in one go. It cycled through about 15 context resets with almost no new edits and was stopped. Its partial edits are still uncommitted in the worktree; see "Current state" below. This assignment covers only the first milestone and two small B.4 fixes.

**Checkpoint rule:**
- Keep a short checkpoint note at `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex_checkpoint_2026-11-21_b3m1.md`, listing completed items, decisions, the next step and the check commands.
- Update it after each completed item.
- After any context reset, read it first and do not re-survey settled ground.

## Goal and acceptance

1. **Overlap bucket observer, including the first batch** (`megatron/profiler/core020_capture.py`, `_overlap_gradient_buckets` / `finish_gradient_buckets`).
   - On the first batch, target Megatron starts bucket communication inside `finish_grad_sync` (`/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/distributed/param_and_grad_buffer.py:873-877`; hooks launch only when `not self.is_first_batch`, `:943`).
   - Required: every launch is emitted exactly once as a `ddp_grad_comm` event with the existing schema. No pending entry survives `finish_grad_sync`. The non-first-batch path is unchanged.
   - Required: for an inner launch, the event lets a reader check that the launch lies inside the wait envelope.
   - Required: one clear code path; the current partial edit repeats the inner pop in both `try` and `finally`.
   - Required: the observer finds the bucket tensor through the real `torch.distributed.all_reduce` signature. The current partial edit adds a chain of fallback argument names. That chain exists only because the new test patches `all_reduce` with a generic mock. Fix the test (use a callable with the real signature) rather than the observer.
   - Required: a CPU regression that runs the real target `start_grad_sync` / `finish_grad_sync` through a first batch and then a later batch, and shows events for both and no leftover pending state.
     - Extend an existing mechanism: `tests/unit_tests/distributed/test_ddp_overlap_trace.py` and/or the fixtures of `tests/integration/megatron_fidelity/probe_target_gradient_buckets.py`.
     - Prefer the repository's existing import pattern over the current `ast`/`exec` class extraction in the test, unless you show that the normal import cannot work.
2. **B.4 fake-mode gradient-norm gate** (`tests/integration/megatron_fidelity/run_target_full_profile_fake.py`).
   - Evidence: `test_report_2026-11-21_b4_full_profile_pilots.md`. Under `--fake-process-group`, P2P receive buffers (`torch.empty`, target `p2p_communication.py:320-333`) and collective outputs receive no data, so gradient values are meaningless. The pilots observed `inf` (GPT) and `NaN` (Qwen).
   - The lead's decision: keep requiring that the optimizer step ran, `update_successful` is true, and a gradient norm value exists. Record `grad_norm` and `grad_norm_finite` in `business.json` as observations, not as pass conditions, with a one-line comment giving the reason.
   - Every other runner check stays as it is. No buffer filling or other change to fake-mode numerics or timing.
3. **Dense overlap native operand capture, ready for submission by the lead** (registry entry `dense_overlap`: TP1/PP2/DP2, world 4, `--overlap-grad-reduce`, explicit `--ddp-bucket-size 10000000`).
   - Required: the native operand capture is the authority for the bucket layout. Its rank reports publish the layout that later fake replay binds to.
   - Required: no CPU- or meta-derived layout is trusted as frozen evidence, and there is no circular lookup. The current `overlap_cases/dense_overlap.json` carries a meta-derived `bucket_layouts`, and the current draft makes the capture validate itself against a report that does not exist yet.
   - Required: a source-bound submitter/launcher path for this capture that reuses the existing Dense native-input launcher mechanism (the one behind the current `dense` case's `native_stem`/`operand_stem` evidence). It must have dry-run support, a 4-H800 request, and receipt-based GPU accounting through the existing `account_gpus` path.
   - Required: CPU qualification of the overlap-on argument vector for every logical rank of world 4, through the existing CPU-qualification mechanism. The partial `prepare_target_overlap_cpu.py` exists; keep it only if no existing mechanism already does this.
   - Required: the existing overlap-off cases (`dense`, `expert_replicas`, `tensor_parallel`), their markers, plans and released evidence behave byte-identically.
4. **`expert_replicas_overlap`** (world 8, TP1/PP2/EP2, bucket size an explicit case input).
   - If the same capture path covers it through one registry entry with no new capability, make it ready the same way.
   - Otherwise report the exact gap with evidence. Do not build it in this assignment.

## Out of scope (milestone 2, after native evidence exists)

- Native timing plans, fake rank matrices, the Q6 analysis extension, and simulator overlap mode. Note that `simulate_trace_step.py` hard-codes overlap off.
- Do not start these. If a milestone-1 interface choice would block them, record the constraint in the report.

## Current state

- Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `679f082`.
- Uncommitted partial edits from `111c5888`:
  - modified: `megatron/profiler/core020_capture.py`, `tests/integration/megatron_fidelity/{capture_target_native.py,dense_reduction_replay.py,target_qwen_work_audit.py,target_timing_cases.py,target_work_audit.py}`, `tests/unit_tests/distributed/test_ddp_overlap_trace.py`;
  - new: `tests/integration/megatron_fidelity/overlap_cases/{dense_overlap.json,expert_replicas_overlap.json}`, `tests/integration/megatron_fidelity/prepare_target_overlap_cpu.py`.
- Nothing in these edits has been reviewed. Keep what is correct and simplify or remove the rest. Every remaining hunk must serve an acceptance item above.
- Findings from `111c5888` that still apply:
  - the Qwen audit constructor dropped the registered overlap case;
  - CPU admission once parsed the world as one rank (reported fixed);
  - the native work audit can tie each DDP collective to its exact `grad_data` tensor.
- Leave all untracked historical receipt JSON files in the task directory untouched.

## Fixed decisions and exclusions

- Target Megatron `core_v0.20.0` @ `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.
- Q6 thresholds and protocol unchanged (5 warmup + 10 measured × 3 repetitions, compute ≤5%, step ≤10%, untrimmed).
- Stage B uses at most 8 H800 at once.
- No platform or API queries, RJob submission or platform dry-runs, and no reads or writes of `/mnt/codesign-exp`.
- Do not edit task records (`requirements.md`, `plan.md`, `progress.md`, test reports) or released receipts. The checkpoint note above is the only task-directory file you may write.
- Do not commit.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2). No usable CUDA locally; CPU-only checks.

## Expected return (English)

- Changed paths with file:line references, and the reason for every hunk kept from the partial state.
- The exact lead-owned command sequence for the Dense native operand capture (CPU qualification, then `--dry-run`, then submission), with the GPU count, marker, output directory and receipt path.
- The same for `expert_replicas_overlap`, or its gap.
- Checks run, with expected and actual results: the new regressions, the existing overlap and profiler regressions, and the B.4 runner checks.
- Milestone-2 constraints and open choices, with a recommendation.
