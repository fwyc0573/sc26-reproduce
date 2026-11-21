# Task: B.3 milestone 2a — make `dense_overlap` timing-ready (replay qualification, fake timing matrix, native timing plan)

## Why, and how this fits

B.3 validates Megatron `--overlap-grad-reduce` (Dense first, then Qwen `expert_replicas`).
- Milestone 1 is committed (`7358300`). It covers:
  - the first-batch bucket observer;
  - the `dense_overlap` and `expert_replicas_overlap` registry cases;
  - all-rank CPU qualification;
  - a source-bound native operand launcher whose rank reports publish the authoritative DDP bucket layout.
- The Dense native operand capture (`20261121b3inputs`, 4 H800) is being submitted now from the main worktree.

This assignment brings `dense_overlap` to the same state the overlap-off `dense` case reached before its formal Q6 run:
- native operands qualified for exact fake replay;
- a fake per-rank timing matrix;
- a native timing reference plan;
- the CPU readiness/admission evidence those plans bind to.

The lead runs every platform step. Q6 analysis and the simulator overlap mode are a separate later milestone (2b). See "Out of scope".

**Checkpoint rule:** keep a short note at `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex_checkpoint_2026-11-21_b3m2a.md` in this worktree, listing completed items, decisions, the next step and check commands. Update it after each item. After any context reset, read it first and do not re-survey settled ground.

## Where to work

- **Write only in the isolated worktree** `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing`, branch `trace-fidelity-overlap-timing`, created at `7358300`.
- **The main worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions` is read-only for you.** Live GPU jobs have frozen its sources by hash; any edit there invalidates them.
  - Its task directory holds the real receipts and business JSONs, including about 170 untracked ones that this worktree lacks. Read them by absolute path when you need real evidence.
  - Unit tests should use fixtures.
- As the native job completes, its local business copy appears at `<main>/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_overlap_native_inputs_business_20261121b3inputs.json`, with a `..._verified.json` after release.
  - The operands themselves are on the cloud volume `/mnt/codesign-exp/...`, which this host cannot read.
  - Real-operand qualification therefore runs as a lead-submitted platform job. Your part is the code, fixtures and lead commands.

## Goal and acceptance

1. **Exact replay of native overlap operands in fake mode.**
   - The fake run, with overlap on, consumes the native `20261121b3inputs` reductions so that per-step state matches the native audit, as the overlap-off `dense` replay does today (`target_dense_replay.py`, `dense_reduction_replay.py`, `target_dense_fake_work.py`).
   - Bucket collectives are identified through the native published layout (`ddp_bucket_metadata` / `TimingCase.bucket_layout`). The replay must not identify buckets by position alone.
   - Under overlap, DDP issues bucket all-reduces with `async_op=True` from backward hooks. On the first batch it issues them inside `finish_grad_sync`. The replay must return a work handle that DDP can wait on, keep the native order, and refuse any mismatch.
   - The native capture waited on each bucket reduction immediately (`target_reduction_capture.py::capture_native_reductions`). So native `pre_dp_grads` after step 0 may already hold reduced buckets. The collective inputs, not `pre_dp_grads`, are the authority. Decide and document how state comparison treats this.
   - Reuse the existing operand qualification mechanism (`qualify_target_dense_operands.py` and the `1115fo` qualification evidence pattern; ring and scalar schedules where needed). Use the registry's `qualification_submission` / `qualification` / `readiness` evidence names for `dense_overlap`.
   - Provide a source-bound, dry-run-capable submitter path for the real-operand qualification. Use the existing lifecycle and `account_gpus`. Choose a CPU or GPU worker with a reason.
2. **Fake per-rank timing matrix for `dense_overlap`.**
   - 4 × 1 H800, one job per rank, with overlap on and the native operands replayed. The protocol is unchanged: 5 warmup + 10 measured steps per invocation, 3 repetitions, the same off/on/nvtx/on_nvtx mode set and order as `dense`.
   - Expected counts must include each rank's `ddp_grad_comm` bucket events per step, derived from the native published layout, and the existing coarse/PP counts.
   - Bind prerequisites the way `target_dense_timing_matrix.py::prerequisites` binds `dense`, but with `dense_overlap`'s own native operands, qualification and CPU readiness. Do not reuse the overlap-off `1115fk`/`1115fo`/`zzdi`/`zzdj`/`20261119do` evidence as if it covered overlap.
   - Plans use the registry marker `20261121b3formal`.
3. **Native timing reference plan for `dense_overlap`.**
   - One 4-H800 job through `submit_target_native_timing.py` / `run_target_native_timing.py` / `capture_target_native_timing.py`, with overlap on.
   - The modes and repetitions follow what the overlap-off `dense` native reference used.
   - Rank reports must carry the `ddp_grad_comm` events in `actual` timing domain.
4. **CPU readiness/admission for the above**, through the existing mechanisms:
   - plan preparation;
   - CPU replay of fixtures through the real target `start_grad_sync`/`finish_grad_sync` with the replay patch installed;
   - dry-run preparation that the lead can run.
5. **Overlap-off behavior is preserved.** `dense`, `expert_replicas` and `tensor_parallel` plans, markers, commands and released-evidence readers stay byte-identical. Note: the overlap-off `dense` prerequisites bind `core020_capture.py`'s hash in `target_dense_trace_admission_20261119do.json`, and milestone 1 changed that file. Report whether the overlap-off `dense` matrix can still be regenerated. Do not change its evidence to make it pass. Its formal Q6 is complete and released.
6. If `expert_replicas_overlap` can follow through the same paths with only registry data, say so. Otherwise list the exact gap. Do not build it.

## Out of scope (milestone 2b)

- The Q6 overlap analysis: compute/step comparison with overlapping DP communication, attribution of `ddp_grad_comm` windows, and slowdown pairing.
- Simulator overlap mode. `simulate_trace_step.py` forces `OverlapConfig(mode="off")`. The engine has `OverlapConfig`, `SlowdownConfig` and `src/extensions/slowdown_predictor.py`.
- Do not start these. If a 2a interface choice would block them (for example, which fields the fake and native traces must carry so the simulator can schedule bucket launches, completions and waits), record the constraint and your recommendation in the report.

## Fixed decisions and exclusions

- Target Megatron `core_v0.20.0` @ `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, source `/data/ycfeng/tmp/megatron-target-685fb8b`.
- Q6 thresholds and protocol unchanged: compute ≤5%, step ≤10%, 5 warmup + 10 measured × 3 repetitions, untrimmed and unscaled. Stage B uses at most 8 H800 at once.
- Fake process groups move no data. Fake comm durations are not timing evidence. The replay supplies values; the simulator predicts communication.
- No temporary patches, error-suppressing fallbacks, or guards for unreachable states. Reuse existing abstractions. A new case should need registry data, not caller changes.
- No platform or API queries, RJob submissions or platform dry-runs, and no `/mnt/codesign-exp` access. Do not commit.
- Do not edit task records (`requirements.md`, `plan.md`, `progress.md`, test reports) or receipts in either worktree. The checkpoint note is the only task-directory file you may write.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2). CPU only. Gloo works on this host; use a short `TMPDIR` under your scratch for socket paths.

## Expected return (English)

- Changed and new paths with file:line references, and the reason for each change.
- The exact lead-owned command sequence from MAIN after merge:
  1. real-operand qualification: prepare, dry-run, submit;
  2. CPU readiness;
  3. native timing plan: dry-run, submit;
  4. fake matrix: dry-run, submit per rank.
  For each: GPU/CPU counts, markers, receipt paths, output directories, and the dependency order.
- Checks run, with expected and actual results: new regressions, the existing target/replay/timing selections (the 308-test and 79-test selections from milestone 1 at least), and the CPU replay fixtures.
- The milestone-2b constraints and open choices, with a recommendation.
