# Assignment: make the trace simulation harness able to simulate an overlap trace, and compare overlap structure

## Goal

Milestone 2b of the Megatron trace-fidelity migration. Two outcomes:

1. The trace-step simulation harness must be able to simulate a `dense_overlap` trace at all. Today it
   cannot: it hardcodes overlap off, and the simulator engine raises when a trace carries DDP overlap
   metadata under that mode.
2. The Q6 comparison must compare **overlap structure** between the native (measured) trace and the
   simulated result, not only step and phase durations.

Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation`, branch
`trace-fidelity-overlap-simulation`, HEAD `69168d7`. The working tree is clean; there is no baseline
change to preserve.

## Context you need

The lead already read the capture-to-simulator contract from source and recorded it in
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/design.md` in this worktree, section
"Overlap trace contract: capture to simulator". **Read that section first.** It names the exact fields
the capture publishes per bucket reduction (`comm_uid`, `trigger_cmd_uid`, `buffer_id`/`bucket_id`,
`bucket_numel`/`bucket_numel_unpadded`, `grad_dtype`, `group_ranks`, launch/completion timestamps,
`timing_domain`, `metadata_only`) and exactly how `simu_engine.py` consumes them. The consuming side
needs no new feature; this assignment is integration plus analysis.

Decisions the lead has already made; do not re-open them:

- **The overlap mode is derived from the registry, not from a caller flag or a trace sniff.** The
  timing-case registry (`tests/integration/megatron_fidelity/target_timing_cases.py`) already carries
  `overlap_grad_reduce` per case. Map it to the engine's `OverlapConfig.mode`: an overlap case uses
  `"on"`, a non-overlap case uses `"off"`. Both are strict assertions in the engine — `"off"` raises if
  overlap metadata is present, `"on"` raises if it is absent — so each case asserts the trace it is
  supposed to have. Do not use `"auto"`, which would silently accept either.
- **Non-overlap behaviour must not change.** Every existing case (`dense`, `expert_replicas`,
  `tensor_parallel`) must keep simulating exactly as it does at `69168d7`, with overlap off.
- **Slowdown stays disabled for this work.** The only slowdown asset directories in the repository are
  keyed by the GPT-175B and Qwen-full `cmd_uid`s, so the four-rank `dense_overlap` case has no
  blueprint and the slowdown path would raise. Do not fabricate, synthesize or copy slowdown assets,
  and do not add a fallback that makes the slowdown path tolerate a missing blueprint.
- **The per-rank bucket asymmetry is native behaviour and must never be averaged, filled in or
  normalized away.** The measured `dense_overlap` case has 65 DDP buckets per step on ranks 0 and 1 and
  a single whole-stage bucket on ranks 2 and 3, because Megatron disables bucketing when the pipeline
  rank is greater than zero. Any per-rank aggregate must preserve that difference; a comparison that
  requires equal bucket counts across ranks is wrong.

## Scope

- The simulation harness entry point `tests/integration/megatron_fidelity/simulate_trace_step.py` and
  the Q6 comparison/analysis path that drives it (`analyze_target_dense_q6.py`, `target_dense_q6.py`,
  and the submitter that freezes their sources) — whichever of these actually need to change; you
  decide after reading them.
- Unit tests under `tests/unit_tests/profiler/`.
- You may read anything in the worktree, including `megatron-sim-engine/src/core/simu_engine.py` and
  `megatron/profiler/core020_capture.py`, but **do not change the simulator engine or the capture**.
  If you conclude the engine genuinely must change, stop and report that as a question for the lead
  with evidence; that is a scope decision, not an implementation detail.
- Do not change the timing-case registry's existing case data or markers.

## What the overlap structural comparison has to establish

For each rank independently, compare the native measured trace with the simulated timeline on:

- **Per-rank bucket reduction count** per step: the simulated timeline must contain exactly the bucket
  reductions the native trace recorded for that rank, matched by identity, with none missing,
  duplicated or invented.
- **Launch position inside the triggering backward**: each bucket reduction's launch offset relative to
  the start of its `trigger_cmd_uid` operation, native versus simulated. The engine places the comm at
  the trigger's join time plus the recorded launch offset and already rejects an offset that falls
  outside the trigger's duration beyond a small tolerance; your comparison should report the observed
  offsets and their differences rather than re-deriving that admission rule.
- **Same-rank serialization**: asynchronous bucket reductions on one rank must not overlap each other
  in the simulated timeline, matching the engine's documented serialization. Report any observed
  interval intersection.
- **Hidden share**: for each bucket reduction, how much of its duration is covered by concurrent
  compute on the same rank, native versus simulated. Report it per rank and per bucket, with the
  totals; do not collapse ranks into one number.

Report observed values and differences as data. Do **not** invent pass/fail thresholds for these new
structural metrics: the task's accepted Q6 thresholds (5% compute, 10% whole step) are for durations,
and the lead will decide any structural threshold after seeing the first real measurement. Where the
comparison can establish an exact structural equality (for example "every native bucket is present
exactly once"), that may be a hard check.

## Verification you must do

There is no measured `dense_overlap` trace on this host yet; the native timing run is in flight
elsewhere, and you must not wait for it or try to reach it. Verify with synthetic traces you construct:

- A synthetic overlap trace that carries the documented DDP overlap metadata fields, exercising the
  per-rank asymmetry (several buckets on the first-stage ranks, exactly one on a later-stage rank).
- A synthetic non-overlap trace, to prove the existing path is unchanged.

Required checks, all CPU-only:

- The simulation harness simulates the synthetic overlap trace successfully and refuses the synthetic
  non-overlap trace when the case says overlap, and vice versa.
- Every existing selected unit test in `tests/unit_tests/profiler/` that covers these files still
  passes, plus your new tests. Report the exact selection and counts.
- `git diff --check` clean.

Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` with `CUDA_VISIBLE_DEVICES=` and
`PYTHONDONTWRITEBYTECODE=1`.

## Authorization limits

- CPU-only. **No GPU work, no RJob submission, no platform calls, no access to `/mnt/codesign-exp` or
  any cloud volume, no network downloads, no package installs.**
- No Git mutations: no commit, no branch change, no stash. The lead commits after review.
- Writable: this worktree only. Keep scratch under `/data/ycfeng/tmp`.
- Other worktrees under `/data/ycfeng/sc26-reproduce/.worktrees/` are owned by other active work and
  must not be touched, including their task records. Jobs elsewhere are hash-bound to their own copies
  of these files, so confine every edit to this worktree.
- Do not edit `task_memory/.../plan.md`, `progress.md` or `requirements.md`; task records are the
  lead's. Writing your own implementation report is expected.

## Expected return

- What you changed and why, with `file:line` references, and which design decision each change serves.
- How the overlap mode is now derived, and the evidence that non-overlap simulation is unchanged.
- The structural comparison's output shape: exact field names and what each one measures.
- Exact verification commands, expected versus observed results, and PASS/FAIL per check.
- Anything you could not establish without a real measured trace, stated plainly as a remaining limit.
- Questions for the lead, with evidence and a recommendation; or none.
