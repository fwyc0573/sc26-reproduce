# Assignment: make bucket consumption an end-to-end invariant in the simulator

## Goal

Four defects found by an independent review of the simulator's new self-launched gradient-bucket
replay path. Together they say: a bucket record can be accepted, counted as replayed, and yet never
dispatched or never resolved, and the interval used to place buckets can be destroyed before it is
used. Fix all four, with controls that fail without the fix.

The review report is
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-55449a92-6cc1-462f-9287-e09cbacc3413/review.md`.
Read findings F003, F005, F008 and F013, and section 5 item 3, before starting. Its `SIM`, `CAP`,
`I/` and `TARGET/` prefixes are expanded in its section 1.

## Background

The project compares a native Megatron-LM training step against a simulator replay of the same step.
The pinned target is Megatron-LM commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, checked out
read-only at `/data/ycfeng/tmp/megatron-target-685fb8b`. Acceptance thresholds are 5% per total and
per phase compute time and 10% whole-step.

The frontier case is `dense_overlap` (world 4, tp 1, pp 2, ep 1, 4 microbatches,
`--overlap-grad-reduce`, bucket size 10,000,000), registered in
`tests/integration/megatron_fidelity/target_timing_cases.py`. The other registered overlap case is
`expert_replicas_overlap` (world 8, tp 1, pp 2, ep 2). **Both run two pipeline stages. No registered
case uses virtual pipeline parallelism, and no registered case uses one pipeline stage with
self-launched buckets.**

On pipeline stages after the first, the pinned schedule withholds `enable_grad_sync()` through the
whole backward and instead launches every gradient bucket in the pipeline bubble, immediately before
`finalize_model_grads_func`. The capture therefore shares one `dp_allreduce`/`finalize` command
between the schedule's two gradient-sync call sites, and the simulator carries those buckets on
`Operation.self_launched_ddp_overlay` and replays them inside the wait
(`TimelinesManager._replay_self_launched_ddp_overlap_comm`). Collection is gated on the module-level
predicate `is_ddp_overlap_wait_operation`, true when `operation.name == 'dp_allreduce'` and
`op_semantics` is in `DDP_OVERLAP_WAIT_SEMANTICS = {'wait_flush_only', 'metadata_placeholder'}`.

That machinery works for the registered PP2 shape; the review confirmed it and confirmed that the
loud-failure path fires for an unlabelled *trigger*. The four defects below are about everything
around it.

## What to change

**1 (F013, P2). The no-pipelining replay branch must not silently drop attached buckets.** With
`MODE_SIMULATE`, one pipeline stage, no pipelining and slowdown off, `simu_engine.py:612-619` routes
to `_replay_profile_no_pipelining`, whose wait pops only finishes from separate queue entries
(`:1556`, `:1575`). The reviewer's two-rank control with three hook buckets and one self-launched
bucket per rank returned with three emitted and one still attached on each rank; with only the self
bucket it rejected a valid pairing as `has no paired DDP overlap comm records`.

**Decision: refuse the unsupported combination before collection, do not implement a second dispatch
path.** No registered case reaches it, the PP2 path already does this job, and a second dispatcher
would be a second way to do the same thing that then has to be kept in step. Fail where the
combination is detected, with a message naming the replay strategy and the fact that self-launched
overlay records are not supported there, so a future caller gets a diagnosis instead of a silent
drop. This mirrors the explicit virtual-pipeline refusal already added to the capture seam in
`a02f084`.

**2 (F005, P2). Trigger consumption and wait consumption must be validated separately.**
`simu_engine.py:6116` removes a record from the collection map as soon as its *trigger* matches, and
`:1408-1409` stores its finish under its *wait* UID, but `:6137` validates only the earlier
collection map and `:889` pops only the addressed list. The reviewer gave each later rank two
self-launched buckets, one with the correct wait and one with a wait UID that exists nowhere; replay
reported success with the optimizer starting at 45.00 ms while the second bucket finished at
80.48 ms. A hook-only unlabelled metadata trace also succeeded.

Make it an invariant that every accepted input bucket has a resolvable trigger **and** a resolvable
wait, and that exactly one emitted operation corresponds to it. Enforce it on every dispatch path
that can accept these records, not only the PP2 one. The existing loud failure
`Unconsumed DDP overlap trace overlay remains for rank {rank_id}` is the right shape; extend the
diagnosis to name the rank, the bucket identity and the unresolved UID, and cover keyed and
unassigned lists alike.

**3 (F008, P2). Ingestion must validate the domain and outcome it now admits.** Two `metadata_only`
guards were deliberately removed so native records could be admitted; `simu_engine.py:1320-1329` now
checks only that an identifier is present. The producer distinguishes `actual` from `metadata_only`
(`megatron/profiler/core020_capture.py`, the `timing_domain` assignment in the overlap bucket
observation) and can emit `status` `failed`. The reviewer replaced the native records' domain with
`unknown` and their status with `failed` and still got `execution_completed=True` and a 49.34 ms step.

Validate the supported combinations at ingestion and reject a failed observation. The supported
forms are the native one (`timing_domain` `actual`, `metadata_only` false, `status` `completed`) and
the scaling-mode one (`timing_domain` `metadata_only`, `metadata_only` true), which the repository's
own scaling producer emits with `op_semantics` `metadata_placeholder`; a contradictory
flag/domain pair and an unknown domain must be refused. Keep the documented legacy metadata forms
working — the review verified that complete rank timelines are byte-identical for hook-triggered
metadata and clean non-overlap traces before and after the guard removal, and that must stay true.
Put the supported combinations in one table rather than spreading conditionals across the ingestion
path: the next domain should need one table entry.

Note for context, not for action: the production native runner already filters failed events
(`tests/integration/megatron_fidelity/run_target_native_timing.py`), so this defect is reachable by
direct simulator consumers rather than by the registered native route.

**4 (F003, P1). Expanding a profiled finalize child must not destroy the interval used to place
buckets.** `simu_engine.py:5746` attaches the records to the wait and `:5806` expands profiled
children; expansion saves the duration in `hidden_duration` and sets `operation.duration = 0`
(`:5213`-`:5222`). `:1430` then exposes that parent as the trigger and `:783` treats its end as its
start. **This is a registered Dense trace shape, not a synthetic one:** the pinned finalizer waits
for DDP and then reduces the shared embedding gradients
(`TARGET/megatron/core/distributed/finalize_model_grads.py`), and the capture records the embedding
`all_reduce` as a child of the finalize command. With one embedding child, a 0.20 ms parent and a
genuine +0.10 ms launch, the scheduler rejected the launch as `-0.10 ms`; moving the launch to the
recorded end let the trace run but mapped it to the simulated start.

Keep an immutable captured extent for launch-offset validation, distinct from the scheduled parent
duration that expansion is entitled to zero. Account for the post-DDP embedding reduction once, in
native order. Do not change the published record schema and do not change any computed number for
traces without expanded children — released operands and receipts depend on both.

## Deliberately out of scope

Do not touch these; they are mine to settle and a separate assignment:

- **F002** (the bucket launch timestamp is raw `perf_counter` while the parent's duration has replay
  I/O subtracted, so an offset can come out hugely negative). The correction needs a capture-side
  coordinate and may change what the fake worker records, so it is sequenced after this slice.
- **F004** (a DP all-reduce can finish before its peer has launched), **F006** (the observed wait acts
  as an independent floor on a predicted finish) and **F007** (the bubble command can start before
  the final blocking pipeline send completes). These three interact in how the bubble command is
  placed and when a collective may complete, and they change the simulator's collective model.

Also do not edit `megatron/profiler/` at all in this assignment, even though the review cites it: the
capture is being changed on another branch and a second edit would collide. Read it freely.

If one of the four items above turns out to need an `megatron/profiler/` change to fix properly, stop
and report that with the code that shows it, rather than working around it.

## Scope

Working directory `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-fidelity`, branch
`trace-fidelity-replay-fidelity`, HEAD `ff15c82`. This is a fresh worktree created for this slice; its
working tree is clean apart from this brief.

Writable: `megatron-sim-engine/`, `tests/`, and
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for your report.

Do not touch: `megatron/`, any `*.json` receipt under the task directory, and `requirements.md`. Do
not run Git commands that change state; I commit. The pinned target at
`/data/ycfeng/tmp/megatron-target-685fb8b` is read-only evidence — read it, never write it.

**Do not touch the sibling worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.**
A 4-H800 native timing job is running from it with 1,690 hash-frozen sources; an edit there fails that
run.

## Verification

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`,
`PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and
`TMPDIR` under `/data/ycfeng/tmp` because the host `/tmp` is memory-backed.

Known-red baseline in this worktree, not yours to fix:
`pytest tests/unit_tests/profiler -q -p no:randomly --continue-on-collection-errors` gives
`23 failed, 781 passed, 1 error` in the lead's namespace — 20 stale residual-policy cases in
`test_target_dense_residuals.py`, 2 gloo tests the lead's network namespace refuses (they pass on the
host, so you may see `21 failed, 783 passed`), 1 order-sensitive process-group test that passes in
isolation, and 1 pre-existing collection error in `test_scaling_replay_cache_paths.py`. Do not refresh
hashes or skip tests to change that count; report what you observe and the differential against your
own pre-change run.

Also keep green: `megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py` and
`megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py` (15 tests), and
`tests/unit_tests/profiler/test_target_overlap_simulation.py`.

A scratch harness that drives eight trace shapes through the real scheduler is at
`/data/ycfeng/tmp/b3m2-span-1124/roundtrip/probe_roundtrip.py`; it takes an output directory
argument. Use or distrust it as you see fit.

Add persistent tests where they are a repeatable regression check for one of the four items;
`tests/unit_tests/profiler/test_target_overlap_simulation.py` is the established place. Keep the test
machinery proportional.

## Acceptance

1. A PP1 no-pipelining trace carrying a self-launched overlay record produces your explicit refusal
   naming the strategy, and the pre-existing PP1 traces without such records still replay unchanged.
2. A later rank with one correctly-waited bucket and one bucket whose wait UID exists nowhere is
   refused, with the rank, bucket identity and unresolved UID in the message. A hook-only unlabelled
   metadata trace is refused as well.
3. A completed native record and a valid scaling record are accepted; a record with `status failed`,
   one with an unknown `timing_domain`, and one whose `metadata_only` flag contradicts its domain are
   each refused at ingestion.
4. With one embedding `all_reduce` child under the finalize command, an interior launch at a genuine
   positive offset is accepted and lands at that offset rather than at the simulated start, with both
   an explicit and an absent base duration.
5. Complete rank timelines for hook-triggered metadata and for a clean non-overlap trace are
   unchanged by this work — compare before and after on the same inputs and report the step times and
   a digest of each timeline.
6. The suites above are at their baselines, with your new cases added to the passing count.
7. `git status --short` shows no change under `megatron/` and no modified `*.json`.

## Report

For each of the four items: what you changed and why, the control that fails without it with its
exact command and output, and PASS/FAIL. State plainly which numbers changed and which did not. List
anything you judged out of scope or could not settle, with evidence. If an item turns out to be wrong
— the review could be mistaken — say so with the code that shows it, and leave that item alone.
