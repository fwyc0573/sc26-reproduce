# Assignment: repair the capture seam's caller contract and the readiness evidence gates

## Goal

Six defects found by an independent review of today's three commits, all in code written this week.
Together they say: the new reduction span assumes the registered overlap contract for *every* caller, and
the readiness gates certify less than they claim. Fix both, with controls that fail without the fix.

The review report is
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-55449a92-6cc1-462f-9287-e09cbacc3413/review.md`.
Read findings F001, F009, F010, F011, F012, F014 and section 5 item 5 before starting. Its `CAP`, `SIM`,
`I/` and `TARGET/` prefixes are expanded in its section 1. The findings below restate what to change; the
report carries the reproductions.

A 4-GPU native timing window is waiting on this work, so the sources are *not* frozen right now — you
may edit them. They will be re-frozen afterwards.

## Background

`megatron/profiler/core020_capture.py` has a `reduction_phase` context manager
(`CoarseCapture.reduction_phase`) installed unconditionally for every captured train step from the
`step()` wrapper. It patches `config.grad_sync_func` and `config.finalize_model_grads_func` and shares one
`dp_allreduce`/`finalize` command between them, so that on pipeline stages after the first — where the
schedule launches every gradient bucket in the pipeline bubble rather than from a backward hook — the
bucket records have a resolvable trigger command. That part works and must keep working: the registered
`dense_overlap` case (world 4, tp 1, pp 2, ep 1) and `expert_replicas_overlap` (world 8, tp 1, pp 2, ep 2)
depend on it, and `tests/unit_tests/profiler/test_target_overlap_simulation.py` covers the simulator side.

## What to change

**1 (F009, high). The span must not require a DDP-wrapped model.** `reduction_phase` reads
`model[0].ddp_config.overlap_grad_reduce` unconditionally. The pre-existing non-overlap schedule gate
`tests/integration/megatron_fidelity/probe_target_pipeline_schedule.py` supplies a plain
`torch.nn.Module` with a `TransformerConfig` and no `ddp_config`, and now raises
`AttributeError: 'Model' object has no attribute 'ddp_config'` before the first forward at both 4 and 8
ranks. Decision: a caller with no DDP configuration is not overlapping gradient reductions, so the span's
label is the non-overlap one. Keep the overlap determination in one place rather than spreading
`getattr` calls; the next caller should not have to re-derive it.

**2 (F010, high). Virtual pipeline parallelism must be refused, not silently corrupted.** With aligned
gradient reduction and more than one model chunk, the pinned target leaves `config.grad_sync_func` as a
*list* of per-chunk callbacks (`TARGET/megatron/training/training.py:4845`), and the interleaved schedule
indexes it per chunk. The span replaces that list with a single function whose body then calls the
original list, which reproduces `TypeError: 'list' object is not callable`. Decision: **refuse**
explicitly — no registered case uses virtual pipeline parallelism, and supporting it would require
defining how a span attributes launches separated by intervening chunk work, which nothing needs yet. Fail
at the seam with a message that names the unsupported configuration and the number of chunks, so a future
caller gets a diagnosis instead of a type error. Do not add machinery for the multi-chunk case itself.

**3 (F011, medium). One span per reduction attempt, and a raised finalize must not publish a timed
reduction.** The `entered` latch is set once for a whole `train_step` and the stack is closed without
forwarding the active exception, so: two reduction attempts inside one step share one command and leave the
latch set (a control observed active commands `dp_allreduce, dp_allreduce, None, None`), and a finalizer
that raises still appends a completed timed reduction to the sample. Ordinary consecutive successful steps
are already clean — keep them byte-identical. Decision: the span's lifetime is one reduction attempt;
when the attempt ends it must be able to begin again, and an attempt that raised must not contribute an
accepted record. Note the related pre-existing behaviour the review mentions: a launch with no subsequent
finalize keeps the range open over trailing work, and a `None` finalizer is made callable-looking and
fails if invoked. Fix the `None` finalizer handling if it is cheap and local; report rather than redesign
if it is not.

**4 (F012, medium). The readiness manifest must contain the code its probes execute.**
`tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py::source_paths` follows
only Python files beside the integration scripts, so `megatron-sim-engine/src/core/simu_engine.py` — which
`probe_target_gradient_buckets.py` imports and whose parsing and expansion it executes — is absent from
both families' manifests (Dense 1,669 paths, Qwen 1,680). The parent also does not carry forward the child
probes' own source maps, which include the process-group adapter and a compiled dataset helper. Record
what the probes actually execute, so drift in those dependencies is reportable.

**5 (F014, medium). The capture fixture gate must check combinations, not three independent sets.** That
same file's gate tests `{timing_mode}`, `{record_overlap_events}` and `{stage}` separately. Deleting the
single row `(record_overlap_events=True, timing_mode="off", stage=1)` — the exact configuration the
capture fix was written for — leaves all three sets unchanged, and a 15-row readiness was accepted by both
the native and the fake planner for both families. Require the full set of 16 combinations, and reject
duplicates that pad the count. The real probe does emit all 16; this is about what the gate proves.

**6 (section 5 item 5, medium). A readiness receipt must prove it observed the pinned target.** The
consumption-time gate was deliberately narrowed (a recorded user decision) to verify only the immutable
target checkout's digests plus the case configuration, rather than demanding every frozen digest match.
The narrowing is correct and stays. The hole is that a receipt whose `source_sha256` contains *zero*
entries under the target checkout passes `all(...)` vacuously, so an alternate checkout cannot be
distinguished; both planners accepted a synthetic control of that shape. See
`tests/integration/megatron_fidelity/target_dense_timing_matrix.py::target_source_drift` and its callers.
Require non-empty pinned-target coverage for real receipts. Be careful: an earlier attempt at this broke
twelve synthetic Qwen unit fixtures that fabricate no target paths at all, and was reverted. Decide
whether those fixtures should carry real target entries or whether the requirement belongs only where a
receipt claims target coverage — the invariant I need is that a receipt produced against a different
checkout cannot pass, and that the twelve fixtures keep testing what they were written to test.

**7 (F001, low here — labelling only, no schema change).** The pinned target issues each bucket
`all_reduce` inside a coalescing manager and waits on the *manager*, and the installed Torch returns
`_IllegalWork` for the individual operation, so no per-bucket future exists. The capture consequently
falls back to the host time at which the `finish_grad_sync` call returned. That is a host observation, not
a device completion, but `tests/integration/megatron_fidelity/analyze_target_dense_q6.py` builds the
native interval from it and describes it as an actual callback duration. Correct the description and any
field name or comment that claims a device completion, wherever that value is named. **Do not change the
published record schema and do not change any computed number** — released operands and receipts depend on
both. This is an honesty fix in wording so the archived data is not over-claimed; the physical mapping
from coalesced CUDA activity to member buckets is deliberately out of scope.

## Scope

Working directory `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch
`trace-fidelity-target-reductions`, HEAD `932a6dd`.

Writable: `megatron/profiler/`, `tests/`, and
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for your report.

Do not touch: `megatron-sim-engine/src/core/simu_engine.py` — the review's other eight findings are about
that file's replay fidelity and are a separate assignment; changing it here would collide. Do not edit any
`*.json` receipt under the task directory, and do not edit `requirements.md`. Do not run Git commands that
change state; I commit. The pinned target at `/data/ycfeng/tmp/megatron-target-685fb8b` is read-only
evidence — read it, never write it.

## Verification

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`,
`PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, and `TMPDIR` under `/data/ycfeng/tmp` because the
host `/tmp` is memory-backed. The simulator needs `SIMULATOR_HARDWARE_TYPE=H800_SXM`.

Known-red baseline, not yours to fix: `pytest tests/unit_tests/profiler -q -p no:randomly
--continue-on-collection-errors` gives `23 failed, 776 passed, 1 error` — 20 stale residual-policy cases
in `test_target_dense_residuals.py`, 2 gloo tests, 1 order-sensitive process-group test that passes in
isolation, 1 pre-existing collection error in `test_scaling_replay_cache_paths.py`. Do not refresh hashes
or skip tests to change that count; report it.

Add persistent tests only where they are a repeatable regression check for one of the six items. Keep the
test machinery proportional — the existing probes and unit tests are the right places.

## Acceptance

1. `probe_target_pipeline_schedule.py` passes against the pinned target at both 4 and 8 ranks.
2. A control with two model chunks and a list `grad_sync_func` produces your explicit refusal naming the
   unsupported configuration, not `TypeError`.
3. A control that runs two reduction attempts in one step, and one whose finalizer raises, leave no
   completed reduction in an accepted sample; two ordinary consecutive successful steps are unchanged.
4. `simu_engine.py` appears in the readiness manifest for both overlap families.
5. Deleting the `(True, "off", 1)` row from a 16-row capture fixture makes the readiness gate refuse, and
   a padded 16-count fixture with a duplicate row also refuses.
6. A receipt with no pinned-target entries is refused, and the twelve synthetic Qwen fixtures still pass.
7. `probe_target_capture.py` still prints `TARGET_CAPTURE_CPU_PASS 16` and
   `probe_target_gradient_buckets.py` still prints `TARGET_GRADIENT_BUCKETS_PASS 16`.
8. The profiler suite is at the baseline above, with your new cases added to the passing count.
9. `git status --short` shows no modified `*.json` and no change under `megatron-sim-engine/`.

## Report

For each of the seven items: what you changed and why, the control that fails without it with its exact
command and output, and PASS/FAIL. List anything you judged out of scope or could not settle, with
evidence. If an item turns out to be wrong — the review could be mistaken — say so with the code that
shows it, and leave that item alone.
