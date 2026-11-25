# Review: the simulator half of context-parallel support (ticket 02) before it is committed

## What I want from you

**A. A defect review of an uncommitted change set** that makes the simulator consume and predict
context-parallel point-to-point exchanges. You wrote the implementation brief it follows (Part B of
your review `e0cb61d3`), so judge it against your own six edits, timing invariant and decisive test,
and against the ticket's criteria.

**B. One piece of design advice for the next ticket** (numerical comparison): where the local compute
budgets of an attention invocation should come from. A concrete recommendation, not a survey.

Where I state a fact, verify it against the code instead of trusting me. Report language: English.

## Where things are

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `a096988` (the accepted capture half `192bf0c`, merged with the
  replay-consumption work of `trace-fidelity-replay-fidelity`, plus the brief). The change set is
  everything `git status` shows: seven modified files, one new engine module
  (`megatron-sim-engine/src/core/context_attention.py`), one new test file
  (`tests/unit_tests/profiler/test_context_attention_simulation.py`), one evidence file.
- Task records under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`:
  - `tickets/02-cp2-exchanges-captured-and-predicted.md` (criteria 3 to 7 are the simulator's)
  - `tickets/03-cp2-operands-qualified-and-compared.md`
  - `design_context_parallel.md` (record contract, ring table, timing rule)
  - `codex/assignment_cp2_simulator_1125.md` (the brief the implementer worked from; its seven lead
    decisions are settled and not up for redesign unless you find one is wrong on evidence)
  - `codex-implement-67a363a7-f049-4f5d-9654-c3662dadadc4/implementation.md` (the implementer's report)
  - `codex-review-e0cb61d3-df8a-495f-a390-7073bfe67f83/review.md` (your earlier review)
  - `cp2_simulator_structural_cpu_20261125.json` (the implementer's evidence file)
- Implementer scratch (readable): `/data/ycfeng/tmp/codex-implement/67a363a7-f049-4f5d-9654-c3662dadadc4/`.
- Pinned target, read-only: `/data/ycfeng/tmp/megatron-target-685fb8b` (Megatron-Core 0.20.0).
  Installed Transformer Engine 2.20.2 and Torch 2.11.0 under `/data/ycfeng/envs/megatron-core020-cu130/`.
- Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/`. No GPU. Do not submit jobs, touch the cloud volume, or change
  Git state. You may write scratch files and run CPU checks.
- A four-H800 native capture of `dense_te_cp2` is being submitted in parallel from another worktree. Its
  rank files do not exist yet; nothing here may depend on them.

My own checks so far: I read the engine and harness diffs in full and reran the implementer's focused
command (`75 passed`). I have not verified the dependency graph against Transformer Engine's control
flow, and I have not rerun the two full suites or the before/after comparisons. Those are the parts I
most need from you.

## Part A: questions, in priority order

1. **Is the dependency graph in `p2p_attention` what Transformer Engine 2.20.2 actually does?** For the
   causal BF16 `p2p` path at two ranks (and the general ring at four): which local work can start
   before which received block, where each wait sits, what the first consumer of each remote block is,
   the forward two-stream alternation, and in backward the draining of both handles before the gradient
   correction and the final gradient exchange. Name every edge that is missing, spurious or attached to
   the wrong node, with the source location that shows it. A graph that completes and passes the
   delayed-edge test can still be the wrong graph.
2. **Timing invariant.** Check on the exported report, not on the code alone: the native parent interval
   is only a reference; no parent duration, wait or host-launch gap ends up in `compute_ms`; each
   directed transfer is priced once and both endpoint views carry that one prediction; the predicted
   parent finish is the join. In particular look at what `parent.duration = 0.` and the appended
   `non_attention` / `partial_attention` / `correction` compute children do to every consumer of
   `comp_timeline` and `final_merge_timeline` (per-phase compute totals, command counts, pipeline
   dependencies, the replay-consumption checks merged from `trace-fidelity-replay-fidelity`).
3. **Silent loss.** `extract_sub_operations` now returns nothing for a forward or backward parent
   whenever the rank's context-parallel group has more than one member. The harness refuses a
   non-singleton tensor or expert child for such a parent, but the engine has other entry points. Can
   any reachable route lose a real tensor- or expert-parallel child, or a context-parallel child,
   without an error? Likewise the removed `cp` branches in group resolution and peer matching: does
   anything reachable now fall through to a guess?
4. **Where pairing lives.** The engine refuses a context-parallel parent unless the caller has attached
   a resolved `attention` object; matching of the two ends and the round inventory live in
   `tests/integration/megatron_fidelity/context_exchanges.py`, imported by `simulate_trace_step.py`. My
   brief asked for the ring inventory to exist in one place, which led here. Is this the right boundary
   for "the simulator engine supports context parallelism", or should pairing and binding move into the
   engine package (with the worker-side check importing it) so that an entry point other than this
   harness can simulate a context-parallel trace? Recommend one, with the cost of changing it now
   versus after the native capture returns.
5. **Rejections.** Do wrong peer, crossed invocation, crossed round, missing terminal exchange on both
   ends, payload disagreement, and absent / singleton / wrong-stage bucket membership each fail before
   any export, naming rank and transfer or bucket, on the formal route? Try at least one mutation the
   implementer's tests do not contain.
6. **Existing cases.** Only `dense` was compared on real inputs (ten samples); the other five were
   compared on synthetic inputs fed identically to both revisions. Is that comparison sound (does the
   synthetic input actually reach the code paths this change touched: the reordered data-size loop, the
   `p2p` fusion condition, the `getattr(..., 1)` default, the `pre_op` blocking condition), and is
   there local real input I should have pointed at instead? Rerun both full suites against the
   implementer's recorded failing sets: engine `187 passed, 9 failed, 3 errors`; profiler
   `21 failed, 848 passed, 1 error`.
7. **Anything that should not ship**: a default that hides a missing attribute, a name that describes
   the change instead of the thing, a second way to do something the engine already does, test
   machinery out of proportion.

For each finding: severity, the exact location, a reproduction or the evidence, and the expected
behaviour. Say clearly which findings must be fixed before commit and which can be recorded as
follow-ups.

## Part B: compute budgets for ticket 03

The strategy takes three numbers per pass: a non-attention remainder placed at parent entry, a cost per
local partial attention, and a cost per correction. In this ticket they are synthetic. Ticket 03 must
compare predicted against native step time within 10% (5% per compute phase) on a matched native
window, and the measured native parent interval may not be used to derive them (it contains the
exchanges and waits).

What we will have by then: the one-rank-per-stage control `dense_te_cp1` (native operands, strict
replay, native and replayed timing per rank), the `dense_te_cp2` structural capture, and the ability to
run fake-work replays of one rank on one H800.

Recommend how to obtain qualified budgets: which measurement, on which case, at what granularity (three
scalars per pass, per invocation, per block), and whether placing the whole remainder at parent entry
is acceptable for a numerical claim or the remainder must be distributed between invocations. State
what the simplest defensible choice is and what evidence would force the finer one.

## Expected return

- Verdict for Part A: `approve`, `approve_with_followups` or `changes_required`.
- Findings as above, then the Part B recommendation.
- Commands you ran, with results, kept apart from what you inferred.
