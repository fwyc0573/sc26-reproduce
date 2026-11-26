# Task: find out whether issue placement is decisive for the predicted context-parallel step, using only data already held

## Goal

Two attempts to price context-parallel attention from host-side elapsed time were refused. An
independent review then showed that the lead's fallback — price the device and carry the host
component as a separate labelled annotation — cannot work, because the simulator's scheduling result
depends on *where inside a parent* a rank issued its work, and a parent total does not identify that.

Before any further instrumentation is designed or any GPU time is spent, answer this question from
the data already on disk:

**Across the placements and peer-release policies that the existing evidence leaves open, how much
does the predicted per-rank completion and two-rank step maximum actually move?**

If the spread is small, the ambiguity does not matter and the budget can be priced from device
service with a declared placement. If the spread is large, there is no defensible point price for the
step, and the honest deliverable is a bound — which is a legitimate result, not a failure. Either
answer is valuable; a confident number that hides the spread is not.

The deliverable is therefore a reusable study plus a report of what it found. It is not a change to
the budget, the admission rule or the formal protocol, and it must not relax any of them.

## The finding this rests on

The reviewer ran the production context-attention graph twice with identical device roles and the
same 6 ms of rank-local work, placed once before the first exchange post and once after attention.

| scenario | rank 0 completion | two-rank maximum |
| --- | --- | --- |
| both ranks ready | 16 ms either way | — |
| peer arrives at 12 ms | **19 ms vs 25 ms** | **22 ms vs 25 ms** |

Both placements reproduce the same parent aggregate exactly. So this is a counterexample to
identifying placement from a parent total — not a forecast of H800 error. Reproduce it first, as a
correctness check on your harness, before generalizing.

The relevant mechanics, which you should read rather than take from this brief: the role medians are
supplied on an active-device clock that explicitly removes launch gaps; the graph starts a node when
its predecessors finish and predicts each matched transfer from its posts; and the engine sets the
inclusive parent duration to zero and releases successors at the graph join, so no later stage
restores omitted issue time. The formal rule already refuses the historical
`qualified-cp-role-medians-v5` artifact for exactly this reason, and that guard must keep refusing.

## What to build

A study that, for case `dense_te_cp2`:

1. Derives a **device-service price per role** from that role's owned kernel and local
   memory-operation intervals in the diagnostic exports already on disk. Keep the across-stream union
   distinct from summed activity and report both. Count each transfer once. Exclude replay copies,
   validation work and observer work.
2. Enumerates the **candidate rank-local issue placements** that the existing evidence does not rule
   out. Placement must be represented at the boundaries that change exposure — exchange post, local
   work ready, dependent submission, and join — and must include the non-attention work that falls
   before, between and after the attention invocations. Device work starts only when submission,
   stream availability and data readiness all allow it; a wait enqueued on a stream does not
   necessarily block the issuing host.
3. Enumerates the **peer-release policies** worth propagating, at minimum an early release and a
   delayed release, since the counterexample above only bites when the peer is late.
4. Propagates each combination through the **actual** graph and engine, not a reimplementation of
   them, and reports for each: the exchange post time, local readiness, first use, exposed wait, join,
   per-rank parent completion, and the two-rank maximum.
5. Reports the **spread** across combinations for each of those quantities, and states plainly
   whether it is material against the project's declared targets — the 5% device-compute comparison
   and the 10% native step comparison — keeping those two separate from the declared 2%
   release-policy and instrument sensitivity check.

Then constrain the enumeration: use the **marker-free replay parent and phase aggregates** from the
pilot receipts as independent checks, and discard any candidate placement that contradicts them.
Report how many candidates survive. Use the protocol's existing replay split — pooling ordinals
against held-out ordinals — rather than inventing a new one, and say which you used for what.

Judge for yourself how to structure this. The constraints that are not yours to change: do not add
host span to a device-service price, do not place a residual at parent entry, do not divide a parent
by device shares, do not read native acceptance results for calibration (they stay blind until a
freeze), and do not modify the budget, the admission rule, the formal protocol or the v5 guard.

## Evidence on disk

- Diagnostic exports with role-owned device intervals: `/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{0,3}/`
  (`diagnostic.sqlite` and `samples/business.json`). **Read-only input**; do not re-export or write there.
- Observer v2 pilot, 58 receipts plus plan and verdict: `/data/ycfeng/tmp/cp2-obs-pilot-20261126b/`.
  **Read-only input.** The marker-free aggregates are in the receipts; the pilot's own verdict is
  `refused` and is not a source of prices.
- The corrected account of both, including which numbers in the first version were wrong:
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_cp_attention_elapsed_v2_pilot.md`,
  and the review's four findings as the second entry of `review.md` in the same directory.
- The budget, graph, engine and protocol modules are in the checkout; find them rather than trusting
  a path from this brief.

`context_budget.py --report-only` reads a diagnostic export without touching acceptance data; the
reviewer used it successfully on both of the original exports from the sibling checkout
`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`. Several of these modules bind
their frozen inputs **by absolute path**, so a probe run from the wrong checkout refuses with a
foreign-source message. That is the gate working; work out which checkout each input was frozen
against instead of bypassing it, and report any case where the only way forward would be to bypass
one.

## Scope and authority

- Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch
  `trace-fidelity-cp2-consolidation` at commit `b03b92f`. Write scope is
  `tests/integration/megatron_fidelity/` and `tests/unit_tests/profiler/`, plus **exactly one** new
  file in the task directory for your report:
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_cp2_placement_propagation.md`.
  Write nothing else in the task directory; another executor is writing receipt files there.
- The lead holds an uncommitted one-line edit in `tests/integration/megatron_fidelity/target_timing_cases.py`
  (the `dense_te_cp1` marker). Leave that file alone.
- Make no Git mutation. The lead commits.
- Do not touch `.worktrees/trace-fidelity-cp2-simulator` or `.worktrees/trace-fidelity-cp2-budgets`
  working trees; read from them if a frozen path requires it, but write nothing there.
- No GPU work, no job submission, no cloud-volume access, no package installs, no deletions, no
  moves, no network writes.
- Temporary files under `/data/ycfeng/tmp`; `/tmp` on this host is memory-backed.

## Verification

- Reproduce the reviewer's counterexample through the real graph and report your numbers against the
  table above. If they differ, that is a finding about the graph or about the scenario's inputs and
  you should report it rather than tuning until they match.
- Cover the study's own logic with unit tests in `tests/unit_tests/profiler/`, following the
  construction of the existing tests there. At minimum: a placement that must be discarded by a
  marker-free aggregate is discarded, and a combination whose inputs are incomplete refuses rather
  than defaulting.
- Run the existing unit tests that cover the graph, the engine's context-attention scheduling and the
  budget modules, and report the exact command and counts. pytest needs isolation flags and a working
  directory that is **not** the checkout root, because `python -m` puts the current directory ahead of
  `PYTHONPATH` and shadows the pinned Megatron target at `/data/ycfeng/tmp/megatron-target-685fb8b`:

```bash
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=<scratch> XDG_CACHE_HOME=$TMPDIR/cache MPLCONFIGDIR=$TMPDIR/mpl
cd "$TMPDIR"
PYTHONPATH=<paths the modules need> \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -c /dev/null --rootdir=<worktree> \
  --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q <absolute test paths>
```

  The interpreter is Python 3.12.13 and there is no GPU on this host.

- Confirm the v5 formal guard still refuses a correctly hashed artifact that claims transferability.

## Acceptance

- The counterexample reproduces through the real graph, or the discrepancy is reported.
- Every candidate combination is propagated and reported with the six boundary quantities and the
  two-rank maximum, and the spread is stated against the 5% and 10% targets.
- The number of candidates surviving the marker-free constraints is reported.
- A clear answer to the question in the goal: is placement decisive here, and if so what bound should
  be published instead of a point price.
- Nothing in the budget, admission rule, formal protocol or v5 guard was weakened, and no native
  acceptance data was read for calibration.
- Unit tests pass, with the new cases explained.

## Report

Write the findings into the single report file named above, and summarize in your reply: status,
exact commands, expected versus actual, PASS/FAIL per acceptance item, the spread numbers, your
answer to the goal's question, and anything that contradicts this brief — in particular if the
existing evidence turns out not to constrain placement at all, or to constrain it fully.
