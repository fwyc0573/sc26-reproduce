# Task: the simulator predicts context-parallel exchanges on the formal route (ticket 02, simulator half)

## Goal

A dense Transformer Engine case at two context-parallel ranks (`dense_te_cp2`: tensor parallel 1,
pipeline parallel 2, context parallel 2, data parallel 1, world four, `p2p` communication type) is now
captured with one child record per context-parallel send and receive. Today the simulator ignores
those records: the reviewer ran the formal analytical subprocess with and without 1,536 valid endpoint
rows and both finished at 51.07 ms with zero context-parallel transfers. Make the simulator consume the
records, price each directed transfer once, schedule each attention invocation's exchanges as explicit
dependencies inside its parent command, and predict the dense gradient reduction as the two-rank
reduction it really is. This ticket makes a **structural** claim only; numerical accuracy belongs to
ticket 03.

Read first, in this order:

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/02-cp2-exchanges-captured-and-predicted.md`
  — the ticket; its simulator criteria are the standard.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-e0cb61d3-df8a-495f-a390-7073bfe67f83/review.md`
  — section 5, "Part B — implementation brief, in dependency order", the timing invariant and the
  decisive test. It names the code locations (they were read at the base commit; this worktree has also
  merged later simulator work, so re-locate them instead of trusting line numbers).
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/design_context_parallel.md` — the
  record contract and the ring structure.
- `tests/integration/megatron_fidelity/context_exchanges.py` — the capture-side matcher; the expected
  round inventory per communication type lives there in one table. Reuse it; do not restate the ring
  in a second place.

Lead decisions (do not reopen):

1. **Follow the reviewer's six edits in order.** (1) carry the real topology and resolved strategy
   through the formal route; (2) normalise context-parallel records once, before either reader prices
   them; (3) match, then price, one directed transfer; (4) schedule one attention invocation as a
   dependency graph inside its parent; (5) validate gradient-bucket membership before any fallback or
   single-GPU filtering, and keep captured pipeline payload shapes as observed; (6) make completion and
   accounting inspectable in the exported report. If (4) proves larger than one coherent change, land
   and verify (1), (2), (3), (5) first and return `partial` with what (4) and (6) still need.
2. **Operation names** `send_cp` and `recv_cp` (kind point-to-point, dimension and group `cp`, peer
   policy "as recorded"), entered through the existing operation tables. No separate forward and
   backward names, no call-site conditionals, and context-parallel traffic stays out of the
   pipeline-only fusion. `cp_reducescatter` is produced by nothing: remove it from the engine and from
   the fixtures that only keep it alive; a placement test that used it keeps running with a live
   context-parallel operation.
3. **No guessing of peers.** A context-parallel record uses its recorded global source and
   destination. First-other-rank, pipeline-neighbour and group-wide collective matching must refuse a
   context-parallel record instead of resolving it, even where the guess would be right at two ranks.
   Payload disagreement between the two ends is an error, not a `max`.
4. **Timing invariant.** The measured native `forward_step` / `backward_step` interval already
   contains the exchanges and the waits. It is a reference envelope: do not schedule it as an extra
   compute node, do not derive compute by subtracting transfers, and do not turn gaps between host
   launches into compute. `duration=0.0` on a launch record is neither a free link nor a measured
   transfer. The non-attention remainder and the local partial/correction work are scheduled once, from
   explicit compute budgets: synthetic in this ticket's tests, qualified inputs later. Predicted parent
   finish comes from the join. Report observed-inclusive and predicted elapsed separately; waits and
   parent envelopes never enter `compute_ms`.
5. **One strategy entry.** The `p2p` exchange is one registered strategy that emits common node types
   (local partial attention, non-blocking post, matched transfer, wait/first use, correction, join). A
   second communication type must later cost one registration, not new branches in the scheduler.
   Attention overlap is local to this strategy and independent of the gradient-overlap flag. Existing
   behaviour for tensor and expert children (gaps between children become compute; compute and
   communication serialise when overlap is off) stays exactly as it is for existing cases.
6. **Gradient membership.** For an actual dense gradient bucket in this case the recorded ordered
   group must equal the rank's data-parallel-with-context-parallel group on all participants, and is
   predicted as a two-rank reduction. Missing, singleton or wrong-stage membership fails with rank and
   bucket identity before either the data-parallel fallback or the single-GPU filter can absorb it.
   Unrelated scalar reductions are not subject to this rule.
7. **Do not relax** the existing ten-sample admission of the formal comparison, and do not present the
   one structural sample as numerical acceptance.

### Acceptance

1. **Visibility.** At tensor parallel 1 and expert parallel 1, a non-empty context-parallel child
   record is visible in both forward and backward; the per-command dimension table carries context
   parallelism as a table entry.
2. **Decisive test, through the formal entry point** (`analyze_target_dense_q6.py` →
   the real `simulate_trace_step.py` analytical subprocess, as the reviewer describes): two otherwise
   identical four-rank samples; in the second, 1.00 ms is added only to forward, microbatch 0,
   invocation 0, round 0, edge `0→1`, identified by transfer identity, with zero slack at the first
   consumer of the remote block. That consumer starts 1.00 ms later within scheduler precision;
   independent local partial work keeps its start **and** finish. Do not perturb a shared send/receive
   curve.
3. **Full frozen-shape fixture**: 768 unique charged transfers, 1,536 endpoint views,
   1,610,612,736 sent bytes, two-rank dense reductions on every rank, pipeline payload
   `[128,1,4096]` BF16 = 1 MiB unchanged from native input through prepared input to exported
   prediction bytes, four completed ranks, no unmatched transfer and no pending join.
4. **Negative cases fail before export**, each naming rank and the offending transfer or bucket: wrong
   peer, crossed invocation or round, terminal gradient exchange missing on both ends, absent
   membership, wrong membership. Include one four-rank ring case in which "first other rank" would be
   the wrong peer.
5. **Existing cases unchanged.** Record a before-state first. For the six existing cases, per-rank
   operations, extents, memberships, predicted durations and step completion from the formal route are
   equal before and after; the existing overlap and padded-bucket tests pass
   (`tests/unit_tests/profiler/test_target_overlap_simulation.py`,
   `megatron-sim-engine/tests/unit/`). State exactly which real inputs each comparison used; where a
   case has no local input, say so instead of substituting a fixture silently.
6. **Suites.** `megatron-sim-engine/tests` and `tests/unit_tests/profiler` show no new failure against
   the baseline you record before editing (the profiler suite is known red: 21 failed, 1 error, from 20
   stale residual-policy hash checks, one order-sensitive process-group shutdown test and one collection
   error; do not refresh hashes or skip tests).
7. **Exported report** carries, per directed transfer: its identity, both endpoint views, predecessor
   identities, ready and finish times, timing provenance, the parent's reference interval and a
   no-pending-work status. Existing report fields keep their names and meaning.

## Approach

- Smallest correct representation; reuse the existing operation tables, backend mapping and group
  resolution (the backend already recognises `send_`/`recv_` on a context-parallel group). No second
  recording or matching route beside the existing ones, no compatibility path for record shapes nothing
  produces, no fallback that prices a guess.
- Each change in `simu_engine.py` must earn its place: in the report, state for each the fidelity or
  capability it adds and why no existing mechanism covered it.
- Names follow the domain. Do not introduce names containing `helper`, `manager`, `data`, `process`,
  `enhanced`, `smart`, `robust`, `advanced` or `bounded`, or names that describe the change.
- The capture and its record contract are frozen for this assignment. If the simulator needs a field
  the contract lacks, stop on that item and report it with evidence.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`. It contains the accepted capture half and has merged the
  replay-consumption work from `trace-fidelity-replay-fidelity` (240 changed lines in
  `simu_engine.py`). HEAD is `1b7faa0` plus one commit that adds this brief; the tree is clean.
- Writable: `megatron-sim-engine/`, `tests/`, and new evidence files of this case under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Do not edit `megatron/profiler/`
  (the capture), `requirements.md`, `plan.md`, `progress.md`, tickets, design or summary files, existing
  receipts, or `frozen_cases/*.json`.
- Read-only: every other worktree (GPU jobs are bound to source bytes in
  `.worktrees/trace-fidelity-context-parallel`, `.worktrees/trace-fidelity-cp2-exchanges` and
  `.worktrees/trace-fidelity-target-reductions`), the pinned target
  `/data/ycfeng/tmp/megatron-target-685fb8b`, installed packages.
- No Git command that changes state; no GPU, RJob, platform or cloud-volume operation; no package
  installation.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13,
  Torch 2.11.0+cu130, Transformer Engine 2.20.2) with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/` (`/tmp` is memory-backed). The reviewer's paired-run probe is
  at `/data/ycfeng/tmp/codex-review/e0cb61d3-df8a-495f-a390-7073bfe67f83/tmp/spec-axis-verification/`
  (readable; a starting point for the decisive test, not a deliverable).
- A native four-H800 capture of this case is being run separately. Its real rank files are not needed
  for this assignment; build fixtures in the published record shape.

## Expected return

- Report language: English.
- Changed paths and behaviour, grouped by the six edits; for each `simu_engine.py` change, its gain.
- Each acceptance item with the exact command, expected result, actual result and PASS / FAIL /
  NOT RUN; executed versus inferred kept apart.
- What the structural result does **not** establish (compute budgets assumed, native timing not
  compared).
- Material unresolved decisions with evidence and a recommendation.
