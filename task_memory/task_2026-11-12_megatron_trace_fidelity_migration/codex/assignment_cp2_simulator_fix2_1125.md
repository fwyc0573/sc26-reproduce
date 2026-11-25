# Task: close the second review of the context-parallel simulator half (ticket 02)

## Goal

Commit `10f1431` made the formal `dense_te_cp2` export reconcile the completed schedule against the
source trace. On the unmodified native four-H800 sample this works: 768 directed transfers priced
once, 1,610,612,736 bytes, 1,620 of 1,620 source children accounted for, step 411.97 ms with
placeholder attention costs. The second independent review (`4c3ac0ba`) confirmed that and returned
`changes_required`, because the same formal entry point still **certifies inputs it should refuse**:
source records with a false group membership remove real transfers (the native step drops from
411.97 to 398.93 ms and still reports 1,620/1,620), contradictory participant records are priced
with one side's bytes, and three of the reconciliation comparisons do not compare independent
values. Close those findings without changing what the valid native sample and the valid fixture
predict.

Read first (paths relative to the working root):

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-4c3ac0ba-a5fc-4281-a885-f4969e63b0f2/review.md`
  — sections 2, 3 and 5. Each finding carries its own "Correction and check"; those checks are the
  acceptance conditions of this task.
- The reviewer's reproductions, readable at
  `/data/ycfeng/tmp/codex-review/4c3ac0ba-a5fc-4281-a885-f4969e63b0f2/tmp/`
  (`mutations.py`, `scalar.py`, `pp_one.py`, `lyingtp.py`, `completed.py`, `owner.py`, `alias.py`,
  `prepared.py`, `grammar.py`, `modelprobe.py`, their logs and result files, and `env`). Use them as
  counterexamples. Do not edit them; copy what you need into your own scratch.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex/assignment_cp2_simulator_fix_1125.md`
  and `…/codex-implement-fe4a9e45-c1d8-4845-8ff9-b65cb276ff96/implementation.md` — the previous
  correction, its eight lead decisions (still in force) and what it verified.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-25_dense_te_cp2_simulator_structure.md`
  and `cp2_simulator_source_consumption_20261125.json` — the accepted state and its commands.

## Approach

Lead decisions for this round (do not reopen):

1. **Membership comes from the resolved topology, not from the row (F008).** For the bound
   context-parallel replay, the shared classifier receives the memberships the engine resolves for
   the registered case on that rank (tensor, expert, embedding, model, data and context groups). A
   row whose declared members differ from the resolved group is rejected, naming rank, parent and
   child ordinal. Whether a child needs no transport is decided from the resolved membership, the
   parent, the primitive and, for a broadcast, its root — never from the declaration alone. The
   admissible combinations of parent, group and primitive for the frozen capture are one table in
   the shared classifier, not conditions spread over callers. `ep` is the embedding group; `exp` is
   expert.
2. **A dense bucket is identified by its producer, not by its size (F003).** A data-parallel
   reduction under the frozen finalize parent is a dense bucket whatever its element count; the
   one-element exemption is removed. The model-group scalar under `optimizer_step` needs no
   exemption.
3. **Physical peers agree before anything is priced (F009).** In the bound replay, each physical
   all-reduce must agree across its participants on ordered members, element count, dtype and
   reduction operator, and each matched pipeline send/receive on extent and dtype; the byte count is
   derived from the agreed operand. Scope this to the bound context-parallel replay: legacy and
   variable-size operations of the other registered cases keep their current behaviour.
4. **Reconciliation compares independent values (F001, F010).** The expected side is an immutable
   signature taken at intake, including nested operand values; the emitted view and the request
   actually priced are compared against it. A local call is checked against the logical owner
   (rank, parent, microbatch, UID) of the operation that carries it, not only against the identity
   it carries.
5. **The prepared trace is bound to the raw capture for pipeline operands too (F011, F012).** The
   raw-to-prepared comparison covers the fields of every command, allowing only the documented
   batch-ID rebase. The duplicate-parent rejection names the rank and the duplicated batch.
6. **The dependency clock keeps full precision past the parent marker (F006).** The first pipeline
   operation after an expanded attention parent must not start before that parent's join or before
   its peer is ready. Rounding of cases without expanded attention stays as it is.
7. **Model-placeholder mode (review "Limits").** The engine's direct model-placeholder mode
   currently completes the native input with zero context-parallel views and without
   reconciliation. Reject a context-parallel group larger than one there with the same kind of
   diagnostic the profile mode already gives; do not build support for it.

Boundaries of the correction:

- Fix the defects the review demonstrated, in the order of its section 5 ("Fix order"). Do not add
  further input defenses, new mechanisms, a second parser migration or another attention strategy.
  If a check would need a state the capture cannot produce and the review did not demonstrate,
  leave it out and say so.
- Where the frozen-case projection (layers, dtype, key/value bytes, memberships) is needed by both
  the worker-side check and the formal analysis, use one small case-to-specification function
  instead of the two copies the review points at. Do this only as far as decision 1 requires.
- No change to the capture (`megatron/profiler/…`), to the frozen cases, to stored hashes or to
  earlier evidence files. No recapture and no GPU or cloud use.
- Ticket 03 will add measured, role-specific compute budgets to the same files next. Do not
  implement that here; simply avoid choices that would force a phase-wide scalar triple to stay.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`. HEAD is the lead's record commit on top of `ab14527`; the code is
  identical to `10f1431`. The tree is clean apart from this brief's commit.
- Task records: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/requirements.md`,
  `plan.md`, `tickets/02-cp2-exchanges-captured-and-predicted.md`, `design_context_parallel.md`.
- Writable: `megatron-sim-engine/`, `tests/`, and **one new** evidence file
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_simulator_review2_closure_20261125.json`.
  Leave every other task record, Git state and commits to the lead.
- Native sample: `/data/ycfeng/tmp/cp2-gpu-20261125/samples` (read-only). Lead replay driver:
  `/data/ycfeng/tmp/cp2-sim-accept-1125/native_replay.py` (arguments: worktree, samples directory,
  fresh output directory) and `/data/ycfeng/tmp/cp2-sim-accept-1125/env`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (3.12.13),
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1
  SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONPATH=<root>/megatron-sim-engine:<root>`. Temporary files
  on disk under your private scratch, not `/tmp`.

## Acceptance

1. **Every accepted counterexample of the review is now refused before `simulation.json`**, on both
   the native sample and the fixture, each naming rank, parent and ordinal (or rank, parent and
   batch for F012): the false singleton and wrong-pair embedding and optimizer memberships, the
   CP2×TP2 `[0]` declaration, the rank-0 broadcast naming source rank 1, the `get_batch` broadcast
   under `optimizer_step` (F008); the two stripped-label one-element buckets (F003); the halved
   rank-0 embedding extent, the SUM/MAX disagreement and the one-sided pipeline extent (F009); the
   mutated completed send view (F001); the moved local call (F010); the prepared-only pipeline
   extent (F011); the model-placeholder run (decision 7).
2. **Positive controls still pass:** the labelled one-element bucket, the real model-group scalar,
   the pipeline extent changed consistently on both ends in source and prepared files, the unchanged
   attachment and split-parent cases, and every rejection the review lists as already working.
3. **Unchanged valid results:** native sample 411.97 ms, 768 once-only charges (256 forward, 512
   backward), 1,536 endpoint views, 1,610,612,736 bytes, 1,620/1,620 children with 4 dense bucket
   views, 8 other collective views and 72 local calls; fixture 96.97 / 97.97 ms. If decision 6
   changes any exported value, report the old and new value and the cause.
4. **Sub-tick handoff:** the existing `correction_ms=0.004` test is extended past the parent marker
   to its first pipeline consumer and peer; no transfer starts before either dependency is ready.
5. **No regression elsewhere:** the six synthetic cases and the ten real dense samples give
   identical per-rank operations, times and predictor requests before and after; both suites
   (`megatron-sim-engine/tests`, `tests/unit_tests/profiler`) keep exactly the recorded failure and
   error identifiers (engine 9 failed / 3 errors, profiler 21 failed / 1 error); focused files
   `test_context_attention_simulation.py` and `test_context_exchanges.py` pass, with the Gloo tests
   actually executed.

## Expected return

- Report language: English.
- Per finding: what changed, where, and the observed result of its check (expected versus actual).
  Exact commands that the lead can rerun, with the environment they need.
- The new evidence file with input and output hashes, per-counterexample diagnostics and the
  comparison results.
- Anything you chose not to do, with the reason, and any remaining limitation or decision for the
  lead. Do not commit.
