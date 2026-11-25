# Task: correct the simulator half of ticket 02 so that a completed export proves the source trace was consumed

## Goal

The first implementation of context-parallel support in the simulator (commit `3714c11`) predicts the
valid four-rank fixture correctly: 768 directed transfers priced once each, and a delayed ring edge
moves only its dependent attention work. The independent review `d5510b05` nevertheless returned
`changes_required`, because a **successful export does not yet prove the simulator consumed what the
trace contains**: the reviewer obtained completed reports after adding an unconsumed
context-parallel send, after adding a two-rank gradient reduction that then disappeared, and with a
real tensor-parallel child dropped. Correct that, and close the remaining review findings, without
changing what the valid fixture predicts.

Since the first implementation, the real four-H800 capture of `dense_te_cp2` has succeeded
(768 matched transfers, 1,610,612,736 bytes). Its eight rank files are now the primary acceptance
input, next to the fixture.

Read first:

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-d5510b05-5ca3-4ca4-84de-f2c602c18039/review.md`
  — findings F001 to F007, the table "What TE actually waits for", and section 5. The reviewer's
  reproductions are in `/data/ycfeng/tmp/codex-review/d5510b05-5ca3-4ca4-84de-f2c602c18039/tmp/`
  (readable; use them as counterexamples, not as deliverables).
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex/assignment_cp2_simulator_1125.md`
  — the original brief; its seven lead decisions and the timing invariant still hold.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/02-cp2-exchanges-captured-and-predicted.md`
  and `design_context_parallel.md`.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-25_dense_te_cp2_exchange_capture.md`
  — what the native sample contains.

Lead decisions (do not reopen):

1. **Consumption is reconciled, not assumed (F001, F003).** Classify every source child record before
   any command or topology filtering. Every context-parallel endpoint and every dense gradient
   reduction in the source is either consumed exactly once in the emitted schedule or rejected before
   export, naming rank, parent and the exchange or bucket (child ordinal where a bucket identity is
   missing). The completion check compares source multiplicities with emitted views; it must not be
   computed from the already-filtered subset. Selecting a case whose topology has no context
   parallelism for a trace that contains context-parallel records is a rejection, not a silent skip.
   Duplicate keys with conflicting values in one record are an error, not "last value wins", for the
   records this path validates.
2. **One home for the semantics (review section 5).** Move the typed child parsing, endpoint and
   bucket validation, the per-strategy round inventory and the construction of the validated
   attention object into the engine package, behind one supported entry point. The harness keeps
   sidecar digests, frozen-case selection, raw-file ordering and measured-window admission. The
   worker-side check (`context_exchanges.py`) calls the same validation and must stay importable
   without CUDA and without importing the scheduler. A strategy is **one** registration that carries
   both its ring geometry/inventory and its graph construction; today the ring stride lives in one
   file and the graph in another. The scheduler receives validated directed transfers; an attention
   object bound with an empty or partial transfer list must be impossible or rejected.
3. **Nothing is dropped by parent name (F002, F007).** Suppressing all children of a forward or
   backward parent because the rank's context-parallel group has more than one member is replaced by
   selection per typed child. Combinations no registered case covers are rejected explicitly, naming
   the child: a non-singleton tensor- or expert-parallel child under a context-parallel parent, and
   the engine's profile mode with a context-parallel group larger than one. Singleton tensor-group
   records (the native last stage records two per forward microbatch, and three broadcasts per
   `get_batch`) keep working. A missing required topology size raises as it did before; no default.
4. **Backward cost boundary (F005).** In the backward pass, `partial_ms` covers the local partial
   through the local query-gradient update, which Transformer Engine performs before it waits on the
   current exchange; `correction_ms` is the key/value-gradient correction after that wait only. State
   the boundary in the strategy's description and in the exported provenance. No additional cost
   input.
5. **Precision (F006).** Inside the attention graph, readiness, finish, endpoint views and the parent
   join keep full precision; rounding happens only where a value is presented. Existing cases must
   stay byte-identical, so do not change how existing operations are rounded.
6. **Readers of the timeline (F004).** A consumer that would report zero or assert on an expanded
   attention parent either supports it (scheduled elapsed = arrival to join; compute work = the sum of
   its compute children, with children carrying explicit parent and phase ownership) or rejects it
   with a clear message. No silent zero. Choose the smaller of the two per consumer and say which.
7. **Fixture follows the native sample.** Extend the synthetic sample to the record shape the native
   capture actually has: inside `dp_allreduce`, besides the dense bucket on the stage pair, the
   shared-embedding reduction between stages (`group=ep`, members `[0, 2]` and `[1, 3]`); inside
   `optimizer_step`, a one-element reduction on the model-parallel group (`group=mp`, same members);
   two singleton tensor-group reductions per last-stage forward microbatch; three singleton
   tensor-group broadcasts per `get_batch`.
8. The capture and its record contract stay frozen. The valid fixture's predictions (768 transfers,
   1,536 endpoint views, 1,610,612,736 bytes, the 0.40 → 1.40 ms move of the first dependent
   consumer with independent work unchanged) must not change, except where decision 5 changes a
   value below the old rounding step; report any such difference explicitly.

### Acceptance

1. **Reviewer counterexamples fail before export**, each naming rank and the offending record: the
   context-parallel send copied into `get_batch` (with a recomputed matching sidecar digest); the
   unchanged `dense_te_cp2` rank lines simulated as case `dense`; an extra two-rank data-parallel
   reduction without bucket labels and membership on both ranks of a stage;
   `bucket_numel_unpadded` larger than the padded extent; duplicated conflicting `group_ranks`;
   an attention binding with an empty transfer list; a genuine two-rank tensor-parallel reduction
   under a context-parallel forward parent (CP2 × TP2); profile mode on the CP2 trace; a missing
   tensor-parallel size in the dimension gate. A scalar reduction unrelated to buckets still passes.
2. **Backward perturbation**, exported through the formal route: delaying one backward
   current-exchange edge leaves the pre-wait local work (partial through the query-gradient update)
   where it was, moves the post-wait correction, and the terminal exchange gates the final
   correction, not the final partial.
3. **Sub-step cost**: with `correction_ms=0.004` in both passes, the sum of child durations, the sum
   of their scheduled intervals and the parent joins agree; nothing is charged that the schedule did
   not execute.
4. **Timeline readers**: on the bound CP2 fixture, the rank-0 phase report and the
   operation-comparison routine named in F004 either return consistent non-zero values or reject with
   a clear message; `dense_te_cp1` field semantics unchanged.
5. **Native sample** (read-only input `/data/ycfeng/tmp/cp2-gpu-20261125/samples/rank{0..3}.{txt,json}`,
   SHA-256 of `rank0.txt` `b339478100fdba609464da608d2e48b8ed091e4cd4e3153dad7e53ef984e616b`):
   the formal route completes on all four ranks with 768 unique charged transfers, 1,536 endpoint
   views, 1,610,612,736 bytes, no unmatched transfer, no pending join; dense reductions predicted on
   `[0, 1]` (13,760,724,992 bytes) and `[2, 3]` (13,727,203,328 bytes); embedding reductions on
   `[0, 2]` / `[1, 3]` (838,860,800 bytes); pipeline payloads 1,048,576 bytes; and the reconciliation
   of decision 1 reports every source child accounted for. With the first implementation and the
   structural placeholder costs this replay completed at 411.97 ms
   (`/data/ycfeng/tmp/cp2-real-replay/replay.py`, output under `/data/ycfeng/tmp/cp2-real-replay/`);
   use that script as a starting point. Record the result in a new evidence file; state clearly that
   the attention costs are placeholders and that this is not a numerical comparison.
6. **Unchanged behaviour**: the original acceptance still holds (decisive forward perturbation, the
   eight negative inputs, the four-rank ring peer check); the ten real `dense` samples
   (`/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119/…zzdj…`) and the six synthetic cases give
   identical operations, predictor requests and durations before (`3714c11`) and after; the
   capture-side tests in `tests/unit_tests/profiler/test_context_exchanges.py` still pass (those that
   need gloo networking cannot run in every sandbox: say which ran).
7. **Suites**: `megatron-sim-engine/tests` and `tests/unit_tests/profiler` show no new failure against
   `187 passed, 9 failed, 3 errors` and `21 failed, 1 error` (passes may only grow; no hash refresh,
   no skip).

## Approach

- Smallest correct change. Prefer deleting the superseded path to keeping two: when validation moves
  into the engine package, the harness copy goes in the same change.
- Tests: small ones at the shared intake plus one exported backward perturbation. Keep the existing
  subprocess perturbation test and its backend observer. No second mock simulator.
- Each change in `simu_engine.py` must earn its place; state its gain in the report.
- Names follow the domain. No names containing `helper`, `manager`, `data`, `process`, `enhanced`,
  `smart`, `robust`, `advanced` or `bounded`, and none that describe the change.
- No fallback that prices a guess, no default for a missing required value, no compatibility path
  for record shapes nothing produces.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `84db64d` (baseline `3714c11` plus the merged capture
  records); the tree is clean.
- Writable: `megatron-sim-engine/`, `tests/`, and new evidence files of this case under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Do not edit
  `megatron/profiler/` (the capture), `requirements.md`, `plan.md`, `progress.md`, tickets, design or
  summary files, existing receipts or evidence files, or `frozen_cases/*.json`.
- Read-only: every other worktree, the pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`,
  installed packages, the native sample directory, the reviewer's and the first implementer's
  scratch (`/data/ycfeng/tmp/codex-implement/67a363a7-f049-4f5d-9654-c3662dadadc4/`).
- No Git command that changes state; no GPU, RJob, platform or cloud-volume operation; no package
  installation.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13,
  Torch 2.11.0+cu130, Transformer Engine 2.20.2) with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/` (`/tmp` is memory-backed).

## Expected return

- Report language: English.
- Per finding F001 to F007 and per lead decision: changed paths, behaviour, and the counterexample
  that now fails or the check that now passes.
- Each acceptance item with the exact command, expected result, actual result and PASS / FAIL /
  NOT RUN; executed versus inferred kept apart.
- Any value of the valid fixture or of the native replay that changed, with the reason.
- Material unresolved decisions with evidence and a recommendation.
