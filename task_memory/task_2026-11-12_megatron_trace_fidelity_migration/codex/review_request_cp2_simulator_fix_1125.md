# Review: the correction to the simulator half of context-parallel support (ticket 02)

## What I want from you

A second defect review. Your review `d5510b05` returned `changes_required` with findings F001 to F007.
The correction is now committed as `10f1431` on branch `trace-fidelity-cp2-simulator`. Decide whether
each finding is closed, whether the correction introduced a new defect, and whether the simulator
criteria of ticket 02 (criteria 3 to 7) can be marked done. A verdict per finding and an overall
verdict. Where I state a fact, verify it against the code instead of trusting me. Report language:
English.

## Where things are

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, HEAD `10f1431`.
  The correction is `git diff 4a2426b 10f1431`; the first implementation you reviewed is `3714c11`.
- Task records under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`:
  - `codex-review-d5510b05-5ca3-4ca4-84de-f2c602c18039/review.md` (your findings)
  - `codex/assignment_cp2_simulator_fix_1125.md` (the correction brief with eight lead decisions)
  - `codex-implement-fe4a9e45-c1d8-4845-8ff9-b65cb276ff96/implementation.md` (the implementer's report)
  - `cp2_simulator_source_consumption_20261125.json` (evidence; `lead_acceptance` holds my reruns)
  - `tickets/02-cp2-exchanges-captured-and-predicted.md`, `tickets/03-cp2-operands-qualified-and-compared.md`,
    `design_context_parallel.md`
- Native four-H800 sample of `dense_te_cp2` (new since your review; the primary acceptance input):
  `/data/ycfeng/tmp/cp2-gpu-20261125/samples/rank{0..3}.{txt,json}`. Replay driver:
  `/data/ycfeng/tmp/cp2-sim-accept-1125/native_replay.py <worktree> <samples> <fresh output dir>`.
- Implementer scratch (readable): `/data/ycfeng/tmp/codex-implement/fe4a9e45-c1d8-4845-8ff9-b65cb276ff96/`.
  Lead scratch (readable): `/data/ycfeng/tmp/cp2-sim-accept-1125/`. Your earlier reproductions:
  `/data/ycfeng/tmp/codex-review/d5510b05-5ca3-4ca4-84de-f2c602c18039/tmp/`.
- Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`,
  `PYTHONPATH=<worktree>/megatron-sim-engine:<worktree>` and `TMPDIR` under `/data/ycfeng/tmp/`.
  No GPU. Do not submit jobs, touch the cloud volume, or change Git state. Scratch files and CPU
  checks are fine.

## What I checked myself

- Read the two new engine modules, `context_attention.py`, the scheduler diff and the harness diffs.
- Reran: the focused test file (13 passed), the capture tests (15 passed, with gloo), both suites
  (engine 9 failed / 187 passed / 3 errors; profiler 21 failed / 850 passed / 1 error; failure and
  error IDs identical to the recorded lists), your five counterexamples (all rejected with no export),
  the timeline-reader and reconciliation checks, the native replay (411.97 ms, 768 transfers,
  1,610,612,736 bytes, 1,620 of 1,620 source children), and the six synthetic cases without context
  parallelism at `3714c11` versus now (identical step times and predictor request logs).
- Counted child records in the four raw rank files without the engine intake: 399, 399, 411, 411.
- Scanned 90 real trace files for duplicate fields under the stricter parser: none.
- One change of mine on top of the implementer's work: the native last stage has three single-member
  tensor-group reductions per forward microbatch (MAX, SUM, SUM), not two as my brief said, so the
  fixture now emits three (1,620 children, 72 local calls). Fixture step times did not move.

I did not rerun the ten real dense samples comparison or `verify_exports.py`, and I did not test
mutations beyond the ones you and the implementer wrote.

## Questions, in priority order

1. **Is reconciliation actually source-derived?** `AttentionReplay.reconcile` is meant to compare the
   completed schedule with the children of the source trace, keyed by rank, parent, UID and child
   ordinal. Find any route where the "source" side is computed from something already filtered, or
   where a child can be classified into a kind that is neither scheduled nor counted. Try mutations
   you have not tried before, on the native sample as well as the fixture: a child moved to a parent
   of another kind, a child on `optimizer_step` or `recv_forward`, a duplicated whole parent line, a
   context-parallel endpoint on a rank whose stage has it but with another pass label, a singleton
   that is not really a singleton, an expert- or model-parallel reduction with wrong members.
2. **Stricter parsing for every Megatron trace.** `parse_megatron_cmd` and `child_fields` now raise on
   a duplicate field for all traces, not only context-parallel ones. Is there a legitimate trace
   family in this repository that repeats a field (look at how the capture side writes records, at
   the legacy hijack, and at the traces under `SC26-AE/`)? Is the extraction of the grammar into
   `megatron_trace.py` behaviour-preserving for the old parser's corner cases?
3. **`extract_sub_operations` after the rewrite.** It now selects by child kind. Check the cases
   without context parallelism on real inputs you choose (not only the ones already compared), and
   state whether any pre-existing behaviour changed: shape spelling, group resolution, ordering,
   the dense-overlap bucket path, expert all-to-all.
4. **Backward boundary and precision (F005, F006).** Is the backward graph now what Transformer Engine
   2.20.2 does at the wait on the current exchange, and does the exported description state the
   boundary so that ticket 03 can measure against it without guessing? Is there any remaining place
   where attention timestamps are rounded before a dependency is evaluated?
5. **Rejections instead of support (F002, F004).** Profile mode with a context-parallel group larger
   than one, mixed tensor- or expert-parallel children, and the two timeline readers now raise. Is
   each rejection reached before partial output is written, and does any reachable caller in the
   repository now break on a case that worked before?
6. **Structure.** Is `context_trace.py` the right single home, or did semantics remain duplicated
   between it, `context_exchanges.py` and `simulate_trace_step.py`? Anything in the new modules that
   is dead, speculative or a second way to do something the engine already does.
7. **Ticket 03 readiness.** Given this code, what is the smallest set of changes ticket 03 needs in
   the simulator to accept measured budgets per rank/stage, pass and block role, with non-attention
   work placed between invocations instead of at parent entry? Name the entry points; do not design
   the measurement again.

## Output

Per finding F001 to F007: closed / partly closed / open, with the evidence. New findings with
priority, confidence, location, a reproduction, and the expected behaviour. An overall verdict:
`accept`, `accept_with_followups` or `changes_required`.
