# Task: context-parallel exchanges captured, and the two-rank case registered (ticket 02, capture half)

## Goal

Ticket 02 makes a dense Transformer Engine case at two context-parallel ranks (world four) visible end
to end: its context-parallel exchanges are captured with their endpoints and then predicted by the
simulator. This assignment is the **capture and registration half**. The simulator half is a separate,
later assignment and `megatron-sim-engine/` is outside your write scope.

Read first, in this order:

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/02-cp2-exchanges-captured-and-predicted.md`
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/design_context_parallel.md`
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-faf3fdec-f193-437b-9ca1-8e6bc0bf59b7/review.md`
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-2442873f-42af-46db-80f0-0ecf5e29984c/implementation.md`
  (how the one-rank control `dense_te_cp1` was registered; your case follows the same lifecycle)

Four outcomes, in dependency order.

**1. Remove the one-case assumptions left by ticket 01 (do this first).** The control was accepted with
known shortcuts that a second Transformer Engine case would have to copy:

- `probe_target_model_constructors.py` selects the Transformer Engine probe by the literal case name
  `dense_te_cp1`, checks a context-parallel size of exactly one inside `inspect_te_stage`, and
  `expected_control` writes sequence length 256, microbatch size 1, 15 iterations and data-parallel
  degree 1 as constants.
- `target_work_audit.py` holds a non-overlap case in an attribute named for overlap cases.
- Several predicates across the harness read "has frozen arguments and is not an overlap case" as
  "is the Transformer Engine control".

Replace these with values derived from the registry and the case's frozen arguments, so that a further
Transformer Engine case costs one registry entry and one frozen-arguments file and no caller change.
Whether a case is a Transformer Engine case must come from its resolved arguments or one registry
field, never from its name. Behaviour for the six existing cases must not change.

**2. Register the two-rank case.** A new case with its own name, evidence stem and markers; the same
workload as `dense_te_cp1` except context-parallel size two and world four (tensor parallel 1, pipeline
parallel 2, expert parallel 1, so data parallel 1 and four microbatches); default `p2p` communication
type; no sequence parallelism, no distributed optimizer, no gradient overlap. It must not reuse or
overwrite any evidence path of another case. Follow the naming pattern of `dense_te_cp1`.

**3. Capture context-parallel traffic.** Today `megatron/profiler/core020_capture.py` has two gaps
(details in the design record):

- A call is recorded only if its process group is one of a fixed tuple of tensor and expert groups;
  every call on the context-parallel group returns the original function unrecorded.
- No point-to-point primitive is observed at all. The ring exchange issues one send and one matched
  receive per round, **either** batched **or** as direct calls depending on device class and an
  environment override, so both forms must be observed.

Each recorded transfer must carry enough to identify it across ranks: pass (forward or backward), round
within the invocation, invocation index, ordered group ranks, source rank, destination rank, payload
shape, dtype and bytes. Group classification should become a table to which the context-parallel group
is one added entry; a later group must not need a new conditional at the call site. The capture
boundary is the `torch.distributed` primitive, not a Transformer Engine internal.

A point-to-point send or receive is asynchronous. State exactly what interval each record's times
cover (launch only, or launch to completion) and name the field accordingly; a launch must not be
published as a completed transfer. Recording must not add device synchronisation or host work inside a
timed window beyond what the existing collective recording already adds in the same timing mode.

Also required: a cross-rank check over captured records that pairs every send with its receive and
fails loudly, naming the rank, the round and the unmatched endpoint, on a wrong peer, a swapped round,
or a missing final gradient exchange. Expected exchange counts come from the resolved communication
type and context-parallel degree through one table entry for `p2p`, not from constants at call sites.

With two context-parallel ranks and one data-parallel rank, a dense gradient bucket reduces over the
combined data-parallel-and-context-parallel group and therefore spans two ranks. Establish what the
capture records as that reduction's group membership for this topology and make sure it is the real
ordered two-rank membership on every rank.

**4. A native capture that can be submitted.** Transformer Engine attention refuses to construct
without CUDA, so the real ring can only be observed on GPUs. Prepare, but do **not** submit, the
smallest source-bound plan on the existing submission lifecycle for one native four-H800 run of the new
case that produces traces containing the context-parallel records. It makes no timing claim and no
operand-qualification claim (ticket 03 owns both; do not relax `target_work_audit.py`'s refusal of
shapes it cannot qualify, beyond what registration strictly needs).

### Acceptance

1. **Existing cases unchanged.** For `dense`, `dense_overlap`, `expert_replicas`,
   `expert_replicas_overlap`, `tensor_parallel` and `dense_te_cp1`: stems, markers, evidence paths,
   resolved parser fields and coarse operation counts are identical before and after (the ticket 01
   report describes a snapshot method that did this for five cases). For `dense_te_cp1`, the value
   returned by `expected_control` and the constructor probe's accepted stage description are equal
   before and after.
2. **No name-keyed dispatch remains** for Transformer Engine handling in
   `tests/integration/megatron_fidelity/`: show the search you ran and its result.
3. **New case resolves as intended.** The pinned parser reads back Transformer Engine, context-parallel
   size 2, data parallel 1, `cp_comm_type` `p2p`, sequence parallelism off, BF16, four microbatches;
   the sequence length is divisible by twice the context-parallel degree. Report what the constructor
   probe can and cannot establish for this case without CUDA, with the actual error if a step refuses.
4. **Both point-to-point forms observed by execution.** Real `torch.distributed` process groups over
   gloo on CPU, at two ranks and at four ranks, exercising the batched form and the direct form
   separately through the installed capture. For each: record counts, bytes and directed
   send-to-receive matches are checked. If megatron-core's own context-parallel sequence roll runs on
   CPU, exercise it through the capture as a second real caller. Note in the report that these runs
   validate the observer and the matcher, not Transformer Engine's exchange schedule.
5. **The matcher fails on each mutation**: wrong peer, swapped round, missing final gradient exchange,
   and an unmatched receive. Each failure message names rank, round and endpoint.
6. **Existing capture output is unchanged** for tensor and expert groups: the existing capture and
   collective tests pass, and a record produced for a tensor-group collective is equal before and after.
7. **Gradient reduction membership** at context-parallel 2, data-parallel 1 is shown from an executed
   capture (CPU, any small model the pinned target can wrap for distributed data parallel) to be the
   real ordered two-rank list on every rank.
8. **Native capture plan** for the new case builds without contacting the platform: GPU 4, the source
   hash count, the cloud destination under
   `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`, and the exact command the
   lead would run to submit it.
9. **Suites.** `tests/unit_tests/profiler` shows no new failure against the baseline
   `21 failed, 788 passed, 1 error` (20 stale residual-policy hash checks, one order-sensitive
   process-group shutdown test, one collection error for `megatron.profiler.utils`); do not refresh
   hashes or skip tests to get there. New tests live under `tests/unit_tests/profiler/`.

## Approach

- Reuse the existing recording mechanism for collectives (the `cmd` decorator path in
  `parallel_collective`) rather than a second recording route. If point-to-point needs something that
  mechanism cannot express, say what and why.
- The record you add is a published trace shape that the simulator assignment will consume. Keep it
  additive: existing record kinds and fields keep their names and meaning. Put the exact contract in
  your report: one example record for a forward exchange and one for a backward exchange, each field's
  meaning and unit, and how two ranks' records are paired.
- Names follow the domain: `contiguous` and `zigzag` for layouts, the target's own `p2p`,
  `all_gather`, `a2a` for communication types. Do not introduce names containing `helper`, `manager`,
  `data`, `process`, `enhanced`, `smart`, `robust`, `advanced` or `bounded`, or a name that describes
  the change instead of the thing.
- No fallback that silently records a guess: when a peer, a group or a count cannot be determined,
  fail with a message that says which.
- Do not add support for `all_gather`, `a2a`, FP8, sequence parallelism under context parallelism,
  expert parallelism with context parallelism, or gradient overlap. They are deferred (`future.md`).

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-exchanges`, branch
  `trace-fidelity-cp2-exchanges`, HEAD `eac8af8`, clean.
- Task records (read-only for you except new evidence files):
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` — `requirements.md`, `plan.md`,
  `tickets/`, `design_context_parallel.md`, `future.md`.
- Writable paths: `megatron/profiler/`, `tests/`, and
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for **new** evidence files of the new
  case only. Do not edit `requirements.md`, `plan.md`, `progress.md`, tickets, design or summary files;
  the lead maintains them. Do not edit `megatron-sim-engine/`.
- Pinned target, read-only: `/data/ycfeng/tmp/megatron-target-685fb8b`
  (commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`).
- Existing work to preserve: every existing JSON under the task directory and every existing
  `frozen_cases/*.json` stays byte-identical. The `dense_te_cp1` CPU receipts in this worktree record
  absolute paths inside the **other** worktree
  `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, where a GPU job is reading
  those sources right now. Do not write anything in that worktree, and do not regenerate or re-point
  those receipts. If a test fails only because a receipt is bound to the other worktree's bytes, report
  it instead of working around it.
- No Git commands that change state; the lead commits. No GPU, RJob or cloud-volume operation of any
  kind; no package installation.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13,
  Torch 2.11.0+cu130, Transformer Engine 2.20.2) with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/` (`/tmp` is memory-backed on this host). Scratch and temporary
  outputs go under `/data/ycfeng/tmp/cp2-capture-1125/`.

## Expected return

- Report language: English.
- Changed paths and behaviour, grouped by the four outcomes.
- Each acceptance item with the exact command, expected result, actual result and PASS / FAIL /
  NOT RUN. Distinguish what was executed from what was inferred from reading code.
- The trace record contract described under Approach.
- What remains unobservable without GPUs, stated as a list the native run must confirm.
- Material unresolved decisions with evidence and a recommendation. Continue independent work within
  scope rather than stopping on the first open question.
