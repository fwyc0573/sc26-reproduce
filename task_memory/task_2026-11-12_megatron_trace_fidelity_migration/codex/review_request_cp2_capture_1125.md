# Review: context-parallel capture (ticket 02, capture half) and how the simulator should consume it

## What I want from you

Two things, in this order of priority.

**A. A defect review of an uncommitted change set** before it is committed and before a four-H800
native run is spent on it.

**B. Design advice for the simulator half**, which is not written yet and will be delegated right
after this review. I want a concrete recommendation I can turn into an implementation brief, not a
survey.

Where I state a fact, verify it against the code instead of trusting me. Report language: English.

## Where things are

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-exchanges`, branch
  `trace-fidelity-cp2-exchanges`, HEAD `eac8af8`. The change set is everything `git status` shows:
  staged, unstaged and untracked.
- Task records, inside the working root under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`:
  - `tickets/02-cp2-exchanges-captured-and-predicted.md` (the ticket; its criteria are the standard)
  - `tickets/03-cp2-operands-qualified-and-compared.md`, `tickets/04-cp4-ring-distinct-peers.md`
  - `design_context_parallel.md`, `future.md`
  - `codex/assignment_cp2_capture_1125.md` (the brief the implementer worked from)
  - `codex-implement-a940600c-1a64-4a57-bd43-52301777fa68/implementation.md` (the implementer's
    report, including the published child record contract)
  - `codex-review-faf3fdec-f193-437b-9ca1-8e6bc0bf59b7/review.md` (your earlier design review)
- Pinned target, read-only: `/data/ycfeng/tmp/megatron-target-685fb8b` (Megatron-Core 0.20.0).
- Installed Transformer Engine 2.20.2 and Torch 2.11.0 under `/data/ycfeng/envs/megatron-core020-cu130/`.
- Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/`. No GPU is available to you. Do not submit jobs, touch the
  cloud volume, or change Git state. You may write scratch files and run CPU checks.

## Part A: the change set

The case is `dense_te_cp2`: dense GPT through Transformer Engine attention, BF16, tensor parallel 1,
pipeline parallel 2, context parallel 2, world 4, default `p2p` communication type.

Please examine these specifically, and anything else you find.

1. **Invocation identity by walking Python frames** (`exchange_parent` in
   `megatron/profiler/core020_capture.py`). It looks upward for a frame named `forward` or `backward`
   whose local `ctx` is a `FunctionCtx`, and keys a per-command weak dictionary on that object.
   - Is that sound for the real caller in the installed Transformer Engine, in forward and in
     backward, given that autograd runs the backward of CUDA nodes on a device worker thread rather
     than the calling thread? Does the current-command lookup the capture relies on still resolve to
     the enclosing `backward_step` command there?
   - Is there a simpler identity that does not depend on frame names, and is it worth it?
   - How much host work does this add inside a timed window compared with the existing collective
     recording, and is anything recorded when the timing mode is `off`?
2. **The asynchronous-launch branch added to `CMD.get_trace_decorator`** in
   `megatron/profiler/cmd.py`: its position relative to the existing branches, what happens when the
   record generator raises after the native call has already launched, and whether any existing caller
   can reach the new branch.
3. **Double counting between the batched and the direct observer**, and whether a point-to-point call
   on a group other than the context-parallel group (for example the pipeline group, which has its own
   existing observer) can be recorded twice or lose its existing record.
4. **The group table** `PARALLEL_GROUPS`: any behaviour change for tensor and expert groups, including
   the case where a getter is not initialised.
5. **The matcher's prediction of the ring** (`EXCHANGE_ROUNDS`, `match_exchanges` and the `kv_bytes`
   formula in `inspect_capture`, all in `tests/integration/megatron_fidelity/context_exchanges.py`).
   The CPU tests supplied their own round schedule, so the peers, the per-round payload sizes and the
   counts are a prediction about Transformer Engine, not an observation. Check each against the
   installed Transformer Engine source for the causal BF16 `p2p` path at two ranks and at four ranks:
   which neighbour receives each round in forward and in backward, how many rounds, and how many bytes
   each round carries. State plainly which parts of the prediction you could confirm from source and
   which only a GPU run can settle.
6. **What a wrong prediction costs.** The worker runs `inspect_capture` after training and raises on
   mismatch. Confirm whether the raw per-rank traces and reports would still be on the cloud volume in
   that case, so a corrected matcher could be rerun offline without another GPU window. If they would
   be lost, say what the smallest change is.
7. **The six existing cases.** The implementer reports identical stems, parser fields and coarse
   counts. Spot-check the riskiest hunk: in `run_target_overlap_operands.py` `inspect_rank`, branches
   that used to be `else` / `elif case.family == "dense"` are now `if case.dense_te` /
   `elif case.dense_te`. Does any existing case lose or gain a check?
8. **The record contract** in the implementer's report. Is it sufficient and unambiguous for a consumer
   that must pair endpoints across ranks and must not mistake a launch for a completed transfer? Note
   the legacy `duration=0.0` field and the `comm_func` values `isend` / `irecv`.

## Part B: the simulator half

Ticket 02's remaining criteria are about `megatron-sim-engine/src/core/simu_engine.py`:

- A non-empty context-parallel child record must be visible at tensor parallel 1 and expert parallel 1.
  Today `CMD_SUBOP_PARALLELISM` lists only tensor and expert for `forward_step` and `backward_step`,
  so `_cmd_has_parallel_suboperations` reports none.
- A non-zero context-parallel transfer must be predicted through the **formal** entry point, and
  delaying one synthetic ring edge must move the first dependent consumer and leave independent work
  where it was.
- The dense gradient reduction must be predicted as a two-rank reduction; a record with missing
  membership must fail loudly instead of falling back to the data-parallel degree, which is one here
  (`_should_filter_single_gpu_comm`, `_get_comm_group_for_operation`).
- Captured pipeline payload shapes are consumed as observed and never re-divided.
- The whole step simulates to completion on four ranks.
- `cp_reducescatter` is a registered name nothing produces and should go.

Questions:

1. Given the record contract as it stands, what is the smallest correct representation of one
   attention invocation's exchanges in the simulator? In particular: the native `forward_step`
   interval already contains the time the rank spent waiting for its peer. How should the children be
   scheduled so that the parent's measured duration is not charged again and already-measured compute
   does not silently gain communication time? Point to how tensor-parallel and expert children are
   handled today and say whether the same mechanism is right for an asynchronous send/receive pair
   whose completion is only observed at a later wait.
2. Where exactly must endpoint matching change so a transfer uses its recorded source and destination,
   and which existing fallbacks (first other rank, pipeline neighbour) must refuse rather than guess
   for a context-parallel record?
3. Which names should the new operations take so they fit the existing operation tables
   (`MG_COMM_OPERATION`, `GLOBAL_NETWORK_ESTIMATOR_GET_LIST`, the kind/dimension map near line 2588,
   the group map near line 6420), with the fewest table entries and no call-site conditionals?
4. Does anything in the record contract need to change before the simulator consumes it? Changing it
   now is cheap; changing it after a native capture is not.
5. What is the right synthetic test for "delaying one ring edge moves the first dependent consumer",
   and what is the formal entry point it must go through?
6. An ordered list of the edits you would make, with the risk of each to the existing calibrated
   cases, and the checks that would show those cases are unchanged.

## Output

- Findings for Part A with severity, file and line, evidence, and a concrete fix. Separate what you
  executed from what you read.
- A verdict on whether the change set is fit to commit and whether the four-H800 capture should be
  submitted as it stands or after specific fixes.
- Part B as a recommendation I can hand to an implementer.
