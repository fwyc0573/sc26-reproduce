# Task: correct the context-parallel capture before it is committed and run (ticket 02, capture half)

## Goal

The uncommitted change set in this worktree (the capture and registration half of ticket 02) was
reviewed and returned with **changes required**. Fix the six findings and one pre-run binding so the
change set can be committed and one four-H800 structural capture of `dense_te_cp2` can be submitted.

Read first:

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-e0cb61d3-df8a-495f-a390-7073bfe67f83/review.md`
  — sections 2 to 5. Findings F001 to F006 carry the reviewer's reproduction and the expected behaviour;
  they are the standard for this assignment.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-a940600c-1a64-4a57-bd43-52301777fa68/implementation.md`
  — what was built and the published child record contract.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/02-cp2-exchanges-captured-and-predicted.md`.

Lead decisions on the review (do not reopen):

1. **F005, observer failure after launch.** Everything that can fail for a reason known before the call
   (which command is active, which autograd invocation owns the call, whether the peers resolve) is
   resolved **before** the native primitive is issued; an unsupported caller fails with no native
   traffic posted. Once the native call has returned, the caller always receives its original work
   handles. If recording then fails, the capture is marked invalid and the error surfaces at the end of
   the enclosing command or sample, never by retrying the launch and never by leaving a partly recorded
   batch that looks valid. The frame-walk identity stays (the reviewer confirmed it sound for the
   installed Transformer Engine function); do not replace it with a count-based identity.
2. **F001, F003, F004, what the worker certifies.** The raw per-rank trace file is the authority,
   because it is what the simulator reads. The check must fail on a duplicated, omitted or reordered raw
   parent command; on an endpoint or bucket that is malformed, contradictory or missing its group label
   (candidates are selected by what the record is, then validated, instead of being selected by the very
   fields under test); and on invocation labels that disagree between the two ends of a directed channel
   even when sizes and counts agree. Compare order per directed channel, not across a whole rank's
   stream (Transformer Engine deliberately reverses send and receive posting order on odd ranks).
   Pipeline records that legitimately exist only in the raw trace must keep passing.
3. **F006, source manifest gate.** A CPU qualification whose aggregate or per-rank source manifest is
   empty, partial or mutually inconsistent is refused for GPU admission. This applies to every case that
   uses this submitter; the genuine receipts of the existing cases must still pass.
4. **F002, GPU accounting across worktrees.** The eight-H800 ceiling and the occupied-node exclusion are
   task-wide, but the accounting reads receipts from one worktree's task directory only. Make it cover
   the same task directory in every worktree of this repository (as listed by Git), de-duplicating by
   job name as it does today, so that an active job submitted from a sibling worktree is counted and its
   node excluded without the operator passing anything. The sibling worktree
   `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel` currently holds a live
   two-H800 receipt (`target_dense_te_cp1_native_inputs_submission_20261125cp1inputs.json`); the dry run
   of the new plan must show it. You cannot query the platform, so verify with the existing injectable
   reader: two receipt roots with a live sibling job, an unbound job, a total above eight, and duplicate
   receipts of one job in two worktrees.
5. **Binding before the paid run.** Each rank's sidecar report already carries the resolved
   communication type, topology and implementation. Bind that sidecar to the raw trace file it describes
   (so a trace cannot be certified against another run's description), and label the timing basis of the
   native `forward_step` / `backward_step` parents as inclusive of the exchanges and waits that happen
   inside them. Additive fields only.
6. **Record contract is otherwise frozen.** Keep `comm_func` `isend` / `irecv`, global endpoints, ordered
   group, invocation, round, payload and `op_semantics=async_launch` exactly as published. If any fix
   needs a contract change, stop on that item and report it instead of changing it.

### Acceptance

1. Each finding's reproduction from the review now fails loudly, naming rank and the offending parent,
   endpoint, channel or bucket: raw duplicate / omitted / reordered parent (F001); send missing its
   semantics, contradictory direction, bucket without group label or membership (F003); invocation
   labels crossed on one rank (F004); non-autograd caller under a traced command posts **zero** native
   operations before failing, and an injected failure on the second record of a batch yields no partly
   valid batch, no retry and intact work handles (F005); empty, partial and inconsistent manifests are
   refused while the genuine receipt is admitted (F006). These are persistent tests under
   `tests/unit_tests/profiler/`, next to the existing four mutations.
2. The existing positive paths still pass: direct and batched forms at two and four ranks, the Megatron
   sequence roll, the dense bucket membership test, and a raw trace that contains pipeline records.
3. Six existing cases unchanged (`dense`, `dense_overlap`, `expert_replicas`, `expert_replicas_overlap`,
   `tensor_parallel`, `dense_te_cp1`): repeat the registry snapshot, parser-field and coarse-count
   comparisons of the earlier report against the same before-state. A tensor-group collective record is
   byte-identical before and after.
4. Regenerate the two CP2 evidence files of this change set in place
   (`target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json` and
   `target_dense_te_cp2_exchanges_preview_20261125cp2inputs.json`; overwriting these two is authorised,
   nothing else) and show the plan builds offline with `--plan-only`: GPU 4, source hash count, cloud
   destination, and that a second build is byte-identical to the stored preview. Report both SHA-256.
5. `tests/unit_tests/profiler` shows no new failure against `21 failed, 791 passed, 1 error` (same
   failing and erroring test identifiers; more passes are expected). Do not refresh hashes or skip tests.
6. A raw trace and sidecar from a failed matcher run remain re-checkable offline: state the exact call
   the lead would run against a recovered directory.

## Approach

- Fix causes where the reviewer located them; keep the change as small as the findings allow. No new
  recording route, no second way to do what the harness already does, no fallback that records a guess.
- Do not add any device synchronisation, wait or extra native call. Host work added inside a timed
  command should not exceed what the review measured for the current observer; report the new figure
  with the reviewer's method if you change the hot path.
- Names follow the domain. Do not introduce names containing `helper`, `manager`, `data`, `process`,
  `enhanced`, `smart`, `robust`, `advanced` or `bounded`, or names that describe the change.
- The simulator half (`megatron-sim-engine/`) is a separate assignment; do not touch it.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-exchanges`, branch
  `trace-fidelity-cp2-exchanges`, HEAD `eac8af8`. Everything `git status` shows is the change set under
  correction; preserve it and build on it.
- Writable: `megatron/profiler/`, `tests/`, and in
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` only the two CP2 evidence files named
  above plus new evidence files of this case. Do not edit `requirements.md`, `plan.md`, `progress.md`,
  tickets, design or summary files, any existing receipt of another case, or any `frozen_cases/*.json`
  other than leaving `dense_te_cp2.json` as it is.
- Read-only: every other worktree (in particular do not write in
  `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, where a GPU job is bound to
  the source bytes), the pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`, installed packages.
- No Git command that changes state; no GPU, RJob, platform query or cloud-volume operation; no package
  installation.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13,
  Torch 2.11.0+cu130, Transformer Engine 2.20.2) with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`
  and `TMPDIR` under `/data/ycfeng/tmp/`. The earlier executor's scratch (snapshots, comparison scripts)
  is at `/data/ycfeng/tmp/codex-implement/a940600c-1a64-4a57-bd43-52301777fa68/cp2/` and the reviewer's
  probes at `/data/ycfeng/tmp/codex-review/e0cb61d3-df8a-495f-a390-7073bfe67f83/tmp/`; both are readable.

## Expected return

- Report language: English.
- Per finding: what changed, where, and the test that now fails on the reviewer's counterexample.
- Each acceptance item with the exact command, expected result, actual result and PASS / FAIL / NOT RUN;
  executed versus inferred kept apart.
- The record contract restated only where it gained fields (decision 5), with one example record.
- The exact submission command for the lead and what the dry run will show for task-wide GPU accounting.
- Material unresolved decisions with evidence and a recommendation.
