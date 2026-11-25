# Task: qualify context-parallel operands so one GPU can replay a rank of `dense_te_cp2` (ticket 03, first half)

## Goal

`dense_te_cp2` runs two context-parallel ranks per pipeline stage. Inside attention each rank
receives key/value blocks and key/value-gradient blocks from its peer. The one-GPU replay that the
fidelity comparison times has no peer: on Torch's `fake` backend the point-to-point calls return
handles whose `wait()` succeeds and leave the receive buffer untouched, so replay would compute on
stale bytes. Today the work audit simply refuses a context-parallel degree above one.

Build the missing operand path, CPU-verified end to end, so that the GPU steps can start:

1. a **native operand run** (timing off) records every context-parallel block sent and the identity
   of every completed receive;
2. a **CPU qualification** proves, per step and directed transfer, that what each rank received is
   byte for byte what its peer sent, and binds the result to the case;
3. the **one-GPU replay** copies the qualified block into the original destination, ordered before
   the first GPU stream that reads it, and checks what this rank itself sends;
4. the **work audit admits** two context-parallel ranks only on that basis.

No GPU, cloud or external action in this task. Everything here is proven on CPU; the GPU-only checks
are prepared as scripts for the lead to submit.

Read first (paths relative to the working root; `T` =
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration`):

- `T/tickets/03-cp2-operands-qualified-and-compared.md` — the ticket and its adopted decisions.
- `T/design_context_parallel.md`, section "Operand qualification of context-parallel exchanges" —
  the adopted design. It is the contract for this task.
- `T/codex-review-465b591b-b6d8-4e24-bad1-4916cdd29c5a/review.md` — the design review behind it:
  sections 2 (answers 1 to 5 and 7), 3 (F001, F002, F004, F005) and 5(b) (the CPU gates). Its file
  and line references into the harness, the pinned target and the installed Transformer Engine are
  your starting evidence; verify them, do not take them on trust.
- `T/test_report_2026-11-25_dense_te_cp2_exchange_capture.md` — what the native four-H800 capture
  contained (batched form only; per step 256 forward and 512 backward sends of 2 MiB).

## Approach

Lead decisions (do not reopen; if the code contradicts one, stop and report the evidence):

1. **One derivation of exchange identity.** The timing capture names an exchange by step, pass,
   microbatch, attention invocation, round, source rank and destination rank. Its derivation is
   stateful (a weak map from autograd context to invocation index, per-direction round counters,
   endpoint validation and row construction) and lives in `megatron/profiler/core020_capture.py`.
   Extract it into one small stateful object that the timing capture and the untimed recorder each
   own per training parent. The untimed recorder runs for every training parent, including warmup
   and timing-off steps, where no timing command exists. **The published trace must not change**:
   same rows, same order, same fields, same launch timestamps; no copy, hash or readiness event
   inside the measured host call.
2. **Native recording.** In the operand run only: validate both endpoints before posting, call the
   original batched helper once, wait on *all* returned requests (never pair endpoints with handles;
   Torch returns one handle or several), then snapshot each sent block and record the identity of
   each completed receive. Return the native handles unchanged. Refuse a direct, unbatched call on
   the context-parallel group before it is issued; leave other groups and the batch's internal
   dispatch alone. Store the logical extent of a view, not its whole backing allocation.
3. **CPU qualification: the wire rule.** Sender's stored block equals the receiver's completed
   identity, whole payload, no exception; the inventory equals the ring inventory of the registered
   case; no stored record is unreferenced; files are unchanged since recording. The result is a
   manifest bound to case, sources, group, rank, step and file digests.
4. **Replay copy and ordering.** Load one step's qualified blocks to the device before the step,
   outside any timed command. At the post, copy into the original destination tensor or view (same
   storage, offset, shape, dtype, aliases) inside the existing replay input/output range
   (`CMD.replay_io_range`); never restore the previous bytes. Return a wrapper around the batch's
   handles whose wait makes the *current* CUDA stream wait for the copy's completion, on every
   repeated wait, keeping the original wait behaviour and without a global synchronization. Every
   record of the rank is consumed exactly once per parent and step; a leftover or a missing record
   fails naming rank and exchange.
5. **The cross-run rule for local sends.** The strict state replay (no timing) compares each block
   this rank *computes and sends* with its native record, at the exchange where it is sent. Compare
   every defined lane exactly. On the second rank of each context-parallel pair, the final
   key/value-gradient message carries, for each of the key and the value gradient, one sequence half
   that the local pass never wrote and the receiver overwrites; exclude exactly those halves, for
   exactly that rank, role and round, located through the resolved layout (not "the last half of
   the flat message"). Confirm this against the installed Transformer Engine source and state the
   lines you relied on. A configuration for which you cannot derive the defined lanes is refused,
   not guessed. Keep the full digest as an observation. In timed replay check the full endpoint key
   at every exchange, not only count, shape and dtype.
6. **Two admissions.** A native audit of a context-parallel case is admitted only with the
   registered recorder active. A strict or timed replay is admitted only with the bound operand
   manifest of decision 3. This binding is separate from the gradient-overlap qualification
   argument, which would select the overlap code path that the non-overlapping `dense_te_cp2` does
   not have. The structural capture of ticket 02 admits neither. `dense_te_cp1` and every other
   registered case behave exactly as before.
7. **Returned loss.** Capture and compare the loss dictionary each last-stage training step returns
   (keys and scalar identities); require it to be empty on other stages.
8. **A pilot that cannot be mistaken for the formal run.** The full operand run stores about
   0.98 TB. The lead will first run the same registered arithmetic for a few steps to check handle
   behaviour, the first live send, the returned loss and writer capacity. Provide the way to plan
   and qualify such a shortened run under its own label; the formal evidence chain (qualification,
   readiness, timing admission) must refuse a pilot's outputs.

Boundaries:

- Reuse the existing operand mechanism for pipeline receives and reductions (native audit, CPU
  qualification, fake replay, strict comparison, the plan/submission/business/verified evidence
  chain and the case registry). Add the context-parallel path beside it in the same shapes; do not
  build a second chain. A further communication type or a larger ring (ticket 04) should cost one
  registration, not edits at the call sites.
- Do not implement the compute-budget attribution (second half of the ticket, review F003). Only
  make sure the wrapper of decision 4 is the single place where "one logical drain per batch and
  round" can later be marked.
- Do not change frozen cases, stored hashes, earlier evidence files, the simulator engine
  (`megatron-sim-engine/`), or the published trace shape. No deterministic-kernel switch, no
  loosened equality, no dropout change.
- Do not paste installed Transformer Engine source into code, comments or the report; cite file and
  line and describe the behaviour.
- Optional storage savings other than the compact view snapshot (identity-only single-member
  reductions, deduplication) are out of scope.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD is this brief's commit on top of `1232777`. The tree is clean.
- Writable: `megatron/profiler/`, `tests/`, and **one new** evidence file
  `T/cp2_operand_path_cpu_gates_20261125.json`. Leave every other task record, Git state and commits
  to the lead.
- Harness: `tests/integration/megatron_fidelity/` (case registry `target_timing_cases.py`; native
  audit `capture_target_native.py`, `target_work_audit.py`, `target_reduction_capture.py`,
  `dense_reduction_replay.py`; qualification `qualify_target_dense_operands.py`; replay
  `target_dense_fake_work.py`, `target_dense_replay.py`; planning and publishing
  `submit_target_overlap_operands.py`, `run_target_overlap_operands.py`).
- Pinned target: `/data/ycfeng/tmp/megatron-target-685fb8b` (read-only). Native structural sample:
  `/data/ycfeng/tmp/cp2-gpu-20261125/` (read-only). CPU probe of the fake backend:
  `/data/ycfeng/tmp/cp2-operand-design-1125/fake_p2p_probe.py`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (3.12.13, Transformer Engine
  2.20.2), `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1
  SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONPATH=<root>/megatron-sim-engine:<root>`. Temporary files
  on disk under your private scratch, not `/tmp`.
- Other worktrees have GPU jobs bound to their source bytes. Do not touch any worktree but this one.

## Acceptance

All on CPU, each as a repeatable test or a script whose command you report.

1. **Trace unchanged.** After extracting the shared identity object, the existing capture tests
   pass with the loopback tests actually executed, and re-reading the native structural sample
   still gives four ranks, 768 matched transfers, 1,610,612,736 bytes.
2. **Recorder and replay on the real helper.** Using the installed batched helper, for both rank
   parities and both stage pairs: real CPU peers for native recording, fake peers for replay; a
   single coalesced handle and per-operation handles; repeated waits; destination views with
   offsets and aliases; the order copy, completion, wait, consumer; a direct call refused before it
   is issued; calls on other groups passed through untouched.
3. **Identity state.** Fresh state across steps, interleaved passes, warmup and timing-off
   execution; sixteen invocations per parent, four microbatches per pass, rank and step, one forward
   and two backward rounds; all sixty rank-steps consumed; a shortened invocation does not shift the
   next one into its place; rows identical to the committed trace contract.
4. **Rejections, each naming rank and exchange and each before any timing is admitted:** a changed
   peer, round, role, final gradient record, one file byte, manifest binding, and an unused record;
   absent, stale and wrong-case manifests; a structural-only receipt; two same-shape rounds swapped;
   a pilot's outputs offered to the formal chain.
5. **The two equality rules.** A changed byte in an undefined half between native sender and native
   receiver fails wire qualification; poisoning an undefined half does not fail the strict local-send
   comparison; one changed defined bit does, naming rank and exchange. Signed zero follows the
   existing state-comparison rule.
6. **Loss.** Changing only the returned ratio fails the strict comparison while the existing
   differentiated-loss and reduction checks still pass; the non-last-stage path is covered.
7. **No regression.** `dense_te_cp1` and the other registered cases plan, qualify and replay exactly
   as before (existing tests; say which). `megatron-sim-engine/tests` and `tests/unit_tests/profiler`
   keep exactly their recorded failure and error identifiers (engine 9 failed / 3 errors, profiler
   21 failed / 1 error, both with `--continue-on-collection-errors`).
8. **Prepared for GPU, not run:** (a) a one-H800 test of decision 4 that delays the producer and
   poisons the destination, with neither a hash nor a host synchronization between copy and consumer,
   in the untimed and the timed configuration; (b) the planning commands for the pilot and for the
   full four-H800 operand run of `dense_te_cp2`, with the storage each will write and the writer
   memory bound you expect, and why.

## Expected return

- Report language: English.
- Per decision: what changed and where, and the observed result of its check (expected versus
  actual), with the exact commands and environment so the lead can rerun them.
- The Transformer Engine lines behind decision 5 and behind "never restore the previous bytes".
- The new evidence file with input and output hashes and per-check results.
- Anything you chose not to do, any place where the code contradicted this brief, and every
  remaining limitation or decision for the lead. Do not commit.
