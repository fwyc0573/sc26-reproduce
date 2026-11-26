# Assignment: the late-peer reader refuses every invocation of a clean native run; find out why and make the ownership criterion correct

## Goal

The four-rank native late-peer diagnostic ran successfully on an H800 node and its reader refuses all
of it. Establish from the preserved profiles what the reader is actually seeing, then make
`late_peer_profile.extract()`'s ownership criterion state the truth about this experiment — so that
the reader either produces a categorical verdict per rank from these same profiles, or refuses with a
reason that is a real property of the experiment rather than an artefact of the criterion. No new GPU
run is authorized or needed.

## What happened

Job `exp-1126-130800-906245`, marker `20261126latepeer01`, node `gpu-h800-0083`, four H800,
`Succeeded`, created 05:08:00Z and finished 05:10:43Z. Receipt `owner_exit_code 0`,
`freeze_released true`, `source_hashes_unchanged true` over 1,827 digests, one replica, exit 0,
restart count 0. No cleanup, preemption, eviction or termination event. Profile inventory has ranks 0
to 3 and its `plan_sha256` matches the receipt's `matrix_sha256`. Each rank produced a 14.5 to 15.0 MB
`.nsys-rep` and a 43 to 46 MB SQLite, plus its own NCCL initialization log (`NCCL version
2.28.9+cuda13.0`, `Connected all rings` five times each). `native.log` shows
`TARGET_NATIVE_CAPTURE ... 0/1/2/3` for all four ranks and training reaching iteration 8. So the
capture itself is sound.

`report_late_peer.py` runs deterministically: its output recomputed from the witness alone is byte
identical, and the sealed witness digest is
`ac9cec95b258a521424f1fecdb044338876fc469e19071edacb02630dcecd741`. Its result is **no selection on
every rank**, reason `unowned or foreign launch`, two matched triples per rank, sham not evaluated,
`rank_agreement false`, `serial_policy_qualified false`.

The executor then located the mechanism without changing any source.
`late_peer_profile.extract()` requires every device activity inside an invocation's sample to agree
with that invocation on `launch_tid`, `cmd_uid` and `op`. In fact **every** sample contains exactly
one kernel whose `cmd_uid` belongs to a different `cmd_trace`. Twelve of twelve samples on every
rank. Where that one kernel sits, per rank:

| rank | inside `post` + `group_end` | inside a `lane` | outside any NVTX scope |
|---|---:|---:|---:|
| 0 | 3 | 5 | 2 |
| 1 | 9 | — | — |
| 2 | 4 | — | — |
| 3 | 8 | — | — |

(For ranks 1 to 3 the executor reported only the `post` + `group_end` count out of 12; derive the rest
yourself.) All 48 invocation rows are therefore unresolved and all 8 triples are rejected.

## Preserved inputs

- Raw profiles and sidecars, copied read-only from the cloud volume:
  `/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` (227 MB, four `.nsys-rep`, four SQLite, sidecars).
  Re-read them with `report_late_peer.py --profiles <dir>`; the plain documented invocation reads
  `plan.cloud_directory`, which is not mounted on this host.
- Plan, submission receipt and profile inventory, written by the launcher into
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`:
  `target_dense_te_cp2_late_peer_{plan,submission,profiles}_20261126latepeer01.json`.
- The executor's own diagnosis scripts and their output, read-only evidence you may reuse or redo:
  `/data/ycfeng/tmp/cp2-latepeer-20261126/{diagnose_unresolved.py,diagnose_foreign.py,diagnose_foreign_rank0.json,...rank3.json}`,
  plus `witness.json`, `witness_stdout.json`, `witness_recompute_stdout.json`.
- The frozen spec `tests/integration/megatron_fidelity/frozen_cases/late_peer_trials.json` and the
  operator documentation `tests/integration/megatron_fidelity/LATE_PEER.md`.

## Approach

1. **Diagnose before changing anything.** For each of the three observed placements, and on more than
   one rank, establish from the SQLite what that one foreign-`cmd_uid` kernel actually is: which
   `cmd_trace` owns it, which stream and correlation it carries, its operation, its launching thread,
   and whether it is the group-end kernel of the batched post, a kernel of a neighbouring lane, or
   something else entirely. Say which of these the data supports and which it does not.
2. **Then decide the criterion.** State the ownership rule that correctly expresses "this device
   activity belongs to this invocation" for this instrument, and implement it. If part of the current
   triple test (`launch_tid`, `cmd_uid`, `op`) is the wrong test rather than a too-strict one, say so
   and replace it; if a kernel genuinely does not belong to the invocation, the sample must exclude it
   rather than the invocation being thrown away — provided excluding it cannot hide the landmark.
3. **Re-read the preserved profiles** with the corrected reader and report the outcome.

## Hard constraints

- **A relaxation that merely admits the refused rows is not acceptable.** Do not add a fallback,
  tolerance or special case whose justification is that the refusal goes away. Every rule change must
  follow from what you established in step 1. If the honest conclusion is that this run cannot decide
  the question, report that and state exactly what a next native run must change; a justified refusal
  is a valid deliverable.
- The release landmark is unchanged: it is the **receiver's** NCCL-stream group-end launch, device
  activity, event record or matching wait. Never the sender's post, and never the return of the host
  wait.
- The decision table is unchanged: `ready-stream`, `queue-held`, held from the post, host issue held
  at the drain, else no selection with a stated reason.
- Every result still sets `serial_policy_qualified=false`. The reader still emits no role price, no
  gap price, no link estimate, no slowdown, no residual and no step-time target. Keep it that way.
- The witness must stay self-contained and recomputable: `--recompute` on a witness produced by the
  corrected reader must reproduce its output byte for byte.
- Do not weaken `verify_design`, the sham condition, or the requirement that the designated peer is
  the only process that waits.
- New and modified worker-side source files must be world-readable (`umask 022`). The previous
  implementation left eleven files and the frozen spec at mode `0600`, which made
  `target_dense_timing_matrix.verify_readable` refuse the job until the executor ran `chmod a+r`.
- Return to the lead, rather than deciding yourself, if the diagnosis turns out to need a change to
  the landmark definition itself or to which NVTX scope owns the batched post's group-end work.

## Scope

- Work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD `582e2a6`, clean except four untracked `execution.json` files
  from earlier delegations. The late-peer implementation is the ten files added by request
  `00f29975`, described in
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-00f29975-*/implementation.md`.
- Editable: the late-peer sources and their tests under `tests/integration/megatron_fidelity/` and
  `tests/unit_tests/profiler/`, plus `LATE_PEER.md` when the operator procedure changes. Leave the
  frozen spec's experimental values alone unless the diagnosis requires a change, in which case
  state the reason prominently.
- Make no Git commit and write no task record; the lead commits and archives.
- No GPU job, no cloud write, and no deletion or move of the preserved profiles.

## Acceptance

- A diagnosis of the foreign-`cmd_uid` kernel grounded in the SQLite, covering all three placements
  and more than one rank, distinguishing what you verified from what you infer.
- The corrected ownership criterion implemented, with CPU tests that fail against the old criterion
  and pass against the new one, including a case that keeps a genuinely foreign launch out.
- The corrected reader re-read over `/data/ycfeng/tmp/cp2-latepeer-20261126/profiles`, exiting 0,
  with `--recompute` byte identical, and its categorical outcome per rank reported: either a verdict
  with its matched trial count and sham result, or a refusal whose reason is a true statement about
  the experiment.
- The existing CPU test suite for this instrument still passes.

## Return

The diagnosis, the rule you implemented and why, the files changed, the exact commands and their
observed results, the reader's categorical outcome, and what remains unresolved. Report no profiler
timestamp, duration, role time or step time: the lead keeps timing values unread until the
simulator's inputs are frozen. Categorical verdicts, counts and digests are fine.
