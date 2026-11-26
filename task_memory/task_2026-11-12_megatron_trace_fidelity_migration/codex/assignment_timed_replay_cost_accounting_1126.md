# Assignment: account for a timed replay command's wall time by caller and by mode, then make the one change that measurement justifies

## Goal

A four-mode repetition unit of `dense_te_cp2` is estimated at about 116 minutes against an effective
105-minute limit, and the lead's first explanation of where that time goes was wrong. Review
`4b948c85` finding F002 requires the cost to be **measured by caller and by mode** before anything is
optimized, and it names one concrete candidate change with an exact equivalence gate.

Deliver, in this order:

1. A wall-time and bytes accounting of a timed replay command, by caller and by mode, that can be
   read off a real run without a profiler.
2. Only if the accounting justifies it, the smallest change it points to, behind the equivalence gate
   below.
3. A handoff for a non-formal GPU measurement that produces a per-rank, per-unit elapsed **upper
   bound** the duration policy can register.

Read
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-4b948c85-08cc-4dd6-af01-1cf250646d1f/review.md`
in the sibling checkout `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units` first;
finding F002 and next actions 2 and 3 govern this work. The 09:30 entry of this checkout's
`progress.md` records which of the lead's earlier claims were wrong and why.

## What the measurement must and must not do

Account separately for at least: startup, source and checkpoint verification; context-parallel block
read, check and staging; pipeline receive load, identity check and copy; live reduction load, copy and
check; and profile flush and artifact sealing. Separate **strict-only** work from work a timed command
performs. Report bytes as well as time.

- Use monotonic enclosing wall clocks and joined worker spans, and device events where a span is
  genuinely device-side. **Do not** sum nested profiler rows: the review showed that doing so gave a
  226.8-second total against a 191-second worker bracket and a 192-second container span, and pooled
  startup, synchronization and step costs into single rows.
- Nothing this instrument does may enter a measured interval. Coarse phase boundaries only; no
  per-tensor counter update inside a measured ordinal. State in your report how you establish that.
- The accounting must be readable from an ordinary run's receipts, not only under a profiler, because
  the bound that matters is full-command elapsed including the profiled modes and the worker's
  publication cost.

## The candidate change, and what is forbidden

The review names one candidate: `dense_reduction_replay.py:313-319` takes **two consecutive
device-to-host snapshots of the same local input**. Validate and reuse one private snapshot if
equivalence holds exactly. Implement it only if your accounting shows it is worth the change, and
only behind the gate below.

Forbidden in this assignment, each for a stated reason:

- **Hashing on the device.** Possible but not established. It would need an actual H800 candidate
  compared to the CPU oracle on identical buffers, a rerun of strict exactness, and proof via event
  ordering and Nsight attribution that no hash or copy kernel enters or overlaps measured compute,
  including non-default consumer streams. Out of scope here.
- **Caching the context-parallel receive working sets.** At about 15 GB per rank-step, fifteen steps
  would need about 225 GB against the unit's 128,000 MiB host allocation.
- **Combining per-chunk digests for one tensor.** Both the raw and the canonical digest are ordinary
  SHA-256 over the ordered byte stream; hashing chunks separately and combining them changes that
  contract. Parallel preparation with ordered updates is permissible, and independent tensors or
  independently specified wire blocks may already be hashed concurrently
  (`audit_old_dense_work.py:114-140`, `context_operand_runtime.py:125-139`).
- **Removing any live check.** In particular the pipeline receive authentication at
  `target_dense_replay.py:84-101` must stay: removing it would admit a wrong activation or gradient.
  The per-step state audit is already absent from the timed path, so there is nothing to remove there.
- **Caching a live comparison result** as if it applied to another computation, and substituting a
  stored reduction output for a reconstructed one.

If you cache loaded reference bytes at all, it must be digest-preserving for an identical, immutable,
verified input and interpretation, bounded in size, keyed by content plus role, rank, ordinal, dtype,
layout and schema, and it must reject stale substitution. A pathname, a size and mtime, or a checksum
taken by an earlier process is not a guarantee of immutability; a cache miss or an ordinary mutable
reopen requires verification of the new bytes.

## Equivalence gate for any digest-producing change

On CPU, run the old and the candidate algorithm on the **same immutable bytes** and compare every
ordered `(shape, dtype, raw_sha256, sha256)` against the existing released tensor identities,
including nested optimizer and state records and wire records. Exercise signed zero, positive and
negative subnormals under the actual CPU flush behaviour, NaN payloads, infinities, scale, dtype,
scalar, empty and non-contiguous views, changed bytes, ordering, and non-mutation of the input.

Two traps the review identified: `audit_old_dense_work.py:33-81` normalizes only the values the CPU
comparison selects with `== 0`, so flushing subnormals indiscriminately is wrong; and
`compare_dense_work_audits.py:8-13` ignores `raw_sha256` for state equality, so a green `exact`
verdict alone does not prove fingerprint compatibility — compare raw bytes on identical snapshots.
Independently produced whole receipt files and undefined backward lanes need not be byte-identical
across runs.

## GPU measurement handoff to produce

The lead will have an operator run this; write it as a procedure, do not run it.

- Cold, full-window elapsed by rank and by mode, under repeated placement and cache conditions, with
  worker overhead included, in **non-formal** runs that are separately admitted and never adopted
  into a matrix.
- The bound is derived from operational elapsed time and its spread — never from a formal target value
  and never from the fastest pilot. Produce bounds for the strict unit as well as each repetition.
- The window is the allocated job: allocation startup, cold child processes, reads and checks, Nsight
  finalization and worker publication; queue delay and post-terminal host release stay outside.
- For an old-versus-new comparison, state the matched conditions required: same rank, runtime,
  placement and cold-cache policy.
- State the GPU count, the expected duration, and what makes the result inadmissible.

## Scope

- Work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `b41b485`, clean. The sibling
  `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units` is **read-only**; it holds the
  review, the unit machinery and the duration policy that will consume your bounds. A separate
  assignment is changing that checkout concurrently — do not depend on its in-progress state.
- Editable: the replay, audit, reduction, context runtime and operand sources under
  `tests/integration/megatron_fidelity/`, and their tests under `tests/unit_tests/`.
- Make no Git commit and write no task record beyond your own report. No GPU job, no platform call, no
  cloud write. New and modified worker-side source files must be world-readable (`umask 022`).
- The simulator tests need `SIMULATOR_HARDWARE_TYPE=H800_SXM` because `nvidia-smi` is absent here.
- Do not read, print or copy any native acceptance timing value; this project keeps them unread until
  the simulator's prices are frozen. Your own wall-time accounting of a replay is not such a value.

## Acceptance

- The accounting is present, is readable from an ordinary run's receipts, and attributes a command's
  elapsed time to the named callers with bytes, demonstrably without touching a measured interval.
  Show it on CPU over a fixture or pilot-scale run, with the residual unattributed time stated rather
  than hidden.
- Any change you make passes the equivalence gate above against the existing released identities, and
  you report the digest comparison explicitly.
- A deliberate decision to change **nothing** is an acceptable outcome if the accounting does not
  justify a change; say so and say what the accounting shows instead.
- The existing CPU suite passes; state the count before and after. The structural replay anchor stays
  **411.97 ms** with 768 transfers and 1,610,612,736 bytes.

## Return

The accounting design and what it showed, by caller and by mode. Whether you changed anything and
why. The digest comparison results in full. The GPU measurement procedure. What remains unresolved,
and anything in F002's correction list you could not do, with the reason.
