# Review request: a `dense_te_cp2` repetition unit does not fit the duration limit, and the cost is the audit, not the operands

Report language: English. Design and evidence review; a decision is needed, not a code audit. Do not
edit any file except your report.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units`, branch
`trace-fidelity-timing-units`, HEAD `1a43d04` plus the uncommitted implementation of review
`a52ba106` in the working tree (read it as it stands; nothing runs against this checkout).
`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`.

Sibling checkouts, read-only: the simulator line
`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator` (same `H`, contains the replay
and audit code named below).

## What is settled

Megatron-Core v0.20.0 trace-fidelity work. The replay timing of a case is a matrix: per logical
rank, one untimed strict state replay and twelve timed commands (three repetitions of
`off`, `on`, `nvtx`, `on_nvtx`). Review `a52ba106` decided this runs as **one strict job plus three
repetition jobs per rank**, each repetition on one node and one physical GPU, bound by digest, with a
registered duration limit that refuses a unit whose predicted elapsed time exceeds it. That decision
is implemented and verified on CPU in this checkout (439 tests;
`T/codex-implement-3134c606-7250-4826-8a46-7a6794c58db5/implementation.md`).

The platform rule that forced it (handbook
`/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md:387-396`): a GPU job whose average
utilization stays below 13% is turned **preemptible after 2 hours** and **closed after 3 hours**.
These replays run at about 4% utilization (measured 0 to 8%). Three of the last four whole-rank
attempts lost a rank this way. The exemption flag exists but by the user's standing rule is used only
on the user's explicit request, which has not been given.

The lead registered the limit as **105 minutes**. That number is the lead's own conservative choice,
not a platform value and not a user decision.

## The problem

- `dense_te_cp1` (two ranks) fits, but barely: the implemented estimates are **55 minutes** per
  strict unit and **104 minutes** per repetition, against the 105-minute limit (verified dry runs for
  both ranks and all four units, see the report's "Final scratch plan").
- `dense_te_cp2` (four ranks) does not. A timed command is about **27 minutes** and a four-mode
  repetition about **116 minutes**, above the limit. The implementer's closing statement refuses to
  plan CP2 and returns the decision to the lead.

## New evidence: where a replay step actually spends its time

The lead assumed the cost was reading the qualified operand blocks (per rank-step, 192 received
blocks, about 15 GB; the strict mode also reads the rank's own 192 sent blocks). Two measurements on
H800 say otherwise.

1. **Concurrent block reads changed almost nothing.** Commit `b66f22a` in the simulator checkout
   reads a step's wanted blocks with one thread per granted CPU (8), entirely before any timed
   interval starts; values and per-block checks are unchanged. The same two-step marker-free timed
   replay of the released two-step pilot operands, before and after:

   | rank | step 1 before / after | step 2 before / after |
   |---|---|---|
   | 3 | 100.4 s / 106.6 s | 73.9 s / 71.9 s |
   | 0 | 137.8 s / 129.3 s | 95.3 s / 85.8 s |

   Jobs `exp-1126-051630-512691` (before) and `exp-1126-072533-964862` (after, node
   `gpu-h800-0178`); different nodes, single runs, cloud-volume cache state not controlled. The lead
   reads this as no established gain.

2. **A profile of the same replay.** Rank 0, two steps, one H800, under `cProfile`
   (`/data/ycfeng/tmp/cp2-reads-20261126/rank0_profile.txt`; steps 96.9 s and 63.3 s, process
   226.8 s including about 65 s of startup). Largest contributions:

   | item | self time | calls |
   |---|---|---|
   | `_hashlib.HASH.update` | 32.5 s (42.9 s cumulative) | 16,870 |
   | `torch.Tensor.cpu` | 18.4 s | 443 |
   | `torch.serialization.load_tensor` | 17.4 s | 511 |
   | `torch.serialization._load` | 15.0 s | 5 |
   | `H/audit_old_dense_work.py:45 _cpu_identity` | 4.6 s (12.2 s cumulative) | 409 |
   | `transformer_engine_torch.fused_attn_fwd` (the real attention compute) | 2.3 s | 512 |

   `H/audit_old_dense_work.py:33 tensor_identity` is 17.2 s cumulative. It copies each tensor to the
   host (`.cpu()`) and SHA-256s it with a canonicalization for subnormals;
   `H/target_dense_replay.py:94` compares replayed weights against reference tensors that are
   `torch.load`ed. So the wall time of a replay step is dominated by **host-side tensor hashing,
   device-to-host copies and loading reference tensors** — the verification machinery — while the
   measured compute is a rounding error. Project rule keeps this hashing outside the measured
   intervals, so it does not corrupt any timing sample; it only consumes the job's wall time, which
   is what the unit limit counts.

## Decision needed

How should the `dense_te_cp2` replay matrix be made executable without the exemption flag, and what
evidence must each unit carry? Options the lead sees:

- **A. Make the audit cheaper without weakening it.** Hash on the device instead of copying to the
  host; load each reference tensor once per job instead of per step; hash the per-tensor blocks
  concurrently. Hard constraint: every recorded digest must stay bit-identical (the subnormal
  canonicalization in `_cpu_identity` exists for a reason), nothing moves into a measured interval,
  and the strict replay's exactness verdict is unchanged. This also widens CP1's one-minute margin.
- **B. Raise the registered limit** to a value still below the platform's 120-minute preemptible
  threshold, with the margin stated. Does not by itself admit CP2 at 116 minutes.
- **C. One job per timed command for CP2 only** (option B of review `a52ba106`), admissible per that
  review only if all four commands of a repetition can be pinned and verified on the same physical
  GPU and node.
- **D. Return to the user for the exemption flag** (user-only decision).

The lead's recommendation is A, with C as the fallback.

Questions:

1. **The highest-value question.** Given a released strict certificate for the same rank, matrix,
   initial state and qualified operands, what verification must each *timed* command still perform
   per step, and what may be done once per unit or dropped? Is a timed command that carries the
   operand qualification but not the full per-step weight-identity audit admissible evidence for the
   5% per-rank and 10% step comparisons, or does each timed command need its own exactness proof?
   Answer against what the receipts and the comparison tools actually bind in this checkout
   (`H/target_dense_timing_matrix.py`, `H/target_timing_release.py`, `H/analyze_target_dense_q6.py`,
   `H/run_target_dense_timing_matrix.py`) and in the simulator checkout's replay and audit code.
2. Is A sound, and which of its three parts preserve every recorded digest exactly? State what must
   be proven on CPU before such a change may be used for a formal matrix (the lead expects a
   digest-equality check against existing released receipts).
3. If A does not bring a CP2 repetition under the limit, choose between B, C and D with reasons, and
   state the admission and placement rules C would need to keep the paired modes inside a repetition
   comparable.
4. Is the 105-minute limit the right form of the rule at all, given that the platform's penalty at
   2 hours is preemptibility rather than closure, and that a preempted unit is now replaceable under
   the review's one-replacement rule? Should the limit instead be expressed against the 2-hour
   threshold with a registered margin?
5. Anything in the implemented unit contract that this change would break.

## Return

A decision with reasons, findings with severity, rules stated precisely enough to be implemented and
tested, and next actions in order. State what you verified by reading source or evidence and what is
inference.
