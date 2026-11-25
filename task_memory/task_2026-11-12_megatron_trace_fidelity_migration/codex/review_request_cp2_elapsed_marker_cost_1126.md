# Review request: how to obtain elapsed role prices for `dense_te_cp2` when the landmark instrument itself adds 22% to 60% to a parent

Report language: English. Design and evidence review; a decision is needed, not a code audit. Do not
edit any file except your report. Review the fixed state `88cba35` of branch
`trace-fidelity-cp2-simulator`; an implementation task edits the working tree in parallel, so read
sources through Git objects (`git show 88cba35:<path>`), not the working files.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`.
`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`,
`L` = `/data/ycfeng/tmp/cp2-elapsed-20261126` (pilot evidence, read-only).

## Background

Megatron-Core v0.20.0, case `dense_te_cp2` (four ranks, pipeline parallel 2, context parallel 2,
`p2p`, Transformer Engine 2.20.2, BF16, H800, `CUDA_DEVICE_MAX_CONNECTIONS=1`), ticket
`T/tickets/03-cp2-operands-qualified-and-compared.md`.

- Your review `0cc4bf8d` (`T/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`) found the
  case host-bound and required (F001) that role prices come from **elapsed time between observed
  boundaries** in an unprofiled, operand-qualified one-GPU replay instead of GPU-active unions.
- Your review `bf6c98bb` (`T/codex-review-bf6c98bb-caa2-46a2-921d-4576b792e88d/review.md`) allowed
  the full-window price acquisition to run before the late-peer mechanism is selected **if the
  instrument retains policy-independent raw boundaries** (post, local issue and device boundaries
  especially of `partial.0`, pre-drain readiness, copy completion, first use, corrections, join,
  parent envelope, exposed I/O).
- The instrument is commit `6dc97a3` (merged as `5f3dba4`): `H/context_attention_landmarks.py`
  (collector; one `torch.cuda.Event.record` plus a host `perf_counter_ns` per mark; some marks are
  placed by `sys.monitoring` LINE callbacks at pinned Transformer Engine lines),
  `H/report_attention_landmarks.py` (`--conservation`, `--intrusion`),
  `H/run_attention_landmark_pilot.sh`. Implementer report:
  `T/codex-implement-9abf3080-c74e-41cc-bfc7-457813ba984f/` if present in the tree, otherwise the
  commit message of `6dc97a3`.

## The pilot (one H800, two measured steps, ranks 3 and 0)

Job `exp-1126-051630-512691`, node `gpu-h800-0146`, Succeeded, 15 minutes. For each rank: one
replay with landmarks and one marker-free control with the same operands. Files in `L`:
`rank{3,0}_attention-landmarks.json` (sidecar), `rank{3,0}_conservation.json`,
`rank{3,0}_intrusion.json`, `report.md`, `analysis.json`.

Observations (not interpretations):

1. All business reports passed. Conservation: 8 of 8 parents admitted on each rank, none refused,
   largest remainder 0.0 ms. Exposed wait 0 ms in every parent.
2. Parent durations, marked against marker-free (same exclusion of replay I/O), milliseconds:

   | Rank | Phase | Marked median | Marker-free median | Difference min / median / max | Relative |
   | --- | --- | --- | --- | --- | --- |
   | 3 | forward | 63.67 | 50.61 | 11.19 / 13.11 / 14.88 | 22% to 28% |
   | 3 | backward | 61.27 | 41.23 | 17.96 / 19.62 / 21.56 | 39% to 54% |
   | 0 | forward | 69.21 | 49.75 | 10.88 / 19.46 / 31.08 | 22% to 60% |
   | 0 | backward | 61.94 | 42.25 | 19.37 / 19.44 / 20.02 | 43% to 48% |

3. Marks per parent: 632 (rank 3 forward), 626 (rank 0 forward), 1,042 (backward, two threads).
   Every mark carries a device stamp. Difference divided by mark count: 17 to 23 µs per mark in 14
   of 16 parents; 43 and 50 µs in the first two forward parents of rank 0 (the two largest
   differences).
4. Most marks are not role boundaries: per forward parent 16 invocations carry 32 each of
   `block.start`, `exchange.start/end`, `validation.start/end`, `post.issue/return`,
   `restore.start/end`, `io.start/end`, `preload.local/resumed`, `peer.ready`, `partial.start/use`,
   `correction.start/use/end`, and 96 each of `drain.start/end`, `peer.local/resumed`.
5. The marker-free control parents (forward about 50 ms, backward about 41 to 42 ms) are close to
   the native four-rank command times of the same case (`forward_step` 51 to 57 ms,
   `backward_step` 41 to 48 ms from the earlier native capture).
6. Example of one marked forward parent on rank 3 (79.6 ms including replay I/O 9.2 ms and replay
   validation 2.8 ms): setup 6.1, `partial.0` 5.1, `partial.1` 5.2, `correction.0` 1.9,
   `correction.1` 5.3, between attention invocations 34.3, before 2.0, finish 2.6, after 4.2.
   GPU utilization of the job averaged 3.8%.

The lead's reading: the cost is roughly proportional to the number of marks (about 20 µs each), so
the marked run's role durations are inflated unevenly (roles with many marks most) and **the marked
run is refused as timing evidence**. The accounting identity and the boundary inventory work.

## Decision needed

How should elapsed role prices be obtained so that they are admissible for the 10% step-time
comparison of the four-rank native run? Options the lead sees:

- **A. Lighter instrument.** Host-clock stamps only (no CUDA event, no stream lookup, no native
  thread id call per mark) at the boundaries that delimit roles and that the late-peer mechanisms
  need; a device stamp only where a device completion is itself the quantity (for example the
  join, the copy completion, the first device start of `partial.0`); replay-internal boundaries
  (validation, restore, I/O) measured as excluded intervals with the minimum number of stamps. A
  predeclared intrusion gate against the marker-free control decides admission.
- **B. Marker-free parent as the total, marked run only for proportions.** Role prices are the
  marker-free parent time distributed by the marked run's role shares.
- **C. Subtract a calibrated cost per mark.**

The lead's recommendation is A with the marker-free control kept as the gate, and to reject B and
C: both rescale or correct measured values by a derived factor, which the project rules forbid
without the user's explicit authorization, and observation 3 shows the cost per mark is not
constant.

Questions:

1. Is the recommendation sound? If not, what is the admissible method?
2. In this host-bound regime, which boundaries need a device stamp and for which is the issuing
   thread's host clock the correct clock? Please name the minimal set that both prices the roles
   (`setup`, `partial.0`, `partial.1`, `correction.0`, `correction.1`, join, the interval between
   invocations) and keeps the policy-independent boundaries your review `bf6c98bb` requires, so
   that one full-window acquisition serves every candidate late-peer mechanism.
3. What intrusion gate should be predeclared (statistic, threshold, per parent or per role), given
   that the acceptance criterion at stake is 10% on step time and that the pilot has only four
   parents per phase per rank? Should the gate also compare against the native command times, and
   if so how without turning a native target into a fitted quantity?
4. Observation 5: is agreement of the marker-free replay parent with the native command time
   usable as evidence that the replay is a faithful elapsed-time source, or is it a coincidence to
   guard against (the replay excludes real NCCL and the peer)? What check would settle it?
5. Does the present sidecar (see `L/rank3_attention-landmarks.json`: per event `boundary`,
   `invocation`, `block`, `host_ns`, `tid`, `stream`, `offset_ms`; per parent `command_io`,
   `wait_exposure`, `local_joins`) already retain everything your item 3 of `bf6c98bb` asks for,
   apart from the intrusion problem? Name anything missing.
6. Anything in the collector that would bias elapsed prices even after the mark cost is removed
   (for example LINE monitoring left enabled on the two Transformer Engine code objects, the
   patched `torch.cuda.stream`, `record_event` and `wait_event` wrappers, or the event pool growth
   during warm-up that probably explains the two 43 to 50 µs parents).

## Return

A decision with reasons, findings with severity, the minimal boundary set, the gate, and the next
actions in order. State what you verified by reading source or data and what is inference.
