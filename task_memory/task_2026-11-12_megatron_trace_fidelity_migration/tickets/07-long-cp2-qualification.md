# 07: Long-sequence two-rank operands qualified and replayed exactly

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-07 | Rebased the dependency on `MG` and this ticket's own readiness/budget prerequisites; Ticket01 is historical and 05b is not a blocker. |
| 2026-12-03 | Bound the blocker and sealed-native requirement to the approved empirical route; preserved exact all-eight-rank qualification and transferred containment. |

**What to build:** the structural and arithmetic foundation of the long-sequence two-rank result.
Every value the native run exchanged across a context-parallel boundary is recorded and bound to the
long case, single-GPU replay consumes those values in order and reproduces the native run's loss,
gradients and optimizer state exactly on all eight ranks, and the wrong-operand faults refuse.

**Geometry, corrected 2026-11-27 on review `c08c7635` finding F005.** "Two-rank" in this ticket means
two context-parallel ranks per pipeline stage. The case has four pipeline stages, so the world is
eight: logical ranks 0 to 7 in four context-parallel pairs, `[0, 1] [2, 3] [4, 5] [6, 7]`. Every
"all ranks" below means all eight. Ticket 05's memory screen replays only ranks 0, 2, 4 and 7; that
is a sampling rule for a memory question and does not carry over to this ticket.

**Which kernel, decided 2026-11-27** (issue I003, "The decision"). If the exact replay in this ticket
is obtained with the deterministic attention setting, it qualifies that configuration only. It does
not stand in for the default configuration, and ticket 08 may not publish a default-configuration
pass on the strength of it.

This is ticket 03's work at the shape that matters. The mechanisms are already built and have formal
evidence at sequence length 256 — interception, directed endpoint identity and matching, group
resolution, paired operand qualification, stream-ordered restoration, the refusal machinery, launch
attribution and the point-to-point exchange graph. None of them is to be reimplemented. What must be
re-established is everything that depends on the shape or on the identity of this case.

The reason re-establishment is not a formality: the qualification binds the resolved target
arguments, the Transformer Engine backend, layout and connection setting, and the batched-versus-direct
transport route. A different sequence length can change which backend Transformer Engine selects and
which transport route it takes, and a changed route refuses the old qualification rather than
inheriting it. Group membership, round structure, actual wire extents and dense reduction membership
must come from the formal simulator at this shape, not from the short case.

This ticket also collects the evidence that ticket 03's criterion 4 never obtained on formal
hardware: each timed parent's start and stop, its ordered cuts, and the copy bounds within each cut,
bound to the formal manifest, so that operand recording and replay input/output are demonstrably
outside the timed interval on a formal run rather than only on CPU and archived pilot slots. It costs
no separate allocation and rides along with the capture.

The native timing reference is collected and sealed in this ticket, because the replay matrix
planner needs that release. Its acceptance values are not read while prices are being chosen; that
separation is what makes the next ticket's comparison meaningful.

**Blocked by:** `MG` (the Phase M legacy gate and shared source freeze), plus this ticket's own
source, operand-readiness, containment and separately staged budget prerequisites. It does not depend
on 05b and does not wait for the CP2 transport price. The 2026-12-03 empirical contract decision
removes physical-clock/complete-mechanism and bounded-width prerequisites only for the empirical route;
it does not waive any source, operand, containment or strict numerical criterion below. The native
values stay sealed until method, prices, assumptions and predictions are frozen; merely validating
prices before comparison is insufficient.

Relaxed 2026-11-26 on review `b84469c3` finding F005: this ticket previously also waited on 06's
measured control, which is not a dependency of anything it does. Qualification reads this case's own
recording, restored states, sends and peer reductions, never the one-rank case's times. The control is
required by ticket 08, for the comparison and the attribution, and ticket 08 still cannot close
without it. Whether the two expensive allocations are nonetheless run one after the other is a
submission-time scheduling choice inside the shared quota, not a precondition recorded here.

**Status:** blocked pending `MG` and this ticket's own readiness/budget prerequisites.

- [ ] Group membership, rounds, actual wire extents and dense reduction membership for the long
      two-rank case are captured and predicted from the formal simulator at this shape, with the
      short case's structural evidence explicitly not reused.
- [ ] One fifteen-step formal operand store is recorded and reused across ranks and repetitions
      under one initialization and one set of batch and work identities, with pinned sources and
      released hashes. The five warm-up steps are really run: starting at the sixth measured step
      without that history is not equivalent.
- [ ] Every initial state, pipeline boundary, reduction operand, context-parallel send, completed
      receive and returned loss is CPU-qualified. Each two-member reduction carries both
      participants' inputs, because each single-GPU replay rebuilds the reduction from its own live
      gradient and the peer's stored one. A hash in place of remote data, or injecting the saved
      reduced output, does not establish matched work.
- [ ] One exact strict replay per logical rank reproduces loss, gradients and optimizer state for
      all fifteen steps on all eight ranks, preserving copy-before-consume, inventory exhaustion,
      defined local-send equality, whole-wire peer equality and exact post-step state.
- [ ] A wrong peer, a swapped round, a missing final gradient exchange and an unconsumed operand
      refuse at this shape, naming the rank and the exchange, before any timing is admitted.
- [ ] Formal containment evidence is retained and published: each timed parent's start and stop, its
      ordered cuts, and the copy bounds within each cut, bound to the formal manifest. This closes
      the obligation ticket 03 left open on CPU and pilot evidence only.
- [ ] The native timing reference is collected and sealed without its acceptance values being read
      during price selection.
