# 07: Long-sequence two-rank operands qualified and replayed exactly

**What to build:** the structural and arithmetic foundation of the long-sequence two-rank result.
Every value the native run exchanged across a context-parallel boundary is recorded and bound to the
long case, single-GPU replay consumes those values in order and reproduces the native run's loss,
gradients and optimizer state exactly on all four ranks, and the wrong-operand faults refuse.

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

**Blocked by:** 05's spending decision.

Relaxed 2026-11-26 on review `b84469c3` finding F005: this ticket previously also waited on 06's
measured control, which is not a dependency of anything it does. Qualification reads this case's own
recording, restored states, sends and peer reductions, never the one-rank case's times. The control is
required by ticket 08, for the comparison and the attribution, and ticket 08 still cannot close
without it. Whether the two expensive allocations are nonetheless run one after the other is a
submission-time scheduling choice inside the shared quota, not a precondition recorded here.

**Status:** blocked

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
      all fifteen steps on all four ranks, preserving copy-before-consume, inventory exhaustion,
      defined local-send equality, whole-wire peer equality and exact post-step state.
- [ ] A wrong peer, a swapped round, a missing final gradient exchange and an unconsumed operand
      refuse at this shape, naming the rank and the exchange, before any timing is admitted.
- [ ] Formal containment evidence is retained and published: each timed parent's start and stop, its
      ordered cuts, and the copy bounds within each cut, bound to the formal manifest. This closes
      the obligation ticket 03 left open on CPU and pilot evidence only.
- [ ] The native timing reference is collected and sealed without its acceptance values being read
      during price selection.
