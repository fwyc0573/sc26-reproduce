# 03: CP2 operands qualified and compared

**What to build:** the numerical result for the two-rank context-parallel case. Single-GPU replay must
receive the same values the native run exchanged, the matched-work audit must accept the
context-parallel shape, and the per-rank comparison must be published and either pass its thresholds
or carry a diagnosis.

Ticket 02 makes the exchanges visible and predictable. That is not enough to time them honestly.
Replay runs one GPU standing in for the whole world, so a rank that receives a key/value block or a
gradient block from a context-parallel peer has no source for it. The established mechanism for this
is operand qualification: the native run records the values crossing a boundary, bound to the case,
and replay fills the receive buffer with the qualified value and checks its identity before the next
consumer reads it. Pipeline receive buffers already work this way; context-parallel key/value and
gradient blocks have no equivalent. Recording a placeholder and lifting the audit guard would produce
timings for work that never happened, which the matched-work acceptance rule exists to prevent.

The work audit currently rejects two context-parallel ranks outright, so it needs to admit the shape
on the basis of real qualified operands rather than by relaxing the check. Operand recording and
replay input/output must stay outside the timed compute interval.

**Blocked by:** 02.

**Status:** ready-for-agent

- [ ] Native operands for every context-parallel exchange are qualified and bound to this case, and
      replay consumes them in order, checking identity before the first consumer reads the buffer and
      restoring the original destination buffer afterwards.
- [ ] A wrong peer, a swapped round, a missing final gradient exchange or an unconsumed operand fails
      before any timing is admitted, naming the rank and the exchange.
- [ ] Loss, gradients and optimizer state after replay match the native run for this case, so the
      compute being timed is the compute the native run did.
- [ ] Operand recording and replay input/output are demonstrably outside the timed interval, with the
      evidence shown rather than asserted.
- [ ] The matched per-rank numerical report is published under the established protocol for every
      rank and repetition, with absolute and relative errors, untrimmed samples, and no averaging
      across cells. A failed cell is reported as failed.
- [ ] Any failure is attributed, using ticket 01's control, to either the Transformer Engine baseline
      or the context-parallel addition. An unattributed failure does not close this ticket.
