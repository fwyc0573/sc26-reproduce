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

This is also the first shape in the plan where two ranks of one pipeline stage wait on each other
inside attention. The registered Transformer Engine cases fail on exactly that: native compute streams
overlap while same-stage ranks wait, and a one-GPU replay shows none of it (up to 7.931 ms against
0.000 ms). Ticket 01 has one rank per stage and cannot show it, so this ticket is where the risk is
first measured. Expecting it here is an inference from that diagnosis, not a measurement.

The simulator schedules each attention invocation from explicit local compute budgets, which ticket
02 leaves as placeholders. This ticket has to supply them. Decisions carried over from the ticket 02
simulator review (`codex-review` `d5510b05`, Part B; adopted 2026-11-25):

- Budgets are measured on the operand-qualified two-rank replay of this case, one logical rank on one
  H800. Ticket 01's one-rank-per-stage control qualifies the Transformer Engine baseline and the
  measurement overhead only; its durations are not block prices, are not scaled by two, and the
  native parent interval is never reduced by modelled communication to obtain them.
- GPU activity is attributed to rank, pass, invocation and block role in a diagnostic replay kept
  separate from the low-intrusion timing window. Backward local work is split where Transformer
  Engine splits it: the partial through the local query-gradient update comes before the wait on the
  current exchange, the key/value-gradient correction after it.
- Start with pooled medians per rank/stage, pass and block role, and place non-attention work where
  it occurs: before the first post, between invocations, after the final join. Placing the whole
  remainder at parent entry is not accepted for a numerical claim unless a held-out comparison shows
  the exposed waits unchanged. Split further only when held-out evidence requires it.
- Budgets are frozen independently of the native cells used for acceptance.

**Blocked by:** 02, and 01's published measurement.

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
- [ ] The attention strategy's local compute budgets are measured on the operand-qualified replay,
      attributed by pass and block role, placed at their real boundaries, and frozen before the
      acceptance comparison; the report states their source and that no native parent interval or
      modelled communication entered them.
- [ ] The matched per-rank numerical report is published under the established protocol for every
      rank and repetition, with absolute and relative errors, untrimmed samples, and no averaging
      across cells. A failed cell is reported as failed.
- [ ] The report gives, per rank and repetition, the native and replay difference between GPU activity
      and the union of active intervals, set beside ticket 01's values and the registered Transformer
      Engine cases' values, and states whether same-stage waiting is present.
- [ ] Any failure is attributed, using ticket 01's control, to either the Transformer Engine baseline
      or the context-parallel addition. An unattributed failure does not close this ticket.
