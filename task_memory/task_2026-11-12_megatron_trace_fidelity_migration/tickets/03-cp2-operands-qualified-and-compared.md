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

Decisions carried over from the design review of operand qualification (`codex-review` `465b591b`,
verdict sound with changes; adopted 2026-11-25; details in `design_context_parallel.md`, section
"Operand qualification of context-parallel exchanges"):

- The native run records every sent block and the identity of every completed receive. Replay copies
  the qualified block into the original destination and makes the library's own wait order the
  consuming GPU stream after that copy; a copy that merely returned on the host is not ordered before
  a consumer on another stream.
- Two equality rules, not one. Between native sender and native receiver every byte must agree.
  Between the native run and replay, a locally computed send is compared on the bytes the arithmetic
  defines; the half of the final key/value-gradient block that the receiver overwrites is allocator
  residue, differs between correct runs, and is excluded for exactly that rank, role and round.
- Compute budgets are attributed by the role of each GPU launch (which block of which invocation it
  belongs to), not by the host interval between a post and a wait: the library waits on the same
  exchange twice in backward, and in forward two streams work inside one host interval.
- The audit admits two context-parallel ranks in two distinct ways: a native run with the registered
  recorder active, or a replay bound to a qualified operand manifest. The structural capture of
  ticket 02 qualifies neither.
- GPU order: a one-GPU test of the stream-ordered copy, then a short four-GPU native pilot with
  qualification and replay of one even and one odd rank, and only then the full fifteen-step operand
  run. The full run stores about 0.98 TB; the pilot measures writer capacity first and is never
  promoted to a formal receipt.

Decisions after the first real diagnostic profile (`codex-review` `0cc4bf8d`, verdict
`changes_required`; adopted by the lead 2026-11-26, recorded in `requirements.md`):

- The case is bound by the host: the GPU is busy for about 7% of a native forward command. A node
  priced with the union of GPU-active intervals loses the host time between launches. The price a
  node contributes to the schedule is therefore the elapsed time between observed boundaries on the
  path the work takes, measured in a dedicated operand-qualified replay without the profiler. The
  profiled diagnostic replay still supplies the role of every launch, the issue order, the streams
  and the overlap evidence; GPU-active unions remain a separate reported observable.
- One rank's forward attention work is composed serially in issue order when the run's bound
  evidence shows no overlap between the two lanes (0 of 128 invocations overlapped in the pilot).
  The rule belongs to the measured regime, and a late peer release must be tested before it is
  relied on.
- No budget is frozen from GPU-active unions. No factor is fitted to native durations.

**Blocked by:** 02, and 01's published measurement.

**Status:** in-progress — criteria 1 and 3 have formal H800 evidence: fifteen-step recording, CPU qualification and four full-window strict replays exact for 15 of 15 steps on every rank (`test_report_2026-11-26_dense_te_cp2_full_window_replay_h800.md`). Open: refusal cases against the formal manifest (criterion 2); the elapsed-time price measurement, whose first instrument was refused for its own cost (`test_report_2026-11-26_dense_te_cp2_elapsed_landmark_pilot.md`, reviews `0cc4bf8d`, `fc0d9140`); the native late-peer diagnostic (review `bf6c98bb`); the matched numerical comparison.

- [x] Native operands for every context-parallel exchange are qualified and bound to this case, and
      replay consumes them in order. Replay copies the qualified payload into the original
      destination tensor or view, preserving its storage, offset, shape, dtype and aliases, and
      orders the copy before the first consuming stream reads it.
- [ ] A wrong peer, a swapped round, a missing final gradient exchange or an unconsumed operand fails
      before any timing is admitted, naming the rank and the exchange.
- [x] Loss, gradients and optimizer state after replay match the native run for this case, so the
      compute being timed is the compute the native run did. The loss returned by each last-stage
      step is compared directly, and every defined byte of every locally computed send is compared
      at the exchange where it is sent.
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
