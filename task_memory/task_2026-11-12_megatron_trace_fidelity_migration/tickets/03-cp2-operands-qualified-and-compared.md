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

**Status:** in-progress, and criterion 5 is blocked on a scope decision the user owns. Criteria 1 and
3 have formal H800 evidence: fifteen-step recording, CPU qualification and four full-window strict
replays exact for 15 of 15 steps on every rank
(`test_report_2026-11-26_dense_te_cp2_full_window_replay_h800.md`).

Criterion 5, the local compute budget, has now had **two** instruments refused by their own
pre-declared gates: the v1 landmark instrument for its own cost
(`test_report_2026-11-26_dense_te_cp2_elapsed_landmark_pilot.md`, reviews `0cc4bf8d`, `fc0d9140`) and
the v2 observer because the comparison's own uninstrumented control fails the gate
(`test_report_2026-11-26_cp_attention_elapsed_v2_pilot.md`). Review `738ae214` then rejected the
lead's proposed replacement — price the device and label the host component separately — because two
placements sharing one parent aggregate predict steps 3 ms apart once the peer is late. Issue
placement must enter the model. The adopted basis is a per-role device-service price plus a model of
when a rank can issue work, with the marker-free replay aggregates as constraints; if issue timing
cannot be bounded tightly enough, the device result is published and elapsed scheduling is left
explicitly unqualified.

That fallback is the one now in force. The placement-propagation study (`c0ff149b`,
`test_report_2026-11-26_cp2_placement_propagation.md`) propagated every surviving placement through
the production graph and engine and found placement decisive: at fixed device service, issue amount,
peer arrival and policy, the eight-parent chain maximum moves 18.21% on rank 0 and 18.01% on rank 3,
and across the 21 placements per rank that survive the marker-free aggregates the spread reaches
54.4% and 51.4%. The device-compute union moves by less than 0.000001 ms throughout, so the
ambiguity is purely in scheduling. The spread is far outside the 10% native-step target, so **no
point price for the native step is published for this case.** This ticket's numerical deliverable is
therefore the role-level device-service characterization plus labelled conditional ranges, with
native elapsed time explicitly unqualified. No further instrumentation and no new allocation follow
from this; the discriminating evidence would be when the forward issuer can submit dependent work
relative to the first drain return and the peer release, on an actual matched pair with the
protocol's pooling and held-out ordinals. Ranks 0 and 3 are on different pipeline stages and are not
peers, and only ordinal 1 was ever measured.

**The user's decision is required before criterion 5 can be closed as written:** is the deliverable a
device-cost characterization at sequence length 256, an elapsed prediction at 256, or a prediction for
a named training shape? The reviewer holds that 256 is a valid registered target and a legitimate
short-context control, that nothing in the evidence shows a longer sequence would pass, and that only
the third option needs a new registered case with its own CP1 control and qualification. The first
option does not close this ticket as written.

The placement study narrows that question. The first option is reachable now from evidence already on
disk. The second needs one more measurement on an actual matched context-parallel pair — when the
forward issuer can submit dependent work relative to the first drain return and the peer release —
because without it the predicted step is only bounded, not priced. The third needs that same
measurement plus a new registered case.

Criterion 2 closed 2026-11-26 (`test_report_2026-11-26_cp2_operand_refusals.md`). A wrong peer, a
swapped round and a missing final key/value-gradient exchange already refused; an operand restored
into its destination but never waited on did not, because replay retired the receive from the pending
inventory when the exchange was posted rather than when a consumer waited. The receive is now retired
by the shared copy completion, so an unwaited one survives to the exhaustion check and refuses. All
four are pinned against the released manifest and against a small four-rank qualification built from
real BF16 blocks. The negative control against the unmodified implementation fails only the
unconsumed case, which is the intended shape.

Criterion 4 is measured but not closed (`test_report_2026-11-26_cp2_io_outside_timed.md`,
2026-11-26). Coverage, non-vacuity and a failing control all pass, and no exclusion was missing: only
the in-place restore needs an active range, because qualified file loads and staging finish before
the captured step starts and native recording runs in a timing-off audit. Containment passes
everywhere it can currently be observed — all 7,680 copies in the four-rank CPU schedule fall between
their exclusion clock reads and the retained segments reproduce all 320 reported CMD durations, and
all 1,536 bounded copies in the archived H800 pilot slots fall inside their cuts. What is missing is
containment on the **formal** H800 runs: those runs recorded operands and checked strict replay but
did not retain timed CMD event pairs for ranks 0-3 at steps 5-14, and neither a strict replay nor a
summed CMD duration can recover those endpoints. The retention needed is each parent's start and
stop, its ordered cuts, and the copy bounds within each cut, bound to the formal manifest. It costs
no separate allocation and should ride along with the next formal capture.

Also open: the native late-peer diagnostic
(review `bf6c98bb`), whose pairing and device identity are now repaired — all four ranks resolve with
twelve drain and twelve join pairs — but whose policy selection is still withheld because the
captured timestamp uncertainty spans the inequality the rule must decide; and the matched numerical
comparison.

- [x] Native operands for every context-parallel exchange are qualified and bound to this case, and
      replay consumes them in order. Replay copies the qualified payload into the original
      destination tensor or view, preserving its storage, offset, shape, dtype and aliases, and
      orders the copy before the first consuming stream reads it.
- [x] A wrong peer, a swapped round, a missing final gradient exchange or an unconsumed operand fails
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
