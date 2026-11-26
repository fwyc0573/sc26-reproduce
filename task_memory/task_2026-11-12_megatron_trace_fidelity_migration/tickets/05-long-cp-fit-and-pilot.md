# 05: Long-sequence fit screen and spending decision

**What to build:** the evidence that decides whether the long-sequence context-parallel case can be
run at all, and at what shape — before any terabyte-scale recording is authorized. At the end of this
ticket the project either proceeds to tickets 06 to 08 at a named shape, proceeds at a reduced shape,
or stops with the specific missing bound named.

The user decided that sequence length 256 does not represent real training and that context
parallelism is to be calibrated at no less than 2048 tokens per context-parallel rank. The first
target is therefore total sequence 4096 at two context-parallel ranks. Nothing about that shape is
measured yet: not whether it fits in device memory, not whether single-GPU replay of it fits, not
what a 32 MiB peer transfer costs, and not whether the two attention lanes of one rank still fail to
overlap. Four separate mechanisms in the harness also refuse a new case name today, so "register a
case and run it" is not yet true.

The order matters because the expensive thing is the operand store, estimated at about 1.35 TB for
the long two-rank case against 0.98 TB at 256. A short native run can disqualify a shape for a few
GPU-minutes. It cannot establish that replay of that shape fits, that a price can be produced and
consumed, or that the predicted step is insensitive to what is still unknown. Those are the three
things that must be true before the store is written.

**Three facts that make this ticket necessary, each verified on review `d682dd8d`:**

- Single-GPU replay stages every receive for a step on device before compute. At 4096 that is
  192 transfers of 32 MiB, about 6 GiB per rank, against 0.375 GiB at 256. At 256 the second strict
  iteration had already reserved about 74 GiB on an 80 GiB H800. So native memory is the wrong
  admission test for replay: a short native success can authorize a store for a replay that cannot
  run.
- The analytical point-to-point cost table for two ranks on one node holds 2 KiB and 10 MiB. A
  32 MiB transfer is past its last point, so the 0.39 ms it returns is an extrapolation, not a
  measurement. The 32 MiB row that exists nearby belongs to the all-reduce table. Every placement
  would agree around the same wrong number, in an unknown direction.
- The budget producer emits GPU-active unions and its own reader refuses that format for exactly
  the reason the price rule was revised. So there is currently no producible price that formal
  acceptance can consume, independently of how busy the device turns out to be. Renaming the
  header passes the first guard and fails the second.

**Blocked by:** None (can start immediately; the registration and contract work is CPU-only).

**Status:** in-progress — waiting on a GPU allocation. Everything that can be done on CPU is done as
of 2026-11-26 (commits `3501e48`, `d86f4ce`, `321e3d8`; 531 tests verified by the lead plus the 15
Gloo exchange tests on the host). The first criterion passes. The second passes for every path that
can resolve today. The price basis for the third is chosen. The fit screen route for the fourth is
built and its artifacts are demonstrably refused by every formal consumer, but **no rung has been
measured**, so there is no fit verdict. The first rung needs about 19 GPU workers at a peak of four
H800 cards and roughly 4.2 GPU-hours.

**The lead's pre-measurement estimate of the fit, 2026-11-26.** This is arithmetic on the observed
short-case figures, not a measurement, and the screen below is what decides. It is recorded here
because it predicts that the model must shrink and so shapes what the screen should try first.

Observed at sequence 256, single-GPU strict replay, rank 0 after the second optimizer iteration:
59,471 MB allocated, 72,596 MB maximum allocated, 73,962 MB maximum reserved, against an 80 GiB card
(85,899 MB in the same units). The 13,125 MB jump at the second iteration is almost exactly one
fp32 gradient copy for this stage's 3.44e9 parameters, which is what each single-GPU replay needs to
rebuild the two-member reduction from its own live gradient and the peer's stored one. Subtracting
the shape-dependent parts leaves about 71,623 MB of parameter, optimizer and reduction state, which
does not change with sequence length.

At sequence 4096 two terms grow. Staged receives go from 403 MB to 6,442 MB per rank per step,
because the block payload is 2 MiB at 256 and 33.55 MB at 4096 — the same payload model reproduces
the review's 386.5 GB context-parallel send total exactly. Activations go from about 570 MB to about
9,127 MB for sixteen layers and two live microbatches, with the attention score matrix excluded
because fused attention does not materialize it.

| layers (total) | stage-0 parameters | estimated allocated | estimated reserved | margin |
| --- | --- | --- | --- | --- |
| 32 | 3.43e9 | 87,193 MB | 88,833 MB | **-2,933 MB** |
| 30 | 3.23e9 | 82,193 MB | 83,739 MB | 2,160 MB |
| 28 | 3.03e9 | 77,193 MB | 78,645 MB | 7,254 MB |
| 26 | 2.83e9 | 72,194 MB | 73,552 MB | 12,348 MB |

So the present 32-layer model is expected to exceed the card by about 3 GB in single-GPU strict
replay at 4096, and 28 layers is expected to fit with about 7 GB of margin. Each layer removed from
each stage frees about 5,000 MB. The estimate does not model fragmentation, communication buffers,
kernel workspace or the extra cost of the profiled modes, all of which push the wrong way, and the
activation coefficient is a heuristic. Treat 32 layers as expected to fail, 28 as the first shape to
try, and let the measurement decide. Depth is reduced symmetrically on both stages in both cases,
under new names, and nothing else about the workload changes.

The decision thresholds are declared here, before the data exists, and may not be revised after
seeing it:

- **Fit:** two complete optimizer iterations in every mode that will actually be run — native
  timing-off, native profiled, and single-GPU strict replay with real preload and checking — on
  stage 0 and on the last-stage odd rank, reporting allocated, reserved and board memory at the
  second iteration's peak. **Specified further on 2026-11-26: each mode is run twice and every
  repetition must fit.** The original wording asked for "a stated allowance for mode variation", and
  there is no honest source for such a number: an allowance exists only to extrapolate from a
  measured mode to an unmeasured one, and the screen measures every mode. The real residual concern
  is run-to-run variation within one mode, from fragmentation and allocator nondeterminism, and
  replication measures that directly instead of guessing it. Two repetitions of a mode that straddle
  the card is an indeterminate result for that rung, which advances the ladder; it is not a pass.
  This is stricter than the original wording, and no measurement existed when it was written.
- **Regime screen:** per rank and phase, owned compute union clipped to the same parent's elapsed
  duration on an aligned clock, measured separately for native and replay. At or above 95% admits a
  device-service price model as a candidate; below it, the elapsed-boundary price stands. This is a
  screen, not proof, and the clipping must be on one clock from one run.
- **Spending gate:** the conservative width of the predicted whole step, `(largest - smallest) /
  smallest` across defensible bounds on issue timing, peer release, lane behaviour and link cost,
  including measurement uncertainty, must be at or below 5%. That reserves headroom against the 10%
  step target; it does not certify that the interval contains the truth. A bound that was not
  measured counts as unknown, not as zero.

- [x] Both long cases are registered through the existing registry with their own frozen arguments,
      evidence identities and cache paths: `dense_te_cp2_s4096` (world 4, TP1/PP2/CP2) and
      `dense_te_cp1_s4096` (world 2), same model, dtype, mask, transport, optimizer, microbatch
      schedule and four-microbatch global batch as the short cases, with sequence and maximum
      positions both 4096. A CPU check shows the derived exchange count and payload size follow from
      the arguments, and that the short cases' receipts refuse the new names.
- [ ] Every harness path a run actually traverses resolves for both new names, not just the
      exchange geometry: per-rank allocation bounds for the replay matrix, the marker-free observer,
      residual attribution, the input/output interval report, per-command worker cost, and the
      structural readiness probe. Shape-dependent evidence sits behind a registered capability
      rather than a case name, and the short cases keep their current behaviour and evidence.

      Partially satisfied 2026-11-26. Every path that can resolve from the registered case now does:
      per-command worker cost, the structural readiness probe, residual attribution, the input/output
      interval report and the matrix prerequisites all read the case's own attributes, and the
      diagnostic bookkeeping witness sits on its own registry field instead of inside the residual
      policy mapping. Three interfaces still refuse, correctly, and are listed here so they are not
      mistaken for defects: the elapsed observer has no measured rules file for a long case and will
      not borrow the short case's; the public recording report takes no case selector and will gain
      one when long recordings exist; and the replay matrix has no measured per-rank allocation bound,
      which the fit route below is what produces. Authoring any of those three before its measurement
      would be inventing the evidence the refusal exists to demand.
- [ ] One producer and one reader for the chosen price basis, specified before the data exists and
      bound to case, operands, sources, role and stream policy, and the pooling-versus-held-out
      split. Exercised end to end into the formal simulator with independent inputs. A GPU-active
      union artifact, a relabelled header, a pilot artifact, foreign operands, missing held-out
      evidence and any price derived from acceptance data all still refuse.

      **The basis was chosen on 2026-11-26** and is recorded in `requirements.md` under "the price
      basis is chosen": each rank's local readiness for a named action, measured as elapsed
      increments between qualified local boundaries in wait-free replay, plus a separately measured
      transport service time, with the exposed delay at a wait left as an output of the graph rather
      than frozen as a price. Both earlier candidates were rejected: a GPU-active union loses the
      host time between launches, and an inclusive elapsed span already contains the wait the
      simulator must predict. The existing placement fixture witnesses the non-identifiability — the
      same 6 ms of local work placed before the first post or after attention is indistinguishable
      under an early peer (16 ms either way) and moves the pair maximum from 22 to 25 ms under a peer
      arriving at 12 ms.

      Six things must be bound, per the review: the workload, environment and transport, down to the
      depth rung, the resolved Transformer Engine backend, the transport primitive, group membership
      and direction; the operands and matched work, including proof that restore preceded use and
      that preload, validation and recording did not become local work; run identity and purpose,
      keeping the native operand release while excluding native acceptance timing from selection,
      fitting and validation; what the clock measures, naming each endpoint as host enqueue, device
      eligibility, completion, consumer first use or join, and preserving the difference between
      readiness before a wait and a timestamp already censored by it; composition, including which
      host or stream a wait holds and the rule that a matched directed transfer is priced once rather
      than once per endpoint; and the estimation and refusal rule, with pooling on ordinals 5 to 9,
      held-out 10 to 14, and held-out evidence used to reject a selection rather than retune it.
      Redundant representations are dropped: a path, a case nickname or a raw stream number is not
      independent proof once the input bytes and the stream's role in that run are bound.

      This criterion is exercised **on CPU with independently sourced inputs**, which is a contract
      exercise and not a long-case admission. Demanding a genuine long-case receipt before collecting
      that case's own inputs would be another circular dependency; ticket 07 supplies the operand
      release and strict evidence, and ticket 08 supplies the formal price window.
- [ ] The fit screen above is measured and published for both cases. On failure the model is
      reduced symmetrically on both pipeline stages, in both cases, under new names, preserving the
      token floor, the width, head and feed-forward geometry, dtype, mask, transport, optimizer and
      schedule. Recomputation, optimizer sharding and sequence parallelism are not touched, because
      changing them defines a different workload.
- [ ] The 32 MiB peer transfer is measured on the actual topology, isolated and with both real
      stage pairs posting simultaneously, and the measured cost replaces the extrapolation. The
      effect of the correction on predicted peer release and on the critical path is reported.
- [ ] The regime screen and the lane question are settled on matched non-acceptance profiles for
      both real context-parallel pairs, with a late-peer and a sham-peer control where the policy is
      otherwise unresolved. A verified positive intersection between a rank's two owned lane
      intervals is reported as falsifying the serial sum; zero intersection alone does not establish
      serial issue under a late peer.
- [ ] A short, separately identified operand recording measures cloud capacity, writer rate and
      reader rate, and is CPU-qualified. It is never promoted to a formal receipt and no pilot hash
      may satisfy a formal slot.
- [ ] The spending gate is evaluated and the outcome published as go, resize, or stop with the
      missing bound named. Opening a formal native acceptance cell is not part of this ticket.
