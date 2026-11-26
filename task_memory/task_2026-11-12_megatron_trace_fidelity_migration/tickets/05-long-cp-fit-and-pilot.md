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

**Status:** ready-for-agent

The decision thresholds are declared here, before the data exists, and may not be revised after
seeing it:

- **Fit:** two complete optimizer iterations in every mode that will actually be run — native
  timing-off, native profiled, and single-GPU strict replay with real preload and checking — on
  stage 0 and on the last-stage odd rank, reporting allocated, reserved and board memory at the
  second iteration's peak, with a stated allowance for mode variation.
- **Regime screen:** per rank and phase, owned compute union clipped to the same parent's elapsed
  duration on an aligned clock, measured separately for native and replay. At or above 95% admits a
  device-service price model as a candidate; below it, the elapsed-boundary price stands. This is a
  screen, not proof, and the clipping must be on one clock from one run.
- **Spending gate:** the conservative width of the predicted whole step, `(largest - smallest) /
  smallest` across defensible bounds on issue timing, peer release, lane behaviour and link cost,
  including measurement uncertainty, must be at or below 5%. That reserves headroom against the 10%
  step target; it does not certify that the interval contains the truth. A bound that was not
  measured counts as unknown, not as zero.

- [ ] Both long cases are registered through the existing registry with their own frozen arguments,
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
- [ ] One producer and one reader for the chosen price basis, specified before the data exists and
      bound to case, operands, sources, role and stream policy, and the pooling-versus-held-out
      split. Exercised end to end into the formal simulator with independent inputs. A GPU-active
      union artifact, a relabelled header, a pilot artifact, foreign operands, missing held-out
      evidence and any price derived from acceptance data all still refuse.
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
