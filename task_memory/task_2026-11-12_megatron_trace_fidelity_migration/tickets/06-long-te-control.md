# 06: Long-sequence Transformer Engine control at one context-parallel rank

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Applied the approved empirical contract and reopened price-contract verification; all-rank control evidence and thresholds remain unchanged. |
| 2026-12-03 | Corrected the blocker description after Criterion5 acceptance: allocation-v1 registration is complete; the final spending decision remains open. |

**What to build:** the same long-sequence training job with context parallelism removed, measured end
to end, so that a later failure at two context-parallel ranks can be attributed to the
context-parallel path rather than to the Transformer Engine baseline at this sequence length.

This is the long-shape counterpart of ticket 01, and it exists for the same reason: an error is only
attributable if the same shape without the feature has already been measured on its own. It is not
the same ticket at a different number, because nothing measured at 256 transfers to 4096 — attention
work grows roughly quadratically with sequence length at fixed context-parallel degree, activation
memory grows with it, and the kernels Transformer Engine selects may differ.

The control is the **same global job**: total sequence 4096 on world four, one rank on each of the
four pipeline stages (logical ranks 0 to 3), matching the long context-parallel-2 case in model, maximum positions, global batch, initialization
policy, optimizer and pipeline schedule, with context parallelism absent. That is what answers "can
this job be predicted at all when the feature is removed".

What this control can and cannot attribute must stay stated in the published report. Removing
context parallelism also changes each rank's local sequence length, the attention implementation and
work partition, and gradient-group membership. So a pass here with a failure at two ranks isolates
the context-parallel path **as a family**; it does not identify a specific wait or kernel. A failure
here is not evidence that the two-rank case failed for the same reason, and must itself be diagnosed.

An optional diagnostic at sequence 2048 on one rank — equal local tokens rather than equal global
job — may be run to localize activation, matrix-multiply and launch behaviour, keeping the 4096
position table so the comparison is clean. It is diagnostic only. It is **not** a substitute for the
same-global-job control, because equal local tokens do not mean equal work: a context-parallel query
also consumes remote keys, applies corrections, and waits on a peer.

**Blocked by:**05's revised empirical preparation and applicable staged resource approval:
real32MiB transport evidence, explicit price/method/policy contracts and their software verification
remain pending. Fit, deterministic qualification and allocation-v1 evidence remain accepted within
their original scope. Physical clock/mechanism certification and a proved<=5% sensitivity width are
not hard prerequisites on the approved route; their historical failures/unknowns are not passes.
The new claim is agreement with declared launch-attributed GPU-active and matched unprofiled native
step observables, not independently certified physical endpoint accuracy. Freeze this control's
method and predictions before opening its native acceptance values, just as for CP2.

**Status:** blocked

- [ ] The long control case is captured, qualified and replayed end to end: fifteen-step native
      operand recording, CPU qualification of every initial state, pipeline boundary, reduction
      operand and returned loss, the native timing reference, one exact strict replay per logical
      rank (all of ranks 0 to 3; the memory screen's sampled-rank rule does not apply here), the
      replay matrix, the formal simulator run and the matched per-rank report.
- [ ] The published report gives per rank, phase and repetition the absolute and relative error
      against the registered thresholds, with every untrimmed sample retained and no averaging
      across cells. A failed cell is reported as failed and diagnosed; it is not required to pass by
      assumption.
- [ ] The report states explicitly what this control can attribute and what it cannot, including
      that it has no same-stage peer and supplies no context-parallel block prices.
- [ ] If the optional equal-local-token diagnostic is run, it is labelled diagnostic, is not used as
      the formal control, and its purpose and limits are stated.
