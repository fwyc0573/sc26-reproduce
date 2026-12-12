# 04: CP4 ring with distinct peers

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Placed CP4 after the Phase M gate and long CP2 prediction; preserved its distinct-peer acceptance criteria. |
| 2026-12-08 | Added CP4-specific post-MG readiness, source, operand and staged-admission gates; 08 remains the comparative-conclusion blocker. |


**What to build:** the same dense case at four context-parallel ranks, world eight, which is the first
configuration that can actually establish a general ring. At two ranks a rank's send peer and its
receive peer are the same process, so a simulator that picks the wrong neighbour, models the ring as
half its real length, or treats a send and its matched remote receive as two independent charges can
still produce the right answer. At four ranks those mistakes separate.

This ticket also settles the one open timing question deliberately left unresolved earlier: whether
per-rank attention work needs the `zigzag` segment-pair structure or whether allocating each rank an
equal share of the full causal work is enough to hold the per-phase threshold. Under the causal
`zigzag` layout a rank holds segments `i` and `2C−1−i`, so its valid query-key pairs are not a single
causal square of its local sequence length — a naive local square omits remote keys entirely. The
correct work total per rank is known in closed form, but kernel efficiency, correction cost and when
a rank can consume a peer's data are not predictable from a work count, so this must be measured
rather than argued. Compare a uniform full-work allocation against a per-round segment-pair
allocation on identical captured transport, and hold out at least one shape or repetition when
choosing. Keep the uniform model if it holds the thresholds and predicts where communication is
exposed; qualified replay compute must not be replaced by a derived work estimate either way.

**Blocked by:** 08 for the long-sequence comparative and numerical conclusion. Before any formal
CP4 acquisition, this ticket also requires the MG source freeze, CP4-specific source-bound
readiness and operand qualification, and the matching 05c staged admission. Not by 03, which
is now the short-context record and does not release this ticket.

**Status:** blocked

Retargeted 2026-11-26 to total sequence 8192, four context-parallel ranks, world 8 — 2048 tokens per
rank, matching the user's calibration floor.

Two things make this more than the two-rank case at a larger degree, and both are CPU-checkable
before any allocation:

- The exchange graph accepts an arbitrary degree, but the operand protocol accepts only the
  two-rank batched pair, and the Transformer Engine batching condition that is installed on this
  device class is specific to two context-parallel ranks. On a direct single send, a wait placed
  immediately can deadlock before its mate posts.
- The dense qualifier refuses a four-member non-scalar reduction. Neither of these passed by virtue
  of the two-rank case.

Going from two ranks at 4096 to four ranks at 8192 changes the degree and the length at once, so a
difference between them cannot be attributed to either. A crossed diagnostic — one of the two
variables held fixed — comes before any claim about which caused it.

- [ ] A CPU fixture establishes readiness before GPU time is requested: a four-member tensor
      reduction and a distinct-neighbour direct-post case, both through the ordinary qualifier.
- [ ] Three forward exchanges and four backward exchanges per rank and attention invocation are
      captured, with distinct send and receive peers, the middle backward rounds carrying both
      key/value and gradient payloads, and the waits and drain recorded.
- [ ] Each send is matched to its remote receive as one transfer, charged once. A deliberately
      mismatched neighbour is rejected with the rank, round and both endpoints named.
- [ ] All eight ranks replay and are compared, with the published per-rank report under the
      established protocol.
- [ ] The uniform and segment-pair timing models are both measured on the same captured transport,
      across both context-parallel degrees and at least two sequence lengths, with a held-out
      sample. The report states which model was chosen, its error on the held-out sample, and whether
      the simpler one was sufficient.
- [ ] Predicted exchange durations come from independent payload and topology measurement, never from
      native durations of the step being compared. Whether isolated link measurements predict
      simultaneous four-rank traffic is reported as a measured result.
