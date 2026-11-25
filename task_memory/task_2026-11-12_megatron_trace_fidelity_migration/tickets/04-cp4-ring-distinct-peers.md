# 04: CP4 ring with distinct peers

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

**Blocked by:** 03.

**Status:** ready-for-agent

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
