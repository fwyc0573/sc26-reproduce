# 02: CP2 exchanges captured and predicted on the formal route

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Marked as a Phase C structural CP ticket whose formal route starts after MG; preserved the completed short structural evidence and removed the superseded Ticket01 blocker. |


**What to build:** the same dense Transformer Engine case at two context-parallel ranks, world four,
with the default `p2p` communication type, such that the context-parallel exchanges appear in the
captured trace with their endpoints, survive every stage of the simulator's consumption path, and are
predicted as real transfers on the route the formal comparison actually runs. A whole simulated step
completes. This ticket makes no claim about numerical accuracy; ticket 03 owns that.

Three things currently prevent this, and all three are in scope.

The capture classifies a communication call by process-group identity against a fixed set covering
only tensor and expert groups, so every call on the context-parallel group passes through unrecorded
even when its primitive is already hooked. It also has no batched point-to-point primitive at all.
The ring helper issues one send and one matched receive per round, and it does so **either** batched
**or** as direct calls depending on device class and an environment override, so observing only the
batched form would silently lose real traffic. Forward and backward differ: ordinary causal forward
exchanges `C−1` times, backward exchanges `C` times with reversed neighbours and a final gradient
exchange. Capture the actual helper invocation and both endpoints, and record enough to identify each
transfer: pass, round, invocation, ordered group ranks, source, destination, payload shape, dtype and
bytes.

The simulator drops context-parallel work before it is ever predicted. Its gate asks whether a
command records communication for the configured topology by consulting a per-command table of
parallel dimensions; forward and backward list only tensor and expert, so at one tensor-parallel and
one expert-parallel rank a non-empty context-parallel child record still reports no parallel
sub-operations. Downstream, endpoint matching falls back to a first-other-rank rule or to pipeline
neighbour rules, neither of which identifies a ring edge. The communication domain itself already
resolves correctly for context-parallel point-to-point, so that is not the gap.

One context-parallel attention invocation should be represented with inspectable child operations and
their dependencies, selected by the resolved communication type, emitting local partial attention
work, exchange intents, waits, the softmax correction and the final join from common operation types.
The parent keeps its own measured interval; children must not have the parent's duration added to
them, and already-measured compute must not gain hidden communication. Adding a second communication
type later should cost one strategy registration, not new branches in the pipeline scheduler.

With two context-parallel ranks and one data-parallel rank, a dense gradient bucket spans two ranks
although data parallelism is singleton. The simulator's single-GPU communication filter uses the
membership recorded in the trace and otherwise falls back to the data-parallel degree, which is one
here, so a real two-rank reduction would be dropped without an error and the step time would be wrong.

Transformer Engine refuses to construct without CUDA, so the CPU can establish structure only, on
records shaped like the capture's. The observed half of each criterion below needs one native
four-H800 capture of this case, which belongs to this ticket.

**Active dependency:** `MG` (the Phase M legacy gate and shared source freeze) for any new formal
Phase C claim. The completed short structural evidence is retained; superseded Ticket01 registration,
CPU qualification and native measurement do not block this ticket.

**Status:** done (capture criteria met by the native four-H800 capture `exp-1125-180940-019259`; simulator criteria confirmed by review `4c3ac0ba` and, for criteria 5 to 7, by the lead's closure of that review on commit `3091de4`, `test_report_2026-11-25_dense_te_cp2_simulator_structure.md`. Structure only: the step time uses placeholder attention costs; ticket 03 owns the numbers.)

- [x] Both the batched and the direct form of the ring helper are observed, verified by exercising
      each form rather than by reading the code. Forward and backward exchange counts, bytes, and
      directed send-to-receive matches are checked against the ring structure for the resolved
      configuration.
- [x] Every exchange recorded on one rank has an identified matched remote counterpart; a missing
      final gradient exchange, a wrong peer or a swapped round fails loudly and names the rank, the
      round and the unmatched endpoint.
- [x] A non-empty context-parallel child record is visible to the simulator at one tensor-parallel and
      one expert-parallel rank, in both forward and backward. The per-command dimension table carries
      context parallelism as a table entry rather than as new conditionals at the call sites.
- [x] A non-zero context-parallel transfer is exported and predicted through the **formal** entry
      point, not through an isolated resolver or backend test. Delaying one synthetic ring edge moves
      the first dependent consumer and leaves independent work where it was.
- [x] The dense gradient reduction is recorded with its real two-rank membership and predicted as a
      two-rank reduction on every rank. A record whose membership is missing fails loudly instead of
      being filtered as single-GPU communication.
- [x] Captured pipeline payload shapes are consumed as observed, never re-divided by the
      context-parallel or sequence-parallel degree; only a synthetic schedule derives a shape. A
      captured extent stays identical through the first replay.
- [x] The whole step simulates to completion on all four ranks and the CPU admission passes. The
      additive child trace contract is reviewed before this ticket closes, since it changes a
      published trace shape.
