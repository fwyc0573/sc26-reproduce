# Design: context-parallel support on Megatron-Core 0.20.0

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First record: communication inventory and extension points, established by reading the pinned target, the capture and the simulator. |
| 2026-11-25 | Rewritten after the independent design review and local verification. Three first-record statements were wrong and are corrected here: a calibrated Transformer Engine baseline does not exist; the simulator's cost resolver does not refuse context-parallel point-to-point; the two sequence shapes are not inconsistent. The open decisions are recorded as settled. |
| 2026-11-25 | Capture section rewritten for what was built: the published child record contract, the ring structure confirmed against the installed Transformer Engine source, the limits of the observer, and the timing rule the simulator must follow (second review `e0cb61d3`). |
| 2026-11-25 | Added the adopted design of operand qualification for context-parallel exchanges (ticket 03), after design review `465b591b`: stream-ordered in-place copy, separate wire and cross-run equality rules, launch-role budget attribution, two admissions, returned-loss comparison, cost and GPU order. |

## Scope

Add context parallelism (CP) to the fidelity migration: a CP case must be natively capturable,
replayable in the simulator, and comparable at the registered thresholds. Only the default `p2p`
communication type is planned; the tickets are `tickets/01` through `tickets/04`, and everything
deliberately left out is in `future.md`.

`TARGET/` is the read-only pinned checkout at `/data/ycfeng/tmp/megatron-target-685fb8b`
(Megatron-Core 0.20.0, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`).

Independent design review: `codex-review-faf3fdec-f193-437b-9ca1-8e6bc0bf59b7/review.md`.

## Vocabulary

The pinned target names the two CP sequence layouts itself, in
`TARGET/megatron/core/context_parallel/layout.py`:

```python
CPLayout = Literal["contiguous", "zigzag"]
```

Use `contiguous` and `zigzag`; do not invent another name. Under the causal `zigzag` layout with `C`
context-parallel ranks the sequence is cut into `2C` segments and rank `i` holds segments `i` and
`2C-1-i`, so that attention work is balanced under a causal mask. The target requires the sequence
length to be divisible by `2C`. For sequence length `S`, each rank owns `S(S+1)/(2C)` valid query-key
pairs. A single causal square of the local length `S/C` is **not** that work: it omits the remote
keys entirely.

## Why a CP case must be a Transformer Engine case, and what that costs

`TARGET/megatron/core/transformer/dot_product_attention.py` asserts one context-parallel rank with
"Context parallelism is only supported by TEDotProductAttention!". The local attention implementation
cannot host CP. Do not generalise this to every architecture: the experimental DeepSeek attention has
its own CP exchange and is outside this work.

**There is no passing Transformer Engine baseline to inherit.** The two registered Transformer Engine
cases are measured and diagnosed, not passing: `expert_replicas` passes 88 of 96 compute cells and
`tensor_parallel` passes 85 of 96 and 0 of 3 steps. Their failures sit on the first pipeline stage
and were diagnosed as several ranks of one stage waiting on each other while Transformer Engine's
four compute streams overlap, which a one-GPU replay does not reproduce (native overlap up to
7.931 ms against 0.000 ms in replay). They are controls to cite.

This is why ticket 01 registers a dense Transformer Engine case at one context-parallel rank. Note
its limit: at world two it has one rank per pipeline stage, so it measures the Transformer Engine
baseline alone and cannot exhibit same-stage waiting. Two context-parallel ranks are the first shape
in this plan where two ranks of one stage wait on each other inside attention, so that risk is first
measured in ticket 03. This is an inference from the diagnosis record, not a measurement.

## Communication inventory

Four distinct sources of CP traffic.

**1. Ring exchange through point-to-point.** One send and one matched receive per round on the CP
group. Transformer Engine's attention uses it under `cp_comm_type=p2p`, the target's default, and
megatron-core itself uses the same primitive family in `context_parallel/sequence_roll.py`.

- The helper issues the pair **either** batched (`batch_isend_irecv` over `P2POp`) **or** as direct
  `isend` / `irecv` calls, depending on device class and an environment override. Observing only the
  batched form loses real traffic.
- Ordinary causal forward exchanges `C-1` times. Non-FP8 backward exchanges `C` times with reversed
  neighbours: key/value first, key/value plus their gradients in the middle rounds, gradients last.
  Causal masking changes block shapes, not the number of exchanges. A half-ring model omits real
  transfers.
- At two ranks a rank's send peer and receive peer are the same process, so a wrong neighbour, a
  half-length ring and a double-charged pair all still give the right answer. Only four ranks can
  establish a general ring.

**2. Sequence layout redistribution.** `contiguous_to_zigzag` and `zigzag_to_contiguous` redistribute
shards through an all-to-all.

**3. Alternative attention communication types.** An all-gather for `cp_comm_type=all_gather` and an
all-to-all for `a2a`. Deferred.

**4. Gradient reduction over the data-parallel-and-context-parallel group.** With CP on, dense
gradients reduce over that combined group. At two context-parallel ranks and one data-parallel rank a
gradient bucket therefore spans two ranks although data parallelism is singleton.

## Capture: what is recorded

`megatron/profiler/core020_capture.py`, `megatron/profiler/cmd.py`. The capture boundary is the
`torch.distributed` primitive, not a Transformer Engine internal: both megatron-core and Transformer
Engine reach the same primitives, so one observer covers both.

Two gaps existed and are closed in ticket 02's capture half:

- Calls were classified by process-group identity against a fixed set covering the tensor and expert
  groups. Classification is now a table, `PARALLEL_GROUPS`, with the CP group as one entry.
- No point-to-point primitive was observed. `isend`, `irecv` and `batch_isend_irecv` are now observed
  on the CP group inside `forward_step` and `backward_step`; a batch records each endpoint once.

**Child record contract** (additive; existing record kinds are unchanged). One record per endpoint:

```text
trace_src_func=isend,duration=0.0,timestamp=…,group=cp,comm_func=isend,primitive=isend,pass=forward,
invocation=0,round=0,group_ranks=[2, 3],source_rank=2,destination_rank=3,input__shape=[16],
input__dtype=torch.bfloat16,payload_bytes=32,op_semantics=async_launch,launch_start_ms=…,launch_return_ms=…
```

| Fields | Meaning |
| --- | --- |
| `comm_func`, `trace_src_func` | Endpoint direction, `isend` or `irecv`. |
| `primitive` | The native call observed: `isend`, `irecv` or `batch_isend_irecv`. |
| `pass`, `invocation`, `round` | Forward or backward parent; zero-based attention invocation within that parent; zero-based occurrence of this direction within the invocation. Forward and backward invocation numbers are local to their own parent and are not a shared layer number. |
| `group`, `group_ranks`, `source_rank`, `destination_rank` | `cp`, the ordered global members, and the directed global endpoints. A receive keeps the remote source and the local destination. |
| `input__shape`, `input__dtype`, `payload_bytes` | The tensor at the primitive boundary. |
| `op_semantics=async_launch`, `launch_start_ms`, `launch_return_ms`, `duration=0.0` | The interval covers only the host call that posts the operation, on the local clock. `duration` is a legacy placeholder: it is neither a measured transfer nor a free link. Batch children share one interval. Never sum these intervals or subtract clocks of different ranks. |

Pairing: one send and one receive agree on step, pass, microbatch, ordered group, invocation, round,
source and destination, and on shape, dtype and bytes. Payload bytes count once per directed transfer.
Order is compared per directed channel, not across a rank's whole stream, because Transformer Engine
posts send and receive in the opposite order on odd ranks.

**Ring structure**, confirmed by the second review against the installed Transformer Engine 2.20.2
source for the causal BF16 `p2p` path (a source reading, not yet a GPU observation). With group index
`i`:

| Degree | Forward: send to `i+1`, receive from `i−1` | Backward: send to `i−1`, receive from `i+1` |
| --- | --- | --- |
| CP2 | 1 round: key/value block | 2 rounds: key/value block, then its gradient |
| CP4 | 3 rounds of one block | 4 rounds: one block, two, two, one |

One key/value block is `2 × micro_batch × (seq / CP) × num_query_groups × kv_channels × 2 bytes`. For
the frozen CP2 step (four ranks, four microbatches, 16 layers per stage) this predicts 256 forward
sends of 2 MiB and 512 backward sends of 2 MiB, 768 directed transfers and 1,610,612,736 bytes in all.
On this GPU class Transformer Engine batches the two calls by default at CP2 and issues them directly
at CP4. Which branch the H800 actually takes, and the emitted shapes and counts, are settled only by
the native capture.

**Limits of the observer.**

- Invocation identity comes from the Python autograd function frame that owns the call. A caller that
  is not inside such a function (megatron-core's token-field roll, used only under multi-token
  prediction) is refused before any native operation is posted. Out of scope for the dense case.
- Nothing is recorded when the timing mode is `off`, and warm-up steps of an `on` run record nothing.
- The record states when an operation was posted. It does not state when the transfer completed or
  which later statement first used the received block. Ticket 02 derives waits and consumers from the
  verified `p2p` strategy; a claim about *observed* wait attribution would need further
  instrumentation and is not made.

**Timing rule for the simulator.** The measured `forward_step` / `backward_step` interval already
contains the exchanges and their waits. It is a reference envelope. It is not scheduled as an extra
compute node, compute is not derived by subtracting transfers from it, and gaps between host launches
are not compute. Local attention work and the non-attention remainder are scheduled once from explicit
compute budgets (synthetic in ticket 02, qualified in ticket 03), and the predicted parent finish comes
from the join of the invocation's dependency graph.

## Simulator: where CP work is lost

`megatron-sim-engine/src/core/`.

**This section is the pre-ticket-02 diagnosis, labelled 2026-11-26 on review `b84469c3` finding
F007.** Every item below describes the engine as it stood before ticket 02's work on the
parallel-dimension table and the endpoint matching, and it is kept because it records why that work
was necessary. None of it should be read as the engine's present behaviour or cited as a current
blocker.

- **CP children are dropped before prediction.** The gate that asks whether a command has parallel
  sub-operations consults a per-command table of parallel dimensions, `CMD_SUBOP_PARALLELISM`, in
  which forward and backward list only tensor and expert. At one tensor-parallel and one
  expert-parallel rank a non-empty CP child record reports no parallel sub-operations. This is the
  real blocker and is reproducible in two lines.
- **Endpoint matching cannot identify a ring edge.** It falls back to a first-other-rank rule or to
  pipeline neighbour rules.
- **The cost resolver is not a gap.** A CP point-to-point operation already resolves to the CP
  domain. Pipeline is the special case that needs explicit mapping.
- **Sequence shapes are not inconsistent.** The initialisation code that divides by the
  context-parallel degree sizes an optional user buffer, not the per-layer input. A captured pipeline
  payload extent must be consumed as observed; dividing it again would shrink a real payload twice.
  Only a synthetic schedule derives a shape.
- **A two-rank gradient reduction can be silently dropped.** The single-GPU communication filter
  uses the membership recorded in the trace and otherwise falls back to the data-parallel degree,
  which is one in the planned CP2 case.
- **Expert parallelism together with CP is refused** by the simulator's topology, while the target
  permits it. Deferred with the Qwen CP extension.
- Stage width stays the world size divided by the pipeline degree. It already includes every CP rank
  of the stage and must not be divided again.
- `cp_reducescatter` is a registered operation name that nothing produces. Remove it when real CP
  operations are added.

## The compute reference: capturing communication is not enough

The 5% gate compares native against one-GPU replay on the union of active compute intervals, per
rank, phase and repetition. Replay stands one GPU in for the whole world, so a rank that receives a
key/value block or a gradient block from a CP peer has no source for it. The established mechanism is
operand qualification, which pipeline receive buffers already use; CP blocks have no equivalent yet,
and the matched-work audit rejects two context-parallel ranks outright. Ticket 03 owns this. Lifting
the audit guard without qualified operands would time work that never happened.

## Operand qualification of context-parallel exchanges

Design for ticket 03, first half. Proposed by the lead
(`codex/review_request_cp2_operands_design_1125.md`), reviewed before implementation by
`codex-review` `465b591b` (`codex-review-465b591b-b6d8-4e24-bad1-4916cdd29c5a/review.md`), verdict
sound with changes. What follows is the adopted design, with the review's five changes folded in.

**Measured starting point.** On a Torch `fake` process group, `isend`, `irecv` and
`batch_isend_irecv` return handles whose `wait()` succeeds and leave the receive buffer untouched
(`/data/ycfeng/tmp/cp2-operand-design-1125/fake_p2p_probe.py`). In a one-GPU replay every block a
rank "receives" from its context-parallel peer is therefore whatever the buffer held before.

**What crosses the boundary at two context-parallel ranks.** Three messages per attention
invocation and rank pair, each one whole peer send: forward, one flat key/value block; backward
round 0, the key/value block saved from the last forward step; backward round 1, one flat
key/value-gradient block. Nothing is accumulated across messages by the transport; gradients are
corrected locally.

**Native recording (operand run, timing off).** The recorder observes the batched point-to-point
call on the context-parallel group inside the forward and backward parents. It validates both
endpoints before posting, calls the original once, waits on all returned requests (without pairing
endpoints to handles, because Torch returns one handle or several depending on coalescing), then
snapshots each sent block and records the identity of each completed receive. The native handles
are returned unchanged so the library still performs its own waits. A direct, unbatched call on
this group is refused before it is issued: the registered case takes the batched branch on H800,
and waiting on a lone send before its mate is posted can deadlock. The immediate wait keeps every
arithmetic dependency; it removes the overlap, which is why this run is never timed.

**One derivation of endpoint identity.** The timing capture and the untimed recorder must name an
exchange identically (step, pass, microbatch, attention invocation, round, source rank, destination
rank). The capture's derivation is stateful: a weak map from autograd context to invocation index
and per-direction round counters. It is extracted into one small stateful object that both callers
own an instance of, per training parent; the untimed recorder runs for every parent, including
warmup and timing-off steps, where no timing command exists. The published trace rows do not
change.

**CPU qualification.** For every step and directed transfer the sender's stored block equals,
byte for byte, the identity the receiver recorded after completion; the inventory equals the ring
inventory of the registered case; no stored record is unreferenced; files are unchanged since
recording. This is the *wire* rule and it has no exception.

**Replay on one GPU.** The qualified blocks of one step are loaded to the device before the step,
outside any timed command. At the post, replay copies the block into the original destination
tensor or view (same storage, offset, shape, dtype and aliases) inside the replay input/output
range, and does not restore the previous bytes afterwards: the library keeps the last forward
key/value block for backward, so restoring would corrupt a later input. The copy needs an explicit
ordering edge to its consumer. In forward the library posts on its original CUDA stream and then
waits and consumes on the context-parallel stream; a fake wait orders nothing, so a copy that only
returned on the host can be read stale or half-written. Replay therefore returns a wrapper around
the batch's handles whose wait makes the *current* stream wait for the copy's completion event,
on every repeated wait and without a global synchronization. Hashing or synchronizing in a test
would hide exactly this defect, so the GPU check uses a delayed producer and a poisoned
destination with neither.

**Two equality rules.** Wire qualification (above) compares whole payloads. The strict state replay
additionally compares each *locally computed* send with this rank's native record, so that a
divergence is reported at the first exchange it reaches instead of being masked by the injected
peer block. That comparison cannot be whole-buffer: on the second rank of each context-parallel
pair, the final key/value-gradient message carries, for each of the key and value gradients, one
sequence half that the local pass never wrote and that the receiver overwrites. Those halves are
allocator residue and differ between two correct runs. The cross-run rule compares every defined
lane exactly and excludes only that rank's, role's and round's overwritten halves, located through
the resolved layout rather than as "the last half of the flat message". The full digest is kept as
an observation.

**Admission.** The work audit refuses a context-parallel degree other than one today. It gains two
separate admissions instead of a relaxed check: a native audit is admitted with the registered
recorder active; a strict or timed replay is admitted with a context-parallel operand manifest
bound to case, sources, group, rank, step and file digests. This is a separate binding from the
gradient-overlap qualification argument, which would select the overlap code path the
non-overlapping CP2 case does not have. The structural capture of ticket 02 qualifies neither.
During timed replay the full endpoint key is checked at every exchange, not only count, shape and
dtype, and every record of the rank must be consumed exactly once per parent and step.

**Returned loss.** The existing strict comparison covers the differentiated loss, gradients,
optimizer state, weights and RNG, but not the loss dictionary the training step returns. It is
captured and compared on every last-stage step and required to be empty elsewhere.

**Determinism.** Nothing found says that exposing one GPU instead of four changes the attention
backend for the same logical group and inputs, and nothing proves it either. The runs record the
selected attention backend, the context-parallel layout, dropout and determinism settings and keep
the native connection setting. If a defined lane differs, a short native-against-native comparison
from the same initial state comes before any conclusion about replay. Deterministic kernels are
not switched on and the equality test is not loosened.

**Compute budgets (second half).** Post and wait events are landmarks, not prices. In backward the
round-0 handles are waited after the local query-gradient update and waited again at the top of
round 1, so counting waits invents a drain; in forward, the partial attention on the
context-parallel stream and the first block's correction on the original stream share one host
interval. Budgets are attributed by the role of each GPU launch, on the existing kernel
ground-truth path: the launch analysis is extended to carry rank, pass, invocation, block and role
next to launch correlation and stream; replay copies stay excluded; activity sum and union are both
measured. CUDA event gaps remain a coarse cross-check only.

**Cost.** The one-rank-per-stage control stored 447 GiB (408 GiB of reduction inputs) and ran for
2 h 03 min. For this case the estimate is about 0.98 TB (0.89 TiB): 825 GB of dense reduction
inputs, 50 GB of embedding reduction inputs, 82 GB of initial states, 24 GB of context-parallel
sends. Every two-member reduction input is needed, because each rank's replay rebuilds the
reduction from its own gradient and the peer's stored one. Safe savings: serialize only the logical
extent of a view (a 2 MiB view of a two-lane allocation otherwise serializes to 4.2 MB), store
identity only for verified single-member reductions, deduplicate byte-identical blocks. Runtime is
unknown until the pilot.

**Gates before GPU time** (all on CPU): the real batched helper for both rank parities and both
stage pairs, with coalesced and per-operation handles, repeated waits, view offsets and aliases,
ordering of copy, event, wait and consumer, refusal of direct calls and untouched other groups;
fresh identity state across steps, passes, warmup and timing-off execution with sixteen invocations
per parent and all sixty rank-steps consumed; independent mutations of peer, round, role, final
gradient record, file byte, manifest binding and an unused record, each rejected naming rank and
exchange; poisoned undefined lanes accepted and a changed defined bit rejected; both loss paths;
the one-rank-per-stage case unchanged.

**GPU order.** (1) One H800: delayed two-stream copy and consumer test. (2) Four H800, a few
steps, separately labelled pilot on the unchanged registered arithmetic; CPU-qualify it; replay
one even and one odd logical rank; measure writer memory and bandwidth. Pilot evidence is never a
formal receipt. (3) Four H800: the full fifteen-step, timing-off operand run; CPU qualification of
every initial state, pipeline boundary, reduction and directed transfer. (4) Four strict replays,
one H800 each, starting with the last-stage second rank (partial gradient block and returned
loss). (5) Diagnostic and low-intrusion replay controls; budgets frozen. (6) The formal comparison:
five warmup and ten measured steps, three repetitions, every rank. Steps 3 onward wait for ticket
01's published measurement and ticket 02's acceptance.

## Settled decisions

- **Capture boundary:** the `torch.distributed` point-to-point primitives, with the helper invocation
  and both endpoints recorded.
- **First communication type:** `p2p` only (user decision).
- **Representation in the simulator:** one attention invocation carries inspectable child operations
  and dependencies, selected by the resolved communication type; a second type costs one strategy
  registration, not scheduler branches.
- **Attention timing model:** uniform full-work allocation versus per-round segment pairs is decided
  by measurement with a held-out sample in ticket 04, not argued in advance.
- **Gradient overlap:** not in the first CP case.
- **No universal parallel-axis table.** The case registry gains one context-parallel dimension and the
  narrow tables for group classification and communication strategy stay separate.
- **Ticket shape (user decisions):** structural CP2 (02) and numerical CP2 (03) are separate tickets.
