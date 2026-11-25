# Design: context-parallel support on Megatron-Core 0.20.0

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First record: communication inventory and extension points, established by reading the pinned target, the capture and the simulator. |
| 2026-11-25 | Rewritten after the independent design review and local verification. Three first-record statements were wrong and are corrected here: a calibrated Transformer Engine baseline does not exist; the simulator's cost resolver does not refuse context-parallel point-to-point; the two sequence shapes are not inconsistent. The open decisions are recorded as settled. |
| 2026-11-25 | Capture section rewritten for what was built: the published child record contract, the ring structure confirmed against the installed Transformer Engine source, the limits of the observer, and the timing rule the simulator must follow (second review `e0cb61d3`). |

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
