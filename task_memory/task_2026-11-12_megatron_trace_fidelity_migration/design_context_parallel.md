# Design: context-parallel support on Megatron-Core 0.20.0

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First record: communication inventory and extension points, established by reading the pinned target, the capture and the simulator. |

## Scope

Add context parallelism (CP) to the fidelity migration: a CP case must be natively capturable,
replayable in the simulator, and comparable at the registered thresholds (5% per total and per phase
compute time, 10% whole step).

## Vocabulary

The pinned target names the two CP sequence layouts itself, in
`TARGET/megatron/core/context_parallel/layout.py`:

```python
CPLayout = Literal["contiguous", "zigzag"]
```

`zigzag` is Megatron's name for the causal load-balanced ordering in which a rank holds two
non-adjacent sequence segments so that per-rank attention work is balanced under a causal mask.
Use `contiguous` and `zigzag`; do not invent another name for this.

`TARGET/` is the read-only pinned checkout at `/data/ycfeng/tmp/megatron-target-685fb8b`
(Megatron-Core 0.20.0, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`).

## Why a CP case must be a Transformer Engine case

`TARGET/megatron/core/transformer/dot_product_attention.py` asserts
`config.context_parallel_size == 1` with "Context parallelism is only supported by
TEDotProductAttention!". The local attention implementation therefore cannot host CP at all.

This is not a new baseline cost. The registered Qwen family already runs
`--transformer-impl transformer_engine --sequence-parallel --context-parallel-size 1`, so a
calibrated TE path exists and the configuration already carries the CP argument pinned at one. The
registered Dense family runs `--transformer-impl local` and cannot host CP.

## Communication inventory

Four distinct sources of CP traffic, established by reading the target and the installed
Transformer Engine 2.20.2.

**1. Ring exchange through batched point-to-point.** Issued as
`torch.distributed.batch_isend_irecv` over `P2POp(isend)` / `P2POp(irecv)` pairs on the CP group.
This appears in two places, and the first is decisive:

- `TARGET/megatron/core/context_parallel/sequence_roll.py` uses it at three sites. This is inside
  megatron-core, above the hijack boundary, so the capture needs this primitive family regardless of
  where the attention ring lives.
- Transformer Engine's `pytorch/attention/dot_product_attention/context_parallel.py` uses it for the
  attention ring under `cp_comm_type=p2p`, which is Megatron's default (`--cp-comm-type` defaults to
  `["p2p"]`).

**2. Sequence layout redistribution.** `contiguous_to_zigzag` and `zigzag_to_contiguous` in
`layout.py` redistribute shards through `megatron.core.tensor_parallel.mappings.all_to_all`, which
reaches `all_to_all_single`.

**3. Alternative attention communication types.** Transformer Engine issues
`all_gather_into_tensor` for `cp_comm_type=all_gather` and `all_to_all_single` for `a2a`.

**4. Gradient reduction over the data-parallel-and-context-parallel group.** With CP on, the gradient
group becomes dp-cp. `TARGET/megatron/core/distributed/finalize_model_grads.py` resolves
`dp_cp_group` and, for MoE router bias, `tp_dp_cp_group`.

## Capture extension points

`megatron/profiler/core020_capture.py`.

**`PARALLEL_COLLECTIVES`** is a table of primitive name to (recorded kind, input argument name). It
lists `broadcast`, `all_reduce`, `all_gather`, `all_gather_into_tensor`, `reduce_scatter_tensor`,
`all_to_all_single`. It has **no batched point-to-point entry**, so inventory item 1 is invisible.

Sources 2 and 3 use primitives that *are* in the table, but the wrapper classifies each call by
**process-group identity** against a fixed tuple covering only the tensor, expert, expert-tensor and
expert-tensor-and-model groups. An unrecognised group returns the unrecorded original function, so
**every CP-group call currently falls through unrecorded** even when its primitive is patched.

Two gaps, therefore, not one: a missing primitive family, and a missing group classification. The
group classification is the cheaper of the two and unlocks items 2 and 3 on its own.

## Simulator extension points

`megatron-sim-engine/src/core/`.

The communication operation names are already one registry list, `MG_COMM_OPERATION` in
`simu_engine.py`, with a parallel membership list for the network estimator and a kind/group mapping
table. `cp_reducescatter` is already a member and already maps to `("reducescatter", "cp")`. Nothing
in the capture or the tests produces that name — only simulator-internal tests and a static profile
reconstruction script reference it — so it is a legacy name from the 0.7-era port with no trace
producer. Adding real CP operations is therefore a matter of table entries in the established places,
which is the shape this codebase wants.

Two substantive gaps beyond table entries:

- **Point-to-point off the pipeline is refused.** `cc_backend/collective_sim_backend.py` carries a
  measured point-to-point table interpolated by transfer size, with intra/inter-node awareness and
  source index, destination index and direction including bidirectional. But `_resolve_domain_dims`
  infers dimensions for `collective_kind == "p2p"` only when the group kind is `pp`, and raises
  otherwise. A CP ring exchange would be refused there.
- **Sequence sharding is self-inconsistent.** `scheduler/mg_scheduling/initialize.py` already divides
  the per-layer input shape by `context_parallel_size`, while `mg_scheduling_plan.py`'s
  `get_tensor_shapes` carries `# TODO: add T5 and CP.` with the CP division commented out directly
  above the shape it appends. Pipeline tensor shapes and per-layer input shapes disagree once CP is
  on.

The ring itself is the real modelling work: communication interleaved with partial attention compute
and a softmax log-sum-exp correction, all inside one attention call.

## Open decisions

Sent to an independent design review as D1 through D6: the capture boundary for the ring; which
communication type to support first; how the simulator should represent the interleaving; whether the
attention cost model needs the zigzag segment-pair structure or whether a uniform one-over-CP split
holds inside 5%; whether the first CP case should also carry `--overlap-grad-reduce`; and whether to
prefactor the parallel dimensions into one table before adding a CP dimension to the case registry.

Review request:
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex/review_request_context_parallel_1125.md`.
