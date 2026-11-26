# Issues

| Date | Change |
| --- | --- |
| 2026-11-26 | First record. Two group-vocabulary defects found in the four-stage context-parallel capture: the gradient all-reduce and the embedding all-reduce both carry labels that name a different parallelism than the group they actually run on. |

## I001: the gradient all-reduce runs on the data-parallel-with-context-parallel group, which the simulator's cost backend does not have

**Status:** open, found 2026-11-26, not yet fixed. Sources must not be edited while the fit rung is in
flight, because the running jobs bind source hashes and check `source_hashes_unchanged`.

**What was observed.** In the real four-stage context-parallel-2 capture
(`exp-1127-014331-902793`, evidence in `test_report_2026-11-26_pp4_structural_fit.md`), every rank
records one gradient bucket all-reduce per step whose traced membership is its **context-parallel
pair**, labelled `group=dp`:

| Ranks | Label | Real members | Elements, float32 | Bytes |
|---|---|---|---:|---:|
| 0, 1 | `dp` | `[0, 1]` | 1,837,531,136 | 7,350,124,544 |
| 2, 3 | `dp` | `[2, 3]` | 1,611,038,720 | 6,444,154,880 |
| 4, 5 | `dp` | `[4, 5]` | 1,611,038,720 | 6,444,154,880 |
| 6, 7 | `dp` | `[6, 7]` | 1,820,762,112 | 7,283,048,448 |

These are the largest transfers in the step by a wide margin — about 6 to 6.9 GiB per rank per step,
against 3 GiB of context-parallel point-to-point traffic and 800 MiB of embedding reduction.

**Why the membership is right and the label is wrong.** Data parallelism is 1 in this geometry, so a
data-parallel group is a single rank and a data-parallel all-reduce would be a no-op. What actually
runs is Megatron's data-parallel-**with-context-parallel** group: the two context-parallel ranks hold
gradients computed from different sequence chunks of the same sample, so their gradients must be
summed. The traced membership `[0, 1]` is therefore correct and the label `dp` names a parallelism
whose degree is 1.

**Expected consequence, which has not yet been triggered.** The cost backend exposes group lists for
`mp`, `tp`, `dp`, `cp`, `exp`, `ep` and `dp_modulo_exp` only
(`megatron-sim-engine/src/core/cc_backend/collective_sim_backend.py:550-565`). There is no
data-parallel-with-context-parallel kind. Two paths then misread the transfer:

1. `collective_sim_backend.py:651-659` validates the traced membership against the group partition
   for the label and raises when it does not match. `strict_mpu_alignment` defaults to **true**
   (`collective_sim_backend.py:228`, `simulator_config.py:143`), so with data parallelism 1 the
   `dp` partition is singletons, `{0, 1}` matches none, and pricing this transfer raises
   `comm_group does not align with mpu_info group partition for placement-aware mode`.
2. `op_mapping.py:55-63` maps the label `dp` to the `DP` domain, so even without the alignment check
   the transfer is priced in the wrong domain.

This is a loud failure rather than a silent wrong number, which is the better of the two, but it
blocks the numerical phase: this transfer is the biggest single cost in the step and it appears only
when context parallelism is above 1.

**Still to confirm.** That the control case at context parallelism 1 has no such all-reduce, which is
what the reasoning above predicts, by reading the control recorder's rank samples. Until that is
checked, the claim "exists only because context parallelism is enabled" is an inference from
Megatron's grouping rule, not an observation.

## I002: the embedding gradient all-reduce is labelled as expert-parallel

**Status:** open, found 2026-11-26, not yet fixed.

**What was observed.** Ranks 0 and 6, and ranks 1 and 7, each record one all-reduce of shape
`[51200, 4096]` float32 — 838,860,800 bytes, 800 MiB, measured at 5.42 ms — labelled `group=ep` with
traced membership `[0, 6]` and `[1, 7]`.

**What it really is.** 51,200 is the vocabulary size and 4,096 the hidden size, and ranks 0 and 6 are
the first and last pipeline stage within one context-parallel lane. This is the tied word-embedding
gradient reduction over Megatron's **embedding group**. Expert parallelism is 1 in this geometry, so
there is no expert-parallel traffic at all.

**Where the label comes from.** It is deliberate, not a fallthrough:
`megatron/profiler/core020_capture.py:783-786` carries a two-entry table pairing a finalization
function with a label, and pairs `_allreduce_embedding_grad` with `"ep"`. The neighbouring entry,
`_allreduce_non_tensor_model_parallel_grads` with `"tp"`, is correct.

**Expected consequence.** The same two paths as I001: the strict alignment check compares `{0, 6}`
against the expert-parallel partition and raises, and `op_mapping` prices the transfer in the `EP`
domain. Additionally `collective_sim_backend.py:598-602` substitutes the expert-parallel degree into
the placement arithmetic for an `ep`-labelled request, so the placement context is built from the
wrong dimension as well.

**Note on what already exists.** The simulator's static-graph layer already computes embedding group
membership, as `embedding_global_ranks` in
`megatron-sim-engine/src/core/static_graphs/sim_parallel_state.py:315-338`, and the scheduler has
`get_embedding_group`. The concept is present in the engine; it is the cost backend's group table
that lacks it.

## Proposed repair for both, for decision after the rung is terminal

**The sequencing question that decides the cost.** The trace records both a label and the real
membership. If the fix makes the *label* the thing the cost backend trusts, then every trace captured
before the fix carries the old labels and has to be captured again to be priced, which is GPU time we
have already spent. If the fix makes *membership* the thing it trusts, traces captured today stay
usable, because their membership was correct all along.

**Recommended: make membership authoritative in the cost backend, and correct the labels for
honesty.**

1. In the cost backend, classify a traced collective by matching its real membership against the
   parallelism partitions, instead of looking up a partition by the label and rejecting a mismatch.
   The partition table at `collective_sim_backend.py:550-565` gains the two missing kinds — the
   embedding group, whose membership the static-graph layer already computes as
   `embedding_global_ranks`, and the data-parallel-with-context-parallel group — and becomes the one
   place where membership is turned into a kind. `_GROUP_KIND_TO_DOMAIN` then states each kind's
   domain explicitly.
2. In the hijack, correct the two labels so they name what they are: the embedding reduction stops
   being called `ep` at `megatron/profiler/core020_capture.py:783-786`, and the gradient bucket
   reduction says data-parallel-with-context-parallel rather than `dp`. With membership
   authoritative, this changes no pricing and no trace already captured becomes unusable; it stops
   the trace from misleading its readers.

Each future member of this classification then needs one table entry and no caller changes, which is
the property the table is supposed to have. Two alternatives are worse: trusting the label would
force recapture of every trace taken before the fix, and special-casing these two collectives at
their consumers would add a second way to classify traffic and leave both labels naming the wrong
thing.

**What needs the user's confirmation.** Turning the alignment check from "look up by label, reject on
mismatch" into "classify by membership" changes how a key module in the simulator decides what a
transfer is. That is a deliberate behavioural change to an existing guard, not an added entry, so it
is worth confirming before it lands. Adding the two partitions by itself is ordinary table work.

**Why this is not being done right now.** Editing either source while the fit rung runs would
invalidate the hash-bound receipts the in-flight jobs verify. The change also adds two kinds to a
data format the cost backend consumes, so it is worth the user's confirmation before it lands rather
than after.

**Scope note.** Neither defect is specific to context parallelism alone: the embedding label is wrong
at any pipeline degree above 1, and the gradient label is wrong whenever data parallelism and context
parallelism do not coincide. Both became reachable because the chosen geometry has four pipeline
stages and context parallelism 2, which is the geometry this task exists to support.
