# Issues

| Date | Change |
| --- | --- |
| 2026-11-26 | First record. Two group-vocabulary defects found in the four-stage context-parallel capture: the gradient all-reduce and the embedding all-reduce both carry labels that name a different parallelism than the group they actually run on. |
| 2026-11-26 | Added I003: every strict single-GPU replay child of the memory screen fails at four pipeline stages, with the candidate causes the lead could rule out from local evidence. |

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

**Confirmed against the control case, 2026-11-26.** The control case's CPU qualification report
(`target_dense_te_cp1_s4096_pp4_operands_20261126cp1s4096pp4operands_pilot2.json`) lists every
reduction it captured, so this needed no further GPU time. At context parallelism 1 the same gradient
bucket reduction is issued, but on a **single-member group**, and the element counts are identical to
the context-parallel-2 case stage for stage:

| Pipeline stage | Control, context parallelism 1 | Experiment, context parallelism 2 | Elements |
|---|---|---|---:|
| 0 | members `[0]` | members `[0, 1]` | 1,837,531,136 |
| 1 | members `[1]` | members `[2, 3]` | 1,611,038,720 |
| 2 | members `[2]` | members `[4, 5]` | 1,611,038,720 |
| 3 | members `[3]` | members `[6, 7]` | 1,820,762,112 |

This is the observation the claim needed, and it is stronger than the original prediction. The group is
not absent at context parallelism 1; it is a group of one, which makes the reduction a no-op and
carries no traffic. The per-stage element counts are equal across the two cases, which is what
Megatron's grouping rule requires: context parallelism changes the *membership* of the gradient
reduction group without changing what each stage owns. So the traffic exists only because context
parallelism is above 1, while the collective itself is present either way.

The same report also shows the tied word-embedding reduction of I002 at context parallelism 1, with
shape `[51200, 4096]` on members `[0, 3]` — the first and last pipeline stage, matching `[0, 6]` and
`[1, 7]` in the experiment case. This confirms I002's scope note: that defect needs only a pipeline
degree above 1, not context parallelism.

## I003: every strict single-GPU replay child fails at four pipeline stages

**Status:** open, found 2026-11-26. The two failing exceptions are now read from the children's own
logs and recorded below; the remaining unknown is which single defect produces both.

**What was observed.** The memory screen runs three measurement modes. The two distributed modes pass
and the strict mode fails, in all eight of its children:

| Mode | Children | Verdict | Return code | Peak reported |
|---|---:|---|---:|---|
| timing-off | 2 | `fit` | 0 | board peak 54,169 MiB |
| native profiled | 2 | `fit` | 0 | board peak 54,197 MiB |
| strict replay | 8 | `unverified` | 1 | none |

Every strict child reports `reason` `Workload failed without a CUDA OOM witness`,
`execution_completed` false, no collected sources and no memory observation. The eight children are
four pipeline ranks times two repetitions, they ran on different nodes, and they fail identically, so
this is systematic rather than a bad card. For comparison, a passing child reports
`completed_steps` 2 with an empty error list.

**The screen's handling is correct.** A harness fault must not be read as a memory verdict. The screen
marks only its own child `unverified`, which does not advance the fit ladder, and healthy work
continues; it did not cancel the run or report `non-fit`. That is the soft-gate behaviour the
large-run rule requires, and it held on first contact with a real failure.

**What this does and does not cost.** The fit question itself is already answered by the structural
capture and the four distributed children, which measured the real peaks. What the rung cannot say
while this is open is the stronger sentence "every repetition of every mode fits", because the strict
mode produced no memory evidence at all.

**Ruled out from local evidence.** Each of these was checked against the receipts and the source, not
assumed:

| Candidate | Why it is not the cause |
|---|---|
| Malformed child command | 17 well-formed arguments; paths consistent with the recorder and the screen |
| Missing or truncated qualification report | 36,292 bytes, `passed` true, `execution_completed` true |
| Qualification bound to another pilot window | report `case`, `native_directory` and `pilot_steps` equal the child's arguments exactly |
| Qualification changed after its release | recorded `qualification_sha256` `f87d8863…` equals the file's actual digest |
| Wrong fit window | `FIT_STEPS` is 2, the case's `pilot_steps` is 2, and the case is on the registered ladder |
| Any argument-validation failure | every such path calls `parser.error`, which exits 2; the children exit 1 |
| Missing ring schedule for a four-member sum | the only four-member reductions in this capture are scalars, which take the scalar-schedule path, and that schedule is present and covers both steps |
| Non-sum scalar reductions without a schedule | integer sums and min/max scalars are order-independent and bypass the schedule by `exact_scalar_reduction` |
| Unpublished gradient bucket layout | `ddp_bucket` is only recorded when the recorder was given a bucket binding, which only an overlap case does, so the bucket branch is not reached |

**The actual failure, read from the children's own logs.** The eight children do not fail in one way.
They fail in exactly two ways, and the split follows the role of the pipeline stage:

| Ranks | Pipeline stage | Exception | Raised at |
|---|---|---|---|
| 1, 2 | interior | `Fake pipeline schedule did not consume all native steps` | `target_dense_replay.py:156` |
| 0, 3 | first and last | `Fake local collective input differs from native; replay refused` | `dense_reduction_replay.py:248` |

Both repetitions produce the same message on the same rank, so each symptom is reproducible and tied
to the stage's position rather than to a node or a run.

**What each symptom means.** The interior ranks reach the end of training with fewer completed
training steps than the native capture recorded: `ordinal` counts completed `train_step` calls and the
guard fires when it does not reach the two-step window. The first and last ranks get further — far
enough to perform reductions — and are refused because a tensor they computed locally does not match
the native operand bit for bit. The first and last stages are the two that own the embedding and loss
reductions, so they are the only ranks that reach a reduction at all; the interior ranks have nothing
to compare.

**Why one cause can produce both.** A wrong pipeline boundary would make interior stages run a
different number of forward and backward passes, and would make the boundary stages compute gradients
from the wrong activations, which then fail the bitwise operand check. The two symptoms are therefore
consistent with a single defect in how the replay models a four-stage schedule, but that is an
inference: it needs the full traceback and the completed-step count from one rank of each kind to
become an observation, and those have been requested.

**Why this geometry is the first to show it.** Four stages is the first pipeline degree above two in
this task. Interior stages exist only when the degree exceeds two, so until now every rank was a
boundary stage, and a four-stage one-forward-one-backward schedule has warmup, steady and cooldown
phases whose per-stage shape has never been replayed before. `target_dense_fake_work.py:257` also
routes the qualification into the replay only when the pipeline degree exceeds two, so that branch
has never executed either.

**Consequence for the plan.** This is an accuracy-path defect, not a memory result, so it does not
change the fit conclusion or the geometry. It does block the strict mode's contribution to the rung,
and it must be fixed before the numerical phase relies on strict replay at four stages.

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
