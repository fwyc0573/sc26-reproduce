# Deferred work

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-26 | Added: released evidence is bound to the absolute path of the checkout that produced it. |
| 2026-11-25 | First record: context-parallel extensions deliberately left out of the planned `p2p` spine. |

## Context-parallel extensions beyond the `p2p` spine

The planned tickets cover the default communication type only: `tickets/01` through `tickets/04`. The
following were designed and reviewed in the same round and then deliberately deferred by the user, who
chose to plan the `p2p` spine alone. They are not tickets and carry no status. Each would need its own
case identity and its own fresh evidence; none may inherit another case's results.

**Gradient groups at CP2 with two data-parallel ranks (world 8).** With CP on, dense gradients reduce
over the data-parallel-and-context-parallel domain while expert gradients use their own expert
data-parallel domain and the optional token-count reduction uses a third. At two context-parallel and
two data-parallel ranks these three are distinguishable for the first time: rank 0 sees context
parallel `[0,1]`, data parallel `[0,2]`, and the combined domain `[0,1,2,3]`. The capture already
records actual bucket membership under a logical label and the simulator can honour recorded
membership, so the work is to keep the real ordered ranks and reduction operation and to stop the
three meanings being conflated. A rename from one label to another is not this work.

Worth knowing: in the planned CP2 case, data parallelism is singleton yet a normal gradient bucket
must still span two ranks. That check is a criterion of ticket 02 and does not wait for this
extension.

**Sequence parallelism with tensor parallelism at CP2 (world 8).** The sequence extent divides by the
context-parallel degree and then again by the tensor-parallel degree when sequence parallelism is
active. The risk is dividing a real pipeline payload twice: a captured extent must be consumed as
observed, and only a synthetic schedule may derive one. This should be settled before the project
claims pipeline-with-sequence-parallel support under CP.

**Context parallelism combined with `--overlap-grad-reduce`.** Both frontiers change when gradient
transport happens. This needs a qualified gradient-overlap control at CP1 for the matching workload;
the in-flight overlap work is a differently shaped case and does not supply that control.

**Qwen MoE at CP2.** Blocked on a simulator limitation rather than on CP itself: the pinned target
permits expert parallelism together with context parallelism, using separate token and expert rank
generators with divisibility and pipeline-group checks, while the simulator uses one generator and
refuses the layout outright. Lifting that refusal is a simulator topology change, which is the
highest-risk item here. Flipping an existing Qwen case from one context-parallel rank to two would
also change its reference workload — the data-parallel degree halves and the microbatch count
doubles — so it requires new case identities and full requalification, not a configuration edit.

**Alternative communication types.** `all_gather` and `a2a` use primitives the capture already hooks,
so they need the context-parallel group classifier and a strategy registration rather than a new
primitive family. `all_gather` would be a useful non-ring control and a test that a second strategy
costs no scheduler branch. `a2a` has a head-count divisibility requirement and no identified
workload. Neither is the default, and the analytical backend substitutes all-reduce curves for some
of these modes, so a mode is not calibrated until its actual collective's prediction error is
established.

**Explicitly outside any current claim.** Mixed per-layer or hierarchical `a2a+p2p`, FP8 — whose
backward can end with an all-to-all that the BF16 strategy must not advertise — packed and hybrid
sequence layouts, the distributed optimizer, dynamic context parallelism, and context parallelism
across nodes.

**Not an architecture to build.** A universal parallelism axis table was considered and rejected with
the reviewer's agreement. Capture resolves live process-group objects, topology computes rank grids,
the cost predictor needs ordered endpoints and placement, and a shape describes one boundary tensor;
these are different contracts and should share resolved facts, not a table of unrelated callbacks.
Adding one context-parallel dimension to the case registry and keeping narrow tables for group
classification and communication strategies is the right size. Note also that the registered stage
width stays the world size divided by the pipeline degree — it already includes every
context-parallel rank on that stage and must not be divided again.

**Legacy name with no producer.** The simulator registers a context-parallel reduce-scatter operation
name that nothing in the capture or tests produces; it dates from the 0.7-era port. Remove it when CP
operations are added, rather than leaving two ways to name context-parallel traffic.

## Evidence is bound to the checkout path that produced it

Recording, qualification and budget evidence key their gating sources by absolute path
(`context_operands.py:22-35`, `context_budget.py:51-57`). Observed on 2026-11-26: the real pilot
profiles recorded from the `trace-fidelity-cp2-simulator` checkout can only be analysed from that
checkout; the same files at the same commit under another worktree path are refused. Consequence
for the final merge: after the trace-fidelity branches are consolidated, released evidence would be
refused from the merged checkout although no byte changed. Likely remedy, not started: the readers
compare sources relative to the repository root recorded in the evidence, so that no re-recording
is needed; the change touches files that running jobs bind, so it waits until no job binds them.
