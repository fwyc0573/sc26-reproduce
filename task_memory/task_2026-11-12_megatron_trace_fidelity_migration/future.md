# Deferred work

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded consensus deferrals: full-size distributed Stage A/P6A comparison, small-size slowdown injection, and final P7 skill closure remain outside the current gates. |
| 2026-11-26 | Added: released evidence is bound to the absolute path of the checkout that produced it. |
| 2026-11-25 | First record: context-parallel extensions deliberately left out of the planned `p2p` spine. |

## Deferred after the 2026-12-07 consensus

The following work is explicitly outside the active Wave 0-4 route and must not be used as an
implicit dependency for Phase M or the first Phase C CP cases:

- Full-size distributed Stage A/P6A real-reference comparison for `gpt175b` and `qwen3_a30b`.
  B.4 one-GPU fake capture plus offline simulator consumption is required in Phase M, but it is
  labelled functional/offline smoke evidence and does not establish distributed timing fidelity.
- Small-size slowdown injection. The Phase M overlap contract is validated with the existing native
  bucket layout, simulator overlap scheduling, and the `5%`/`10%` acceptance semantics; a new
  slowdown asset is not fabricated to close that gate.
- Final P7 skill closure and completion archive. The migration experience can be recorded during the
  waves, but the final skill package waits for the Phase M gate, MG source freeze, Phase C CP1/CP2
  evidence, and CP4 result.
- The CP extensions already described below: CP with gradient overlap, CP combined with sequence
  parallelism, Qwen MoE at CP2, alternative communication types, hierarchical or cross-node CP,
  distributed optimizer behavior, and dynamic context parallelism. Each requires its own case
  identity, source closure, and qualification decision.

These are deferrals, not failures. They do not change the required five-case Phase M baseline or the
long CP1/CP2/CP4 route.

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

### The fit screen spends a full case on a decision already made (2026-11-26, deferred)

`submit_fit_screen.walk` runs both members of a depth rung before reading the rung's verdict. When
the first member returns a measured non-fit, the rung is already decided, so the second member's
recorder, qualification and eight measurement workers buy nothing. Roughly one recorder of about
1,429 s plus eight short workers.

**The reason first recorded here was false, and it is withdrawn (2026-11-26, review `b84469c3`
finding F006).** I wrote that the pair order puts the one-rank control first and so de-risks the route
on the cheaper case before the two-rank case commits a four-GPU structural capture. The controller
does not do that. `submit_fit_screen.walk` prepares **both** members before recording either, and when
wire evidence is missing and preparation is enabled, that preparation itself launches the distributed
structural worker. The observed call order was prepare the one-rank case, prepare the two-rank case,
then record the one-rank case. So the four-GPU capture can already have been paid for before the
cheap control has measured anything, and the claimed protection does not exist. In the other
direction, missing two-rank readiness can stop the pair before the one-rank control measures at all.

What that leaves is a real defect rather than a deferred saving: a decisive one-rank non-fit cannot
produce a joint fit, yet the second case is still prepared and measured. The correction is to keep the
cheap input checks up front, where they are, and move each case's **paid** case-specific preparation
to after the previous case's verdict — or, if the preparation is wanted regardless, to budget it
explicitly as a separate diagnostic rather than let it hide inside the screen's cost. The acceptance
behaviour to verify is stated in ticket 05: a runner with missing two-rank wire evidence and a
decisive one-rank non-fit publishes that result with no two-rank submission, while a fitting one-rank
control still leads to full two-rank qualification.

Still deferred rather than fixed, because it reshapes just-verified control flow and the
published-receipt count its tests assert, and no rung has been measured yet. It is now listed as work
to do before the screen's first paid rung, not as a judgement that the current order is better.

