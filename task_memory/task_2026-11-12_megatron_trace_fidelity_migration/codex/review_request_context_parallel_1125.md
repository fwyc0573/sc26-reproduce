# Design review: adding context-parallel support to the capture hijack and the simulator

## What I want from you

This is a **design discussion**, not a defect review of existing code. I need your judgement on six
decisions before I break the work into tickets. For each, tell me what you would do and why, name the
evidence in the code that supports it, and say what you would need to measure before committing to it.

Finish with a **recommended ticket breakdown**: vertical slices that each cut a complete path from the
case registry through the capture, the trace, the simulator and the comparison, with the blocking
edges between them. Say which slice you would do first and what makes it demoable on its own. Tell me
plainly if you think a slice I propose is wrong, out of order, or not worth doing.

Where I state a fact below, verify it rather than trusting me. Where I state a preference, argue with
it if the code says otherwise.

## The project in one paragraph

A simulator predicts the per-operation timeline of a Megatron-LM training step. Fidelity is
established by running the real thing on GPUs, capturing a trace, replaying that trace in the
simulator, and comparing. Acceptance is 5% relative error per total and per phase compute time and
10% on the whole step. The pinned target is Megatron-Core **0.20.0**, commit
`685fb8bd970185e9ac3283fe32a5d6667bf4b268`, checked out read-only at
`/data/ycfeng/tmp/megatron-target-685fb8b` (referred to below as `TARGET/`). The capture is a hijack
layer in `megatron/profiler/core020_capture.py` (658 lines) that patches both Torch collective
boundaries and Megatron-level functions. The simulator is `megatron-sim-engine/`, principally
`src/core/simu_engine.py`, with a communication cost model in
`src/core/cc_backend/collective_sim_backend.py`.

Registered cases live in `tests/integration/megatron_fidelity/target_timing_cases.py`. Currently
calibrated: a Dense family (`--transformer-impl local`) and a Qwen MoE family
(`--transformer-impl transformer_engine`, `--sequence-parallel`), each at tp/pp/ep combinations, plus
an in-flight `--overlap-grad-reduce` frontier. **No case uses context parallelism.**

## Goal

Add context-parallel (CP) support so a CP case can be captured natively, replayed in the simulator,
and compared at the thresholds above. Both halves are in scope: the Megatron-Core hijack and the
simulator engine.

## Facts I have established, for you to verify

1. **CP is only reachable through Transformer Engine.** `TARGET/megatron/core/transformer/
   dot_product_attention.py` asserts `config.context_parallel_size == 1` with the message "Context
   parallelism is only supported by TEDotProductAttention!". So a CP case must be a TE case.

2. **A calibrated TE baseline already exists, and already threads a CP argument pinned at 1.** The
   Qwen overlap case configuration passes `--transformer-impl transformer_engine --sequence-parallel
   --context-parallel-size 1`. I read this as meaning CP does not need a new baseline family; it
   needs an existing TE case moved from `--context-parallel-size 1` to `2`. Check whether the Qwen
   family's MoE features make it a bad host for the first CP case — `TARGET/megatron/core/
   parallel_state.py` rejects some expert/context combinations, and a smaller dense-TE case might be
   the better first slice even though it would be a new case.

3. **The CP ring communication is inside TE, below the hijack boundary.** TE 2.20.2's
   `transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py` (6,016 lines)
   issues the exchange with `torch.distributed.batch_isend_irecv` over four `P2POp`s built from
   `isend`/`irecv` for `cp_comm_type=p2p`; one `all_gather_into_tensor` for `all_gather`; and three
   `all_to_all_single` for `a2a`.

4. **The capture cannot currently see any of it.** `PARALLEL_COLLECTIVES` in the capture lists
   `broadcast`, `all_reduce`, `all_gather`, `all_gather_into_tensor`, `reduce_scatter_tensor`,
   `all_to_all_single` — no `batch_isend_irecv`. Independently, the wrapper classifies the call by
   **process-group identity** against a fixed tuple of (group, kind) pairs covering only tensor,
   expert, expert-tensor and expert-tensor-and-model groups; an unrecognised group returns the
   unrecorded original. So even the two `cp_comm_type`s whose primitives *are* patched fall through
   because the context-parallel group is not in that tuple.

5. **Megatron's default is the one the capture cannot see.** `--cp-comm-type` defaults to `["p2p"]`.

6. **The simulator knows exactly one CP collective and no ring.** `simu_engine.py` adds only
   `cp_reducescatter` to its operation-to-group map when `cp_size > 1`. I believe this is legacy from
   the 0.7-era port; confirm.

7. **The simulator already has a P2P cost model but refuses to use it off the pipeline.**
   `collective_sim_backend.py` carries a measured P2P table interpolated by transfer size with
   intra/inter-node awareness, and src index, dst index and direction (including `bidir`). But
   `_resolve_domain_dims` only infers dimensions for `collective_kind == "p2p"` when `group_kind` is
   `pp`, and raises otherwise.

8. **Sequence sharding is half-wired and self-inconsistent.** `src/scheduler/mg_scheduling/
   initialize.py` already divides the input shape by `context_parallel_size`, while
   `mg_scheduling_plan.py`'s `get_tensor_shapes` carries `# TODO: add T5 and CP.` with the CP
   division commented out directly above the shape it appends. Pipeline tensor shapes and the
   per-layer input shape therefore disagree once CP is on.

9. **CP changes the gradient-reduction group.** `TARGET/megatron/core/distributed/
   finalize_model_grads.py` and `param_and_grad_buffer.py` both reference context parallelism; the
   data-parallel group becomes a dp-cp group. An `--overlap-grad-reduce` frontier is landing right
   now on a separate branch, so the two interact.

10. **The case registry has no CP dimension.** `TimingCase` carries `world`, `tp`, `pp`, `ep` as
    separate scalars and derives stage membership as `world // pp`. There is no `cp` field.

## The decisions I need

**D1. Where to put the capture boundary for the CP ring.** Two candidates. Either add
`batch_isend_irecv` to the primitive table as a new family, accepting that one host call expands into
several recorded operations each with its own peer and tensor, and that the op list is built by TE
rather than passed as a single tensor like every existing entry. Or patch the TE CP entry point and
record the whole CP attention as one span with its internal communication attributed analytically.
The first keeps one mechanism for all communication and gives per-exchange evidence; the second is
far less code but makes the simulator's ring model unfalsifiable against the capture. Tell me which
the 5%/10% thresholds actually require, and whether there is a third option I am missing — for
instance classifying by group at the process-group level so that any primitive on the CP group is
recorded wherever it is issued from.

**D2. Which `cp_comm_type` to support, and in what order.** `all_gather` and `a2a` need only a group
classification entry because their primitives are already patched. `p2p` is the default and needs a
new primitive family plus a ring model. Supporting the cheap ones first produces a working CP case
quickly but not the configuration anyone runs. Recommend an order and say whether the cheap ones are
worth shipping at all or are a distraction.

**D3. How the simulator should represent the ring.** The exchange is `cp_size - 1` steps (or
`cp_size / 2` under load-balanced causal attention) of communication **interleaved with partial
attention compute and a softmax log-sum-exp correction**, all inside one attention call. Options: emit
an alternating compute/communication operation sequence into the existing timeline, so the existing
overlap machinery places it; or keep one composite operation with an internal overlap model. Which
preserves the property that adding the next `cp_comm_type` costs one table entry rather than new
branches in the scheduler? Note that the project already has a self-launched-overlay mechanism for
gradient buckets replayed inside a wait, which may or may not be the right precedent.

**D4. Causal load balancing and the attention cost model.** With causal masking Megatron reorders the
sequence into `2 * cp_size` chunks and gives rank `i` chunks `i` and `2*cp_size-1-i`, so per-rank
attention work is balanced but is not a contiguous `1/cp` slice. Does the simulator's attention cost
model need the chunk-pair structure to stay inside 5% per phase, or is a uniform `1/cp` sequence split
sufficient? Say what measurement would settle this, because I would rather measure than argue.

**D5. Whether the first CP case should also carry `--overlap-grad-reduce`.** CP changes the
gradient-reduction group to dp-cp while the overlap frontier is landing separately. My instinct is to
make the first CP case non-overlap so a failure is attributable to one frontier, and to add the
combination only after both are green. Confirm or correct, and say whether the dp-cp group change
alone needs its own slice independent of attention.

**D6. Prefactor.** "Make the change easy, then make the easy change." Adding CP touches the case
registry, the capture's group classification, the simulator's group manager, the domain-dimension
resolver and the tensor-shape derivation. Is there a prefactor that turns the parallel dimensions
into one table consulted by all of these, instead of adding a fifth and sixth scalar at each site? If
you think the prefactor is not worth it, say so — I would rather add one field than restructure five
call sites for its own sake.

## Scope and conventions

Working directory `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, branch
`trace-fidelity-context-parallel`, HEAD `ff15c82`, clean. This is a fresh worktree created for this
work.

Read anything. **Write only** your report, under
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Do not modify source, do not run
Git commands that change state, and do not write to `/data/ycfeng/tmp/megatron-target-685fb8b`, which
is read-only pinned evidence.

**Do not touch these sibling worktrees.** A 4-GPU native timing job is running out of
`.worktrees/trace-fidelity-target-reductions` with 1,710 hash-frozen sources, and another agent is
editing `.worktrees/trace-fidelity-replay-fidelity`.

No GPU is available to you. A CPU environment for reading and small experiments is
`/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` with `CUDA_VISIBLE_DEVICES=`,
`PYTHONDONTWRITEBYTECODE=1` and `TMPDIR` under `/data/ycfeng/tmp` because the host `/tmp` is
memory-backed. Transformer Engine is installed but cannot load its NCCL shared library in this
namespace, so read its source rather than importing it.

This codebase names things after what they are in the domain's own vocabulary and centralises growing
categories in a registry or table rather than spreading conditionals across callers. Judge the design
against that standard, and in your ticket breakdown prefer slices that keep it.

## Report

Answer D1 through D6 each with a recommendation, the evidence, and the measurement that would confirm
it. Then give the ticket breakdown with blocking edges. Separate what you verified in the code from
what you are inferring. If one of my ten stated facts is wrong, say which and show the code.
