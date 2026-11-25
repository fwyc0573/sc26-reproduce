# Review request: measured attention budgets for context parallel, and whether the forward lanes really overlap

Report language: English. This is a design and evidence review. Do not edit any file except your
report. Review the fixed state `abd116d` of branch `trace-fidelity-cp2-budgets`
(`git show abd116d`, `git diff 8559652..abd116d`); a correction task is editing the working tree in
parallel, so read sources through Git objects, not the working files.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`.
`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`.

## Background

Megatron-Core v0.20.0, case `dense_te_cp2`: dense GPT, BF16, Transformer Engine 2.20.2 attention,
pipeline parallel 2, context parallel 2 (`p2p`), four ranks. The simulator schedules each attention
invocation as a dependency graph (`megatron-sim-engine/src/core/context_attention.py`,
`p2p_attention`). Ticket `T/tickets/03-cp2-operands-qualified-and-compared.md` requires real compute
budgets for the graph nodes, measured in a one-GPU diagnostic replay of each logical rank under
`nsys`, pooled, frozen, and only then compared with native step time.

Read:

- the brief the implementation answered: `T/codex/assignment_cp2_budgets_1125.md`;
- its report: `T/codex-implement-d1829263-2fd0-4c06-9cab-ba4b3c99386d/implementation.md`;
- the lead's correction brief (decisions A to E): `T/codex/assignment_cp2_budgets_fix_1125.md`;
- earlier reviews: `T/codex-review-465b591b-b6d8-4e24-bad1-4916cdd29c5a/review.md` (answer 6, F003)
  and `T/codex-review-d5510b05-*/review.md` (Part B);
- installed library (read, do not paste):
  `/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py`,
  forward loop from line 1906, backward loop from line 2694.

## New measured fact

One H800, job logs in `/data/ycfeng/tmp/cp2-pilot-20261125/`:

- probe `stream_order_probe.py` (read it): a producer stream copies recorded bytes into a buffer; a
  consumer on another stream reads the buffer, once without and once with an explicit
  `wait_event` dependency;
- `order2_concurrent.log` (`CUDA_DEVICE_MAX_CONNECTIONS` unset): without the dependency the
  consumer read stale bytes, with it the copied bytes;
- `order2_single_connection.log` (`CUDA_DEVICE_MAX_CONNECTIONS=1`): the consumer read the copied
  bytes in both trials.

`CUDA_DEVICE_MAX_CONNECTIONS=1` is in the launch recipe of every native training job and every
replay job of this project (Megatron's recommended setting).

## Questions

1. **Do the two forward lanes overlap on the device under this launch recipe?** The graph composes
   forward block 0 (`partial.0`, `correction.0`, original stream) in parallel with `partial.1`
   (second stream). State what the measured fact above does and does not establish about execution
   order and concurrency of kernels launched on different streams of one process with one
   connection (start order only, or no overlap at all), with sources where you rely on documented
   behaviour and a clear mark where you infer. If the lanes execute in launch order without
   overlap, give the dependency rule the graph should use for one rank's compute nodes (forward and
   backward), where the rule should live (strategy, graph, or a per-run device property recorded
   with the trace), and which existing results it would change (`dense_te_cp1` has one lane).
   Design a minimal one-H800 measurement that settles the question in a few minutes, independent of
   the attention library, and say what the pilot diagnostic of correction C must report to settle
   it for the real kernels.
2. **Which statistic should a node consume?** The implementation prices every node by the interval
   union of its role's device activity and lets the graph add concurrency. Is that consistent in
   both possible worlds of question 1 (overlapping lanes whose kernels slow each other down;
   strictly serialized lanes)? Name any double counting or under-counting.
3. **Held-out check (correction D).** Is "readiness error per landmark at most the compute limit
   applied to the parent's measured active time" the right acceptance scale, given that both sides
   use the same attribution and that in a one-GPU replay the copies are local? If not, give the
   criterion you would freeze before seeing real data, and what must be reported to decide about a
   finer pooling key (for example the layer index).
4. **Source binding (correction A).** Is the proposed gating set sufficient for a budget, or does
   any diagnostic-specific file have to gate because it changes what is measured rather than how it
   is read?
5. **Pilot diagnostic (correction C).** Any way in which admitting a two-step pilot to the
   diagnostic mode could leak into formal evidence, and the controls that prevent it.
6. **Code findings** in `abd116d` that would produce a wrong budget or a wrong refusal on real
   data: `H/context_budget_diagnostic.py` (hooks on the library's forward and backward, the stream
   context, the post, the shared completion), `H/context_budget_analysis.py` (`CausalPairInvocation`,
   `attribute_step`), `H/context_budget.py` (`pool`, `compare_held`, `graph_projection`,
   `bound_budget`), the changes in `H/analyze_nsys_launches.py`, `H/analyze_target_dense_q6.py`
   (`bind_context_sample`, `analyze_formal`), and the three simulator files. Give file and line,
   the failing scenario and the correction. Check in particular launches from the autograd thread,
   kernels that execute after their host scope closed, and the first `before` and the last `after`
   work of a parent.

## Expected report

Findings ordered by severity with evidence (file:line, command output, or source citation), a
direct answer to each question, and a short list of what must be settled before GPU time is spent
versus what can wait for the first measurement.
