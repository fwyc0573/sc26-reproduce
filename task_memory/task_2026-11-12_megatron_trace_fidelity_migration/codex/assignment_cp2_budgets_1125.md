# Task: measured compute budgets for context-parallel attention (ticket 03, second half)

## Goal

The simulator schedules each context-parallel attention invocation as a small dependency graph:
non-attention work, then per key/value block a partial attention and a correction, joined at the end,
with the peer transfers between them. Today every node of one kind costs the same placeholder
(`remainder_ms`, `partial_ms`, `correction_ms`), and all non-attention work sits at the parent's
entry. The predicted step of `dense_te_cp2` is therefore structural only.

Make the budgets real, CPU-verified end to end, so that the GPU diagnostic run can produce them:

1. the **diagnostic replay** of one logical rank on one GPU labels every GPU launch with the role it
   plays (rank, pass, attention invocation, block, role), or as replay input/output, or as
   non-attention work with its position (before the first post, between two invocations, after the
   last join);
2. the **launch analysis** turns such a profile into per-role GPU activity, counted once;
3. a **budget file** holds pooled medians per pipeline stage and context-parallel position, pass and
   role, bound to case, sources and the samples it was built from, and frozen before any acceptance
   comparison;
4. the **simulator** prices each node from that file and places non-attention work where it occurs;
   a numerical verdict without a bound budget file is refused.

No GPU, cloud or external action in this task.

Read first (paths relative to the working root; `T` =
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration`):

- `T/tickets/03-cp2-operands-qualified-and-compared.md` — criteria five to eight and both decision
  blocks.
- `T/design_context_parallel.md` — sections "The compute reference" and "Operand qualification of
  context-parallel exchanges".
- `T/codex-review-465b591b-b6d8-4e24-bad1-4916cdd29c5a/review.md` — answer 6, finding F003 and CPU
  gate 4. Verify its file and line references; do not take them on trust.
- `T/codex-review-d5510b05-*/review.md`, Part B — the earlier review that fixed where backward work
  is split.
- The first half's reports: `T/codex-implement-205436b5-111e-45e4-81db-df1479e9afb9/implementation.md`
  and its correction `T/codex-implement-9262a499-b1af-47da-8102-2906daa29b2e/implementation.md`.
  `CopyCompletion` and `OrderedWork` in `tests/integration/megatron_fidelity/context_operand_runtime.py`
  are the single place where one logical drain per batch and round is marked. The correction
  measured the host cost of the timed path; nothing added here may increase it.
- `T/test_report_2026-11-25_dense_te_cp2_operand_path_cpu.md` — what the lead accepted and what is
  still unverified without a GPU.

## Approach

Lead decisions (do not reopen; if the code contradicts one, stop and report the evidence):

1. **Roles come from launches, not from host intervals.** A GPU activity belongs to the role that
   was current on the launching thread when it was launched, joined through the launch correlation
   and the stream it ran on. It is never clipped to, or assigned by, the host interval in which it
   executed, and never classified by kernel name. The library waits on the same exchange twice in
   backward; that is one logical drain. In forward, two streams work inside one host interval; the
   stream separates them.
2. **Backward split.** The partial covers the work through the local query-gradient update, before
   the wait on the current exchange; the correction is the key/value-gradient work after it.
3. **Non-attention work has three positions:** before the first post of the parent, between two
   invocations, after the last join. Each is a budget of its own.
4. **Replay input/output is excluded** from every budget even when a kernel implements it.
5. **Sum and union are both reported** per role and sample; concurrent work on two streams is not
   added as if it ran in series. The budget of a node is the activity the dependency graph
   serializes, so state per role which of the two the simulator consumes and why.
6. **Pooling.** Medians per (pipeline stage, context-parallel position, pass, role), over the steps
   of the budget samples only. Finer keys are added only when a held-out comparison requires them;
   provide that comparison (budgets from one subset of steps predict the exposed waits and compute
   envelope of the remainder) as part of the file's construction.
7. **Independence.** The budget file is built from the diagnostic replay only. No native parent
   interval, no native acceptance cell and no modelled communication enters it. The formal analysis
   refuses a budget file whose inputs include a native acceptance sample.
8. **Mechanism.** Build on the kernel-ground-truth NVTX path and the existing launch analysis
   (`analyze_nsys_launches.py`), including launches from the autograd thread. One registration per
   role; the next attention strategy (ticket 04: a larger ring) adds roles, not call-site edits.

Boundaries:

- The diagnostic replay is separate from the low-intrusion timing run. Nothing added here may run
  inside a timed command of the `off` or `on` modes.
- Do not change frozen cases, stored hashes, earlier evidence files, the published trace or the
  operand path of the first half. `dense_te_cp1` and the other registered cases keep their results.
- Do not paste installed Transformer Engine source; cite file and line.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD = the commit that adds this brief. The tree is clean. The
  sibling worktree `trace-fidelity-cp2-simulator` has GPU jobs bound to its source bytes: read it
  if useful, never write there.
- Writable: `megatron/profiler/`, `megatron-sim-engine/`, `tests/`, and **one new** evidence file
  `T/cp2_attention_budget_cpu_gates_20261125.json`. Leave every other task record, Git state and
  commits to the lead.
- Simulator: `megatron-sim-engine/src/core/context_attention.py` (the graph and its three cost
  keys), `context_trace.py`, `simu_engine.py`. Harness: `tests/integration/megatron_fidelity/`
  (`analyze_nsys_launches.py`, `analyze_target_dense_q6.py`, `simulate_trace_step.py`,
  `target_dense_timing_matrix.py`, `target_dense_fake_work.py`).
- Native structural sample: `/data/ycfeng/tmp/cp2-gpu-20261125/samples` (read-only); lead replay
  driver `/data/ycfeng/tmp/cp2-sim-accept-1125/native_replay.py`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch
  2.11.0+cu130, Transformer Engine 2.20.2) with `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
  MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONPATH=<root>/megatron-sim-engine:<root>`,
  temporary files under `/data/ycfeng/tmp`. Pinned target: `/data/ycfeng/tmp/megatron-target-685fb8b`.
  Both suites need `--continue-on-collection-errors`; their recorded failure and error identifiers
  are in `T/cp2_simulator_review2_closure_20261125.json`.

## Acceptance

All on CPU, each as a repeatable test or a script whose command you report.

1. **Attribution fixture.** A synthetic two-stream launch profile with crossing intervals, a repeated
   wait, a replay copy, a query-gradient update, a key/value-gradient correction, work between two
   invocations and a tail assigns every activity exactly once to the intended role or exclusion. A
   launch without provenance fails, naming it. A launch that executes after its host interval ended
   keeps its launch role.
2. **Budget file.** Built from fixture profiles: the pooled medians, sum and union, the held-out
   comparison, and the binding to case, sources and samples. A changed input byte, a wrong case and
   a native acceptance sample among the inputs are each refused.
3. **Simulator, unchanged anchor.** With every role priced at today's placeholder and all
   non-attention work in the first position, the native structural sample still gives 411.97 ms,
   768 transfers priced once and 1,620 of 1,620 children; the fixture still gives 96.97 / 97.97 ms.
4. **Simulator, real placement.** Moving non-attention budget from the first position to "between"
   or "after" changes exactly the nodes that depend on it; a budget for one rank, pass and role
   changes only that rank's nodes of that role and what depends on them. A missing key for a role
   the graph needs is refused, naming stage, position, pass and role, not defaulted.
5. **Formal refusal.** The formal analysis of a context-parallel case without a bound budget file,
   or with placeholder costs, produces no numerical verdict.
6. **No regression.** The non-context-parallel cases are identical (six synthetic cases and ten real
   dense samples); both suites keep exactly their recorded failure and error identifiers.
7. **Prepared for GPU, not run:** the commands for the diagnostic replay of one rank and for
   building the budget file from its profile, with what each writes.

## Expected return

- Report language: English.
- Per decision: what changed and where, and the observed result of its check (expected versus
  actual), with exact commands and environment.
- The role table: each role, its landmarks, the stream rule, and the Transformer Engine lines behind
  it.
- The new evidence file. Anything you chose not to do, any contradiction with this brief, and every
  remaining limitation or decision for the lead. Do not commit.
