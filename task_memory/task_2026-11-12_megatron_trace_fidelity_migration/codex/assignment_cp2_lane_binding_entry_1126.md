# Assignment: the numerical entry point passes the measured forward-lane regime to the attention graphs

## Goal

Ticket `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/03-cp2-operands-qualified-and-compared.md`,
case `dense_te_cp2` (Megatron-Core v0.20.0, context parallel 2). Commit `7352cd5` made the attention
graph schedule forward lanes under a named policy bound to measured evidence
(`megatron-sim-engine/src/core/context_attention.py::ForwardLanes`,
`tests/integration/megatron_fidelity/context_budget.py::BoundBudget`). Its report is
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-c783f587-d316-47c8-9f64-b877f404ec39/implementation.md`
(read the sections "Remaining work" and "Review handoff").

The one missing connection: `tests/integration/megatron_fidelity/simulate_trace_step.py` takes
only the prices from the bound budget and discards the binding, so an end-to-end numerical replay
of a serial budget is refused. Make the numerical entry point keep the binding, apply the bound
forward-lane policy to the replay's attention graphs before the engine starts, and export the
derived regime with the numerical report.

## Approach (lead's decision)

- Retain the bound budget object, pass its cells as before, bind the forward lanes on the replay's
  graphs right after the replay is bound and before the engine runs, and write the regime
  (policy name and the evidence identity it was derived from) into the numerical output.
- No second way to reach the prices: once the entry point uses the binding, the refusal in
  `BoundBudget.prices` for a serial budget either stays as the guard of a remaining caller or the
  accessor is removed if nothing else uses it. Decide from the callers you find.
- The structural path (no budget) keeps `independent-streams` and its result
  (`411.97 ms`, 768 transfers, 1,620 of 1,620 children) must not change.

## Scope

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `7352cd5`.
- Editable: `tests/integration/megatron_fidelity/simulate_trace_step.py`,
  `tests/integration/megatron_fidelity/context_budget.py`,
  `tests/integration/megatron_fidelity/probe_context_budget.py`,
  `tests/integration/megatron_fidelity/probe_context_budget_controls.py`,
  the two unit test files `tests/unit_tests/performance/test_nsys_launch_oracle.py` and
  `tests/unit_tests/profiler/test_context_attention_simulation.py`, and your report directory.
  `megatron-sim-engine/src/core/context_attention.py` only if the binding needs a small addition
  there; say why.
- **Do not edit** any other file. In particular these are bound by a GPU recording that is being
  released right now and must stay byte-identical: `target_dense_fake_work.py`,
  `context_operand_runtime.py`, `context_budget_protocol.py`, `target_dense_timing_matrix.py`,
  `context_trace.py`, `target_timing_cases.py`.
- Untracked receipt files in the task directory
  (`target_dense_te_cp2_native_inputs_*20261125cp2inputs*.json`) belong to a running job: do not
  touch them. No Git commits, no task-record edits, no GPU, no platform client, no cloud volume.
- Environment: `/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1/run-env`
  defines the interpreter and paths used by the earlier assignments of this checkout (`W P H I L N`);
  `CUDA_VISIBLE_DEVICES=` empty; temporary files under `/data/ycfeng/tmp`, not `/tmp`.

## Acceptance

- The serial fixtures of the previous assignment (its scratch `handoff_serial.py`, both release
  bindings) run through the real numerical entry point (`simulate_sample` or whatever the entry
  point calls) and produce: the exported policy name equal to the bound one, and the early and
  delayed joins of the model table in the previous report (queue-held 12 / 18 ms, ready-stream
  12 / 16 ms) or the corresponding per-parent landmarks. A budget with missing or mixed regime
  evidence is refused at the entry point with a clear message.
- Existing probe exits 0: `probe_context_budget.py` with a fresh `--directory` and
  `--structural-directory "$N"`.
- Structural anchor unchanged: the `native_replay.py` run used before prints `411.97`.
- Focused tests pass (46 before your change):
  `tests/unit_tests/performance/test_nsys_launch_oracle.py` and
  `tests/unit_tests/profiler/test_context_attention_simulation.py`.
- Real two-step pilot profiles still report (exit 0) for ranks 0 and 3:
  `context_budget.py --case dense_te_cp2 --report-only --profile /data/ycfeng/tmp/cp2-pilot-20261125/diag/rank<r>/samples/business.json /data/ycfeng/tmp/cp2-pilot-20261125/diag/rank<r>/diagnostic.sqlite --output <fresh>`.
- `git diff --check` clean; only the editable files changed.

## Return

Report in your output directory: what changed and why (file:line), the exact commands and their
results (PASS / FAIL / NOT_RUN with numbers), the shape of the exported regime in the numerical
report, any caller of the removed or kept price accessor, and anything in the budget artifact
format that the later elapsed-time prices will need to agree with (the price source is being
changed to elapsed time between observed boundaries; see
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`
finding F001). Do not implement the elapsed-time price source here; only name the fields that
would have to change.
