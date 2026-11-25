# Assignment: the attention graph can represent a post-held and a drain-held peer dependency (`dense_te_cp2`)

## Goal

Ticket `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/03-cp2-operands-qualified-and-compared.md`.
Review `bf6c98bb`
(`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-bf6c98bb-caa2-46a2-921d-4576b792e88d/review.md`;
read it in full, especially "Minimal graph change if a different boundary holds" and findings F001
and F002) found that when a context-parallel peer is late, the native run may behave in two ways
that neither forward-lane policy describes:

- **held from the post**: the rank's local `partial.0` cannot start on the device until the
  exchange posted just before it has completed;
- **host issue held at the first drain**: the issuing thread waits at the drain, so nothing after
  it (in CP2: `correction.0`) is issued before the exchange completes.

Which one holds natively will be measured by a separate native diagnostic (another assignment,
different checkout). This assignment makes the simulator able to represent each mechanism, in
production and in the held-out projection, and corrects the present selector so that it can no
longer certify a serial lane policy from evidence that is really one of these two mechanisms.

## Approach (lead's decisions, following the review)

1. These are **edges of the attention strategy enabled by a bound execution condition**, separate
   from `ForwardLanes` (which keeps its three values and keeps governing arbitration among compute
   nodes). Name the condition after what the peer dependency holds (domain words; no fourth lane
   value; do not serialize the whole transport engine).
2. Edges exactly as the review states: for *held from the post*, the completion of the round's
   local grouped exchange precedes the device start of `partial.0` (handles returned by that post;
   no edge before `first_use(block0)` or the post itself, which would be a cycle); for *host issue
   held at the first drain*, a zero-cost drain return depends on that completion and the issue of
   `correction.0` depends on the drain return; `partial.0` stays independent of the drain; a host
   return permits issue and does not imply that `partial.1` finished. The directed transfer is
   still created once; transfer count and prices do not change; backward is unchanged.
3. The same registered strategy runs in production (`simulate_trace_step.py`, binding as done for
   the lane policy in `8184b8d`) and in the held-out projection (`context_budget.py::project`,
   which at present assumes a native transfer leaves local work runnable).
4. Selector (`context_budget.py::delayed_release_policy` and its callers): it must refuse to
   certify `queue-held` or `ready-stream` from the three counterexamples in the review's
   reproduction script (only `partial.0` crossing the release; host return after the release with
   late launches; failed sham). Until the native diagnostic's evidence format exists, the reader
   keeps requiring a control per rank; do not invent the final evidence format here. Keep the
   place where the condition is bound narrow so that the later evidence reader plugs in at one
   point, and say where that point is.
5. If an elapsed role price would include host issue time before a gated device start, the node
   must be split at that boundary rather than shifted or charged twice. Do not implement elapsed
   prices here; state in the report where such a split would go.

## Scope

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `8184b8d`.
- Editable: `megatron-sim-engine/src/core/context_attention.py`,
  `tests/integration/megatron_fidelity/context_budget.py`,
  `tests/integration/megatron_fidelity/context_budget_analysis.py`,
  `tests/integration/megatron_fidelity/simulate_trace_step.py`,
  `tests/integration/megatron_fidelity/probe_context_budget.py`,
  `tests/integration/megatron_fidelity/probe_context_budget_controls.py`,
  `tests/unit_tests/performance/test_nsys_launch_oracle.py`,
  `tests/unit_tests/profiler/test_context_attention_simulation.py`, your report directory.
- **Do not edit** any other file. GPU jobs bind these and they must stay byte-identical:
  `target_dense_fake_work.py`, `context_operand_runtime.py`, `context_budget_protocol.py`,
  `target_dense_timing_matrix.py`, `context_trace.py`, `target_timing_cases.py`, and every file
  the lead may add from the landmark instrument (`context_attention_landmarks.py`,
  `report_attention_landmarks.py`, `run_attention_landmark_pilot.sh`,
  `test_context_attention_landmarks.py`). The lead may merge those files into this checkout while
  you work; they do not overlap your files.
- Untracked receipt files in the task directory belong to running jobs: do not touch them. No Git
  commits, no task-record edits, no GPU, no platform client, no cloud volume.
- Naming: domain words only. Do not use `arm`, `helper`, `manager`, `data`, `process`, `bounded`,
  `enhanced`, `smart`, `robust`, `advanced` in identifiers.
- Environment: `/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1/run-env`;
  `CUDA_VISIBLE_DEVICES=` empty; temporary files under `/data/ycfeng/tmp`.

## Acceptance

- Model fixture of the review (post 2 ms, partials 4/3 ms, corrections 2/1 ms, release at 12 ms):
  with the post-held condition `partial.0` starts at 12 ms and both serial joins are 22 ms; with
  the drain-held condition `partial.0` starts at 2 ms and both serial joins are 18 ms; without a
  condition the existing 18 / 16 ms. Also check the early release (3 ms) for each condition, start
  and join landmarks, asymmetric directed releases, rescheduling early, late, early on the same
  graph, unchanged transfer count, and unchanged backward.
- Graph and held-out projection give the same landmarks under each condition.
- Through the real numerical entry point, a budget bound to each condition produces the expected
  joins and exports the condition with the lane regime.
- The three counterexamples are refused or classified as their own mechanism, never as a serial
  lane policy.
- Unchanged: structural anchor `411.97` (`native_replay.py`), `probe_context_budget.py` exit 0,
  both real pilot profiles report (exit 0, 64 of 64 serial in issue order), focused tests pass
  (48 before your change), `git diff --check` clean, only editable files changed.

## Return

Report in your output directory: what changed and why (file:line), commands and results
(PASS / FAIL / NOT_RUN with numbers), the one point where measured evidence selects the condition,
what the budget artifact now carries, and questions for the lead.
