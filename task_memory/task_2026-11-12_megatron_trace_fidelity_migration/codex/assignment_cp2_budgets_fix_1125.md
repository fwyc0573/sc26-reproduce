# Task: corrections to the attention-budget path for context parallel (ticket 03, second half)

## Goal

The lead reviewed the delivered work (commit `abd116d`, your report
`T/codex-implement-d1829263-2fd0-4c06-9cab-ba4b3c99386d/implementation.md`) and reran
`probe_context_budget.py` (exit 0). The role mapping was checked against the installed attention
library and is accepted: forward lanes `(0,0) (1,1) (1,0) (2,1)` with the stream deciding inside the
mixed sweep; backward `setup | post 0 | partial.0 | drain 0 | correction.0 | post 1 | partial.1 |
drain 1 | correction.1` with the repeated wait not opening a second drain.

Four things must change before any GPU time is spent on this path. Each is described as the defect,
why it matters, and the behaviour expected; the implementation is yours.

`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`.

## Corrections

### A. A frozen budget must survive harness and simulator edits

`foreign_sources` (used by `freeze` and `bound_budget`) requires every recorded source hash —
including `simu_engine.py`, `context_attention.py`, `context_trace.py`, `analyze_target_dense_q6.py`,
`simulate_trace_step.py`, the analysis and the diagnostic files — to equal the current tree.

Why it matters: the budget is produced by four GPU diagnostic replays. With this rule the first
later edit to the simulator or to the analysis makes it unusable, so a simulator correction could
never be evaluated against the same frozen budget, which is the reason for freezing it. This is the
defect corrected in the first half (`T/codex/assignment_cp2_operands_fix_1125.md`, correction A) and
it contradicts the repository's source-drift rule (`target_source_drift` in
`H/target_dense_timing_matrix.py`: a released artifact gates on the pinned target and explicit
immutable inputs; harness movement is reported as `refrozen` / `unobserved`).

Expected:

- Gating for a budget: the same immutable set that gates the operand recording (frozen case, the
  pinned target files, the attention-library files, `distributed_c10d.py`), plus the operand
  manifest and qualification digest (already bound). These decide which GPU work the replay
  launches.
- Everything else recorded at diagnostic time and at freeze time (harness, analysis, diagnostic
  hooks, simulator files) is kept in the file and its movement is **reported**, not refused: in the
  result of `bound_budget` and in the formal report next to `harness_source_drift.context_native`
  (for example `harness_source_drift.attention_budget`).
- The four rank inputs must agree on the gating set, the manifest and the qualification. They may
  differ in reported sources (the replays run hours apart); the differences are listed.
- The frozen samples, cells and held-out comparison still have to reproduce from the file's own
  bytes, and every input file still has to match its digest.
- Use the one existing classification (`source_paths` of the first half) rather than a second list;
  add the budget-specific reported files to it or next to it in one place.

Check: after freezing a fixture budget, changing a byte in a scratch copy of `simu_engine.py`, of
`context_budget_analysis.py` and of `analyze_target_dense_q6.py` still admits the budget and lists
each as drift; changing each gating file refuses, naming it.

### B. Step windows come from the registered case and protocol

Literals `15`, `5`, `range(5, 10)`, `range(10, 15)`, `range(5, 15)` and `(ordinal-5)` are spread
over `context_budget.py`, `analyze_target_dense_q6.py` (`bind_context_sample`, `simulate_sample`)
and `target_dense_fake_work.py` (`warmup_steps != 5`).

Expected: the recorded step count comes from the case (`case.steps` after `operand_window`), warmup
and measured counts from the one existing place that defines the timing protocol; the split into
budget steps and held-out steps is derived from the measured window in one function (first half /
second half) and recorded in the file as today. A missing value fails with a clear message; no
literal fallback. The stale message "expected one measured final structural sample" must not be
raised for the full-window branch.

### C. A short diagnostic of the pilot recording, report only

Today a pilot recording (two steps) can only be replayed strictly. The first time the diagnostic
hooks meet real fused attention, two real CUDA streams and a real launch profile would therefore be
the four full-window runs, after the 0.98 TB recording.

There is also a measured fact from this evening that makes early evidence necessary. On one H800,
with `CUDA_DEVICE_MAX_CONNECTIONS=1` (the launch recipe of every training and replay job of this
project), a consumer on a second stream observed a copy that had been enqueued earlier on another
stream even without an explicit dependency; with the variable unset it read stale bytes
(`/data/ycfeng/tmp/cp2-pilot-20261125/order2_single_connection.log`, `order2_concurrent.log`). If
the two forward lanes execute one after the other rather than overlapping, the graph's parallel
composition of `partial.0 + correction.0` with `partial.1` predicts too little, and the held-out
compute check would reject the budget only after the whole expensive sequence.

Expected:

1. `target_dense_fake_work.py --case dense_te_cp2 --pilot-steps 2 --timing-mode nvtx
   --warmup-steps 1 --attention-budget-diagnostic` is admitted. A pilot with a timing mode but
   without the diagnostic flag stays refused, and so does a pilot diagnostic in any other mode. The
   business report says it is a pilot.
2. The diagnostic business report records the value of `CUDA_DEVICE_MAX_CONNECTIONS` the process
   saw (record only; never set or default it).
3. A report-only command (an option of `context_budget.py` or a small entry next to it) takes one
   `<business.json> <sqlite>` pair, full window or pilot, runs the same attribution, and prints or
   writes a JSON summary: per measured step and parent the role inventory (count, sum, union); for
   every forward invocation the device-time overlap between lane 0 work (`partial.0`,
   `correction.0`) and `partial.1` in milliseconds and as a fraction of the shorter one; per parent
   sum versus union; the exclusions; and pooled over the profile the distribution (min, median,
   max) of that overlap fraction per pipeline stage and position. It writes no budget file.
4. `freeze` and `bound_budget` keep refusing pilot input; add that negative control. The full
   budget file additionally stores the pooled overlap summary of item 3, so that a reader can see
   whether the concurrency assumed by the graph was present in the measurement.
5. Prepared commands for one pilot rank on one H800 (replay under `nsys`, export, report-only
   summary), next to the existing prepared commands in the evidence file.

Do not change how the graph composes the lanes in this task. That decision waits for the
measurement.

### D. Held-out tolerances at the scale of the acceptance limits

`compare_held` accepts a readiness error of at most 5% of `max(copy_active_ms, exposed_ms)`. The
replay copy of a 2 MiB block is a few tens of microseconds on the device, so the tolerance is a few
microseconds (about 10 µs in the fixture). No real measurement can meet it: the predicted position
of a landmark is a sum of pooled medians over everything launched before it, and that sum differs
from one held-out parent's observed position by ordinary step-to-step variation. The gate would
refuse every real budget, and with it the formal comparison.

What the check has to decide is whether pooled medians per (stage, position, pass, role) reproduce
the compute envelope and the position of each exchange inside its parent well enough for the
acceptance limits of this project (compute 5%, step 10%), or whether a finer key is needed. Both
compared quantities come from the same attribution, so the check cannot detect an attribution error
and does not need a tolerance sized for one; attribution is covered by the conservation checks and
the fixtures.

Expected:

- Per landmark, the readiness error (pooled prediction versus observed, and pooled versus
  per-occurrence graph) is accepted up to the project's compute error limit applied to that
  parent's measured active time. Take the limit from the existing protocol value, in one named
  place; no new literal.
- The compute-envelope condition stays as it is.
- The file reports, per cell, the largest and the 95th-percentile readiness error as a fraction of
  the parent, and the per-invocation profile of the signed error (median over held-out parents per
  invocation index), so that a systematic dependence on the layer is visible before a finer key is
  considered.
- The misplacement control is rescaled: one misplacement above the limit is rejected and one below
  it is accepted; both are shown in the evidence.

### E. Small items

- In `analyze_formal`, modes skipped for a context-parallel case are skipped silently. Add one
  limitation entry per skipped mode saying why.
- Regenerate `T/cp2_attention_budget_cpu_gates_20261125.json` for the final bytes.

## Scope and context

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD = the commit that adds this brief on top of snapshot
  `abd116d`. The tree is clean.
- Writable: `megatron-sim-engine/`, `tests/`, and the evidence file named in E. Leave every other
  task record, Git state and commits to the lead. Never write in the sibling worktree
  `trace-fidelity-cp2-simulator` (a GPU job is bound to its bytes).
- The pilot window is defined by the first half (`operand_window`, `case.pilot_steps`); the pilot
  recording of `dense_te_cp2` is being produced now under marker `20261125cp2inputs_pilot2`.
- An independent design review of corrections C and D and of the stream question is running in
  parallel; if it changes a decision, a short follow-up brief will say so. Keep the tolerance of D
  and the pilot admission of C each in one place.
- Environment and baseline as in the first brief (`T/codex/assignment_cp2_budgets_1125.md`); your
  previous environment file is `/data/ycfeng/tmp/codex-implement/d1829263-2fd0-4c06-9cab-ba4b3c99386d/env`.
- No GPU, cloud or external action. Do not paste installed Transformer Engine source.

## Acceptance

1. `probe_context_budget.py` passes with the new controls of A (drift admitted and listed; each
   gating file refused), B (a case with a different step window is handled or refused by name, not
   by a literal), C (pilot diagnostic admitted, pilot refused by `freeze` and `bound_budget`,
   report-only summary produced from a fixture profile with one overlapping and one non-overlapping
   forward invocation and the two reported correctly), D (both misplacement controls).
2. Unchanged: native structural anchor 411.97 ms, 768 transfers priced once, 1,620 of 1,620
   children; fixture 96.97 / 97.97 ms; six synthetic and ten real dense cases identical; the 40
   focused tests; both suites keep exactly the failure and error identifiers of
   `T/cp2_simulator_review2_closure_20261125.json`.
3. The timed `off` and `on` commands still run nothing of the diagnostic; the first half's operand
   path files are byte-identical to `abd116d` except where C.1 requires the pilot admission.
4. `git diff --check` clean.

## Expected return

- Report language: English.
- Per correction: what changed and where, and the observed result of its check with exact commands.
- The list of gating and of reported sources for a budget.
- The prepared pilot commands of C.5 and what each writes.
- Anything not done, any contradiction with this brief, remaining limitations. Do not commit.
