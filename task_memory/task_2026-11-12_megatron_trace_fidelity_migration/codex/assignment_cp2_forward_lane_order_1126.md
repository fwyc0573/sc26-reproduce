# Task: forward attention lanes of `dense_te_cp2` are composed in the order the measured regime shows (review `0cc4bf8d`, finding F004)

## Goal

The simulator's context-parallel attention graph
(`megatron-sim-engine/src/core/context_attention.py::p2p_attention`) lets the two forward lanes of
one attention invocation overlap, and the held-out projection (`context_budget.py::project`)
computes the same parallel maximum independently. In both real pilot profiles (ranks 0 and 3,
`CUDA_DEVICE_MAX_CONNECTIONS=1`) all 64 of 64 forward invocations per rank ran
`setup → partial.0 → partial.1 → correction.0 → correction.1` with no kernel or memory
intersection between the lanes. Independent review `0cc4bf8d` (finding **F004**, read it in full:
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`)
sets the rule adopted in `requirements.md` (section of 2026-11-26) and ticket 03:

- the **strategy** owns the semantic issue order, the streams and the real data dependencies;
- the **trace/budget binding** owns the validated execution regime (device, software, connection
  setting, case, overlap evidence);
- the **scheduler** applies rank-local serial compute composition when that regime qualifies.

Observable result wanted:

1. One rule, used by both the production graph and the held-out projection, composes the forward
   roles of a rank in the measured issue order when the bound regime qualifies. Nodes are emitted
   in topological order (the scheduler reads predecessor finishes in insertion order, so adding an
   edge to the present insertion sequence is not enough). The transfer after its post, the remote
   first-use dependency, the corrections, the final join and the finish node are preserved. Ranks,
   transport and memory engines are not serialized with compute. Backward keeps its single compute
   lane: partial through the local query-gradient update before the drain, key/value-gradient
   correction after it; a later wait on the same exchange is not a second transfer or price.
2. Without a bound regime the structural result is unchanged (anchor below: 411.97 ms, 768
   transfers, 1,620 of 1,620 children). No regime is assumed from a literal: it is read from the
   binding, and an unknown, mixed or unqualified regime is refused or keeps the separately named
   policy that was validated for it; it never silently falls back.
3. **Early and delayed peer release are both tested in the model and their meaning is stated.**
   Establish from the pinned Transformer Engine source (the lines the review cites:
   `TE:1905–1908,1925–1942,2141–2148,2244–2247`) and from the two real pilot profiles whether the
   wait for the remote block holds the issuing host thread (then everything issued after it on the
   rank is delayed with it) or is only enqueued on one stream (then the local correction issued
   after it can still run). Report the evidence with file:line and with the measured host and
   device timestamps of the drain, post and first dependent work in the profiles. If the evidence
   decides the question, implement that behaviour and test both an early and a late release; if
   it does not, implement the issue order and the resource readiness as separate dependencies so
   that either outcome is a binding value, and specify the one GPU control that decides it
   (exact replay perturbation, expected observations for each outcome, on the two-step pilot
   operands, one H800) without running it.
4. A full-window lane check in the analysis, replacing the one-direction opportunity flag
   (`context_budget_analysis.py`, about lines 84 to 107 before the last change): for every forward
   invocation of every rank, stage, context-parallel position and measured step it requires both
   streams, the role runs, launch and device times, kernel and memory intersections, outstanding
   work in both directions (last device end of a role against the first launch of its successor),
   and the connection setting and identity; the verdict per rank is serial-in-issue-order,
   overlapping, or refused (mixed order, a missing lane, changed setting). For the formal window
   that is 2,560 forward invocations over four ranks and ten measured steps; the count must come
   from the case, not from a literal. Include a positive-overlap control and a mixed-order control.
5. On the two real pilot profiles the report-only analysis still completes and now states the
   lane verdict with its evidence (64 of 64 serial on both ranks; the review measured minimum
   positive gaps after `partial.0` of 200.750 / 84.753 / 81.186 µs on rank 0 and
   204.472 / 84.229 / 81.065 µs on rank 3 — reproduce or explain any difference).

## Approach

- Prices are not this task: keep the price source as it is (another assignment, running in the
  sibling checkout `trace-fidelity-cp2-budgets`, adds an elapsed-time measurement in
  `target_dense_fake_work.py` and `context_budget_protocol.py`; do not touch those files and do
  not change what a price means). Do not fit anything to a native result.
- A regime is an observed fact with provenance, not a property of a strategy name; the next case
  (another device, another connection setting, another strategy) must need one new binding value
  and no caller change.
- Prefer the smallest change that makes the graph and the projection share one composition rule;
  remove the second implementation rather than keeping two.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator` (HEAD at submission `0c5fbf8` or later; the lead adds task
  records while you work — leave `progress.md`, tickets, `requirements.md`, `README.md` alone).
- **A queued GPU recording and its later qualification bind 1,833 source files of this checkout
  by SHA-256. Do not modify any of them.** Writable code is limited to:
  `megatron-sim-engine/src/core/context_attention.py`,
  `tests/integration/megatron_fidelity/{context_budget.py,context_budget_analysis.py,context_budget_diagnostic.py,analyze_nsys_launches.py,target_dense_residuals.py,probe_context_budget.py,probe_context_budget_controls.py}`,
  unit tests under `tests/unit_tests/` except `tests/unit_tests/profiler/test_context_exchanges.py`,
  and new files next to them. In particular do **not** edit `megatron/profiler/*`,
  `megatron-sim-engine/src/core/context_trace.py`, `context_budget_protocol.py`,
  `target_dense_fake_work.py`, `context_operands.py`, `context_operand_runtime.py`,
  `context_exchanges.py`, `target_timing_cases.py` or any file under `frozen_cases/`. If the
  correct change needs one of them (for example the simulator's scheduler outside
  `context_attention.py`), stop that part, say exactly what is needed and why, and deliver the rest.
- Real profiles (read-only): `/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{0,3}/samples/business.json`
  and `…/rank{0,3}/diagnostic.sqlite`; launch ledgers
  `task_memory/…/cp2_pilot_launches_20261126_rank{0,3}.jsonl.gz`. Real-profile analysis works only
  from this checkout (evidence binds absolute source paths).
- CPU only: no GPU, no platform job, no cloud-volume access, no `ssh`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`.
  `/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1/run-env` sets
  `W P H T I L N` for this checkout (copy it to your own scratch
  `S=/data/ycfeng/tmp/codex-implement/<request id>` and redirect its scratch paths). Checks that
  must keep their results:
  - `cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/<fresh>" --structural-directory "$N"` (exit 0; controls whose expected verdict changes on purpose must be listed with the reason);
  - `REQUEST_LOG="$S/x.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/<fresh>"` (411.97 ms);
  - `"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp=…` (42 passed at entry, plus yours);
  - for both ranks: `"$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile <business.json> <diagnostic.sqlite> --output <fresh>` (exit 0; role, wait, parent and exclusion samples unchanged).
- Repository style: formal English; names from the domain vocabulary (no `helper`, `manager`,
  `process`, `data`, `enhanced_`, `smart_`, `robust_`, `bounded` names); no comment that restates
  the code; no hardware-dependent literal; no second way to do what an existing mechanism does.

## Expected return

Report language: English. The evidence on the host-held versus stream-enqueued wait; the
composition rule and where the regime is bound; changed paths; predicted join times of the early
and late release tests under the old and the new rule; the lane verdicts on both real profiles;
checks with expected and actual results; anything that needs a bound file; remaining limits.
No commit; the lead reviews, reruns and commits.
