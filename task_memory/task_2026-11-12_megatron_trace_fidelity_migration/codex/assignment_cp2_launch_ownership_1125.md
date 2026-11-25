# Task: make the attention-budget analysis accept the two real `dense_te_cp2` diagnostic profiles without weakening launch ownership

## Goal

The analysis that attributes every GPU launch of a diagnostic replay to an attention role
(`tests/integration/megatron_fidelity/analyze_nsys_launches.py` with `budget=…`,
`context_budget_analysis.py`, entry `context_budget.py --report-only`) refuses both real profiles
of the two-step H800 pilot. Independent review `0cc4bf8d` confirmed the two causes and rejected the
lead's quick candidate. Read its findings **F002** and **F003** in full before designing:
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`.
They are the specification of this task; the summary here does not replace them.

1. **Collective labelled by a command that is never entered (F002).** The capture gives each native
   `all_reduce` / `broadcast` a phase range of a freshly constructed command
   (`megatron/profiler/core020_capture.py::observed`), nested inside the command that really issues
   it. The analysis compares that phase with the enclosing parent as if both were owners and stops
   with `Conflicting launch owners` (rank 0 correlation 483089, rank 3 correlation 355480: kernels
   under `dp_allreduce` → its phases → `all_reduce` comm scope → `scaling_replay_io` → `aten::add_`).
   Expected: the enclosing entered command stays the issuer, the collective is a child operation,
   and these particular activities are classified as replay input/output. A foreign **compute**
   phase must still be refused, alone and when a comm or replay-I/O scope is nested inside it (the
   reviewer's counterexample: foreign optimizer compute `[15,17)` with a narrower all-reduce comm
   `[16,17)` around correlation 1 inside a forward parent must be refused).
2. **Training-loop bookkeeping between commands (F003).** 16 activities (0.026560 ms, rank 0) and
   19 (0.034401 ms, rank 3) are launched on the step thread outside every command (first refusals:
   correlations 362444 and 237835). Expected: a separate, reported exclusion that is admitted only
   with a positive witness (recognized operator ancestry and schedule position on the step's own
   thread, outside every command, phase, invocation, autograd and replay-I/O scope, with the exact
   expected count per rank position), never by thread and missing parent alone. Unknown, multiply
   matched, wrong-count and other-thread launches stay refusals. The existing controls that shorten
   a parent range (`short_prefix`, `short_tail`) must keep refusing.

Observable acceptance:

- `context_budget.py --case dense_te_cp2 --report-only --profile <business.json> <diagnostic.sqlite> --output <fresh>`
  completes for rank 0 and rank 3 on the committed code path (no wrapper), run from this checkout
  (the evidence binds absolute source paths of this checkout). The role, wait, forward-overlap and
  parent samples equal the survey outputs `/data/ycfeng/tmp/cp2-budgets-accept-1125/survey-rank{0,3}.json`
  (`samples[0]`), except for fields this task adds or reclassifies on purpose; list every
  difference and its reason. The report shows the bookkeeping ledger (group, correlation, thread,
  position, count, summed and union device time) and the collectives' issuer and child identity.
- Every existing adversarial control of `probe_context_budget.py` keeps its verdict, and the new
  controls named in F002 and F003 exist and behave as specified there (both real nesting shapes
  reproduced synthetically; broadcast; a nested legitimately entered command; foreign compute alone
  and under comm and under replay I/O; invented comm identity; cross-thread attribution; a
  recognizable bookkeeping operator in the wrong position and with the wrong count; a valid
  witnessed gap; a same-time launch on another thread; a worker launch with its own autograd
  command provenance still accepted).
- Unchanged results: `probe_context_budget.py` exit 0; structural anchor 411.97 ms; the focused
  tests (40 passed at entry) plus the tests you add.

## Approach

- Resolve the nearest genuinely entered command on the launch thread first; validate all
  command-owning compute phases at that ownership level; treat a recognized phase-only collective
  as a child operation; classify replay I/O or communication only after ownership is valid.
- For bookkeeping, reuse the existing vocabulary for residual launches where it fits
  (`target_dense_residuals.py`: operator ancestors, same-thread checks, positional selectors, exact
  counts) instead of a second mechanism. Check the pinned training sources for the call sites
  (`/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py`,
  `megatron/training/training.py`).
- The survey wrapper `/data/ycfeng/tmp/cp2-budgets-accept-1125/real_survey.py` and
  `owner_rule_candidate.patch` are diagnostics of the lead, not a design to keep (the wrapper also
  reads `step.get('tid')` where the key is `global_tid`).
- This task does not change what a price is. The pricing basis (GPU-active union versus elapsed
  landmarks, review finding F001) and the forward lane order (F004) are a separate later task; do
  not start them. Keep `active_ms` and all report fields that exist.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `efb3589` or later (the lead may add record commits).
- **A four-H800 recording job (`exp-1126-014929-746135`) and then a CPU qualification run from this
  checkout for several hours and re-check the bytes of the files they bind. Those files are
  read-only for you by sandbox**: everything under `megatron/`, `megatron-sim-engine/`, and in
  `tests/integration/megatron_fidelity/` every file except the writable ones listed next;
  `tests/unit_tests/profiler/test_context_exchanges.py`; the two JSON files
  `cp2_operand_path_cpu_gates_20261125.json` and `target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json`.
  Among the read-only files are `target_timing_cases.py`, `context_budget_protocol.py`,
  `context_operands.py`, `target_dense_fake_work.py` and the capture. If the correct design needs a
  change in one of them (for example the capture emitting an explicit enclosing identity for
  future diagnostics, which F002 recommends), do not work around it with a temporary placement:
  implement what is correct for the existing profiles in the writable files, and describe the
  deferred change precisely in the report for the next task.
- Writable (granted): `tests/integration/megatron_fidelity/analyze_nsys_launches.py`,
  `context_budget_analysis.py`, `context_budget.py`, `probe_context_budget.py`,
  `probe_context_budget_controls.py`, `target_dense_residuals.py` (all in that directory);
  `tests/unit_tests/performance/`; `tests/unit_tests/profiler/test_context_attention_simulation.py`;
  the task directory `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` (new report
  or evidence files only; do not edit `progress.md`, tickets, the two bound JSON files or
  `README.md`). If an in-place write to a granted file is refused by the sandbox, report it at once
  instead of looking for another route.
- `analyze_nsys_launches.py` and `target_dense_residuals.py` also serve the earlier dense cases:
  their behaviour without `budget=` must not change (the launch-oracle tests cover part of it; say
  what else you checked).
- Inputs, read-only: `/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{0,3}/diagnostic.sqlite` and
  `…/samples/business.json`; open SQLite read-only and immutable.
- CPU only: no GPU, no platform job, no cloud-volume access, no `ssh`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`.
  The environment file `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env`
  exports `W P H T I I0 L N M` for the sibling checkout `trace-fidelity-cp2-budgets`; reuse `P I I0
  L N M` and set `W`, `H`, `T` to this checkout, with your own scratch
  `S=/data/ycfeng/tmp/codex-implement/<request id>` and `TMPDIR=$S/tmp`. Acceptance commands:
  - `cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/<fresh>" --structural-directory "$N"` (exit 0);
  - `REQUEST_LOG="$S/x.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/<fresh>"` (411.97 ms);
  - `"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp=…`.
  Probes that create directories exclusively need fresh output directories. Python must not write
  bytecode into the checkout (`-B`).
- Repository style: formal English; names from the domain vocabulary (no `helper`, `manager`,
  `process`, `data`, `enhanced_`, `smart_`, `robust_`, `bounded` names); no comment that restates
  the code; no literal that depends on hardware; no second way to do what an existing mechanism
  does; when a path is superseded, delete it in the same change.

## Expected return

Report language: English. The rules as implemented, with file:line; the launch ledger of both real
profiles; the table of controls with expected and actual verdicts; every difference from the
survey outputs; checks with expected and actual results; the deferred capture change, if any;
limitations (for example ranks 1 and 2 have no profile yet: say what the rule does when a rank
shows a bookkeeping pattern that is not registered). No commit; the lead reviews, reruns and
commits.
