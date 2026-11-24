# Task: scope the consumption-time source gate and make `--record-overlap-events` work in `off` mode

## Context and decisions

The `dense_overlap` native timing job `exp-1124-175500-971149` failed with
`ValueError: Native overlap bucket events changed identity or collective order` because its first
`--timing-mode off` window produced **zero** DDP bucket records. The cause is verified in source:

- `megatron/profiler/cmd.py:545-558` — `CMD.set_current_cmd` stores the global current CMD only when
  `cmd._is_timing_enabled() or cmd._is_kernel_ground_truth_enabled()`. In `--timing-mode off` it stores
  `None`, so `CMD.get_current_cmd()` returns `None`.
- `megatron/profiler/core020_capture.py::CoarseCapture._overlap_gradient_buckets` — `_overlap_gradient_buckets` returns the unobserved
  native call when `current is None`, so no record is ever built in `off` mode.
- `megatron/profiler/core020_capture.py::CoarseCapture.installed.step` — the `elif self.record_overlap_events:` branch already
  installs the `start_grad_sync` / `finish_grad_sync` hooks in `off` mode, so the intent is present and
  only the gate defeats it. That branch is currently dead on arrival.
- `megatron/profiler/core020_capture.py::CoarseCapture.operation` — `CoarseCapture.operation()` builds a real CMD through
  `self.command(name, state)` in **every** mode (it passes `stage_operations_trace_dict=self.traces`,
  `rank_id=self.rank`, `current_iter`, `stage_id`, `mg_state`). `installed()`'s `backward` wrapper enters
  `self.operation("backward_step")` unconditionally, and `finalize_model_grads_func` is wrapped with
  `self.timed(..., "dp_allreduce", "finalize")` unconditionally. So a correct, fully attributed CMD is
  live when the bucket hooks fire in `off` mode — it is simply not the *global* current CMD.

Separately, the mandatory capture fix cannot be consumed under the current source gate. Measured:

| Released artifact | frozen entries | under `TARGET` | harness-owned |
| --- | --- | --- | --- |
| `target_dense_overlap_operand_cpu_20261121b3inputsb.json` | 1660 | 1653 | 7 |
| `target_dense_overlap_timing_cpu_20261121b3formal.json` | 1669 | 1652 | 17 |
| `target_dense_overlap_operands_20261121b3inputsb.json` | 6 | 0 | 6 |
| `target_qwen_expert_operands_20261118d.json` | 4 | 0 | 4 |
| `target_qwen_tp_operands_20261118v.json` | 4 | 0 | 4 |

The harness-owned entries of the two CPU reports include
`megatron/profiler/core020_capture.py`, `megatron/profiler/cmd.py`,
`tests/integration/megatron_fidelity/target_timing_cases.py` and
`tests/integration/megatron_fidelity/target_dense_timing_matrix.py`.
`prerequisites()` demands `all(verify_hashes(...).values())` over those whole sets, and
`submit_target_native_timing.py:prepare_plan` calls `prerequisites()`. Under that gate, fixing the
capture or bumping a marker makes the retry unbuildable, and re-earning the gate would mean re-reading
485 GB on CPU or re-capturing it on four H800 GPUs after every harness correction. The user has
authorized narrowing the consumption-time gate (recorded below as D6).

Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`,
branch `trace-fidelity-target-reductions`, HEAD `2772aa9`.
Existing changes to preserve: the working tree carries many untracked `task_memory/*.json` receipts.
Leave every one of them alone; they are released evidence.

### D6 — consumption-time source口径 (authorized by the user)

In `tests/integration/megatron_fidelity/target_dense_timing_matrix.py::prerequisites`, replace every
full-set `all(verify_hashes(<released artifact>["source_sha256"]).values())` gate with **one** shared
mechanism:

- **Fail** when any frozen entry under `TARGET` (`/data/ycfeng/tmp/megatron-target-685fb8b`, the
  immutable upstream Megatron checkout at `685fb8bd970185e9ac3283fe32a5d6667bf4b268`) no longer matches
  its recorded digest. This keeps 1652–1653 of the 1660/1669 entries enforced.
- **Report, do not fail,** harness-owned entries (anything not under `TARGET`) whose digest no longer
  matches. Return them from `prerequisites()` so every downstream submission receipt records exactly
  which harness files changed since the artifact was produced.
- Keep **every** existing content-level check exactly as it is: `passed`, `execution_completed`, `case`,
  `ranks`, `steps`, `total_rank_steps`, `arguments == training_arguments(case, native)`,
  `native_business_sha256`, `native_directory`, `configuration_report_sha256`, the per-rank bucket
  layout non-emptiness/uniqueness checks, and the per-(rank, step) `ddp_bucket_metadata` set comparison
  against `case.bucket_layout(rank, native)`. Those are what actually establish that a released
  artifact still describes this case; the registry's substantive fields are re-derived and compared
  there, which is why its file digest is redundant for substance and blocking for markers.
- Apply the same mechanism to the non-dense branch, including the existing profiler-scoped gate at
  `target_dense_timing_matrix.py:353-356` (`capture_hashes and all(verify_hashes(capture_hashes)...)`).
  It is the same defect: the capture fix would otherwise break the already-released Qwen timing slice.
  The existing TARGET-scoped gate in `target_source_drift` is the precedent to follow.
- Do not add a per-file exclusion list, a flag to choose strictness, or a way to refresh a recorded
  digest in place. One rule, derived from the path, with the drift reported.

### D7 — `off`-mode overlap events

In `megatron/profiler/core020_capture.py`, let `CoarseCapture` keep its own reference to the CMD that
`operation()` has entered, and use it as the source for the overlap bucket observation:

- Add one instance attribute (suggested name `active_command`, initialized to `None` beside
  `self.current = None`) that `operation()` sets and restores with the same save/restore discipline it
  already uses for `self.cmd_type.set_current_cmd(...)`, so nesting stays correct.
- In `gradient_buckets`'s `synchronize`, pass `current or self.active_command` into
  `_overlap_gradient_buckets`. **Only** the overlap branch. The non-overlap branch at lines 198-205
  must keep using the global current CMD, so that `off`-mode non-overlap capture is bit-for-bit
  unchanged.
- In `finish_gradient_buckets`'s `finish`, source `current` the same way, so `wait_cmd_uid` is attributed
  to the live `dp_allreduce` CMD instead of `None`.
- Change nothing else. In particular: do not widen `CMD.set_current_cmd`, do not emit records with
  `None`/placeholder attribution, do not add a timing-mode branch inside the record construction, and
  do not touch `timing_domain` / `metadata_only`, which must stay `"actual"` / `False` for this case.

In traced modes `self.cmd_type.get_current_cmd()` and `self.active_command` are the same object, so the
fallback must be a no-op there — verify that, do not assume it.

### D8 — marker bump for the native timing retry

`20261121b3formal` is consumed by the failed job, so the retry needs a fresh marker. In
`tests/integration/megatron_fidelity/target_timing_cases.py`, change **only** the `dense_overlap`
entry's `marker` from `"20261121b3formal"` to `"20261121b3formal2"`. Leave its `native_marker` and
`operand_marker` at `"20261121b3inputsb"` — those name released artifacts. Leave every other case,
including `expert_replicas_overlap`, untouched. The `marker` change renames the readiness artifact to
`target_dense_overlap_timing_cpu_20261121b3formal2.json`; regenerating it is step 4 below.

### D9 — CPU proof before any GPU time

`tests/integration/megatron_fidelity/probe_target_gradient_buckets.py` is the established CPU-only
fixture for this capture (fake transport, `use_cuda=False` CMD subclass, real
`_ParamAndGradBucketGroup`). Extend it so it also covers the `off` + `record_overlap_events` path, and
drive the CMD through `meter.operation("backward_step")` rather than assigning one, so the probe
exercises the real coupling that production uses. The probe must establish, for the `off` case:
records exist for every bucket; `trigger_op == "backward_step"`; `_rank_id` and `_trace_dict` come from
the live CMD (`_trace_dict is meter.traces`); `timing_domain == "actual"`; `metadata_only is False`;
`status == "completed"`; `completion_observed_timestamp_ms`, `wait_start_timestamp_ms` and
`wait_end_timestamp_ms` are not `None`; the per-sample event key tuple
`("bucket_id", "bucket_offset", "bucket_numel", "bucket_numel_unpadded", "param_count", "grad_dtype",
"group_ranks")` matches the published collective order; and a `ddp_grad_comm` event reached
`meter.traces`. Those are the fields `run_target_native_timing.py:18-44` validates on the worker, so
the probe is the gate that decides whether the GPU retry is worth submitting.

## Scope and authority

Writable:

- `megatron/profiler/core020_capture.py`
- `tests/integration/megatron_fidelity/target_dense_timing_matrix.py`
- `tests/integration/megatron_fidelity/target_timing_cases.py` (the one `marker` field in D8 only)
- `tests/integration/megatron_fidelity/probe_target_gradient_buckets.py`
- any `tests/integration/megatron_fidelity/test_*.py` whose expectations D6/D7/D8 legitimately change
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-*/` for your report

Out of scope, do not touch:

- `megatron/profiler/cmd.py` — read it, do not change it
- any `task_memory/**/*.json` receipt (released evidence), any cloud path under `/mnt/`
- GPU submission, `submit_*.py` launch behaviour, Git operations, commits, task records other than your
  own report directory
- the `.worktrees/trace-fidelity-qwen-overlap` and `.worktrees/trace-fidelity-overlap-simulation`
  worktrees
- `tests/integration/megatron_fidelity/test_target_dense_residuals.py`'s **20 pre-existing failures**:
  five residual policies dated 2026-11-20 freeze `core020_capture.py` at `a50a7360b9c55a1f` while the
  committed file is already `9e8a6fc2882ebba6` after commits `bf31a90`, `7358300`, `4cebcb3`. Your D7
  change moves that digest again. Those tests stay red and are tracked as an open issue. **Do not
  refresh a frozen digest to silence a test, anywhere, for any reason.** If a test you are allowed to
  edit fails only because a digest moved, report it instead of updating the digest.

Scratch: `/data/ycfeng/tmp/codex_overlap_capture_1124/`. `/tmp` is memory-backed; do not use it for
anything large.

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. The frozen target checkout is at
`/data/ycfeng/tmp/megatron-target-685fb8b` and must be passed as `--target-source` where a script wants
it. No package installs, no GPU, no network, no deletions or moves.

Routine implementation choices inside these decisions are yours. Return scope, interface, data-format
and authorization questions to the lead.

## Actions and checkpoints

1. D7 capture fix, then D9 probe extension. Print `TASK 1 DONE:` with the `off`-mode record evidence.
2. D6 gate scoping in `prerequisites()`, including the non-dense branch. Print `TASK 2 DONE:` with the
   call sites changed and the shape of the returned drift report.
3. D8 marker bump. Print `TASK 3 DONE:`.
4. Re-run the CPU readiness preparation so the `20261121b3formal2` readiness artifact exists, using the
   existing `prepare_target_dense_overlap_timing_cpu.py` mechanism and whatever entry point the repo
   already uses for it. If that preparation writes outside your scope or needs a receipt file under
   `task_memory/`, **stop and report** instead of writing it — the lead will run it.
5. Stop and report after step 4 (or at the first blocker).

## Acceptance

- `cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity && timeout 1800s /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -x -q probe_target_gradient_buckets.py` is not a test module; instead run the probe the way the repo runs it and show the `off`-mode assertions passing.
- The seven-file suite the 2026-11-24 review used must stay green except for the 20 known residual
  failures. Report the exact file list you ran, with counts, and name any test whose expectation you
  changed and why D6/D7/D8 makes the old expectation wrong.
- `prerequisites(paths, case="dense_overlap")` must succeed with the edited `core020_capture.py`,
  `target_timing_cases.py` and `target_dense_timing_matrix.py` in place, once the step-4 readiness
  artifact exists — and must still **fail** if a file under `TARGET` is perturbed. Demonstrate both
  directions with a temporary, reverted perturbation; never leave `TARGET` modified.
- `prerequisites(paths, case="dense")`, `("expert_replicas")` and `("tensor_parallel")` must still
  succeed, proving D6 did not break the released non-overlap slices.

## Report

Status, changed files with file:line reasons, the exact commands with expected and actual results and
PASS/FAIL/NOT RUN, deviations, and questions for the lead.
