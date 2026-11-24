# Correction assignment — Qwen overlap routing, review findings from 2026-11-24

## Baseline and status

Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap`, branch
`trace-fidelity-qwen-overlap`, HEAD `d7c1fba`. Your earlier request
`5623628a-e43d-4b78-8b33-ff39e742f008` left nine modified tracked files, still uncommitted; its report
is at `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-5623628a-e43d-4b78-8b33-ff39e742f008/implementation.md`.
That work is **not accepted**. An independent review plus my own verification against the cited source
confirmed seven defects. Correct them in this worktree, on top of the current working tree. Do not
revert the parts that are right (the per-rank bucket binding in qualification and parallel replay is
the right direction).

Every claim below I verified myself; the measurements are quoted so you can reproduce them.

## Decisions already made — implement these, do not re-litigate

**D1. `tests/integration/megatron_fidelity/target_timing_cases.py` must be byte-identical to `d7c1fba`.**
Restore it (`git checkout d7c1fba -- tests/integration/megatron_fidelity/target_timing_cases.py`) and
delete `CASE_ROUTES` and the `TimingCase.route` property for good. Its SHA-256 must be
`f74fa0fb792c6b4ac0702649cf03bd9b46403a9fe7867d52172df91462cc1009`.

Reason: that digest is frozen inside the released CPU configuration reports
`target_dense_overlap_operand_cpu_20261121b3inputsb.json` and
`target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputsb.json` (1660 frozen sources each), and
the released 485 GB 4×H800 capture `target_dense_overlap_native_inputs_business_20261121b3inputsb.json`
binds `configuration_report_sha256` to the first of those. Changing the registry's bytes makes
`prepare_matrix("dense_overlap")` fail at `target_dense_timing_matrix.py:265-270`
(`all(verify_hashes(cpu["source_sha256"]).values())`) with no repair short of re-capturing on four H800
GPUs. The registry at `d7c1fba` already contains the `expert_replicas_overlap` entry and its evidence
names, so nothing is lost. Dispatch metadata belongs in the callers named below.

**D2. Qwen overlap operand qualification runs through the overlap qualification pair, not through
`submit_target_qwen_operands.py`.** Revert `submit_target_qwen_operands.py` to `d7c1fba` byte-identical;
it is the non-overlap Qwen route and must stay as released.

`submit_target_dense_overlap_qualification.py` is already case-parameterized (`--case`, `get_case`,
`case.evidence()`, `case.native_directory()`, `case.operand_stem`, `case.operand_marker`,
`case.qualification_directory()`), already requires `case.overlap_grad_reduce`, already reads the
overlap business schema correctly, and already provides the `owner_exit_code` / `freeze_released` /
`verify_release` lifecycle that `prerequisites()` demands at `target_dense_timing_matrix.py:246-249`.
`run_target_dense_overlap_qualification.py` is plan-driven and needs no change at all. The only
family-specific thing is the hardcoded `qualify_target_dense_operands.py` at
`submit_target_dense_overlap_qualification.py:22` and its companion entry in the frozen source list at
lines 65-68. Replace those two with a single per-family selection in that file, so that adding another Qwen
overlap case costs zero edits there. Also make sure the per-family qualification program and the
`--ring-schedule` input it needs are both reflected in the plan's command and frozen source set.

Do **not** rename `submit_target_dense_overlap_qualification.py`. Its absolute path is a key in released
frozen source sets; renaming breaks hash verification exactly as D1 describes.

**D3. The overlap native business schema is whatever `run_target_overlap_operands.py` writes.** I read
the released file: its top-level keys are `case, configuration_report, configuration_report_sha256,
configuration_sha256, deterministic_backward, execution_completed, python, qualified_native_operands,
scope, source_hashes_unchanged, target_commit, torch, total_rank_steps, worker_node`. There is **no**
top-level `target_source`, and `commands[0]["directory"]` is already the native directory
(`…/target_dense_overlap_native_inputs_20261121b3inputsb`), not a parent of it. Consumers must take the
target source from their own `--target-source` argument, the way `target_dense_fake_work.py:150` does
(`target = options.target_source.resolve()`), and the native directory from `case.native_directory()`.

**D4.** Keep `prepare_matrix("dense")` and `prepare_matrix("dense_overlap")` output byte-identical to
`d7c1fba`. This is the regression guard for every edit to `target_dense_timing_matrix.py`.

**D5. Out of scope:** `submit_target_qwen_fake_work.py` (the formal matrix invokes
`target_qwen_fake_work.py` directly, so the single-rank wrapper needs no overlap case), any GPU
submission, any cloud write, any Git commit, and any edit to released receipts in `task_memory/`.

## Defects to correct

**F1 (critical).** `target_qwen_fake_work.py` `OperandReplay.all_reduce` clones the tensor
(`local = tensor.detach().clone()`) and then calls `self.replay.all_reduce(local, op, members)`. Inside
`DenseReductionReplay.all_reduce` the bucket is resolved as
`bucket_metadata if bucket_metadata is not None else self.bucket_by_tensor.get(id(tensor))`, so the
clone's `id()` misses, `runtime_bucket` is `None`, and with a bucket layout present the native
`ddp_bucket` record raises `ValueError("Fake collective bucket identity differs from native")`. Every
`expert_replicas_overlap` rank would abort inside `run_strict_state_replay` before a single timing
command. Resolve the bucket from the source tensor's identity before cloning and pass it through
`bucket_metadata=`. Note the existing `all_reduce_clone` helper (`dense_reduction_replay.py:361`) exists
for exactly this, but it clones and replays in one call, whereas this caller must run the original send
between the clone and the replay — so reuse its lookup, not necessarily the method.

**F2 (critical).** Three consumers read `business["target_source"]`, which the overlap schema does not
have: `target_qwen_fake_work.py::main`, `qualify_target_qwen_operands.py::main`, and
`submit_target_qwen_operands.py:70`. The third disappears with D2. Fix the first two per D3, and make
sure nothing else derives the native directory from `Path(business["commands"][0]["directory"]).parent`
for an overlap case.

**F3 (high).** Addressed by D1. Beyond the registry, `target_dense_timing_matrix.py` and
`prepare_target_dense_overlap_timing_cpu.py` also appear in released frozen sets
(`target_dense_overlap_timing_cpu_20261121b3formal.json`, 1669 sources, and the native/qualification
receipts), but their artifacts are CPU-regenerable, so editing them is allowed and I own the
re-generation and merge ordering. Keep those edits as small as the result allows, and keep D4.

**F4 (high).** `prepare_target_dense_overlap_timing_cpu.py::prepare` writes
`dense_replay={"passed": True, "scope": "Qwen uses the shared DenseReductionReplay path; …"}` without
running any probe. A readiness gate that reports its own assumption is worse than no gate: the consumer
`target_dense_timing_matrix.py` requires `readiness["dense_replay"]["passed"]`, and
`submit_target_qwen_fake_work.py:88-93` requires the same field for the non-overlap case where it is a
real measured section with `cases` (see the released `target_qwen_timing_replay_cpu_20261119zzdi.json`).
Had a real CPU probe run, it would have caught F1. So:

- Run real probes for the Qwen overlap case that exercise both `OperandReplay` and
  `_TimedReductionReplay` bucket binding on CPU, and report their measured results. No field may be set
  to `True` without a probe that could have set it to `False`.
- Pass every executed probe script into `task_module_sources(...)`. The current manual list drops the
  transitive imports `probe_target_capture.py`, `target_dense_fake_work.py`, `target_moe_work_audit.py`
  and `target_reduction_capture.py`, so edits to those bypass the readiness freeze.
- The new `expert_replicas_overlap` branch of `prerequisites()`
  (`target_dense_timing_matrix.py::prerequisites`) is a stripped copy of the `dense_overlap` branch. It drops
  `timed_parallel_replay_boundaries_exact == 40`, `timed_parallel_metadata_records == 40`,
  `receipt["image"] == IMAGE`, `native["source_hashes_unchanged"]`, the rank-coverage check, the
  `native_verified` and `cpu_qualification` files, the `TARGET`-scoped hash verification from
  `native_owner["source_sha256"]`, `training_arguments(case, native)`, the `deterministic_backward`
  agreement, the per-rank non-empty unique `bucket_layout` check and the per-(rank, step)
  `ddp_bucket_metadata` completeness check. `source_paths()` also omits `readiness["source_sha256"]`,
  and `prepare_matrix()` omits `planned_ddp_grad_comm_records` and `planned_strict_state_replays`.
  Share the family-independent overlap validation between `dense_overlap` and `expert_replicas_overlap`
  as one path with small per-family additions, rather than maintaining two copies that drift. D4 is the
  guard that this does not change Dense behaviour.

**F5 (medium).** With D1 and D2 applied, routing lives in the callers. Make the remaining dispatch come
from `case.family` and `case.overlap_grad_reduce` rather than from literal case names: the Qwen CLI
`choices` should be derived from the registry's Qwen-family cases, the qualification's `overlap_case`
should follow `case.overlap_grad_reduce`, and the fixed-ring hypothesis should be required from the
case's own data-parallel group size rather than a name list. Target: adding the next Qwen overlap case
is one registry entry plus zero caller edits.

**F6 (medium).** `qualify_target_qwen_operands.py::qualify_reductions` keys `scalar_groups` by `tuple(members)`,
keeping only the first shape, while the replay lookup matches on both members and shape
(`dense_reduction_replay.py:282-283`: `row["members"] == members and row.get("shape", [1]) ==
list(tensor.shape)`) and the Dense qualifier already keys by `(tuple(members), tuple(inputs[0].shape))`
(`qualify_target_dense_operands.py:203`). With `TREE_SUM_SHAPES = {(4, (1,)), (8, (1,)), (4, (2,))}` a
4-member group that reduces both a 1-element and a 2-element FP32 `SUM` loses the second shape and
replay raises `ValueError("Native scalar group or step is absent from the qualified schedule")`. Key by
members and shape. Separately, when `overlap_case is None`, `qualify_reductions` silently accepts
records carrying `ddp_bucket` / `ddp_bucket_metadata`; reject them instead, so a non-overlap
qualification can never pass over overlap operands.

**F7 (low).** Remove the dead and unreachable code this change introduced: the unread `"qualification"`
and `"readiness"` route keys (gone with D1), the `if case.configuration:` guard in
`prepare_target_dense_overlap_timing_cpu.py::source_paths` that is followed by an unconditional
`case.configuration.read_text()` at line 129, the unreachable `overlap_case.overlap_grad_reduce` and
`native_business is None` guards in `qualify_target_qwen_operands.py::qualify_reductions` and
`target_qwen_parallel_replay.py::replay_qwen_timed_steps`, the unused `native_directory` / `qualification` locals at
`target_dense_timing_matrix.py::rank_commands`, and the identity dict comprehension at
`prepare_target_dense_overlap_timing_cpu.py::prepare`. In `replay_qwen_timed_steps`, make `case` a required
argument instead of `get_case(case or "expert_replicas")` — the current default silently turns every
overlap check off when a caller forgets the argument.

Extend the unit tests accordingly. The present fixtures use symmetric one-bucket cross-stage groups
(`range(rank % 2, 8, 2)`) and 1-element `torch.int32` tensors, so
`test_qwen_overlap_qualification_binds_native_bucket_layout_and_scalar_schedule` never reaches
`scalar_sum_trees` (`report["groups"] == []`) or `simple_ring_sum` despite its name. Cover instead: a
PP=2 asymmetric layout (stage 0 multi-bucket dense `[0,1,2,3]` plus expert `[0,2]`/`[1,3]`, stage 1
single-bucket dense `[4,5,6,7]` plus expert `[4,6]`/`[5,7]`), FP32 scalar trees with both shapes on a
4-member group, `OperandReplay.all_reduce` against a bucket layout (this is the F1 regression test),
`_TimedReductionReplay`, and `prepare_matrix("expert_replicas_overlap")`.

## Scope

- Writable: the whole worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap`,
  except that `target_timing_cases.py` and `submit_target_qwen_operands.py` must end byte-identical to
  `d7c1fba`, and nothing under `task_memory/` may be edited apart from your own
  `codex-implement-*/` output directory.
- Expect to touch: `target_dense_timing_matrix.py`, `prepare_target_dense_overlap_timing_cpu.py`,
  `qualify_target_qwen_operands.py`, `target_qwen_fake_work.py`, `target_qwen_parallel_replay.py`,
  `submit_target_dense_overlap_qualification.py`, `tests/unit_tests/profiler/*`.
- Python: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. Run tests with
  `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp` and
  `-p no:cacheprovider`.
- No GPU, no RJob submission, no cloud write, no Git commit, no history rewrite.

## Acceptance

1. `sha256sum tests/integration/megatron_fidelity/target_timing_cases.py` →
   `f74fa0fb792c6b4ac0702649cf03bd9b46403a9fe7867d52172df91462cc1009`, and
   `git diff d7c1fba -- tests/integration/megatron_fidelity/{target_timing_cases.py,submit_target_qwen_operands.py}`
   → empty.
2. `prepare_matrix("dense")` and `prepare_matrix("dense_overlap")` byte-identical to `d7c1fba` under
   stubbed `source_paths`/`prerequisites` and a fixed timestamp, with the real 4×H800 bucket layouts
   (`{0: 65, 1: 65, 2: 1, 3: 1}`) taken from
   `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_overlap_native_inputs_business_20261121b3inputsb.json`.
   Report both plan SHA-256 values.
3. A test that fails before your F1 fix and passes after it, exercising `OperandReplay.all_reduce`
   against a native `ddp_bucket` record.
4. A test that fails before your F6 fix and passes after it, with both a 1-element and a 2-element
   FP32 `SUM` on the same 4-member group surviving qualification into replay.
5. The Qwen overlap readiness report contains a measured `dense_replay` section with per-case results,
   and no field in it is set without a probe that could have failed. Report the probe commands and
   their observed output.
6. `prerequisites("expert_replicas_overlap")` enforces every family-independent overlap check the
   `dense_overlap` branch enforces; state in your report, per bullet of F4's third item, where each
   check now lives.
7. The whole profiler and fidelity unit suite passes, at least the seven files the review ran:
   `test_target_timing_cases.py`, `test_target_dense_timing_matrix.py`, `test_target_overlap_operands.py`,
   `test_target_qwen_operands.py`, `test_target_qwen_operand_submission.py`,
   `test_dense_reduction_replay.py`, `test_target_full_profile_fake.py`. Report the exact count.
8. `git diff --check d7c1fba` clean.
9. `/usr/bin/grep -rn "CASE_ROUTES\|\.route\b" tests/integration/megatron_fidelity --include='*.py'`
   returns no hit in the fidelity harness (unrelated `router`/`MoELayer.route` matches are fine).

## Report

State, per finding F1–F7, what you changed and the evidence. Give the exact commands and observed
values for every acceptance item, PASS/FAIL each. Name anything you could not verify on CPU and why.
If you disagree with D1–D5, say so in the report with evidence — but implement them as written.
