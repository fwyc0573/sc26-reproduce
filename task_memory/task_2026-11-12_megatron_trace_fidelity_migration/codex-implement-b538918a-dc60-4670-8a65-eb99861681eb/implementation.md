# 1. Assignment and outcome

Build target Dense formal Q6 analysis and its CPU RJob launcher, preserving the accepted old-Dense methodology, thresholds, repetition/sample pairing, simulator, capture sources, and existing receipts.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.

Allowed writes were `tests/`, new analysis/plan JSON files under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`, and the supplied private scratch directory. All implementation changes stay within those paths. No Git operations, delegation, dependency installation, GPU operations, platform submission/query, or cloud access occurred.

Read the named requirements, measurement/accounting plan, recent progress, both comparison/attribution reports, prior implementation verification commands, launcher/admission examples, staged-input manifest, and source/provenance evidence. No applicable AGENTS.md or CLAUDE.md files were found in the inspected working tree or ancestor locations.

**Outcome: partial.** The software implementation, focused required regressions, mocked-platform tests, and local diagnostic replay are complete. Operational readiness and full validation remain limited by:

- The existing `dw` and `dl` submission receipts are mode 0600. The launcher correctly refuses its worker-readability guard; these receipts were not changed.
- Native `dw` SQLite/profiles and fake Nsight profiles are not staged locally. Re-attribution must run through the lead-owned cloud CPU job. The `dm` residual JSON was not present locally when checked.
- Fake residual allowances require independent fake capture/source evidence. They are deliberately not inherited from native.
- Unfiltered profiler collection encounters an unchanged import/dependency problem outside the changed files. The remaining profiler selection passes.

Final acceptance remains with Claude. No successful native re-qualification, formal Q6 verdict, job submission, or acceptance is claimed.

# 2. Changes

## Changed and new files

| File | Status | Behavior and reason |
| --- | --- | --- |
| `tests/integration/megatron_fidelity/analyze_nsys_launches.py::analyze` | Modified | Retains enclosing NVTX ranges on the actual CUDA launch thread for unknown activities, plus step start/end and thread identity. Supplies source provenance without a kernel-name classifier or GPU-window clipping. Existing attribution/qualification behavior remains unchanged for ordinary callers. |
| `tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py:21` | Modified | Adds optional native/fake residual qualification to `summarize_steps`. Keeps existing compute/phase values and legacy default qualification; preserves orphan and unclassified-compute rejection. |
| `tests/integration/megatron_fidelity/target_dense_residuals.py:1` | New | Implements fail-closed native explained-residual accounting, independent fake-policy support, exact group counts, source hashes, positional/provenance guards, full residual evidence, and separate GPU-time summaries. |
| `tests/integration/megatron_fidelity/target_dense_q6.py:1` | New | Implements per-repetition/rank/phase Q6 arithmetic, zero-actual undefined relative errors, descriptive median-of-repetition-medians with spread, and Markdown tables. No aggregate descriptive value controls acceptance. |
| `tests/integration/megatron_fidelity/analyze_target_dense_q6.py:1` | New | Reads target-format captures, verifies staged/native hashes and sample membership, performs native/fake attribution, prepares individual four-rank simulations, invokes the unchanged simulator, and emits JSON/Markdown plus failure evidence. Provides diagnostic and optional partial-formal previews. |
| `tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py:1` | New | Implements native/formal CPU job planning, dry-run serialization, release prerequisites, source/plan SHA binding, exclusive new evidence files, terminal waiting, and independent release checks. |
| `tests/integration/megatron_fidelity/TARGET_DENSE_Q6.md:1` | New | Documents quantities, phase membership, residual rules, fake policy schema, launcher usage, outputs, and known prerequisites. |
| `tests/unit_tests/profiler/test_target_dense_residuals.py:1` | New | Tests exact native counts, missing/extra/misplaced/wrong-thread/wrong-source activities, no phase/total contamination, orphan rejection, fake independence, source binding, and launch-thread SQLite provenance. |
| `tests/unit_tests/profiler/test_target_dense_q6_launcher.py:1` | New | Tests mocked resources/mounts/source hashes, formal terminal/release refusal, backend/image/protocol guards, plan permissions, terminal-before-release ordering, and negative identity/container/resource evidence. |
| `tests/unit_tests/performance/test_target_dense_q6.py:1` | New | Tests zero actual, boundaries, invalid values, independent rank/phase/repetition verdicts, no cancellation, diagnostic/formal separation, sample preservation, and descriptive-only aggregation. |
| `tests/unit_tests/performance/test_target_dense_q6_pipeline.py:1` | New | Exercises all 90 formal/diagnostic simulation identities with mocked capture/simulator IO; verifies 48 compute cells, 96 explanatory cells, and retained simulator refusals without passing incomplete windows. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_q6_analysis_plan_20261119executor.json:1` | New | Records implementation bindings, protocol, phase mapping, lead dry-run commands, verification counts, frozen-hash verification, and prerequisites. This is an implementation handoff plan, not a submitted job receipt. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_q6_diagnostic_preview_20261119executor.json:1` | New | Retains selected diagnostic numbers, every sample error, native reference medians, unqualified dl compute values, reference hashes, full report paths/hashes, and limitations. |

Pre-existing receipts and task records remain intact. Their untracked status/count was supplied by the assignment, not independently checked with Git. All **1,678** hashes in the formal matrix were checked and remain unchanged, including the protected worktree paths and pinned target sources. The simulator, `build_active_compute_trace.py`, `capture_target_native.py`, `run_old_dense_native_controls.py`, and `target_runtime_probe.py` were not edited.

## Explained-residual rule

`explain_native` at `target_dense_residuals.py::explain_native` uses activity kind, enclosing ATen/NVTX ranges, launch-thread identity, source-established order, and forward/optimizer boundaries. Kernel names are never consulted.

Exact native groups per rank/sample:

| Group | Required count |
| --- | --- |
| Token initialization | 1 kernel in zeros/zero_/fill_ before forward |
| Token accumulation | 4 kernels, one add_ after each forward |
| Loss reporting | 0 kernels on ranks 0/1; ordered cat/sum/div, 3 kernels on ranks 2/3 |
| Rerun decision | Constructor/read, 2 memcpy before optimizer |
| Samples seen | Constructor/read, 2 memcpy before optimizer |
| Observer norm | One read, 1 memcpy after optimizer |
| Update success | Constructor/read, 2 memcpy after optimizer |
| Norm statistic | Read/constructor/read/read, 4 memcpy after optimizer |

These produce exactly **5 kernels + 11 memcpy** on ranks 0/1 and **8 kernels + 11 memcpy** on ranks 2/3. Across 120 measured rank-steps, that is 780 kernels + 1,320 memory activities = 2,100, consistent with retained dl evidence. Matching that aggregate alone does not qualify a step: every group must match individually and every residual must satisfy provenance/placement checks.

Evidence is the source table in `test_report_2026-11-19_target_native_attribution.md`, the retained zzau/zzbe reports, and the preceding source/CPU provenance investigation. Historical batch copies, late MulBackward0 activities, and the second observer norm read are not allowances in corrected dw.

Residual groups retain exact counts, summed GPU time, GPU-active union, and launch evidence. They never acquire a neighboring CMD identity or enter phase values. The existing independently formed CMD-owned complete-step compute union is retained so this re-attribution changes qualification rather than the dl timing quantity. A separate `scoped_plus_explained_residual_gpu` union is also emitted for boundary review; it is not silently substituted into verdicts.

Fake handling at `target_dense_residuals.py::explain_fake` is separate and fail-closed. Without an independently source-bound fake policy, fake residuals remain unexplained. Their provenance groups/counts/GPU times are preserved for investigation. Optional policies require source hashes, explicit counts for every rank, source explanations, activity-kind/range/position selectors, and unambiguous assignment.

## Phase membership and output semantics

The fake/native membership is shared directly from `PHASE_OPERATIONS`:

- Forward: `get_batch`, `forward_step`, `loss_func`.
- Backward: `backward_step`, `dp_allreduce`, `ep_allreduce`, `tp_allreduce`, `finalize_model_grads`.
- Optimizer: `optimizer_step`.

Total is formed independently from the complete-step compute intervals, not summed phase medians. Communications and replay IO retain their existing separate attribution.

Formal JSON contains 48 independently judged compute cells: 3 repetitions × 4 ranks × total/forward/backward/optimizer. Every cell reports actual, predicted, absolute milliseconds, relative error/fraction and percent, qualification, samples, and spreads. Step verdicts use event_on only, pair repetition/sample directly with ac, and require complete ten-sample windows. Across-repetition medians and min/max/range are descriptive only. Actual zero produces JSON null relative errors and an UNDEFINED verdict, including correctly rendered Markdown.

The simulator path retains `rebase_step_trace`, stage schedules from rank `2 * stage`, four ranks/local size four, PP2/TP1/EP1, four microbatches, H800_SXM, analytical NCCL, and overlap off. No scaling or sample trimming is introduced. Simulator refusals retain inputs/logs, successful sample outputs and failure records; incomplete windows receive no passing median. Active conversion uses the unchanged `convert_trace` mechanism and refuses unqualified steps.

## Launcher

`prepare_plan` at `submit_target_dense_q6_analysis.py::prepare_plan` supports native and formal kinds. Formal requires every corresponding rank receipt to be successful, terminal, released, correct-rank, and source-unchanged; native dw must also be successfully terminal/released.

Configuration: one worker, **4 CPU / 64 GB / 0 GPU**, no H800 tag, the exact dl company image digest, local `/data/ycfeng` NFS through the established StepMind source-mount path, and the dynamic personal cloud mount. Serialized CPU/GPU/replica values are checked before submission. Writes go to a fresh `target_dense_q6_<marker>` directory under the approved personal cloud root and new plan/submission/analysis JSONs in T. Markers cannot overwrite existing local evidence.

The native source-binding closure inspected locally contains 155 files. Code, simulator/configuration, native residual sources, prerequisite receipts, matrix, and evidence are SHA-bound; the worker command also binds exact plan bytes. Newly created plan JSONs are forced to 0644, and worker output uses umask 022.

Dry-run prints the plan and serialized task without creating a job, querying the platform through this launcher, or creating receipt/plan files. Actual submission wraps the normal blocking RJob wait, then checks creator, image/NFS/cloud mounts, zero GPU resources, one terminal unrestarted container, owner/container exit agreement, unchanged plan/sources, and completed publication. Failed release checks keep the new freeze unreleased.

# 3. Verification

Target interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12). Tests use `-B`, `-p no:cacheprovider`, CPU-only execution, and scratch basetemp directories. StepMind Python 3.10 was additionally used for CLI import/help and static compilation.

## Executed checks

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| New residual/Q6/pipeline/launcher tests | All pass | 83 passed, 0.74 s | PASS |
| Existing analyzer/active-trace/mode selection | All pass | 32 passed, 0.53 s | PASS |
| Required 41-test simulator set | All pass | 41 passed, 1.97 s | PASS |
| Required prior 143-test combined selection | All pass | 143 passed, 3.05 s | PASS |
| Final 143 + 32 + 83 combined selection | All pass | 258 passed, 3.70 s | PASS |
| Profiler selection excluding the existing cache-path collection blocker | All collected tests pass | 455 passed, two existing deprecation warnings, 26.83 s | PASS, exclusion explicit |
| Unfiltered profiler suite | All collect/pass | Collection fails in unchanged `test_scaling_replay_cache_paths.py` import path | FAIL |
| Native source-readability inspection | All worker-bound files readable | Two existing submission receipts are 0600 | FAIL / prerequisite |
| Final Python 3.10 AST/compile and source-binding audit | All valid/current/readable | 11 implementation source/doc bindings valid; all 1,678 frozen hashes match | PASS |
| Local staged diagnostic replay | Ten complete matching samples, no trimming | Ten simulations complete and match retained do predictions exactly | PASS, diagnostic only |
| Real platform dry-run/submission/release | Lead-owned, not executor-run | Not executed | NOT_RUN |
| Full dw re-attribution and fake Nsight analysis | Cloud worker required | Profiles/SQLite unavailable locally | NOT_RUN |
| Partial formal repetition-0 preview | All four on directories staged | Not present locally; recorded NOT_RUN | NOT_RUN |

The final combined command was:

```sh
SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH="$PWD/megatron-sim-engine" CUDA_VISIBLE_DEVICES= /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/performance/test_analyze_nsys_cmd_kernel_breakdown.py tests/unit_tests/performance/test_active_compute_trace.py tests/unit_tests/performance/test_dense_simulation_modes.py tests/unit_tests/profiler/test_target_dense_residuals.py tests/unit_tests/profiler/test_target_dense_q6_launcher.py tests/unit_tests/performance/test_target_dense_q6.py tests/unit_tests/performance/test_target_dense_q6_pipeline.py --basetemp=/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/pytest/combined-final
```

The separate 41-test command used exactly the first seven test paths of that command, the same environment/options, and basetemp `.../pytest/41-final`. The separately executed 143-test command used exactly its first fourteen paths and basetemp `.../pytest/143`. The 32-test analyzer command used its four analyzer/active-trace/mode files with basetemp `.../pytest/analyzers`. The 83-test command used the final four new test files with basetemp `.../pytest/new-delivery`.

The broader executed profiler command was:

```sh
CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH="$PWD/megatron-sim-engine" /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler --ignore=tests/unit_tests/profiler/test_scaling_replay_cache_paths.py --basetemp=/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/pytest/profiler-without-cache-paths
```

Unfiltered collection was attempted, including an isolated profiler invocation and an invocation excluding the existing interception stub test. Observed errors were `megatron.profiler is not a package`, then a circular import of `trace_decorator`. An import-order experiment importing `megatron.core` before the cache-path module exposed `ModuleNotFoundError: No module named 'six'`. These paths are outside the patch. After reassessment, no unrelated source change or forbidden dependency installation was attempted; the exclusion and incomplete full-suite check are explicitly preserved.

Initial new tests had 9 readability failures and 66 passes because newly added source files inherited mode 0600. Only new implementation/test files were made 0644; generated-plan permission handling was then implemented and tested. The final 83-case set passes. Existing private receipts were not altered.

## Diagnostic preview

Exact final command:

```sh
TMPDIR=/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/analyze_target_dense_q6.py --kind preview --partial-formal --output-directory /data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/preview-release
```

Observed exit 0 and `TARGET_DENSE_Q6_ANALYSIS_COMPLETED preview q6_passed=False`.

- Verified all 125 staged-manifest files and ac rank-report hashes; independently reconstructed each distributed step as the maximum corresponding rank completion.
- Native repetition medians: **369.20079961419106 / 361.77046969532967 / 367.8523078560829 ms**. Their descriptive median is **367.8523078560829 ms**, with min/max **361.77046969532967–369.20079961419106 ms** and range **7.430329918861389 ms**.
- zzdj event_on_nvtx repetition-0 predicted median: **587.04 ms** versus matched ac repetition-0 median **369.20079961419106 ms**. Absolute difference **217.8392003858089 ms**, relative difference **59.002905902004386%**; all ten diagnostic sample errors exceed 10%.
- All ten fresh predictions match retained do values exactly. Sample 11 remains **1213.95 ms**; it was not removed. Predicted sample range is **569.91–1213.95 ms**.
- dl remains explicitly `qualified_compute=false` diagnostic evidence. No fake active-time comparison or active conversion is claimed without staged Nsight profiles.
- All four formal repetition-0 on directories were not staged, so the partial preview is explicitly NOT_RUN.

Full reports: `/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/preview-release/analysis.json:1` and `/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/preview-release/analysis.md:1`. Selected numbers and hashes are retained in the new T diagnostic JSON. Final audit checked both full-report hashes and all ten retained do predictions.

# 4. Remaining work and decisions for Claude

## Observations

1. `target_dense_native_nvtx_submission_20261119dw.json` and `target_dense_native_nvtx_compute_submission_20261119dl.json` remain mode 0600. They are the only readability blockers in the inspected 155-file native binding closure.
2. dw raw attribution data and fake Nsight profiles are not in the staged local copy. dm evidence was absent locally when checked.
3. No real launcher dry-run, cloud analysis, submission, terminal query, or release was executed in this session.
4. The unfiltered profiler suite remains unverified because of the import/dependency errors described above; focused required regressions and the explicitly excluded broader selection pass.

## Recommended next actions

1. Authorize/perform a permission-only correction making those two exact existing receipts worker-readable, without changing their JSON contents. This executor did not do so or create a workaround copy.
2. Use the established personal StepMind environment and run the documented native dry-run; after review, submit through Claude's executor with a fresh marker. Verify all 120 measured rank-steps have zero unexplained work, exact group counts, zero orphan correlations, and no unclassified compute before accepting the native reference.
3. After all four formal jobs are successful, terminal, and released, run the formal analysis. If fake residuals appear, inspect their preserved launch/source evidence and supply a separately reviewed source-bound exact-count policy under a fresh analysis marker. Do not reuse native counts by assumption.
4. Inspect the explicit compute-total boundary: the existing CMD-owned complete-step union is preserved, while a scoped-plus-explained-residual diagnostic union is emitted separately. If Claude intended the verdict total to include those out-of-CMD groups, settle that metric boundary explicitly before acceptance rather than silently changing the phase/total attribution.
5. Resolve the unfiltered-profiler runtime/import prerequisite in a Claude-owned environment and rerun the excluded cache-path test/full suite if required. No dependency changes are included here.

Formal failures, simulator defects, incomplete conversions, and unknown fake work are reported rather than hidden or rescaled. There is no proposed simulator patch in this implementation; the diagnostic replay reproduces existing do predictions exactly.

# 5. Review handoff

Inspect the two existing-file changes for provenance preservation and legacy compatibility. Review native residual signatures/order/count guards, separate fake policy handling, independent total/phase unions, undefined-zero arithmetic, and repetition-local verdict conjunctions. Review launcher source/plan binding, serialized zero-GPU enforcement, formal release refusal, exclusive evidence creation, terminal ordering, and fail-closed release behavior.

Rerun the final 258-test command, then the lead-owned native/formal dry-runs after prerequisites are corrected. For native acceptance, inspect every measured residual group—not only aggregate counts. For formal acceptance, inspect all 48 compute cells and each event_on repetition verdict, retain all ten samples, and treat diagnostic variants and median-of-medians only as explanations. Existing receipts, frozen sources, simulator implementation, and task records remain preserved.
