# Task: Formal Dense Q6 analysis for target Megatron (explained-residual attribution, compute comparison, simulator step comparison, CPU job launcher)

## Goal
Build the analysis that turns the formal Dense matrix and the existing native references into the accepted Q6 verdict tables, plus the CPU job launcher that runs it where the cloud data lives. It will be used twice:
1. Now: re-attribute the existing native NVTX run `dw` with the explained-residual rule below, so the native GPU-active compute reference can qualify (the current analyzer reports `qualified_compute=false` only because out-of-CMD activities count as unknown).
2. After the formal matrix ends (about 23:30 HKT): attribute the fake Nsight profiles, then produce the compute and step comparisons.

Q6 is accepted and unchanged. Per rank, the total and forward/backward/optimizer compute errors must each be at most 5%. The simulated step error must be at most 10%. Each repetition is judged separately, so no repetition, rank or phase may hide another's failure. Report actual, predicted, absolute ms and relative error (relative error is undefined when the actual value is 0). Also report the median of the three within-repetition medians as a descriptive value, with its spread.

## Approach and decisions already made
- **Methodology: reproduce the old Dense formal comparison on the target formats.** See `T/test_report_2026-11-14_dense_formal_comparison.md` and its scripts: `compare_old_dense_simulation.py`, `inspect_dense_completed_repetition.py`, `build_active_compute_trace.py` and `prepare_old_dense_simulation.py` under `tests/integration/megatron_fidelity/`.
  - **Compute verdict:** compare the fake GPU-active union with the native GPU-active union, per phase and for the complete-step total. The total is formed independently from complete-step intervals. Fake values come from the `on_nvtx` profiles, which are the CMD+NVTX control. Native values come from the `dw` native NVTX run.
  - **Explanatory compute values (not verdicts):** the CMD toggle (fake `nvtx` versus `on_nvtx` active time), and the fake `on` CMD event elapsed time per phase versus active time.
  - **Step verdict:** simulator output from `event_on` inputs versus the native trace-off reference `ac`. The `event_on` inputs are `formal_simulator_inputs` in `T/target_dense_timing_plan_20261119formal.json`: CUDA-event durations with no Nsight. The native distributed step is the maximum rank completion time.
  - **Diagnostic simulator variants:**
    - `active_on_nvtx`: `on_nvtx` traces with durations replaced by GPU-active time, through the existing `build_active_compute_trace` mechanism;
    - `event_on_nvtx`.
  - **Pairing:** fake repetition r is paired with native repetition r. Each repetition has 10 measured samples, and sample s of the four ranks forms one simulation.
  - **Phase membership:** the CMDs that belong to forward, backward and optimizer (including get_batch, loss_func, gradient finalization and dp_allreduce) must be identical on the fake and native sides. Establish this mapping from the analyzers and record it in the report.
  - **Formal inputs:** come from `on` captures. Nsight modes serve only activity attribution. Do not trim any sample: a recorded Nsight host stall of about 300 ms in `on_nvtx` runs is profiler perturbation (`T/progress.md`, 2026-11-19 entries).
- **Explained-residual rule.** The decision is recorded in `T/test_report_2026-11-19_target_native_attribution.md`, section "Residual activity explanation".
  - Qualification means zero *unexplained* activities, not zero out-of-CMD activities. Every GPU activity must lie either in a CMD scope or in one of the source-identified out-of-CMD native groups in that table.
  - Per-sample counts must be exact. Native ranks 0/1 have 5 kernels + 11 memcpy; native ranks 2/3 have 8 kernels + 11 memcpy.
  - Report out-of-CMD groups per rank with count and GPU time. Never attribute them to a neighbouring CMD, and never add them to phase totals.
  - Identify each group from launch provenance, such as the enclosing aten/NVTX ranges on the launch thread and the activity kind. A kernel-name classifier was rejected earlier: it was falsified by provenance regressions.
  - A wrong count in any group leaves that step unqualified.
  - Evidence:
    - The current analyzer run on `dw` (`T/target_dense_native_nvtx_compute_20261119dl.json`) found exactly 2100 unknown activities = 780 kernels + 1320 memory activities, so the counts already match.
    - The diagnostic reader `dm` (`exp-1119-191212-812691`) is collecting kernel names and enclosing NVTX ranges for repetition 0, sample 5. It writes `T/target_dense_native_unknown_20261119dm.json` when it finishes; use the file if it exists.
    - `T/target_dense_native_unknown_20261119zzau.json` and `T/target_dense_native_unknown_selected_20261119zzbe.json` hold the same group evidence from the earlier capture.
  - Fake captures can have their own out-of-CMD activities. Explain those by source in the same way; do not assume the native groups apply to them.
- **Native step reference `ac`:** `T/target_dense_native_off_business_20261118ac.json` and `T/target_dense_native_off_verified_20261118af.json`. The median of the repetition medians is 367.85 ms. Native NVTX attribution data for `dw` is on the cloud under `.../target_dense_native_nvtx_20261119dw/`: exported `repetition{0,1,2}.sqlite`, `repetition*_launches.json` and `native_controls.json`.
- **Local copies of cloud inputs:** `/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119`. Its `MANIFEST.json` lists files with sha256. It contains:
  - the `ac` rank reports;
  - the `zzdj` `on_nvtx` fit captures for all four ranks (business files and traces; profiles excluded);
  - the `do` admission outputs.
  - Formal repetition 0 `on` directories will be added under `target_dense_timing_20261119formal/` there by about 20:30 HKT. The fake trace and business formats are the same as `zzdj`.
- **Simulator:** use `megatron-sim-engine` unchanged, through `tests/integration/megatron_fidelity/simulate_trace_step.py`, the same way `/data/ycfeng/tmp/sc26-admit-dense-all-ranks-20261119do.py` does:
  - `rebase_step_trace` per sample;
  - stage schedule from the traces of rank 2×stage;
  - world size 4, PP2, TP1, EP1, 4 microbatches;
  - `SIMULATOR_HARDWARE_TYPE=H800_SXM` and the analytical NCCL backend (`nccl_comm.py` now holds a measured TP2 broadcast entry).
  - `do` simulated the `zzdj` `on_nvtx` traces at about 582–594 ms against the native 367.85 ms. Its sample 11 at 1213.95 ms is unexplained. This is a known large gap for the `event_on_nvtx` variant.
  - Do not change the simulator, thresholds or scaling, and do not trim samples. If you find a simulator defect, report the evidence and a proposed fix instead of editing `megatron-sim-engine/`.
- **CPU job:** the analysis needs `nsys export` (available in the company image, not on this host) and the cloud data, so it runs as a CPU RJob with 0 GPUs.
  - Follow the existing launcher pattern, for example `/data/ycfeng/tmp/sc26-submit-dense-nvtx-analysis-20261119dl.py` and `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py`:
    - personal StepMind Python RJobBackend with `STEPMIND_BACKEND=rjob`;
    - the company image digest that `dl` used;
    - local NFS mount of `/data/ycfeng`;
    - dynamic cloud mount `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`, with writes confined to a new directory under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`;
    - source sha256 binding, a receipt in T and `--dry-run`;
    - the launcher blocks until the job is terminal, then a release check runs.
  - Support two job kinds, or one parameterized job:
    - `native`: `dw` re-attribution, runnable now;
    - `formal`: requires all four formal rank jobs terminal and released (`T/target_dense_timing_submission_20261119formal_rank<N>.json` with `freeze_released`), and refuses otherwise.
  - The lead's executor runs dry-runs and submissions. You do not submit jobs or query the platform.

## Scope and context
- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `37cf092`. T = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.
- Task records to read:
  - `T/requirements.md`;
  - `T/plan.md` ("Measurement and Accounting", items 1–9);
  - `T/progress.md` (the latest 2026-11-19 sections);
  - the two test reports above;
  - the previous implementation report `T/codex-implement-339e008f-5e3a-407f-853f-0e61b69106ef/implementation.md`, for the test commands.
- Frozen until the lead releases the live jobs: live GPU jobs check the sha256 of these files.
  - Every worktree path in `source_sha256` of `T/target_dense_timing_plan_20261119formal.json`. That is 26 paths, including `megatron/profiler/{cmd.py,core020_capture.py}`, the 14 listed `tests/integration/megatron_fidelity` scripts (among them the matrix `run`/`submit`/`release`/`target_dense_timing_matrix.py` and `target_dense_fake_work.py`) and some JSON files in T.
  - Everything under `/data/ycfeng/tmp/megatron-target-685fb8b`.
  - Also leave `capture_target_native.py`, `run_old_dense_native_controls.py` and `target_runtime_probe.py` unchanged.
  - Live jobs do not bind these analyzers, so you may change them: `analyze_nsys_launches.py`, `analyze_old_dense_native_controls.py`, `build_active_compute_trace.py`, `tests/performance/analyze_nsys_cmd_kernel_breakdown.py`. Keep their existing tests passing.
- Writable:
  - `tests/` (new files, and existing files outside the frozen list);
  - new analysis/plan JSON files in T (do not edit `progress.md`, `plan.md`, `requirements.md` or existing receipts);
  - scratch under `/data/ycfeng/tmp`.
  - Not writable: `megatron-sim-engine/` and Git.
- Existing work to preserve: about 147 untracked receipt JSON files in T. Do not touch them.
- Not allowed: platform submission or queries, and cloud reads or writes. The staged local copy is your cloud data.
- Environment: target interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. Temporary files go under `/data/ycfeng/tmp`. Files the CPU worker reads must stay world-readable.

## Expected return
- **Report language:** English.
- **Report contents:**
  - changed and new paths and their behavior;
  - how the explained-residual rule is implemented, and its evidence;
  - the phase mapping;
  - the output format: JSON, plus markdown tables laid out like the 2026-11-14 report;
  - launcher and dry-run behavior;
  - checks with expected and actual results;
  - open questions.
- **Local diagnostic preview, if feasible:** native `ac` step + `dl` compute + the `zzdj` `on_nvtx` traces, simulated through the same path. Label it diagnostic, because `zzdj` is Nsight-perturbed and not the formal input. If the formal repetition 0 `on` directories have appeared in the staging directory, also simulate them against `ac` repetition 0, labelled as a partial preview.
- **Acceptance:**
  - Unit tests for the residual rule: exact counts pass; a missing, extra or wrongly placed activity fails; out-of-CMD time is not added to phases.
  - Unit tests for the Q6 arithmetic: per rank, phase and repetition; relative error undefined at actual 0; no cancellation between ranks, phases or repetitions.
  - Unit tests for the launcher with a mocked platform: resources, mounts, source hashes, and refusal while the formal jobs are not terminal and released.
  - The existing analyzer and profiler suites, the 41-test simulator set and the 143-test combined command from report 339e008f still pass.
