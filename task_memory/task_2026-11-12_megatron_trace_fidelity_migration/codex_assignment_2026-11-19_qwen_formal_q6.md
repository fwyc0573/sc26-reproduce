# Task: Formal Q6 timing for the two Qwen3 MoE cases on target Megatron (fake matrix, native references, analysis)

## Goal
Prepare everything needed to measure and judge the two mandatory Qwen3 MoE cases under the accepted Q6 rule, so the GPU runs can start as soon as the Dense formal matrix finishes (about 23:45 HKT):

1. the fake formal timing matrix for all 8 ranks of both cases;
2. the native target references for both cases:
   - trace-off step timing;
   - Nsight NVTX attribution;
3. the Q6 analysis for these cases.

Dense is already implemented. Extend the existing Dense mechanisms to a case registry rather than building a second parallel path. When the work is done, adding a further case should need one registry entry and no changes to callers.

Q6 (accepted, unchanged):
- Per case, per rank, and per repetition, the total compute error and the forward, backward and optimizer compute errors must each be ≤5%.
- The simulated step error must be ≤10%.
- Report actual, predicted, absolute ms and relative error. Relative error is undefined when the actual value is 0.
- No case, rank, phase or repetition may hide another's failure.
- Protocol: 5 warmup steps + 10 measured steps, × 3 repetitions.
- No sample trimming, scaling factors, tolerance changes or error-suppressing fallbacks.

## Approach and decisions already made
- **Cases**: as in `T/plan.md`, "Workload Matrix".
  - `expert_replicas`: TP1 PP2 DP4 EP2, GBS 32, 8 microbatches.
  - `tensor_parallel`: TP2 PP2 DP2 EP2, GBS 16, 8 microbatches.
  - Both use the smoke Qwen dimensions and 8 logical ranks, and all ranks are captured.
- **Fake side**: the same structure as the Dense formal matrix.
  - Dense references: `tests/integration/megatron_fidelity/{target_dense_timing_matrix,submit_target_dense_timing_matrix,run_target_dense_timing_matrix,release_target_dense_timing_matrix}.py`, with tests in `tests/unit_tests/profiler/test_target_dense_timing_matrix.py`.
  - Shape: one 1-H800 job per rank, 12 commands per job: modes off/on/nvtx/on_nvtx × 3 repetitions.
  - Mode roles:
    - `on` (CUDA events, no Nsight) is the formal simulator input;
    - `on_nvtx` is the fake compute-attribution control;
    - off/nvtx give the explanatory CMD-toggle comparison.
  - The single-command Qwen timing entry `submit_target_qwen_fake_work.py --timing-mode … --warmup-steps 5` was functionally verified on H800 as `dq` (expert rank 0, TP rank 4; on_nvtx; 260 and 340 coarse records; containers ran about 5.3 and 7 min). Its exact arguments are in `/data/ycfeng/tmp/sc26-submit-qwen-{expert,tp}-timing-20261119dq-rank{0,4}.py`.
  - Reuse its inputs:
    - native work receipts: `target_qwen_native_work_*_20261117x` (expert) and `target_qwen_tp_native_work_*_20261118r` (TP);
    - operand qualifications: `target_qwen_expert_operand*_20261118d` and `target_qwen_tp_operand*_20261118v`;
    - readiness report: `target_qwen_timing_replay_cpu_20261119zzdi.json`.
  - Derive the expected per-rank, per-mode record counts from the code and the dq evidence.
  - Put the repetition-0 `on` command first in every Qwen rank job, so the 8-rank simulator admission can run on CPU as soon as all ranks finish that command. Keep the existing Dense command order.
- **Native side**: new, reusable launcher in `tests/` for target native timing runs. Today, Dense `ac` (trace-off) and `dw` (NVTX) were launched from ad-hoc scripts:
  - `/data/ycfeng/tmp/sc26-target-dense-nvtx-{launch,worker}-20261119dw.py` (dw);
  - the `ac` launcher command recorded in `T/target_dense_native_off_submission_20261118ab.json`.

  Requirements:
  - Use `capture_target_native.py` unchanged.
  - Use the accepted Qwen training arguments of each case, from the native work receipts, without the work audit.
  - 8 H800 per case.
  - Trace-off mode `off` is the step reference. The distributed step is the maximum rank completion time.
  - Mode `nvtx` with Nsight provides compute attribution.
  - Both modes use 5 warmup + 10 measured × 3 repetitions.
  - One job per case running off before nvtx is acceptable; choose the structure.
- **Matching configuration**: native timing and fake timing must use the same algorithm configuration for each case. Check in particular:
  - the deterministic-backward context. The strict-state audit used it only as a diagnostic context, and the timing runs must not differ between the two sides.
  - fusion and TE options;
  - routing.

  The fake side replays qualified routing. Record which routes each fake measured step uses, and what routing information the native timing run can expose for the same steps, so that a MoE load difference can be diagnosed. If matching requires a change to frozen capture code, report the evidence and a proposed change instead of making it.
- **Resources and isolation** (accepted):
  - At most 8 H800 concurrently across all task jobs. This uses the receipt-based accounting of `submit_target_dense_timing_matrix.py`; zero-GPU receipts do not count.
  - An 8-GPU native job can start only when no other task GPU is committed.
  - Timing jobs that run at the same time must be on different nodes. Use the existing single-value `metadata.name NotIn` exclusion, one requirement per excluded node in every term.
  - Use a short worker-local TMPDIR so AF_UNIX socket paths stay ≤107 bytes.
  - Personal StepMind Python RJobBackend with `STEPMIND_BACKEND=rjob`, the company image digest `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, local `/data/ycfeng` NFS, and the dynamic cloud mount.
  - Cloud writes go to new directories under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`.
  - Source sha256 binding, receipts in T, `--dry-run`, a launcher that blocks until the job is terminal, and a release check.
- **Analysis**: extend the Dense Q6 analysis to these cases. The Dense files are `target_dense_q6.py`, `target_dense_residuals.py`, `analyze_target_dense_q6.py`, `submit_target_dense_q6_analysis.py` and `TARGET_DENSE_Q6.md`. Methodology is the same as Dense (`TARGET_DENSE_Q6.md`, `T/test_report_2026-11-14_dense_formal_comparison.md`):
  - compute verdict: fake `on_nvtx` GPU-active union versus native NVTX GPU-active union, per phase and for the complete-step total;
  - step verdict: simulator on fake `on` CUDA-event traces versus native trace-off;
  - repetition r is paired with r; sample s of all 8 ranks forms one simulation.
  - Simulator configuration per case: world 8, PP2, TP1 or TP2, EP2, 8 microbatches; `SIMULATOR_HARDWARE_TYPE=H800_SXM`; the analytical NCCL backend through `simulate_trace_step.py`, as Dense uses it.
  - Phase membership must be identical on both sides. Establish the MoE-specific CMD membership, for example the expert all-to-all and the TP/EP reductions, from the capture code, and record it.
  - Native out-of-CMD residual groups for Qwen are **unknown**, and the Dense groups must not be assumed for Qwen.
    - The native analysis must report every out-of-CMD activity with its launch provenance: enclosing NVTX/aten ranges, kind and count per sample.
    - Native Qwen compute stays unqualified until the lead accepts a Qwen residual policy entry from that evidence.
    - Make adding that policy a single registry entry.
  - The same applies to fake residuals.
- **Simulator**: do not change `megatron-sim-engine/`, thresholds or scaling.
  - An unmeasured collective configuration must fail clearly. For example, the only measured broadcast is TP2 intra-node.
  - If the Qwen traces need simulator support that is missing, report the exact failure and a proposed fix.
  - If feasible, check simulator admission on CPU with whatever Qwen traces exist locally.

## Scope and context
- **Working root**: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-formal`, branch `trace-fidelity-qwen-formal`, HEAD `ae4ea27`. T = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.
- **Why a separate worktree**: the Dense formal jobs live in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions` (call it MAIN) and check the sha256 of their sources there, including the four matrix scripts. A running native Q6 CPU job binds the Q6 analysis files. You may edit any of them **in this worktree**. The lead merges into MAIN after those jobs are released. GPU submission happens only from MAIN after the merge, so the 8-GPU accounting sees every receipt.
- **Receipts**: about 146 receipts and business JSON files are untracked and exist only in `MAIN/T`. Read them from there, read-only. Code must keep resolving T relative to its own location (after the merge, that is MAIN's T). Tests use fixtures and mocks.
- **Read first**:
  - `T/requirements.md`;
  - `T/plan.md` ("Workload Matrix", "Measurement and Accounting");
  - the latest 2026-11-19 sections of `T/progress.md`;
  - `T/codex-implement-b538918a-dc60-4670-8a65-eb99861681eb/implementation.md` (Dense Q6 analysis);
  - `T/codex-implement-339e008f-5e3a-407f-853f-0e61b69106ef/implementation.md` (Dense matrix; test commands).
- **Writable**:
  - this worktree's `tests/`;
  - new JSON or markdown files in this worktree's T (do not edit `progress.md`, `plan.md` or `requirements.md`);
  - scratch under `/data/ycfeng/tmp`.
- **Not writable**: `megatron-sim-engine/`, `megatron/profiler/{cmd.py,core020_capture.py}`, `capture_target_native.py`, `target_qwen_work_audit.py`, `/data/ycfeng/tmp/megatron-target-685fb8b`, anything in MAIN, and Git.
  - If a change to one of these is needed, report it with evidence.
- **Not allowed**: platform submission or queries, and cloud reads or writes. The lead's executor runs dry-runs and submissions.
- **Dense behavior must stay intact**:
  - Regenerating the Dense plan with the extended code must give the same 48 commands and protocol as `T/target_dense_timing_plan_20261119formal2.json`.
  - The existing Dense tests must still pass.
- **Environment**: target interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`; temporary files under `/data/ycfeng/tmp`. Files the CPU worker reads must stay world-readable.

## Expected return
- **Report**: English, with:
  - changed and new paths and their behavior;
  - the registry design, and how a further case would be added;
  - per case: rank count, per-rank job shape and expected record counts per mode;
  - the native launcher design and per-case arguments;
  - the configuration-matching evidence (deterministic backward, fusion, routing);
  - the Qwen phase membership;
  - the resource and isolation plan, with an estimated order and duration of GPU runs under the 8-H800 limit;
  - checks with expected and actual results;
  - open questions and proposed changes to frozen code, if any.
- **Acceptance**:
  - Unit tests for the Qwen registry entries: commands, ordering (repetition-0 `on` first), the resources and exclusion form, socket path ≤107 bytes for every rank, and refusal when the 8-GPU limit would be exceeded or when an 8-GPU native job meets any committed GPU.
  - The native launcher tests use a mocked platform and cover resources, mounts, source hashes and the dry-run, for both Qwen cases.
  - Analysis tests: Qwen pairing and 8-rank simulation assembly, unknown-residual reporting (unqualified without a policy), and per-case Q6 arithmetic with no cancellation.
  - Dense plan equivalence, plus the existing suites: the 50 matrix tests, the Q6 analysis tests, the 41-test simulator set and the 143-test combined command from report 339e008f.
  - Real `--dry-run` command lines for each new launcher, written for the lead's executor to run from MAIN after the merge.
