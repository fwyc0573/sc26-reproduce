# Replay exclusion from CMD timing

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded corrected full Dense rank0 results, remaining CMD errors and same-node overlap limits. |
| 2026-11-13 | Prepared a complete rank0 GPT regression using the existing capture runner and formal5/10 window. |
| 2026-11-13 | Recorded the failing regression, isolated timer correction, 43 CPU checks and real H800 CUDA-event validation. |

## Reason and scope

The first formal rank0 trace-on capture recorded a median59012.22ms for `dp_allreduce`. The strict experiment's native operand reads, equality checks, transfers and output hashing occur inside this CMD. `replay_io_range` identified those operations for Nsight but did not exclude them from the elapsed event interval. This is experiment contamination, not evidence that the original timer mismeasured ordinary model execution.

The change in `megatron/profiler/cmd.py` records CUDA boundaries around explicit replay scopes and sums the intervening compute intervals at the existing final synchronization. CPU-timed commands subtract the corresponding host replay intervals. Existing operation identities, trace format, rounding and trace-off behavior remain unchanged. No constant correction or fitted scaling is used. The scope does not exclude ordinary host launch gaps or unrelated work.

Implementation is isolated on branch `trace-fidelity-replay-timing`, worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing`, created from `c9e73f6`. The live formal matrix still reads `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`; its source must remain unchanged until capture completes. Consolidate this branch's code and task records into that final branch afterward. This isolation does not change accepted task scope or authorize A-stage resources.

## CPU regression

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13, Torch2.11.0+cu130, pytest9.1.1. The new test exercises actual `CMD` and `replay_io_range` control flow with a deterministic clock and CUDA-event substitute. It distinguishes three compute intervals totaling6.75ms from two replay intervals totaling1500ms.

Before the fix:

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py -k 'excludes_replay or replay_inside' --tb=short
```

Result: **2 failed, 2 passed**. Both CUDA- and CPU-timed commands recorded1506.75ms instead of6.75ms. Trace-off cases already passed. Exact error is retained in `/data/ycfeng/tmp/megatron-replay-timing-red-1113.log`.

After the fix:

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_subop_sync_mode.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py --tb=short
```

Result: **43 passed in2.04s**. Replay-free recorded duration6.75ms, one existing final synchronization, one trace record, and no timing events/synchronization for trace-off. Existing sub-operation timing, NVTX, asynchronous tracing and DDP overlap schema regressions also pass. Log: `/data/ycfeng/tmp/megatron-replay-timing-green-1113.log`. Python3.9 AST parsing and the GPU probe CLI loading pass.

## Real H800 regression

Job `exp-1113-105658-626532`, one H800/codesign,4CPU/16GB, creator `i-fengyicheng`. The original capture continued on another GPU; total task allocation was2≤8. This diagnostic allocated its own H800 on node `gpu-h800-0255.host.platform.shaipower.com`; the formal capture was on node0301. Company image digest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, Python3.9.18, Torch2.1.2. Local source mount `100.96.128.195:/data/ycfeng/sc26-reproduce:/data/ycfeng/sc26-reproduce` includes both frozen and corrected source files.

Exact worker command:

```bash
/opt/conda/envs/megatron_env/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/tests/integration/megatron_fidelity/probe_cmd_replay_timing.py --baseline-cmd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/megatron/profiler/cmd.py --sleep-cycles 10000000 --delay-seconds 0.05 --absolute-tolerance-ms 0.1 --cloud-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/cmd_replay_timing_1113a.json --local-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cmd_replay_timing_1113a.json
```

The probe executes GPU work before, during and after a marked replay scope, with an intentional50ms CPU delay in replay. Independent CUDA event pairs bracket the two retained compute intervals. Pass requires baseline timing to reproduce the full window, detect a material replay contribution, and corrected timing to agree with independent compute within0.1ms. This is a timer regression, not the formal5/10/3 model protocol.

| Version | Recorded CMD, ms | Independent compute, ms | Absolute difference, ms | Relative difference | Raw CMD window, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 60.330000 | 10.126048 | 50.203952 | 495.790207% | 60.334270 |
| Corrected | 10.160000 | 10.124448 | 0.035552 | 0.351152% | 60.307713 |

**PASS:** corrected timing excludes50.147713ms of the raw window and retains the two compute intervals. All statements derive from `cmd_replay_timing_1113a.json`; the baseline and corrected source hashes are recorded there. Platform and replica Succeeded, container exit0/restart0, business report `qualified=true`. Exact submission and terminal evidence are in `cmd_replay_timing_submission_1113a.json`; launcher3217 completed normally.

## Limits and next validation

- This proves the real CUDA timing mechanism for the demonstrated replay pattern, alongside the CPU control regressions. It does not qualify the full Dense/Qwen measurement matrix or simulator step accuracy.
- Marked replay is excluded from recorded CMD duration; replay execution still happens and may influence GPU state or wall time. Its I/O has not been accelerated by this change.
- Existing first-rank fake/native activity agreement does not replace the remaining ranks, repetitions, on+NVTX control or overlap tests.
- Keep the running baseline source fixed. After all original captures finish, consolidate the isolated fix and rerun the affected complete-step comparison before claiming corrected model accuracy. Migration, full fake regressions and A remain unfinished.


## Complete GPT step regression preparation

The existing `run_old_dense_controls.py` now accepts `--ranks` to select affected logical ranks. The default remains all four. `/usr/bin/python3`3.10.6 executed its actual dry-run interface: default three-repetition/four-mode matrix remains72commands; `--ranks 0 --repetitions 1 --modes on on_nvtx` produces exactly `rank0_on`, `rank0_on_nvtx`, and `rank0_on_nvtx_export`. Both captures retain15train iterations with5warmup/10measured, strict native reductions, original TP1/PP2/DP2 dimensions and initial loss scale128. Duplicate rank0 arguments exit2 with the explicit parser error. Python3.9AST parsing and `git diff --check` pass.

Exact selected dry-run JSON: `/data/ycfeng/tmp/megatron-corrected-dry-run.json`. These checks verify command construction only. GPU strict-work and timing comparisons remain pending.

## Corrected full Dense rank0 regression

Capture job `exp-1113-111350-909691` Succeeded, container exit0/restart0, creator i-fengyicheng, codesign,1H800/32CPU/256GB. Source is this isolated worktree at6d3bca5; exact NFS and image are in `old_dense_corrected_rank0_submission_1113a.json`. Worker Python3.9.18/Torch2.1.2+cu121 selected the approved company image. Actual worker invocation:

```bash
/opt/conda/envs/megatron_env/bin/python -u tests/integration/megatron_fidelity/run_old_dense_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_corrected_rank0_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_corrected_rank0_1113a.json --native-replay-source /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_matched_inputs_1113a --initial-loss-scale 128 --warmup-steps 5 --measured-steps 10 --repetitions 1 --strict-reductions --ranks 0 --modes on on_nvtx
```

A node guard rejected sharing the original baseline node0301. Capture ran on node0240. Both on/on_nvtx contain all15complete steps, every4F/4B/1finalization/1optimizer, exact native norms and strict local/reduced collective equality. Export exit0. Reused zero-GPU analyzer job `exp-1113-115446-500798` also Succeeded/exit0/restart0; exact analysis invocation and terminal evidence are in `old_dense_corrected_analysis_continuation_1113a.json`. Selected analysis is `old_dense_corrected_rank0_on_nvtx_gpu_1113a.json`. All ten measured samples have qualified GPU activity and zero unknown/unclassified/orphan correlations; the all15 qualification flag remainsfalse because warmup is outside the configured NVTX command window.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Original finalization replay pollution | Reproduce material replay in raw CMD | Baseline dp_allreduce median59012.22ms | Reproduced |
| Corrected on finalization | Exclude marked replay and retain local compute | 4.80–4.82ms, median4.81ms | PASS, diagnostic window limit below |
| Corrected on+NVTX finalization | Same exclusion, actual model | CMD median4.94ms; compute active4.6730155ms | PASS for replay mechanism |
| Native work and measured activity | Complete matched work and coverage | Every step matches, every measured activity qualified | PASS |

Rank0/repetition0 medians; each quantity aggregated separately.

| GPU active quantity | Corrected fake ms | Native ms | Absolute difference ms | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Total | 167.823097 | 167.5234135 | 0.2996835 | 0.178891% |
| Forward | 20.702298 | 20.643999 | 0.058299 | 0.282402% |
| Backward | 58.297897 | 58.2454095 | 0.0524875 | 0.090114% |
| Optimizer | 88.867471 | 88.624104 | 0.243367 | 0.274606% |

These partial matched GPU quantities are below5%, with corresponding activity counts still equal to native. This is one rank/repetition, not full-matrix acceptance.

| Unprofiled corrected CMD quantity | Fake elapsed ms | Native active ms | Absolute difference ms | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Total | 224.90 | 167.5234135 | 57.3765865 | 34.249891% |
| Forward | 68.14 | 20.643999 | 47.496001 | 230.071708% |
| Backward including finalization | 69.495 | 58.2454095 | 11.2495905 | 19.314124% |
| Optimizer | 86.96 | 88.624104 | 1.664104 | 1.877710% |

These are elapsed-versus-active diagnostics. The original coarse CMD metric still fails the agreed active-compute5% criterion for total/F/B; the replay fix alone does not qualify it. On+NVTX CMD total353.185ms/forward96.38ms/backward167.555ms/optimizer88.44ms is further perturbed. Same-capture ordinary forward GPU active20.672379ms lies within summed command spans93.2551675ms; backward53.6250415ms within141.978654ms; optimizer88.867471ms within98.0924705ms. Native profiled spans also have ordinary gaps. Do not call every event-minus-active difference a timer defect or an overlap-slowdown effect.

### Shared-node limitation

The Qwen functional fit was separately allocated on node0240 and its container ran11:21:34–11:22:31HKT. It overlapped part of the Dense capture job. Sample-file mtime minus summed measured step wall durations estimates the unprofiled measured-window start at11:22:19.350573HKT; this estimate omits between-step gaps and final-write latency. Thus overlap near the first measured step is plausible but is not an exact observed interval. Keep those samples diagnostic, without claiming an isolated unperturbed window.

On+NVTX measured-window start is estimated11:42:47.185421HKT, long after the Qwen container exited. This task-local overlap does not apply to the on+NVTX measured GPU comparison. Selected estimates and their method are in `old_dense_corrected_window_estimates_1113a.json`; Qwen terminal timestamps are recorded on the primary branch.

### Remaining acceptance

Original48capture/24export matrix and automatic simulator chain remain running on the frozen primary source. Corrected code remains isolated. Full-rank/repetition compute and simulated step acceptance are unresolved; Qwen/overlap/migration also remain pending.
