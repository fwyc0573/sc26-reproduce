# Dense B Fit and DDP Execution Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Preserved the initial fit failure, passing DDP regressions, and build-interpreter RCA. |

## Scope and Expectations

Qualify the approved dense GPT configuration before formal 5-warmup/10-measured/3-repetition comparisons. This run checks execution and memory fit; it does not qualify timing accuracy. The two native training steps must execute on TP1/PP2/DP2 with four microbatches per step; fake rank0 must execute one warmup and one profile iteration without actual distributed collectives.

The DDP fix separates fake execution from active timing. Trace off, warmup and NVTX-only fake execution must bypass both all-reduce and reduce-scatter while preserving launch state. Existing training setup sets the independent `CMD` profile sign before model construction and warmup. `_get_trace_enabled_cmd` uses the existing timing predicate.

## Environment and Commands

Source: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`. Worker interpreter: `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18, Torch2.1.2, CUDA12.1; same image digest as `runtime_probe_megatron_env.json`. Job `exp-1112-192850-442534`, creator `i-fengyicheng`,4 H800/codesign,32 CPU/256GB, local NFS100.96.128.195. Exact native/fake argument vectors are in `old_dense_fit_1112a.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-fit-1112a-launch.py
/opt/conda/envs/megatron_env/bin/python -m pytest -q tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py --junitxml=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112a/scaling_regressions.xml
python3 tests/integration/megatron_fidelity/old_dense_fit.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112b --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_fit_1112b.json --dry-run
```

## Results

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Affected high-level suite1112b | No failures |44/44 passed,6.845s; platform/replica Succeeded,exit0/restart0 | PASS |
| Updated scaling fixture in dense fit1112a | Both collective variants disabled outside timing |9/9 passed,7.586s | PASS |
| Native dense execution1112a | Model construction and two complete steps | Dataset helper compilation failed before construction | FAIL |
| Fake execution1112a | One warmup and one profile iteration | Not reached | NOT RUN |
| Host fit dry-run after PATH repair | Exact vectors parse without GPU imports | Exit0,Python3.10.6; `/data/ycfeng/tmp/megatron-dense-fit-1112b-dryrun.json` | PASS |

Original error: `/opt/conda/bin/python3: No module named pybind11`; `helpers.cpp:11:10: fatal error: pybind11/pybind11.h: No such file or directory`. The dataset Makefile invokes `python3` and `python3-config` by PATH. Selecting the absolute training interpreter did not select those build commands. Ranks1–3 then reported NCCL-store `Connection reset by peer` after rank0 exited; this is a consequence in the observed sequence, not evidence of an independent NCCL root cause. The fit wrapper now prepends its interpreter directory to subprocess PATH and records resolved build interpreters. No dependencies or model fields changed.

Native rank0 exit1 was observed at11:33:12Z; worker command exit1 at11:33:13Z; platform Failed and critical-task cleanup at11:33:17Z; launcher stop afterward at19:33:18+08:00. Exact job/replica evidence is `old_dense_fit_1112a_rca.json`. Six source queries succeeded, both all-operation audit reads timed out after25s, existing DeepScan count0. Initiating manual stop actor/reason/request time remain UNKNOWN. Returned evidence contains no positive OOM/preemption finding; this limited coverage does not exclude unobserved incidents.

## Evidence and Limits

Raw native log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112a/native.log`; selected local raw copy: `/data/ycfeng/tmp/megatron-dense-fit-1112a-native.log`. Original cloud logs and report remain intact. No predicted/actual model durations or absolute/relative errors are available. The repaired build PATH still requires actual worker confirmation and complete native/fake execution.
