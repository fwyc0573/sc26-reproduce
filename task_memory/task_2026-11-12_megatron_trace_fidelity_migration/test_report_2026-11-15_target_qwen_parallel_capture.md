# Target Qwen Parallel Operand Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Reproduced eight missed native cached mapping boundaries and verified the two-alias correction; refreshed SDK readiness. |
| 2026-11-15 | Added backward-context and two-case native SDK preparation; no GPU submission. |
| 2026-11-15 | Verified the target step wrapper against actual CPU Gloo2 original sends; retained the CUDA and complete-state limits. |

The target Qwen audit already retains native MoE values and all-reduces. It also needs the original TP all-gather/reduce-scatter and EP all-to-all sends to qualify later strict fake execution. `capture_target_qwen_parallel_inputs.py` reuses `ParallelCollectiveCapture` around the native training step, preserving the existing tensor/manifest format and excluding TP1 singleton groups from its two-member recorder. The native work-audit admission remains unchanged.

Command, executed in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port`:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
/data/ycfeng/envs/megatron-core020-cu130/bin/python \
tests/integration/megatron_fidelity/probe_target_qwen_parallel_inputs.py \
--target-source /data/ycfeng/tmp/megatron-target-685fb8b \
--output-directory /data/ycfeng/tmp/megatron-target-qwen-parallel-cpu-1115id \
--report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_parallel_capture_cpu_1115id.json
```

Environment: Python3.12.13, Torch2.11.0+cu130; no conda activation or GPU allocation. Owner15629 exit0 was consumed. Log: `/data/ycfeng/tmp/megatron-target-qwen-parallel-cpu-1115id.log`.

| Condition | Expected | Observed | Result |
| --- | --- | --- | --- |
| Two native CPU ranks, two steps, four primitives | 16 recorded boundaries; original-input assembly equals actual outputs | 16 exact Gloo all-reduce/all-gather/reduce-scatter/all-to-all boundaries | PASS |
| Native step return and rank/step/order | Preserved and complete | Original returns and all recorded identities checked | PASS |
| Normal and injected failure lifetimes | Restore training/distributed functions; propagate error | All functions restored; original RuntimeError propagated | PASS |
| Frozen original consumers | No source changes | 2025 unique source hashes unchanged before/after cleanup | PASS |
| Completed toy artifact cleanup | Keep source/report/log; remove regenerable inputs | See `target_qwen_parallel_cleanup_1115ie.json` | PASS |

Evidence: `target_qwen_parallel_capture_cpu_1115id.json` records source hashes and results. This is CPU Gloo/API/orchestration evidence using a small step fixture; actual CUDA target Qwen, native auxiliary-loss backward, numerical fake/state equality and timing acceptance remain unverified. Diagnostic copies/waits do not belong in formal timing runs.

The subsequent native preparation restores the old Qwen diagnostic's existing `deterministic_backward` context around the target `schedules.backward_step`. The forward path and native fusion settings remain unchanged. Repeat the command above with suffix `1115if`: owner1513 exits0;16 actual Gloo boundaries remain exact, eight backward fixture invocations observe deterministic algorithms=True, and caller/forward/post-exception state remains False. The actual modes are retained in the auxiliary collective manifest. `target_qwen_parallel_capture_cpu_1115if.json` records this API result; the native CUDA backward algorithm has not yet been exercised. `target_qwen_parallel_cleanup_1115ih.json` records removal of the completed second toy inputs after2025 unique frozen hashes were checked.

Native preparation commands:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python \
tests/integration/megatron_fidelity/run_target_qwen_native_work.py \
--configuration-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_configs_cpu_1115gk.json \
--cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_1115ig \
--local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_business_1115ig.json \
--submission-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_submission_1115ig.json \
--warmup-steps 5 --dry-run

bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh \
tests/integration/megatron_fidelity/submit_target_qwen_native_work.py \
--prerequisite-records /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration \
--cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_1115ig \
--submission-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_submission_1115ig.json \
--work-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_business_1115ig.json \
--warmup-steps 5 --dry-run
```

The business runner uses Python3.12.13; the SDK launcher uses the existing personal Python3.10.6/brainpp2.8.6 environment. SDK owner63358 exit0 was consumed. Independent `bash -n` and AST checks pass. Both commands preserve every previously qualified training argument: two8-rank cases,15 steps,8 microbatches, ordinary topk4/BF16 routing. Actual SDK serialization passes8GPU/64CPU/256000Mi/one replica, with both default RDMA resource requests preserved. Preflight: `target_qwen_native_work_preflight_1115ig.json`; no submission receipt exists. Native work/state, input reconstruction, timing and auxiliary-loss CUDA behavior remain unverified. The launcher rejects submission while either current task GPU allocation is active, so Qwen8 plus another task GPU never exceeds the accepted ceiling.

The native mappings cache their two Torch collective aliases at import. Before the correction, the native `_gather_along_first_dim` and `_reduce_scatter_along_first_dim` return correct actual Gloo values but bypass the public-function recorder: expected24 boundaries, observed16; owner83452 exit1. Preserve `target_qwen_parallel_capture_red_1115ij.json`, the original IJ log/manifests and commit2eb3830. The minimal wrapper correction binds those two native aliases to the already installed recorder and restores both afterwards. The same probe, suffix1115ik, passes24/24 boundaries including eight actual native mapping calls, with only device allocation set toCPU for this check; owner28557 exit0. All backward modes and normal/exception restoration remain exact. Independent five-source verification and refreshed SDK owner83437 exit0 pass; readiness now uses IK. `target_qwen_native_work_preflight_1115ig.json` is refreshed in place, and `target_qwen_parallel_cleanup_1115il.json` records28 completed green toy files/84440bytes removed while keeping the first failure evidence. Native CUDA dispatch/backward, TE collectives and complete Qwen state/timing remain unverified.
