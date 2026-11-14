# Target Qwen Parallel Operand Capture

## Modification History

| Date | Change |
| --- | --- |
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
