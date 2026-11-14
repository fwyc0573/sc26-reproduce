# Target Qwen Native Dataset CPU Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded both native Qwen dataset preparations and their exact input/source validation. |

## Command and environment

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-target-qwen-dataset-runtime-1115gq.sh --configuration-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_configs_cpu_1115gk.json --output-directory /data/ycfeng/tmp/megatron-target-qwen-datasets-cpu-1115gq --output /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_datasets_cpu_1115gq.json
```

CPU host, `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2, fixed target 685fb8b. Owner12907 exits 0 and is consumed. Log `/data/ycfeng/tmp/megatron-target-qwen-datasets-cpu-1115gq.log` ends `TARGET_QWEN_DATASETS_CPU_PASS 2`.

Expected: both original argument arrays unchanged; native dataset helper exact outputs; train/valid/test datasets contain all requested samples with expected token/label/loss-mask/position-id shapes, token range and finite loss mask; eight microbatches per rank. The wrapper reuses the existing `capture_target_native --prepare-only`, native helpers, original native provider and declared CPU device-property fixture. No existing frozen source is modified.

| Case | Train checked | Valid checked | Test checked | Microbatches | Helper calls exact | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| expert_replicas | 480 | 3200 | 3200 | 8 | 2 | PASS |
| tensor_parallel | 240 | 1600 | 1600 | 8 | 2 | PASS |

Total 10,320 requested samples checked. Native mock datasets expose 266,368/266,248/266,746 available samples. Counts follow each actual command; TP2 global batch is 16, whereas expert_replicas global batch is 32. Independent read verifies both prepared report hashes, each native source/helper hash, completion, microbatch count and two exact helper calls. `target_qwen_datasets_cpu_1115gq.json` records exact report paths and hashes.

## Limits and next step

PASS covers native CPU dataset/config/helper readiness, not model constructors, H800 TE attention/grouped GEMM, ordinary routing arithmetic, expert exchange, complete native/fake state or timing. No dataset tensors or model checkpoints are copied to local disk. Current Qwen native AlltoAll constructor creates a CUDA stream even under meta initialization (`token_dispatcher.py:482`); CUDA-specific constructor work belongs in the eventual prepared GPU run. Avoid inserting fake stream objects to declare full constructor qualification. Next port the changed native MoE observation boundaries; old `observe_module_work` expects removed `token_permutation/token_unpermutation`, while target defines route/dispatch/expert/combine methods. P5b owns that migration dependency.
