# Target Process-Group Bootstrap Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded actual training callbacks, exact TP1 CPU results and the GPU architecture boundary. |
| 2026-11-15 | Recorded actual native bootstrap, explicit group consumers, CPU shard initialization and physical API restoration. |

The fixed target group bootstrap is now exercised through an adapter in `megatron/profiler/core020_process_groups.py`. It calls the unchanged target `initialize_model_parallel` and `ProcessGroupCollection.use_mpu_process_groups`. The adapter replaces communicator creation and rank metadata over one physical process. Target code owns every group partition, embedding-stage membership and collection alias. No communication backend or measured-time adjustment is implemented by this step.

## Environment and commands

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port`, branch `trace-fidelity-core020-port`, initial HEAD `79d5158`. Fixed target: `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, source `/data/ycfeng/tmp/megatron-target-685fb8b`. CPU interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130. The exact immutable source/runtime qualification remains in the existing target reports.

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_process_groups.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-core020-groups-1115bc --hidden-size 16 --ffn-hidden-size 32 --vocab-size 128 --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_process_groups_1115be.json
```

The probe initializes one physical Gloo process on the CPU host. No GPU is allocated. Rendezvous files are removed by the existing temporary-directory context after process-group shutdown. The probe dimensions above are small constructor inputs; they are not the accepted full model dimensions or a performance workload. Five inspected source files are SHA-bound in the result.

The first attempt failed before logical bootstrap because native `ModelParallelConfig` requires `pipeline_dtype` when PP>1 (`model_parallel_config.py:574`). The relevant original error is `ValueError: When using pipeline parallelism, pipeline_dtype must be specified`. The probe now explicitly selects FP32 for both parameter and pipeline tensors. The preliminary `1115bc` CPU constructor result did not select sequence parallelism for TP/EP. Final `1115be` exercises those Qwen cases with sequence parallelism enabled, as required by the native configuration; no numerical implementation or threshold changed. The optional missing `absl.logging` warning remains visible and does not affect these consumers.

## Expected and observed results

| Case | Logical topology | Ranks checked | Result |
| --- | --- | ---: | --- |
| GPT-6.7B topology | world4 / TP1 / PP2 / EP1 | All4 | PASS |
| Qwen expert-replica topology | world8 / TP1 / PP2 / EP2 | All8 | PASS |
| Qwen TP topology | world8 / TP2 / PP2 / EP2 | All8 | PASS |
| GPT-175B full fake topology | world1024 / TP8 / PP8 / EP1 | 5 representatives | PASS |
| Qwen full fake topology | world256 / TP8 / PP8 / EP4 | 5 representatives | PASS |

Expected conditions: every populated collection field is an actual Torch `ProcessGroup`; local/global rank translation and memberships agree; native TP/PP/DP/EP/expert-TP/expert-DP sizes match the configured topology; native optimizer and DDP setup consume the explicit collection; native CPU embedding, column-linear and row-linear initialization produce the exact corresponding master-weight partitions; native MPU and physical rank0/world1 metadata are restored after each context.

Actual: all30 logical rank checks pass, all90 weight-partition comparisons are exact, all five case completion markers and the final `TARGET_PROCESS_GROUPS_PASS 30` appear, exit0. Both full-topology cases check ranks0, TP-1, world/2, world-TP and world-1. Their complete group-structure qualification already exists in `target_rank_groups_check.json`; this new result verifies native bootstrap handles and actual constructor consumers rather than repeating the earlier AST-only rank-group check.

## Limits and next dependency

`target_process_groups_1115be.json` retains the generic Core bootstrap qualification. The native training callback qualification is recorded separately below. It establishes one migration prerequisite. Communication launch capture, matched remote operands, GPU kernels, optimizer updates, coarse F/B/optimizer timing, overlap, simulation and full-model execution are still unqualified. Default collectives cannot execute through these groups because they contain no communicator; the subsequent communication adapter must cover the actual target call sites and qualify their operands. P5b remains in progress.

The active Dense GPU diagnostic remains on its original branch with366 frozen files. The new target files do not alter that job. Independent bootstrap preparation can proceed while it runs; final capture integration and P6B acceptance still depend on the verified P4 corrections.

## Actual training callback CPU qualification

The accepted Qwen command has `--untie-embeddings-and-output-weights`. Target `pretrain_gpt.get_embedding_ranks` therefore chooses only the first PP stage, unlike the generic Core default first/last group. The adapter forwards that unchanged callback; the probe uses target `parse_and_validate_args`, then the existing `unset_global_variables` between independent cases. Position callbacks are also forwarded when supplied. No native membership calculation is replaced.

The completed CPU invocation (owner session83124, exit0) used `tests/integration/megatron_fidelity/probe_target_process_groups.py`, target `/data/ycfeng/tmp/megatron-target-685fb8b`, `--hidden-size 16 --ffn-hidden-size 32 --vocab-size 128 --cases gpt67b qwen_replicas`, and output `target_process_groups_cpu_1115bg.json`. Python3.12.13/Torch2.11.0+cu130. The historical shell wrapper and scratch argument are not present in the retained result; no new run was performed to reconstruct them. Each case retains all exact native argument vectors in its JSON.

Expected: all12 logical ranks/36 embedding-column-row CPU weight partitions exact; Dense tied embeddings use first/last PP membership; Qwen untied embeddings use first only; native optimizer/DDP collection consumers and rank/world/MPU restoration pass. Actual: PASS, 4 Dense+8 Qwen ranks, all36 partitions exact. On continuation, every retained embedding membership and all7 recorded source hashes were independently checked against current files.

The complete TP2 native parser reaches `arguments.py:1380` and `get_device_arch_version()`, which calls CUDA device properties. The CPU host has no NVIDIA driver and correctly fails there. Its raw failure is recorded in progress.md. No architecture mock, parser bypass or production fallback was added. The full30-rank callback check therefore requires one H800; it remains pending until actual GPU business/terminal/source checks pass.

Cleanup: removed the untracked433,562-byte preliminary `target_process_groups_1115bc.json` after checking no current source manifest or task consumer references it. The generic final1115be and actual-entry1115bg evidence remain. Required input/runtime/target source and Dense frozen files are preserved.
