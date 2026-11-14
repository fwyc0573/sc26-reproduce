# Target Process-Group Bootstrap Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Qualified actual batched P2POp peer conversion and native message order with physical transport intercepted. |
| 2026-11-15 | Verified complete H800 native-entry checks, exact30-rank/90-partition results and independent source release. |
| 2026-11-15 | Preserved the observed ETP/bias failure and verified the corrected actual Qwen flags on CPU. |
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

## GPU failure and corrected CPU prerequisite

`exp-1115-023850-275460` ran on H800 node0346, excluding Dense node0195. Worker exit1 at2026-11-14T18:40:08Z (November15,02:40:08HKT); launcher cleanup followed at02:40:16.969HKT. Native GPU architecture lookup progressed, then the Qwen TP2 embedding callback constructed `TransformerConfig` and raised `Bias in Moe is only supported when ETP==1`. The probe omitted the actual Qwen shell's `--disable-bias-linear` (line229). The original error, all8 successful platform RCA query statuses, complete12/1 all-operation audit counts and zero existing DeepScan flows are retained in `target_process_groups_failure_rca_1115bk.json`; no manual stop actor is inferred.

Personal API independently verified Failed/workerexit1/restart0/creator/companyimage/localNFS and all1658 unchanged source hashes before releasing only this reader. No GPU model execution, communication or timing PASS occurred. The fix adds the existing Qwen bias flag to the probe; production algorithms and target source are unchanged.

Exact corrected CPU command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_process_groups.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-core020-groups-1115bl --hidden-size 16 --ffn-hidden-size 32 --vocab-size 128 --cases gpt67b qwen_replicas --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_process_groups_cpu_1115bl.json
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-target-config-cpu-1115bl.py
```

Expected/actual: PASS, corrected native callback CPU12ranks/36exactpartitions, exit0; direct unchanged `TransformerConfig` constructor passes all5 topology configurations, exit0. Both ETP>1 MoE configurations reject the original bias=True setting with the exact observed assertion and accept bias=False. This settles the recorded bias hypothesis without mocking hardware or bypassing the native GPU argument validator. The direct constructor result is `target_config_bias_cpu_1115bl.json`. Logs: `/data/ycfeng/tmp/megatron-target-callbacks-cpu-1115bl.log` and `/data/ycfeng/tmp/megatron-target-config-cpu-1115bl.log`; Python3.12.13/Torch2.11.0+cu130.

Full30-rank actual native-entry validation must still run on GPU. Retain failed1115bh and historical1115bg identities; use corrected1115bl readiness for the successor.

## Complete H800 native entry verification

Exact launcher: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-groups-launch-1115bm.py`. Its preceding `--dry-run` passed1H800/8CPU/32000Mi/1replica and the required NotIn constraint for Dense node0195. The actual worker command uses `/data/ycfeng/envs/megatron-core020-cu130/bin/python` and `probe_target_process_groups.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /workspace/tmp/target_groups_1115bm --hidden-size 16 --ffn-hidden-size 32 --vocab-size 128 --output <task>/target_process_groups_gpu_1115bm.json`; the complete command is retained in `target_process_groups_business_1115bm.json`.

Expected/actual: PASS, all5 native-entry cases/30ranks, all90 CPU weight partitions exact, correct tied/untied training embedding membership, native optimizer/DDP collection consumers and physical rank/world/MPU restoration. Worker device is NVIDIA H800, compute capability9.0; Python3.12.13/Torch2.11.0+cu130/CUDA13.0. Owner70316exit0; job `exp-1115-024509-814711` and container Succeeded/exit0/restart0 on node0346, away from live Dense node0195.

Independent local personal API verifies actualcreator/companyimage/localNFS/admittednodeconstraint, terminalcontainer and1658unchangedsourcehashes before release. Independent bounded cloud inspection checks all native callback memberships and CPU exactness verdicts; cloud and local full JSON hashes match, as do business JSON hashes. Evidence: `target_process_groups_gpu_1115bm.json`, `target_process_groups_business_1115bm.json`, `target_process_groups_identity_1115bo.json`, `target_process_groups_cloud_verification_1115bo.json`, and the updated receipt. Full canonical cloud report: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_process_groups_1115bm/probe.json`, SHA256 `6acb45b096e956aba0c033eec9d4dc6d87649ab86f2a15a8ff2273dbfbc97c73`.

This completes the native GPU architecture/argument/callback prerequisite. Weight checks execute native CPU constructors at explicit small probe dimensions, so they do not establish model GPU execution, training communication, matched remote operands, timing, full-model fake or formalB/A acceptance. No rerun of this completed GPU prerequisite is needed.

## Native batched P2P metadata regression

The initial empty `_p2p_ops` call fails at `get_backend` for an unregistered logical handle. A further native configuration read changes the implementation decision: target validation disables P2P overlap for the accepted non-interleaved schedule, and config construction selects `batch_p2p_comm=True`. That alternative failure remains in progress.md; no unused backend wrapper was added.

The configured `_batched_p2p_ops` constructs native Torch `P2POp` objects. Its first actual CPU call fails at `distributed_c10d.get_group_rank` with the original `Group ... is not registered` error; overriding only public `torch.distributed` aliases misses Torch's internal canonicalization. The correction exposes the same logical `get_group_rank` and `get_global_rank` functions at those internal module aliases, with restoration after the capture context. Native ordering, P2POp constructors and rank algorithms stay unchanged.

Exact commands (same script; baseline1115bp exit1, corrected1115bq exit0):

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_p2p_metadata.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-target-batched-p2p-1115bp --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_p2p_metadata_1115bp.json
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_p2p_metadata.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-target-batched-p2p-1115bq --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_p2p_metadata_1115bq.json
```

Expected/actual: PASS for all4 Dense B ranks, 16native P2POp intents with exact peers, group-local peers, shapes/dtypes and forward-before-backward ordering; group-peer input canonicalization also passes. Physical world rank0/global/local queries and original internal functions are restored. The transport boundary alone is intercepted and returns identity objects to check native list propagation; these are test fixtures and no physical communication executes. This verifies metadata coverage, not actual remote operands or training timing. Python3.12.13/Torch2.11.0+cu130. Raw before/after logs are `/data/ycfeng/tmp/megatron-target-batched-p2p-before-1115bp.log` and `/data/ycfeng/tmp/megatron-target-batched-p2p-after-1115bq.log`; retained baseline/corrected JSONs preserve exact failure and results.

The earlier H800 native-entry qualification remains evidence for architecture/callback semantics; this subsequent CPU correction touches only the two peer-query aliases. GPU model execution and formal communication/capture checks remain pending and must use the corrected adapter.
