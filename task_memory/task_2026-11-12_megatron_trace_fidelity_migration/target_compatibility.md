# Pinned Megatron Compatibility Map

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source, execution/API changes, group checks, and required migration seams. |

## Source and Limits

Baseline is local commit `f43a0510bf2468c615f53e0848041f63c1f74748`; its source declares0.7.0rc0. It is the repository's root commit, so Git history cannot identify its exact upstream ancestor. Upstream core_v0.7.0 (`a645f89671be698612170539f2089dc15db66a80`) and core_v0.7.0.beta (`3c0f3ef38c645043be18e51ce2698b37eaceb128`) were found through the official matching-refs API, but neither is established as this fork's ancestor. Exact upstream ancestry remains UNKNOWN; use the fixed local snapshot for old measurements.

Target is the accepted `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The official codeload archive is retained at `/data/ycfeng/tmp/megatron-target-685fb8b.tar.gz`, SHA256 `091b2db258583648b23741184ba07ce29f2ae436ae69a53d605620b9809bb0ee`; extracted source is `/data/ycfeng/tmp/megatron-target-685fb8b`. `target_source.json` records five excluded symlinks; training/library source files were extracted unchanged. Initial extraction deliberately stopped on the first link, then repeated extraction excluded links explicitly. No active-repository code was replaced.

Read target AGENTS.md and its required build/dependency and testing skills. They describe upstream container/uv and distributed CI workflows. Local operations continue under the user's company-image, personal Python RJobBackend, persistent-host-runtime and storage rules; no NVIDIA CI, SLURM, publication, or global dependency changes are initiated.

`target_api_map.json` records inspected function/class signatures with baseline/target line numbers. This map establishes source compatibility requirements, not runtime or migrated timing accuracy.

## Required Migration Seams

| Component | Observed target behavior | Required port and verification |
| --- | --- | --- |
| Training/config | `training.pretrain` now takes PretrainConfigContainer first; `pretrain_gpt.py:570` parses/validates arguments, constructs model/full config, initializes services and resolves vocabulary before pretrain. Native callbacks provide train-step boundaries. | Keep native config/startup sequence and resolved model fields. Integrate capture at supported step/phase boundaries; do not pass old extra_args_provider/args_defaults directly to new pretrain. Verify both real and fake resolved configs. |
| Process groups | `ProcessGroupCollection` is passed into model, MoE, schedules, DDP, and finalization. RankGenerator builds separate dense and expert grids; expert TP is explicit, GTP remat defaults1. | Preserve logical membership and rank identities while suppressing physical communication. Use explicit collection/group injection at existing bootstrap seams; old global MPU overrides alone cannot establish new group.size()/rank() behavior. Verify true local shard layouts. |
| Schedule/loss | forward_step adds cp_group_size, vp_stage/is_last_stage; backward_step removes model_type/args. forward_step_calc_loss handles two-value legacy versus three-value token-count loss, microbatch averaging, CP and auxiliary-loss scaling. | Reuse native forward/loss/backward semantics rather than duplicate old literal2 loss scaling. Count real F/B microbatches separately from one optimizer. Verify final/first-stage outputs and accumulated gradients. |
| Pipeline communication | Schedule accepts P2PCommunicator and collection; old individual schedule globals and communication wrapping are insufficient coverage. | Map sends/receives and tensor lifetimes through the communicator actually used by the required non-interleaved pipeline cases. Preserve existing simulator operation labels and ordering unless measurements prove a format change necessary. |
| DDP/overlap | Old Bucket/ParamAndGradBuffer become `_ParamAndGradBucket`, `_ParamAndGradBucketGroup`, `_ParamAndGradBuffer`; group start/finish_grad_sync and register_grad_ready own launch/coalescing. | Move trigger/wait observation to actual group-level launch/completion while retaining per-bucket tensor metadata. Preserve dense/expert replica groups and compute gradient scaling. Suppress real collectives in fake mode without removing local scaling or finalization computation. |
| MoE routing/dispatch | Router produces probs/routing_map; dispatcher has preprocess/dispatch/postprocess and combine stages. Tokens AND probabilities launch all-to-all (`token_dispatcher.py:708–730`). Ordinary route stays model-driven. | Capture ordinary route/counts and remote inputs at actual stages; qualify real/fake tensor loads. Record both payload collectives and all local permutation/copy work. Do not transplant old counts/indices substitutions or count only token all-to-all. |
| Experts/kernels | Old GroupedMLP is absent; target TEGroupedMLP.forward also receives permuted_probs and supports selective fusion/version-dependent implementations. | Use native supported expert spec. Freeze real/fake kernel path and dimensions inside each runtime. Old/new absolute timing differences alone cannot prove capture bias. Do not carry the old grouped_gemm dependency into a TE path without a reachable need. |
| TP communication | mappings now receive explicit group; all_to_all uses input_split_sizes/use_nccl_stream. Old func/group_type injection is absent. | Wrap actual callable/group inputs and backward collectives using the existing communication classifications. Preserve stream provenance for the independent oracle. |
| Optimizer | MixedPrecisionOptimizer/ChainedOptimizer expose prepare_grads/step_with_ready_grads, and target step owns that sequence. | Keep native preparation, update-success, clipping and scheduler semantics. Capture one optimizer occurrence per actual step and verify state/outcome; do not duplicate prepare_grads. |
| Runtime | pyproject requires Python>=3.12, Torch>=2.6, packaging>=24.2. Dev image pin is NGC26.09; lock includes TE2.20.2+44f31bbe. Canonical dev native extensions are container-built. | Qualify a complete pinned runtime before GPU target tests. Minimum metadata is not proof that every selected TE path works. Preserve actual interpreter/Torch/CUDA/TE and native-extension provenance; ordinary workers must not run dependency-install loops. |

The gain of each integration change is maintaining the agreed capture/simulator capability against a reachable target API or execution-semantic change. Unsupported hybrid models, dynamic CP, GTP remat>1, CUDA-graph/FP8/FP4/inference paths, DeepSeek, and unrelated registry refactoring are outside this task's mandatory matrix.

## Group-Structure Verification

```bash
python3 tests/integration/megatron_fidelity/target_rank_groups.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_rank_groups_check.json
```

Executed unchanged target RankGenerator/helper AST and existing sim_initialize_model_parallel on CPU. All five cases PASS; all30 comparisons match ordered rank partitions for TP, PP, dense DP, EP, expert DP and TP×EP. Inputs: three accepted B topologies and existing full fake GPT1024/TP8/PP8/DP16/EP1 and Qwen256/TP8/PP8/DP4/EP4. CP=1, expert TP=TP, GTP remat=1. This shows existing group membership is reusable for these cases, while the container API/injection still requires a port. It does not verify distributed execution, shard computation, or performance.

## Execution Order

P5a source mapping is complete. P3 still owns runtime qualification and original measurements; P4 makes only demonstrated corrections. P5b uses this map to port corrected capture, then P6B checks the same matched matrix and complete operation accounting. Any material simulator-interface/format expansion still needs evidence and a concrete reviewable proposal under the accepted plan.
