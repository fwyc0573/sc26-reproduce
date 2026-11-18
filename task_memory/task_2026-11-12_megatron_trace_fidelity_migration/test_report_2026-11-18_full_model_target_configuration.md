# Full-Model Target Configuration

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Checked target arguments and runtime services for all AE representative ranks on CPU. |

PASS for pinned target configuration admission across all 40 representative ranks. The inputs came from the existing Task1 shell commands with the production argument adapter. The test used Python 3.12.13, Torch 2.11.0+cu130, and a CPU fixture for H800 device capability. No GPU was allocated.

| Model | Expected and observed ranks | Logical world | TP / PP / DP / EP | Layers / hidden | Sequence length | Global batch | Microbatches per step |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| GPT-175B | 8 | 1024 | 8 / 8 / 16 / 1 | 96 / 12288 | 2048 | 768 | 48 |
| Qwen3-A30B | 32 | 256 | 8 / 8 / 4 / 4 | 48 / 2048 | 256 | 128 | 32 |

The active repo source was 0dacbbe. `ae_task1_load_config`, `ae_task1_selected_ranks`, `ae_task1_write_torchrun_adapter` and `ae_task1_write_rank_loop` came from `SC26-AE/lib/task1_trace.sh`. Ran the generated GPT and Qwen shell entries with `SC26_ARGV_OUT` set to separate JSONL files and `AE_TASK1_REAL_TORCHRUN` pointing to `/data/ycfeng/tmp/sc26-full-profile-20261118.IdYfWR/argv-recorder`. The recorder preserved the argument vector and exited without starting training.

For target admission, used the logical topology from the original fake flags with the target's native parallelism flags and `--fake-process-group`. Retained BF16, mock data, and overlap settings. Preserved exact model dimensions and resolved batch counts. The target archive has no Git metadata, so the first provenance check via `git rev-parse` failed. The final check verified five imported target file hashes against the native submission receipt for commit 685fb8bd970185e9ac3283fe32a5d6667bf4b268. A subsequent argument check detected the absent `CUDA_DEVICE_MAX_CONNECTIONS` setting. The successful check used the same value as the AE scripts and the mounted native worker recipe.

```bash
scratch=/data/ycfeng/tmp/sc26-full-profile-20261118.IdYfWR
PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=1 timeout 60s \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u "$scratch/qualify_configs.py" "$scratch" \
task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tp_native_work_submission_20261118r.json
```

Expected exact rank list, logical topology, model dimensions, dtype and microbatch count. Observed `FULL_PROFILE_CONFIG_PASS gpt175b 8 [12] 48` and `FULL_PROFILE_CONFIG_PASS qwen3_a30b 32 [6] 32`, exit 0. The target's padded vocab sizes were 51,200 and 152,576. Qwen preserved sequence parallelism, 128 experts and top-k 8. The full resolved rank fields, translated sample arguments and source hashes are in [configuration evidence](full_model_target_configuration_20261118w.json). Logs and exact recorded AE arguments are in the stated scratch directory.

GPU model construction, grouped GEMM, a complete training step, capture, communication metadata, simulator and overlap are pending for these full-model profiles.
