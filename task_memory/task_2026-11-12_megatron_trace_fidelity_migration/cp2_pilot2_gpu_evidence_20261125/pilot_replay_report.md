# Steps 4-5 evidence (2026-11-25, dense_te_cp2 pilot2)

## Step 4 CPU qualification (project submitter)

- prepare: 1835 source hashes, cpu 16, gpu 0, marker `20261125cp2operands_pilot2`
- dry run: `gpu_admission {known_active_task_gpu 3, requested_gpu 0, aggregate_task_gpu 3, blockers []}`
- job `exp-1125-233025-663298`: Succeeded, `owner_exit_code 0`, `freeze_released true`, `release_error null`,
  `replica_exit_codes [0]`, `restart_counts [0]`, `source_hashes_unchanged true`
- node `cpu-0007.host.platform.shaipower.com`; pod 15:31:01Z -> 15:53:12Z; container 15:33:49Z -> 15:50:38Z
  (1009.0 s wall)
- report `$T/target_dense_te_cp2_operands_20261125cp2operands_pilot2.json`
  sha256 `f62bcb487ce1f9773ebf1f8e2182c00160245032cfdc76fb910c581cd986e50c`
  - `passed true`, `execution_completed true`, `case dense_te_cp2`, `pilot_steps 2`, ranks 4, steps 2,
    `total_rank_steps 8`, `input_only_reductions 74`, `pipeline_operands 32`, `chunk_elements 4194304`
  - `native_business_sha256 bb3336be...aa0df7`, `harness_source_drift {context_native: {refrozen [], unobserved []}}`,
    `error_type null`, `error null`
  - `context_manifest`: `protocol p2p_causal_bf16_cp2`, `partial_local_send {when {pass backward, role dkv, round 1},
    source_group_index 1, half_axis {sbhd 1, bshd 2}, defined_half 0}`, 24 sources,
    ranks 0/1 group [0,1], ranks 2/3 group [2,3], two step digests per rank, audit prefixes
    308b2f84/3c73de32/1e72f5b7/9b71be5e
- carried bytes: initial_states 82,464,561,256 B (4 entries), pipeline 33,604,896 B (32), context 3,221,225,472 B
  (1536 files x 2 MiB), 74 reductions = 14,582,831,124 elements, one-tensor bytes 58,331,324,496 B
  (dtypes float32/int32), member groups (0,1) (0,1,2,3) (0,2) (1,3) (2,) (2,3) (3,)

## Step 5 one-H800 job

- `exp-1125-235613-933044`, creator `i-fengyicheng`, non-preemptible, 1 GPU / 8 CPU / 125Gi,
  tag H800, image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775...`
- mounts: `100.96.128.195:/data/ycfeng:/data/ycfeng`, `s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`
- created 15:56:14Z, first worker file 16:02:08.7Z, finished 16:47:37Z (container ~45.5 min)
- node name not recoverable after pod teardown (replica_state empty); all timings below from file birth/modify
  times plus Megatron iteration lines
- worker script sha `483491e5...` (`launch_pilot_replay.py`), probe sha `7027b6f3...` (unchanged)

### Stream overlap (GPU 0, torch 2.11.0+cu130, cuda 13.0)

| setting | layout | outstanding rounds | verdicts |
| --- | --- | --- | --- |
| `env -u CUDA_DEVICE_MAX_CONNECTIONS` | same_stream_control | 5 | 5 launch_order |
| same | two_streams | 5 | 5 interleaved |
| same | two_new_streams | 5 | 5 interleaved |
| same | two_streams_swapped | 5 | 5 interleaved |
| same | all four | 10 each | 10 no_opportunity (B enqueued after A drained) |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | same_stream_control | 5 | 5 launch_order |
| same | two_streams | 5 | 5 launch_order |
| same | two_new_streams | 5 | 5 launch_order |
| same | two_streams_swapped | 5 | 5 launch_order |
| same | all four | 10 each | 10 no_opportunity |

`verdict=interleaved` total: 15 (unset) vs 0 (connections=1). Both logs end with
`H800_STREAM_OVERLAP_DONE connections=<unset|1>` and `exit=0`.

Example unset interleaved round: `layout=two_streams a_solo_ms=223.116 b_solo_ms=230.046
a_last_end_ms=459.554 b_first_end_ms=4.960 b_kernels_ended_before_a_last=142
a_kernels_ended_after_b_first=142 makespan_over_solo_sum=1.021 b_submitted_while_a_outstanding=True
verdict=interleaved`. Same layout with connections=1: `b_first_end_ms=214.100 a_last_end_ms=212.504
b_kernels_ended_before_a_last=0 makespan_over_solo_sum=0.998 verdict=launch_order`.

### Strict replays (single process per rank, CPU operand replay)

| rank | log birth -> modify | step 1 | step 2 | startup->step1 start | tail | total |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 16:03:33.90 -> 16:25:01.91 | 715.6 s | 552.8 s | 14.7 s | 5.0 s | 1288.0 s |
| 0 | 16:25:01.91 -> 16:46:56.37 | 729.6 s | 549.9 s | 10.9 s | 4.0 s | 1314.5 s |

- rank 3: `TARGET_DENSE_STRICT_FAKE_PASS 3 2`, `exit=0`; loss 1.166216E+01 / 1.164531E+01,
  grad norm 37.687 / 39.364; peak allocated 72,885.53 MB, peak reserved 73,630 MB
- rank 0: `TARGET_DENSE_STRICT_FAKE_PASS 0 2`, `exit=0`; no `lm loss` field, grad norm 37.687 / 39.364;
  peak allocated 72,596.41 MB, peak reserved 73,962 MB
- business.json both ranks: `passed true`, `comparison.exact true`, both steps exact,
  all 19 compared fields true per step, `initial_fields_equal` all true, `pipeline_receives 8`,
  `recorded_state_steps 2`, `execution_completed true`, `native_nan_check true`,
  `restored_nan_check true`, `fake_admission_nan_check false`,
  `harness_source_drift {context_native: {refrozen [], unobserved []}}`
- audit returned_loss digests equal native pilot audit for both steps on rank 3
  (3661adce...08c, 8a2b04fa...4b3), empty dicts on rank 0 (both sides)
- scan for `Traceback` / `out of memory` / `watchdog`: 0 real hits (rank 0 has two config lines
  `inprocess_progress_watchdog_interval ... 1.0`)

### Worker resources

- `df -h /tmp /dev/shm /`: tmpfs 125G (28K used), tmpfs 100G (0 used), overlay 3.5T (1.7T avail)
- GPU samples (`-l 30`, 90 samples): whole job avg util 3.00 %, max 100 % (probes), avg power 141.1 W,
  peak memory 74,671 MiB; replays only (87 samples) avg util 0.80 %, max 8 %
- replay cloud directory `.../target_dense_te_cp2_pilot2_strict_replay_20261125`: 4 files, 2.9 MB
  (`rank0/{business.json,audit/...,}` `rank3/...`)
