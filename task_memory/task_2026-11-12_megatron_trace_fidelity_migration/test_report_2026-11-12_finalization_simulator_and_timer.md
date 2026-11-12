# Local Finalization Simulation and Same-Capture Timer Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Verified normal fake base metadata, DP1/DP2 actual timeline retention and all-rank same-capture CUDA event/GPU span differences. |

## Change and criteria

Normal fake finalization now fills the existing finalize_base_duration_ms with its measured local duration. The simulator consumes this metadata and places an existing compute SubOperation before normal DP communication. Communication remains predicted by the existing backend. Overlap wait/metadata-placeholder semantics retain their existing base handling and do not get a second compute operation. Native real duration is not relabeled as local fake compute.

Expected: DP1 keeps local compute while filtering singleton communication; DP2 executes local compute before predicted all-reduce; existing overlap/communication checks pass; actual four-rank fake traces emit base metadata and cover all measured launches.

## Commands and environment

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
```

CPU Python3.12.13/Torch2.11.0, pytest9.1.1;75/75 PASS2.52s. Simulator original DP1/DP2 regression2FAIL/1PASS0.51s. Metadata original1FAIL/5PASS2.03s. Raw red/green logs: /data/ycfeng/tmp/megatron-finalize-simulator-red.log, megatron-finalize-metadata-red.log and megatron-finalize-simulator-green.log. First implementation omitted math import and raised NameError; no GPU job ran that version. Import was corrected and all75 checks pass.

GPU: launcher /data/ycfeng/tmp/megatron-dense-timer-nvtx-1112d-launch.py, exp-1112-222228-752127,1 H800/codesign/8CPU/96GiB; company image sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, /opt/conda/envs/megatron_env/bin/python3.9.18/Torch2.1.2+cu121. Same local worktree NFS100.96.128.195 and creator i-fengyicheng verified. All8 training/export commands returned0; launcher succeeded. Latest final platform/replica evidence is retained in old_dense_timer_nvtx_1112d_status.json. Exact commands and worker nvidia-smi: old_dense_timer_nvtx_1112d.json.

Read-only Nsight analysis: /data/ycfeng/tmp/megatron-timer-nvtx-1112d-analysis.py, timeout60s/remote systemd MemoryMax30G. It executes the current analyzer and additionally retains the already parsed CMD uid for grouping; compute activities are attached through actual launch and NVTX provenance. Selected result: old_dense_timer_nvtx_1112d_result.json; durable raw SQLite/nsys-rep/business logs: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_timer_nvtx_1112d/.

## Observed simulation results

DP1: local compute0–4.68ms; no communication timeline entry/backend request. DP2: local compute0–4.68ms; predicted communication3.25ms,4.68–7.93ms; one backend request for both ranks. Local compute absolute/relative error0ms/0%; backend3.25ms is a deterministic regression input, not a measured H800 communication claim. Overlap placeholder has one existing compute base4.68ms.

Actual fake normal DP traces emit base equal to recorded duration on all4 ranks. Both steps per rank execute4F/4B/1finish and finite successful optimizer updates. Every measured trace has unknown0/orphan0. Actual complete-step simulator accuracy remains unqualified; this validates one demonstrated compute-loss mechanism.

## Same-capture timer observations

Each row below compares the event duration and actual compute activities from the same on_nvtx process. GPU span is min start to max end across the command's complete compute activities. Gap is GPU span minus compute-active union. Event-minus-span also includes boundary intervals and, for optimizer, the separately tagged zeroing after the original CMD closes; negative optimizer values are therefore expected and do not indicate a negative CUDA duration.

| Rank | Phase | Event ms | GPU active ms | GPU span ms | GPU gaps ms | Event minus span ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | forward_step | 93.260 | 20.629005 | 92.420048 | 71.791043 | 0.839952 |
| 0 | backward_step | 155.560 | 53.548963 | 136.149043 | 82.600080 | 19.410957 |
| 0 | dp_allreduce | 4.800 | 4.674833 | 4.678961 | 0.004128 | 0.121039 |
| 0 | optimizer_step | 87.510 | 88.776025 | 92.318706 | 3.542681 | -4.808706 |
| 1 | forward_step | 88.350 | 20.634149 | 87.589792 | 66.955643 | 0.760208 |
| 1 | backward_step | 154.100 | 53.561449 | 133.947785 | 80.386336 | 20.152215 |
| 1 | dp_allreduce | 4.890 | 4.676014 | 4.680528 | 0.004514 | 0.209472 |
| 1 | optimizer_step | 87.540 | 88.673798 | 92.250866 | 3.577068 | -4.710866 |
| 2 | forward_step | 90.340 | 22.265888 | 89.246311 | 66.980423 | 1.093689 |
| 2 | backward_step | 153.580 | 52.998556 | 150.392232 | 97.393676 | 3.187768 |
| 2 | dp_allreduce | 4.770 | 4.663281 | 4.667377 | 0.004096 | 0.102623 |
| 2 | optimizer_step | 88.800 | 88.066215 | 93.630679 | 5.564464 | -4.830679 |
| 3 | forward_step | 90.330 | 22.277291 | 89.247335 | 66.970044 | 1.082665 |
| 3 | backward_step | 155.010 | 53.002723 | 151.756331 | 98.753608 | 3.253669 |
| 3 | dp_allreduce | 4.780 | 4.663441 | 4.667441 | 0.004000 | 0.112559 |
| 3 | optimizer_step | 88.690 | 88.117453 | 93.481048 | 5.363595 | -4.791048 |

Inference supported by actual intervals: the forward event predominantly measures launch gaps as well as active computation. The event is correctly measuring elapsed GPU-stream time; using it as active compute gives a different quantity than the accepted oracle. Backward also contains material gaps and boundary time. Finalization kernels have negligible within-span gaps. Optimizer's post-CMD zeroing is still omitted from its raw event duration.

The on_nvtx observation adds host overhead: these gap values are not an estimate of unprofiled-native host cost. Independently observed GPU active per rank167.577–168.090ms is close to NVTX-only1112c167.903–168.294ms, but one measured step per run cannot establish profiler uncertainty or formal5/10/3 accuracy. No scalar rescale or tolerance relaxation is justified. The next fidelity correction will derive active durations from launch-correlated activities using the existing trace/profile input format, retaining raw event values as diagnostic evidence.

## Limits

Full remote DP/shared reduction values and native/fake optimizer state are not matched. Formal repeated old/new GPT/Qwen comparisons, overlap, full fake functionality and A-stage accuracy remain unfinished. This report is not a5%/10% acceptance pass.
