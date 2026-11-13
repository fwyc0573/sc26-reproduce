# Qwen Native Nsight Reference Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Qualified all six completed native profiles, their step samples, terminal states and unchanged source identities. |

## Result and Acceptance

PASS for native reference completeness. Existing job `exp-1113-191433-477177` completed both Qwen cases, three repetitions each, five warmup and ten measured steps. All 48 native rank processes and 720 rank-steps, including 480 measured steps, have eight forward operations, eight backward operations, one successful optimizer update and finite gradient norms. All 15 frozen source/input identities match; the native source freeze is released. The original failed native abort remains UNKNOWN.

This result does not qualify compute attribution, fake work/state, or simulator accuracy. The separate zero-GPU analysis must attribute every required measured GPU activity to the existing coarse forward/backward/optimizer operations, retaining unknown activities as failures of qualification.

## Exact Commands and Environment

Submission and all native commands: `old_qwen_native_nvtx_controls_submission_1113f.json` and `old_qwen_native_nvtx_controls_1113f.json`. Launcher `/data/ycfeng/tmp/megatron-qwen-native-nvtx-launch-1113f.py`; owner session48184 exited0. Worker command uses `/opt/conda/envs/megatron_env/bin/python` and native `run_old_qwen_native_controls.py --cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --repetitions 3 --modes nvtx`. Actual Python3.9.18/PyTorch2.1.2, eight NVIDIA H800 GPUs,64CPU/256GB,codesign, pinned company image manifest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.

Qualification reuses the existing `summarize_ranks` and independently checks all command vectors, rank/sample identities, step counts, finite measurements and source hashes:

```bash
timeout 60s python3 /data/ycfeng/tmp/megatron-qwen-native-nvtx-qualify-1113g.py
```

Host Python3.10.6; output `native_nvtx_reference_qualification_1113g.json`. Personal Python platform inspection:

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-nvtx-platform-1113g.py
```

Expected creator `i-fengyicheng`, current-host NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`, Succeeded replica, container exit0/restart0, matching image and owner exit0: all PASS. Actual node `gpu-h800-0042.host.platform.shaipower.com`; container ran19:17:53–19:34:24HKT on November13,2026. Receipt preserves exact terminal and mount evidence; selected platform read `/data/ycfeng/tmp/megatron-qwen-native-nvtx-platform-1113g.json`.

## Observed Step Differences

These are observed native wall times, not simulation predictions. Native off remains the actual step-time reference. Both columns are medians of the three repetition medians; each repetition is first formed from ten complete measured distributed steps.

| Case | Native off ms | Native Nsight ms | Absolute difference ms | Relative difference % |
| --- | ---: | ---: | ---: | ---: |
| expert_replicas | 340.894070 | 786.292031 | 445.397961 | 130.655826 |
| tensor_parallel | 429.164303 | 1036.380942 | 607.216639 | 141.488152 |

Expert-replicas Nsight repetition medians:864.327553/695.986694/786.292031ms; range divided by median21.409458%. Tensor-parallel:1036.380942/1049.561401/907.435824ms; spread13.713642%. Native off ran on node0080; Nsight ran on node0042. Their different nodes and profiling modes confound causal attribution. The full difference cannot be treated as measured profiler overhead, a timer error or a simulator correction factor.

All reference phase/step values here are positive, so these relative differences are defined. No predicted compute or predicted step value is available from this reference qualification; the formal5%/10% accuracy result remains pending.

## Artifacts and Remaining Work

All six complete `.nsys-rep` files and native rank sample JSONs remain under:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_nvtx_controls_1113f/
```

Native compute attribution can now run on zero GPUs alongside the prepared eight-GPU first-step EP receive probe. Whole-model gradients, DP reductions, optimizer state, three-repetition corrected comparisons, fixed-target migration, overlap, B full fake, A full-model accuracy and the final experience skill remain unfinished.
