# Completed Native Qwen Launch Reanalysis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Consumed all six existing SQLite reanalyses and verified complete attribution and terminal identity. |

`exp-1113-210237-533668` reuses the six completed read-only SQLite exports. It makes no new Nsight export and no GPU allocation. Original unqualified results remain unchanged. The correction attributes actual forward scalar launch scopes and native gradient-finalization compute/communication using their real call provenance, without changing coarse F/B/optimizer timers or using kernel names.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-reanalysis-launch-1113p.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-native-reanalysis-1113p.py
```

Environment:0GPU/8CPU/32GB, codesign, approved company image digest, Python3.9.18, current local NFS100.96.128.195:/data/ycfeng:/data/ycfeng. Personal API confirms creator i-fengyicheng, node0451, platform/replica Succeeded, container exit0/restart0. Launcher2867exit0. All5source/input hashes verified before releasing freeze. Receipt: old_qwen_native_reanalysis_submission_1113p.json. Exact commands and SQLite/raw-launch output paths are retained in old_qwen_native_compute_1113p.json.

Expected: six complete profiles (2cases×3repetitions),120rank-steps/profile,80measured/profile, complete launch attribution and no orphan correlations. Actual:720complete rank-steps and480measured, all six complete/qualified,0unknown activities,0unclassified compute and0orphans. Coverage PASS. Original unknown totals per repetition were1920for expert_replicas and4520for tensor_parallel; all original profiles remain unqualified evidence.

The following values are milliseconds. Each rank first forms complete-step totals, takes the ten-step median within each repetition, then the median of the three repetition medians. Phase medians are computed independently; their sum need not equal the independently computed total median. The final column is the addition from repaired attribution compared with the original unqualified analyzer; it is not fake-versus-native error.

| Case | Rank | Total active | Forward active | Backward active | Optimizer active | Attribution addition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| expert_replicas | 0 | 60.936092 | 23.007400 | 33.674280 | 4.276312 | 0.031712 |
| expert_replicas | 1 | 62.104807 | 22.650815 | 35.261908 | 4.284868 | 0.031424 |
| expert_replicas | 2 | 61.686825 | 23.008976 | 34.508736 | 4.283033 | 0.031824 |
| expert_replicas | 3 | 62.034705 | 22.803068 | 35.100200 | 4.281988 | 0.032096 |
| expert_replicas | 4 | 62.619422 | 25.242076 | 33.057707 | 4.283162 | 0.030928 |
| expert_replicas | 5 | 63.163459 | 24.981989 | 34.282215 | 4.292013 | 0.030432 |
| expert_replicas | 6 | 63.963569 | 25.290077 | 34.417079 | 4.285289 | 0.030735 |
| expert_replicas | 7 | 62.826382 | 24.924085 | 33.745493 | 4.293145 | 0.029968 |
| tensor_parallel | 0 | 111.933255 | 36.934309 | 60.705519 | 2.235005 | 0.077984 |
| tensor_parallel | 1 | 136.784875 | 65.969438 | 61.873967 | 2.230297 | 0.076607 |
| tensor_parallel | 2 | 141.726114 | 39.616638 | 73.647681 | 2.230763 | 0.077518 |
| tensor_parallel | 3 | 107.946334 | 59.531621 | 52.058628 | 2.236420 | 0.077664 |
| tensor_parallel | 4 | 94.662591 | 32.573767 | 60.052629 | 2.235838 | 0.076367 |
| tensor_parallel | 5 | 140.799086 | 70.728926 | 60.315635 | 2.244215 | 0.075327 |
| tensor_parallel | 6 | 108.076307 | 41.235119 | 55.297819 | 2.240157 | 0.078209 |
| tensor_parallel | 7 | 132.846218 | 57.560863 | 63.699681 | 2.235407 | 0.075616 |

Expert-replicas total medians span60.936–63.964ms across ranks; TP case medians span94.663–141.726ms. Repetition-specific medians and all480measured samples remain in the two JSON reports. The repaired attribution adds about0.030–0.032ms per EP rank and0.075–0.078ms per TP rank. These observations qualify the independent launch oracle and identify previously uncovered work; they do not establish an ordinary F/B timer defect or the size of fake compute bias.

Predicted fake values, absolute errors and relative errors remain uncomputed because matched complete fake work/state is still not qualified. Native Nsight step medians786.292ms (expert_replicas) and1036.381ms (tensor_parallel) are profiled step elapsed quantities, distinct from active compute and from an unperturbed reference. The later original off reference did not complete all required cases; profiler perturbation and simulated-step acceptance remain pending. No5%compute/10%step PASS is claimed.

Durable output directory: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_compute_1113p`. Local full summary: old_qwen_native_compute_1113p.json; compact per-rank aggregation: old_qwen_native_compute_aggregate_1113p.json. Original reports and exports remain available under their original cloud paths.
