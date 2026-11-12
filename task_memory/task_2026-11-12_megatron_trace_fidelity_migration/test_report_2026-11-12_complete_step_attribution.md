# Complete Fake Step Attribution and Compute Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Collected all four ranks from the existing complete-control job; recorded measured coverage and original CMD versus GPU active differences. |
| 2026-11-13 | Clarified elapsed-versus-active diagnostics and relabelled cross-metric differences without changing raw observations. |

## Change and verification expectation

Explicit compute scopes now cover native/fake get-batch and loss. Post-CMD gradient zeroing retains its optimizer command identity in a standalone compute scope. Activation/gradient replay load, save and device copies use an observation-only replay IO scope. The analyzer attributes standalone phases through their complete CMD identity and reports replay IO separately. No CUDA timing events or synchronization were added to these observation scopes.

Expected: each measured fake step executes4F/4B/1finish, finite successful optimizer update, complete launch provenance, no unknown/orphan activities, replay separately accounted, identical source and numerical results across off/on/NVTX. Warmup is intentionally outside CMD attribution and is not a measured timing sample.

## Commands and environment

- Worktree: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade; source HEADdd9e706 plus the verified scope changes recorded in the per-mode source SHA256 maps.
- Launcher: /data/ycfeng/tmp/megatron-dense-complete-controls-1112c-launch.py; exact16 training/export commands: old_dense_complete_controls_1112c.json.
- Job: exp-1112-221217-950958; personal local Python RJobBackend;1 H800/codesign,8 CPUs/96GiB. Platform/replica Succeeded, exit0, restart0; creator i-fengyicheng and current worktree NFS100.96.128.195 verified in old_dense_complete_controls_1112c_status.json. No concurrent task GPU job shared the measurement GPU.
- Image: hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Worker Python3.9.18/Torch2.1.2+cu121; prescribed /opt/conda/envs/megatron_env/bin/python.
- Native replay reused from /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_replay_1112a/native_pipeline_replay; no native rerun.
- CPU check Python3.12.13/Torch2.11.0 in /data/ycfeng/envs/miles-agent-opd-cpu;40 passed2.17s, including three simulator tests unrelated to the observation change. Before this job, observation/finalization/oracle subset37 passed2.19s.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
```

Read-only analysis uses the current analyzer's AST with the existing breakdown functions, through /data/ycfeng/tmp/megatron-complete-controls-1112c-analysis.py, timeout60s and remote systemd MemoryMax30G. No full traces were copied locally. Selected report: old_dense_complete_controls_1112c_result.json. Durable traces/logs/business reports: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_complete_controls_1112c/.

## Observations

All12 controls completed two steps with4F/4B/1finish and finite successful optimizer results. For each rank, all three modes use identical capture-source SHA256 maps and return identical two-step optimizer norms. Off and NVTX-only create no CMD timing records; on records14 CMDs on first-stage ranks and18 on last-stage ranks.

All four measured Nsight steps: unknown activities0, orphan correlations0, complete source-backed compute attribution PASS. The analyzer's all-sample qualified flag is false because unmeasured warmup intentionally has no CMD scopes. Measured coverage is PASS; formal timing is NOT QUALIFIED.

CMD totals versus the same fake workload's independent NVTX-only GPU active union:

Clarification (2026-11-13): CMD event elapsed and GPU active interval union are different time quantities, obtained here from separate trace-on and NVTX-only controls. The table records their signed and relative numerical differences, including possible observation perturbation. These are not matched fake-versus-native errors and do not alone prove the CMD timer is incorrect. The phase table has the same limitation; optimizer active coverage additionally includes separately observed zeroing outside its original CMD. Raw values are unchanged.

| Rank | CMD compute ms | GPU active ms | Signed difference ms | Relative difference | Zeroing outside CMD ms | Replay IO ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 213.78000 | 167.903407 | 45.876593 | 27.323% | 4.044454 | 0.590622 |
| 1 | 217.29000 | 167.904148 | 49.385852 | 29.413% | 4.044934 | 0.626652 |
| 2 | 212.84000 | 168.205411 | 44.634589 | 26.536% | 4.035848 | 0.682750 |
| 3 | 213.55000 | 168.293663 | 45.256337 | 26.891% | 4.035431 | 0.666907 |

Phase diagnosis (optimizer GPU active includes the separately observed zeroing; its recorded CMD does not):

| Rank | Phase | CMD ms | GPU active ms | Signed difference ms | Relative difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | get_batch | 0.98000 | 0.031005 | 0.948995 | 3060.781% |
| 0 | forward_step | 61.25000 | 20.668119 | 40.581881 | 196.350% |
| 0 | backward_step | 60.72000 | 53.795077 | 6.924923 | 12.873% |
| 0 | dp_allreduce | 4.75000 | 4.688642 | 0.061358 | 1.309% |
| 0 | optimizer_step | 86.08000 | 88.720564 | -2.640564 | -2.976% |
| 1 | get_batch | 1.08000 | 0.031424 | 1.048576 | 3336.864% |
| 1 | forward_step | 62.44000 | 20.716836 | 41.723164 | 201.397% |
| 1 | backward_step | 62.74000 | 53.781945 | 8.958055 | 16.656% |
| 1 | dp_allreduce | 4.70000 | 4.675427 | 0.024573 | 0.526% |
| 1 | optimizer_step | 86.33000 | 88.698516 | -2.368516 | -2.670% |
| 2 | get_batch | 0.99000 | 0.030527 | 0.959473 | 3143.031% |
| 2 | forward_step | 61.26000 | 22.285448 | 38.974552 | 174.888% |
| 2 | loss_func | 1.21000 | 0.066848 | 1.143152 | 1710.077% |
| 2 | backward_step | 58.74000 | 53.058746 | 5.681254 | 10.707% |
| 2 | dp_allreduce | 4.70000 | 4.666882 | 0.033118 | 0.710% |
| 2 | optimizer_step | 85.94000 | 88.096960 | -2.156960 | -2.448% |
| 3 | get_batch | 0.95000 | 0.030620 | 0.919380 | 3002.547% |
| 3 | forward_step | 61.97000 | 22.279103 | 39.690897 | 178.153% |
| 3 | loss_func | 1.24000 | 0.065662 | 1.174338 | 1788.459% |
| 3 | backward_step | 58.60000 | 53.066328 | 5.533672 | 10.428% |
| 3 | dp_allreduce | 4.69000 | 4.667554 | 0.022446 | 0.481% |
| 3 | optimizer_step | 86.10000 | 88.184396 | -2.084396 | -2.364% |

Measured wall ms off/on/NVTX respectively: rank0 311.192/324.721/444.989; rank1 302.636/326.248/482.948; rank2 332.009/367.874/522.659; rank3 431.916/317.201/509.172. Rank3 reverses the on/off direction. One warmup/one measured step cannot establish stable instrumentation overhead; NVTX emit/profiler wall is not an unperturbed step reference.

## RCA and next checks

Observed: zeroing4.035–4.045ms executes after CMD closure; its original duration therefore omits that work. Normal fake finalization4.69–4.75ms emits finalize_base_duration_ms=None and is treated as communication, so simulator local-compute preservation needs that existing metadata filled. Forward CMD61–62ms exceeds independently attributed GPU active20.7–22.3ms; CUDA event elapsed includes gaps while the GPU waits for later launches. Same-mode profiled event/gap evidence is required to quantify that mechanism and exclude profiler/runtime variation before selecting a measurement correction.

No coefficient, tolerance change, silent unknown omission, or timing pass is introduced. Full remote DP/shared reduction state still differs from native; independent fake instrumentation diagnosis can proceed, but matched-native timing acceptance cannot. Formal5warmup/10measured/3repetitions, overlap, Qwen and fixed-target migration remain unfinished.
