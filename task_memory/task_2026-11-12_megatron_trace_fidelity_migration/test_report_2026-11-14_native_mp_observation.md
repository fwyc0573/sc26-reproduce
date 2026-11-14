# Native CMD and Nsight Observation Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Verified complete matched native CMD/Nsight capture, strict norms, terminal state and source release; CPU profile analysis remains pending. |

The existing native runner completed three repetitions with five warmup and ten measured steps on every rank of the Dense GPT6.7B TP1/PP2/DP2 case. All120measured rank-steps have four forward and four backward commands, one optimizer command and two FP32 shape[1] MP scalar allreduces. All180warmup/measured gradient norms are exactly equal to the original immutable native inputs. This is capture/work qualification, not formal compute or step acceptance.

Commands:

```text
/opt/conda/envs/megatron_env/bin/python tests/integration/megatron_fidelity/run_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_native_mp_cmd_nsight_1114bx --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_native_mp_cmd_nsight_1114bx.json --warmup-steps 5 --measured-steps 10 --repetitions 3 --modes on_nvtx
/data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/tmp/megatron-native-mp-nsight-terminal-1114cd.py
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-native-mp-nsight-integrity-1114ce.py
```

Environment: companyimage`hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, workerPython3.9.18, Nsight2024.4.2.133, H800/codesign,4GPU/32CPU/256GB on node0058; source`d8ecfea`. PersonalAPI/Python3.10.6 verifies creator`i-fengyicheng` and local NFS`100.96.128.195:/data/ycfeng:/data/ycfeng`. Owner78459 exit0, RJob`exp-1114-173900-052031` and replicaSucceeded, containerexit0/restart0. All345recorded hashes independently unchanged and released. Exact raw commands, workerGPU inventory and rank samples are in`dense_native_mp_cmd_nsight_1114bx.json`; terminal evidence is`ended_owner_verification_1114cd.json`.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Repetitions/rank-steps | 3×4×10 complete measured samples |120, all retained| PASS |
| MP scalar records |2 per optimizer, FP32 shape[1], ordered |240,4.02–22.65ms event spans| PASS |
| Norms versus immutable input publication |180 exact |180 exact| PASS |
| Source and terminal release |345 unchanged, successful owner/platform/container |345unchanged, exit0, Succeeded| PASS |

Distributed step medians are506.610631943/487.220502924/507.616882212ms. Native CMD-on/Nsight-off medians from the prior capture are304.808820598/305.994460359/304.980475456ms. The observation run is slower, but this comparison alone does not isolate Nsight from phase-label overhead, node or run variation. Do not use this combined observation as the unperturbed step reference. Its scalar event spans include collective execution and arrival waits. Optimizer elapsed minus recorded scalar spans has per-rank/repetition medians65.590–66.205ms; this remainder is distinct from GPU-active computation. No arbitrary correction is applied.

Cloud captures and logs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_native_mp_cmd_nsight_1114bx/`. Profile export/complete launch-stream attribution and comparison with strict fake captures remain pending. Fakeowner96221/oneH800 remains alive and its343source freeze remains in force. Formal/default/overlap/migration/B/A/skills are unfinished.

The complete CPU launch attribution now qualifies all120measured samples. Per-rank/repetition optimizer GPU-active medians88.072804–88.907631ms differ substantially from the reported optimizer-minus-scalar remainder65.590–66.205ms in this observation. Source inspection explains a possible mismatch: `CMD.get_trace_decorator()` uses wall-clock time plus `cuda.synchronize()` for native global-mode subops, while the parent CMD uses CUDA events. The scalar subop span can include GPU work queued before the scalar call. It is not safe to treat subtraction of those spans as a pure-compute measure. The next CPU analysis checks all240scalars against their same-command communication phases, global-sync API and prequeued GPU activity; this remains a hypothesis until those boundaries are verified.

A separately completed fake command(repetition0/rank0) has all15norms exact and10measured samples. Compared with native CMD-on/Nsight-off, F/B/optimizer median elapsed is63.130/62.380/86.965ms versus61.575/60.390/87.030ms: absolute errors1.555/1.990/0.065ms and relative errors2.525376%/3.295248%/0.074687%. Complete per-sample F+B+optimizer median212.540ms versus209.130ms,3.410ms/1.630565% error. Every measured sample is retained in`dense_completed_rank_cmd_1114ci.json`. These are partial raw coarse observations, not full-window or GPU-active acceptance. The fake MP scalar metadata is present with0ms durations, as required by scaling metadata-only recording. Its fake wall median71754.300008ms contains strict replay I/O and must not become the simulated real step reference. The existing full comparator completeness requirements are unchanged.
