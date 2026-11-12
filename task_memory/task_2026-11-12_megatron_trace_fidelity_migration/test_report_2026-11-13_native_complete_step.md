# Native Dense Complete-Step Reference

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified all six native5/10/3 off/Nsight runs, rank-step work and observed profiler perturbation. |

## Environment and exact entry

Personal local Python RJobBackend, creator i-fengyicheng, codesign,4H800/32CPU/256GiB, source16be34d in the requested worktree, pinned image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Worker Python `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18/Torch2.1.2+cu121, Nsight2024.4.2.133. Exact worker entry:

```bash
/opt/conda/envs/megatron_env/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/tests/integration/megatron_fidelity/run_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_controls_1112a --local-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_controls_1112a.json
```

Six exact subprocess argument arrays, all rank samples/resolved arguments and source hashes are retained in `old_dense_native_controls_1112a.json`. Dense32layers/hidden4096/FFN16384/seq256/FP16/GBS8/MBS1, TP1/PP2/DP2, loss scale128, overlap off. Native step boundaries include initial gradient reset through scheduler/post-optimizer work; only start/end synchronize. No tensor hashes/copies inside measurement.

## Expected and observed results

Expected six successful subprocesses, each four ranks with5warmup+10measured complete steps, each step4F/4B and one finite successful optimizer; distributed max before per-run and across-run medians. Actual all6subprocesses exit0,360/360 rank-steps complete and successful, including240measured rank-steps: **work qualification PASS**. All samples retained; no trimming.

| Repetition | Off median(ms) | Off min/max(ms) | Nsight+NVTX median(ms) | Nsight min/max(ms) |
| --- | ---: | --- | ---: | --- |
| 0 | 296.687994 | 288.372386 /297.273293 | 420.087663 | 408.003755 /642.613713 |
| 1 | 297.657618 | 290.606320 /300.793301 | 459.756069 | 408.390645 /634.509087 |
| 2 | 297.822138 | 293.042932 /303.447384 | 420.431020 | 411.444701 /632.668849 |

Native unperturbed distributed-step reference (median of the three run medians): **297.657618ms**. Corresponding observed Nsight+NVTX median420.431020ms, signed/absolute difference+122.773401/122.773401ms, relative difference41.246517%. This is profiler observation perturbation, not simulator prediction error. Native/fake compute and simulator step predictions are not yet available for the formal pair.

Job `exp-1113-001906-468817` launcher26624 reported Succeeded and exited0 at00:23:21HKT; personal API previously verified exact creator/NFS/worker0566. Final platform/replica/container inspection follows before the analysis submission and is recorded in the status JSON. Nsight reports/logs/samples remain under the personal cloud directory above. Selected result: `old_dense_native_controls_1112a_result.json`.

## Verification limits

The off step reference is established for this Dense case. Nsight step timing has large perturbation and outliers; it cannot replace the off denominator or prove≤5% compute fidelity. Kernel compute attribution, memory operations, unknown activities, actual communications and observer uncertainty require the next launch-correlation analysis. Qwen, overlap, migrated source and A-stage accuracy remain pending.
