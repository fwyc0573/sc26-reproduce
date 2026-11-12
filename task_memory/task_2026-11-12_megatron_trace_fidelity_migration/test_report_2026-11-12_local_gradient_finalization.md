# Local Gradient Finalization Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded original fixture failure and corrected GPU suite; collected all four ranks and terminal state. |

## Change and expected behavior

Original fake emitted a zero-duration DP command without calling finish_grad_sync; DDP scaling used physical world size1. Corrected fake executes the existing finalization once per complete step. Dense/expert buffers use native dense-DP scaling semantics with logical fake_dp, preserving physical groups and buffer layouts. Local scaling has explicit compute provenance. Overlap finalization metadata uses actual CMD duration, replacing inferred host-time differences.

Expected DP2: factor0.5,4F/4B, one actual finalization, native-exact pre-DP gradients and post-DP hashes equal local0.5 reference. Remote DP/shared sums and optimizer-state equality are separate requirements.

## Commands and environment

- Worktree: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade; branch trace-fidelity-megatron-upgrade.
- Launcher: /data/ycfeng/tmp/megatron-dense-finalization-1112b-launch.py. Personal local Python RJobBackend,1 H800/codesign,8 CPUs/96GiB.
- Image: hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4.
- GPU interpreter: /opt/conda/envs/megatron_env/bin/python, Python3.9.18/Torch2.1.2+cu121. Exact workload and regression argument vectors: old_dense_finalization_1112b.json.
- Native replay: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_replay_1112a/native_pipeline_replay. No native rerun.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
```

CPU result:33 passed in2.08s, including finalization, backward controls and launch oracle. GPU regression result:76/76 PASS6.52s.

## Actual results

RJob exp-1112-214723-250070 completed Succeeded; replica Succeeded, exit0, restart0. Creator i-fengyicheng and local NFS100.96.128.195:<worktree>:<worktree> verified. All four ranks completed2 steps,4F/4B each, factor0.5 and actual DP metadata issuance. All8 post-DP hash comparisons exactly match independent local scaling. All194/194/195/195 pre-DP parameter gradients by rank remain native-exact in both steps; pipeline and batch values are exact. Local numerical/hash error0; timing relative error is not defined by a hash check.

| Rank | Step0 norm | Step1 norm | Local scaling | Native pre-DP mismatches | Native optimizer-input mismatches |
| --- | ---: | ---: | --- | ---: | ---: |
| 0 | 279.7679423423992 | 281.9124420808702 | PASS2/2 | 0/194 | 194/194 |
| 1 | 263.5334715458361 | 268.4602071304051 | PASS2/2 | 0/194 | 194/194 |
| 2 | 126.84139410229021 | 127.69616878919078 | PASS2/2 | 0/195 | 195/195 |
| 3 | 121.2417845154879 | 122.12637137791944 | PASS2/2 | 0/195 | 195/195 |

Every native/fake optimizer-input gradient remains different in both steps. Local scaling PASS; full native/fake state and formal timing NOT QUALIFIED. The saved native reference predates e22bb82; its global norm scalar is not a qualified full-model norm oracle.

Evidence: old_dense_finalization_1112b_result.json and old_dense_finalization_1112b_status.json. Raw native references remain in old_dense_replay_1112a/native_audit/rank{0,1,2,3}.json. Durable outputs: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_finalization_1112b/. Read-only comparison: /data/ycfeng/tmp/megatron-finalization-1112b-analysis.py, timeout60s/MemoryMax30G; no native pipeline rerun.

## Original failure and RCA

RJob exp-1112-214505-428749 failed before training.73/76 checks passed;3 agent-written mock assertions indexed ParamAndGradBuffer incorrectly. Group is positional[4], factor[7]; fixing fixtures only yields76/76 PASS in1112b. Container exit1 at2026-11-12T13:45:54Z precedes critical-task cleanup13:45:57Z, restart0.

Collector: /data/ycfeng/tmp/megatron-collect-finalization1112a-rca.py; personal Python3.10.6/brainpp2.8.6; exact replica exp-1112-214505-428749-cfcd2084;13:45–13:47Z incident window. Six query groups succeeded; both all-operation audits timed out12s; no existing DeepScan. Initiating stop actor/reason/request time remain UNKNOWN. No preemption/OOM conclusion is inferred. Selected: old_dense_finalization_1112a_failure_rca.json. Raw: /data/ycfeng/tmp/megatron-finalization1112a-rca/ and /data/ycfeng/tmp/megatron-finalization-1112a-regressions.log.

## Limits

Remote DP/shared values, full model norm and formal5/10/3 are unfinished. Overlap-off simulator still treats parent DP duration as communication and drops local scaling compute. That integration issue remains open; no timing coefficient or expanded simulator interface was added.
