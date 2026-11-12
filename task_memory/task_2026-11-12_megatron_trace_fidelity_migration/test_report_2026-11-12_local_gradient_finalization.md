# Local Gradient Finalization Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded original fixture failure, corrected GPU suite and rank0 local finalization; remaining ranks continue in the same job. |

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

RJob exp-1112-214723-250070 is Running with live launcher. Creator i-fengyicheng and local NFS100.96.128.195:<worktree>:<worktree> verified. Rank0 completed2 steps,4F/4B each, factor0.5 and actual DP metadata issuance. Both post-DP hashes exactly match independent local scaling; all194 pre-DP parameter gradients remain native-exact in both steps. Local numerical/hash error0; timing relative error is not defined by a hash check.

Rank0 optimizer norms279.7679423423992/281.9124420808702 are finite. Every native/fake optimizer-input gradient remains different. Local scaling PASS; full native/fake state and formal timing NOT QUALIFIED. Ranks1–3 and terminal state remain pending in this same job.

Evidence: old_dense_finalization_1112b_partial_result.json; raw native rank0 reference remains in the existing cloud native_audit/rank0.json. Durable outputs: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_finalization_1112b/.

## Original failure and RCA

RJob exp-1112-214505-428749 failed before training.73/76 checks passed;3 agent-written mock assertions indexed ParamAndGradBuffer incorrectly. Group is positional[4], factor[7]; fixing fixtures only yields76/76 PASS in1112b. Container exit1 at2026-11-12T13:45:54Z precedes critical-task cleanup13:45:57Z, restart0.

Collector: /data/ycfeng/tmp/megatron-collect-finalization1112a-rca.py; personal Python3.10.6/brainpp2.8.6; exact replica exp-1112-214505-428749-cfcd2084;13:45–13:47Z incident window. Six query groups succeeded; both all-operation audits timed out12s; no existing DeepScan. Initiating stop actor/reason/request time remain UNKNOWN. No preemption/OOM conclusion is inferred. Selected: old_dense_finalization_1112a_failure_rca.json. Raw: /data/ycfeng/tmp/megatron-finalization1112a-rca/ and /data/ycfeng/tmp/megatron-finalization-1112a-regressions.log.

## Limits

Remote DP/shared values, full model norm and formal5/10/3 are unfinished. Overlap-off simulator still treats parent DP duration as communication and drops local scaling compute. That integration issue remains open; no timing coefficient or expanded simulator interface was added.
