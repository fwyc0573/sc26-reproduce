# Native forward and gradient-finalization attribution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Preserved all six original outputs and verified the corrected launch-scope analyzer. |

Original CPU job exp-1113-193717-443959 Succeeded/container exit0/restart0, owner68990 exit0, personal creator/company image/current local NFS verified by its retained receipt. All4 source/input hashes unchanged before release. Six profiles contain720 complete rank-steps,480 measured rank-steps, no orphan correlation. All measured results remain unqualified. Each expert-replicas repetition has1920 unknown measured activities; each TP repetition has4520. The original unqualified outputs remain unchanged in the cloud and old_qwen_native_compute_1113f.json.

The analyzer now owns scalar GPU launches inside an actual mixed_forward_step call only when that call encloses one unique forward CMD UID. Native finalize_model_grads_func owns previously unlabeled local finalization work under its real call identity; c10d::allreduce_ and nccl:all_reduce launch scopes distinguish its communication. Existing explicit CMD phases take priority. Native finalization has cmd_uid=None; no neighboring DP UID is borrowed. Kernel names are not used to decide compute versus communication. The unchanged phase registry classifies tp_allreduce and finalize_model_grads as backward.

A4596-byte exact SQLite projection retains3 TP activities and11 enclosing NVTX ranges. Expected/actual projected compute active0.004896ms and communication active1.023678ms; absolute/relative errors0/0; PASS. Actual fixture scopes and runtime correlations support these values. Renaming kernel strings leaves classification unchanged; removing the native finalization scope disqualifies all3 activities; an explicit DP command retains its own UID. Forward and ambiguous-UID regressions remain included.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-native-attribution-candidate-test-1113o.py
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/performance/test_dense_compute_comparison.py tests/unit_tests/performance/test_dense_step_comparison.py
```

Original source12PASS/4FAIL; candidate16/16PASS. Applied production analyzer plus existing compute/step comparison regressions38/38PASS in0.23s, Python3.10.6/pytest8.3.5. These tests verify attribution only. Six full SQLite reanalyses remain required; complete native timing qualification and matched fake/state/simulator accuracy are pending.
