# Qwen TP2 rank7 NaN diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Captured the first NaN autograd node and prepared targeted loss/projection observations. |

## Exact scenario and observed failure

The corrected fixed-routing fit passed TP2 rank0, then TP2 rank7 failed its first native gradient-finalization check. The diagnosis retains TP2/PP2/DP2/EP2, BF16, 12 layers, hidden1024, 32 experts/top-k4, 8 microbatches, one warmup/one measured step, trace off and the native NaN guard. A diagnostic success is not a functional fit or timing pass.

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-rank7-anomaly-launch-1113.py`. Worker command and hashes: `old_qwen_tp2_rank7_anomaly_submission_1113a.json`. Model command and outcome: `old_qwen_tp2_rank7_anomaly_1113a.json`.

Job `exp-1113-125911-178693` ran as i-fengyicheng on H800/codesign node0240, with the exact pinned b707 image and local NFS source verified. Platform and replica Succeeded, container exit0/restart0; workload subprocess exited1, as required by this expected-failure diagnostic. Worker Python3.9.18. GPU UUID is retained in the result.

Expected: a nonzero model exit and named backward function returning NaN. Actual: `_LinearBackward` returned NaN in its0th output. Diagnostic PASS; Qwen functional fit FAIL. Forward traceback follows `Attention.forward -> self.linear_proj(core_attn_out) -> TELinear.forward -> transformer_engine/pytorch/module/linear.py:932`. This identifies the attention projection input gradient, but does not yet establish whether its input/weight/incoming gradient or the TE implementation first became nonfinite.

Raw log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_rank7_anomaly_1113a/anomaly.log`; selected local inspection: `/data/ycfeng/tmp/megatron-qwen-rank7-anomaly-1113.log`.

## Next hypotheses, recorded before execution

1. Fake TP nonzero-rank batch generation leaves `loss_mask` uninitialized through torch.empty. Prediction: observed mask and resulting loss/gradient are invalid; the deterministic CPU seam will return poisoned allocator values instead of the provided dataset mask.
2. Projection activation or incoming gradient is already nonfinite independently of that mask. Prediction: projection forward operands or output gradient observations expose the first nonfinite value before `_LinearBackward`.
3. TE backward creates NaN despite finite activation, weight and incoming gradient. Prediction: all observed operands are finite while the same node fails.

A second diagnostic uses loss/projection boundary summaries only, keeps the model command/native guard unchanged, and writes separate1113b output/cache. It must not be interpreted as timing evidence. No epsilon, tolerance, clipping or guard change is proposed.
