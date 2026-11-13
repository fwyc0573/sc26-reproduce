# Local Qwen Backward Branch Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the hypotheses, actual CPU preflight and prepared one-H800 local branch probe. |

The first complete backward observation has exact native/fake forward values and exact output/expert/dispatched/routing-score gradients, but layer5 input_gradient differs845elements by at most1.49e-08. The next layer4 strict send still refuses34993elements/max3.81e-06. The earlier same-operand permutation probe found default-mode variation and deterministic-mode repeat equality. This experiment tests the first local backward source; it does not rerun the full strict model or alter any equality.

Rank0/layer5/microbatch0 hypotheses, in priority order:

1. Default expert token-gradient accumulation varies; deterministic expert results stabilize.
2. Router or auxiliary-loss backward leaves a discrepancy after expert accumulation stabilizes.
3. Stable branch gradients leave a combined-gradient discrepancy from BF16 gradient addition.

The probe initializes the actual fake model using the previously executed native-matched command, verifies the selected router initial weight hash against the native audit, then ends after selected local backward work. It evaluates the shared-input graph and two separate branches with production permute and router methods, native dispatched/routing-score gradients, and the native loss scale divided by the actual microbatch count. Every default/deterministic sample and the first results versus retained native/fake input gradients are reported. A negative hypothesis result remains an observation, not a reason to modify tolerances.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-backward-branches-preflight-1113r.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-backward-branches-launch-1113r.py --dry-run
```

CPU Python3.10.6/Torch2.1.0+cu121: actual production permute is loaded through AST;3x1x4FP32 inputs,3x2expert indices,6x4dispatch gradients and3x2score gradients. Expected gradients are independently accumulated in token order. Default3repeats PASS; deterministic3repeats PASS; all branch sums equal common-input backward. Fault injection preserves the original computation exception and restores deterministic state: PASS. This validates the decomposition entrypoint; actual native BF16/router operands remain to be tested on H800.

The locally installed Torch2.1.0 API documentation requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 for deterministic CUDA BLAS operations. Both GPU modes use the same explicit :4096:8 setting, and the forward score comparison checks equality against native values. The old native run did not record this workspace setting, so an algorithm difference versus that native run remains a verification limit even when the new local modes repeat exactly.

Actual GPU command, source/input hashes, image, local NFS and terminal verification will be retained in qwen_backward_branches_submission_1113r.json. GPU result is pending; no complete-model state or compute/step acceptance is claimed.
