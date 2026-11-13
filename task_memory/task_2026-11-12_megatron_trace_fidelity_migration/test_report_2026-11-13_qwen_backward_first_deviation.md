# Actual Qwen first backward deviation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Retained the first complete MoE backward boundary and the unchanged strict refusal. |

Command: bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-backward-observation-launch-1113o.py. The complete torchrun argv and CUDA_DEVICE_MAX_CONNECTIONS=1 are in qwen_backward_observation_submission_1113o.json. Job exp-1113-205030-751199,1H800/8CPU/32GB/codesign, creator i-fengyicheng, exact company-image identity and current local NFS mount verified. Node0346,Failed/container exit1/restart0, owner24679 exit1. All7 source/input hashes unchanged before freeze release. Worker Python3.9.18/Torch2.1.2. This script did not retain a fresh nvidia-smi print; hardware claim is limited to the admitted H800 allocation/node rather than a new device-query artifact.

Prediction: exact routing-score/expert/received gradients with a differing MoE input gradient implicate local backward accumulation; earlier differing gradients would implicate another source.

Actual rank0/layer5/microbatch0: all seven retained forward tensor boundaries exact. Output gradient, expert-output gradient, dispatched-input gradient and routing-score gradient are exact. The only differing tensor is input_gradient:845 elements, maximum absolute difference1.4901161193847656e-08, relative L2 error0.0002202006731357202. No native gradient is missing. Observation qualification PASS; this does not qualify the complete replay or timings.

The unchanged strict replay accepted26 exchanges, then refused layer4/microbatch0/backward_combine: splits exact,34993 differing elements, maximum absolute difference3.814697265625e-06. Business/platformFailed is expected for that preserved check; it is not converted to Succeeded. The first local difference now has full tensor evidence and aligns with the independent same-operand BF16 permutation variability. Subsequent amplification to layer4 is still an inference requiring a matched deterministic or local backward decomposition experiment. Equality and production backward algorithms remain unchanged.

Original startup-error preservation PASS: this run reached the model and retained the actual strict refusal; no missing-boundary exception masks it. Six RCA queries succeeded. Both exact all-operation audit queries timed out at45seconds, retained as unavailable coverage; no retry or unsupported stop-actor claim. The worker's business refusal precedes local owner cleanup.

Cloud evidence remains at /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_backward_observation_1113o/expert_replicas_rank0/observed_moe_gradients.pt and sibling JSON. Local selected evidence: qwen_backward_observation_1113o.json and qwen_backward_observation_rca_1113o.json. This is numerical RCA, not a compute-error or step-time pass.
