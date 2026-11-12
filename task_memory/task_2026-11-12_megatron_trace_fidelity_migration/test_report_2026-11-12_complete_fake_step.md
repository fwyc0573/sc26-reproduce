# Complete Fake Step and Autograd Provenance Validation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Archived full-step GPU validation, signed-zero audit correction, and autograd provenance observations. |

## Scope and Commands

This verifies corrected execution semantics; it does not establish compute or step timing accuracy. Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`. Native topology TP1/PP2/DP2, GBS8/MBS1, four microbatches, GPT32/hidden4096/FFN16384/seq256/FP16. Five business commands and their full vectors are in `old_dense_work_1112e.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-work-1112e-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-work-1112e.py
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-probe-scaling-loss.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-autograd-sequence-1112a-launch.py
```

GPU environment: Python3.9.18, Torch2.1.2/CUDA12.1; company image digest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Work job `exp-1112-203202-589310` used four H800/codesign. Autograd job `exp-1112-203336-451018` used one H800/codesign; combined maximum five GPUs. Both personal API terminal records confirm creator `i-fengyicheng`, current-host NFS source, Succeeded, container exit0, no restarts.

## Results

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Affected image regression suite | All pass | 62/62; 8.382s; no failures/errors/skips | PASS |
| Complete fake step | Four forward, four backward, one optimizer | Native and each of four fake ranks, both steps, match occurrence counts | PASS |
| Input identity | All five batch tensors match corresponding step/microbatch | All four ranks: indices0,1,2,3 match in each step | PASS |
| Loss normalization and scale | loss/4 or loss/8 before backward scaling | CPU production-function probe: four original cases FAIL (2x/4x gradients), four corrected cases PASS | PASS |
| Non-shared initial parameters | Full names/shapes/dtypes/values match | No byte mismatches outside shared embedding/head on any rank | PASS |
| Shared initial values | Numerical equality | Fake raw hash differs only by 126 negative zeros; canonicalized full hash equals native | PASS for numerical values |
| FP32 main/model after shared replay | Full equality | True, all four fake ranks | PASS |
| Full training state | Finite gradients and matching optimizer state | Native nonfinite skips; fake ranks2/3 match skip/scaler decisions; ranks0/1 synthetic gradients update with norms8.4e-7–9.0e-7 | FAIL |
| Autograd thread ownership | Explicit node provenance for cross-thread CUDA launches | Each measured diagnostic sample: five main-thread kernels, seven autograd-thread kernels; all seven enclosed by actual backward node NVTX ranges | PASS for probe only |
| Timing acceptance | Qualified compute oracle and formal5/10/3 | Neither exists yet | NOT RUN |

The cleanup removing obsolete `_get_scaling_pipeline_states` and requiring cache writer step/microbatch arguments happened after GPU verification. AST inspection confirms all callers supply all required arguments; this cleanup has no separate GPU runtime claim.

## Signed-Zero Correction

Original audit byte-hash results remain intact in `old_dense_work_1112e_result.json`, including `shared_weight_matches_after_replay=False`. That flag denotes raw storage identity and must not be interpreted as a numerical mismatch. `old_shared_weight_identity_1112e.json` records the actual retained tensor comparison: original hash `1ca19fb1cf5181dff2342d47829dd94ffd424af133c1651fed5ec61cf453eff1`, canonicalized/native hash `89453583e6cd2ea8129fa0cf39d8000dc8c0859c7cb33b66ac0d905637b6a109`, 126 negative zeros, `torch.equal(original, original+zero)=True`. Model weights were not changed. The audit now canonicalizes zeros only in its CPU fingerprint and retains `raw_sha256`. A CPU call of the actual audit function under Python3.12.13/Torch2.6.0 confirms +0/-0 equality, distinct raw hashes, and detection of a changed nonzero value.

## Autograd Evidence and Limits

Projection `autograd_sequence_1112a_projection.json` includes151 NVTX ranges and74 kernels across warmup, measured samples and outside work. Each of three measured samples has12 kernels and exact gradient2. Actual Torch2.1.2 node labels are `MeanBackward0, seq = 5, op_id = 14` and include `autograd::engine::evaluate_function`; they do not contain literal `stashed seq`. Sequence numbers alone are thread-local and are not an unambiguous operator identity. The model analyzer still needs explicit backward-node/CMD/phase linkage, memcpy/memset, and asynchronous communication coverage; its current kernel-only output is not a qualified compute oracle.

Cloud evidence: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_work_1112e/` and `.../autograd_sequence_1112a/`. Local signed-zero tensor: `/data/ycfeng/tmp/megatron-initial-shared-1112e.pt`. No predicted or actual matched compute durations are available; absolute and relative timing errors remain unavailable, not zero.
