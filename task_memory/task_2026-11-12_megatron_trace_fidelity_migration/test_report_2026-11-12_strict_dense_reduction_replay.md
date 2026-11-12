# Strict Dense Reduction Replay Prerequisites

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Verified exact local-plus-remote reduction replay, native capture boundary selection, full-state comparison rejection and five-command dry-run. |

## Problem and implementation

Previously verified local pre-DP gradients and scaling are insufficient for native optimizer/model state equality. Native post-reduction tensors alone cannot reconstruct true remote inputs independently. This experiment captures actual scaled DP operands, shared-embedding operands after DP, and model-parallel scalar MAX/SUM inputs and reduced-output identities. It filters by actual process-group identity, excluding loss-reporting scalar reductions. Real arithmetic remains unchanged.

Fake replay first compares the entire actual local input tensor with its corresponding native operand. If it differs, replay refuses before modifying that tensor. With equal local work it adds the actual remote input for SUM, or applies MAX, and checks the result against the native output fingerprint. It never copies a saved reduced tensor or scales an input to force equality. DP, shared-embedding and optimizer scalar replay execute at the existing actual call sites; transfer/reduction work is explicitly marked with the existing scaling_replay_io scope.

The experiment is restricted to the approved Dense TP1/PP2/DP2 topology with overlap off and two-member groups. It does not qualify Qwen, larger groups, overlap, capture perturbation, or timing. Full-state comparison requires complete rank/step work, batches, pipeline tensors, pre-DP/post-DP/pre-optimizer gradients, optimizer scalar behavior, FP32 main weights and Adam state, model weights, scheduler state, and every strict reduction. Successful exits or matching final gradients alone cannot qualify it.

## CPU verification

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_dense_state_comparison.py tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/performance/test_active_compute_trace.py tests/unit_tests/profiler/test_cmd_trace_controls.py
python3 tests/integration/megatron_fidelity/run_old_dense_reduction_replay.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_reduction_inputs_1112a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_reduction_inputs_1112a.json --dry-run
```

Python3.12.13/Torch2.11.0+cu130/pytest8.3.5:50/50 PASS in2.37s. Checks cover SUM/MAX with both ranks, rejection of wrong local work before mutation, wrong collective/order, unconsumed collectives, evidence overwrite, wrong remote operand, actual native hook selection of DP/DP-with-CP/shared gradients and model scalars, exclusion of loss scalars, and full-state mismatch/incomplete-replay rejection. Python3.10.6 AST/dry-run:PASS for one four-process native command plus four sequential fake rank commands, two steps, loss scale128, trace off, exact pipeline replay and optimizer-state fingerprints. Official Torch2.1.2 distributed source confirms get_process_group_ranks exists; selected source excerpt:/data/ycfeng/tmp/megatron-torch212-process-group-ranks.txt.

## GPU expectations and limits

Use four H800/codesign GPUs with the qualified company image and its /opt/conda/envs/megatron_env/bin/python3.9.18/Torch2.1.2+cu121. Capture native first, then replay fake ranks0/1/2/3 in order on one GPU so existing shared-weight cache dependencies are met. This allocation is required by native PP2/DP2. The other original native state job remains separate; combined task commitment is at most8GPUs.

Expected each native/fake step:4F/4B, one optimizer, finite successful update. Expected captured reduction sequence:DP SUM, shared-embedding SUM, optimizer nonfinite MAX, model norm SUM; all logical groups have two members. Every local operand and reduced output must match, and complete optimizer/model/scheduler state must be exact on every rank and both steps. Large operand files remain in the personal cloud directory; only selected metrics/paths stay locally. Tensor copies and replay reductions perturb execution, so no elapsed-time acceptance is claimed. GPU submission:exp-1112-230128-180401 at23:01:28HKT, source91555b9,4H800/codesign, launcher25334. Personal creator/charged group/local NFS verified; native initialization observed in cloud log. Original capture exp-1112-224742-549175 remains separate; total task commitment8GPUs. Full GPU state verification remains pending. Exact start record:old_dense_reduction_inputs_1112a_start.json.
