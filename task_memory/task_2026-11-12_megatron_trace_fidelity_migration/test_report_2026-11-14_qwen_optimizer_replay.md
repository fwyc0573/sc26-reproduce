# TP2 Qwen Optimizer Replay Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Verified singleton gradient replay, fixed MP4 scalar arithmetic and CPU qualification refusal cases. |

## Scope and evidence

The approved `tensor_parallel` case uses TP2/PP2/DP2/EP2 and BF16. Inspected `Bucket.start_grad_sync` scales each local buffer before native all-reduce, including the singleton expert-replica group. `clip_grad_norm_fp32` uses FP32 scalar SUM on the four-member model-parallel group. Existing replay supported only two-member reductions and four-member flat buffers with the previously qualified TP1 SIMPLE ring schedule.

The capture format and native execution are unchanged. `DenseReductionReplay` now consumes the singleton SUM as an identity and supports an independently qualified fixed MP4 scalar addition tree. The existing fifteen-tree evaluator is shared with the inspector. `qualify_qwen_optimizer_inputs.py` selects the first matching tree from native step zero and requires that same tree at every subsequent step; a later matching alternative cannot replace it. It qualifies all singleton/DP2 inputs as well. Unsupported arithmetic, incomplete coverage or mismatched results cannot pass.

This is a CPU prerequisite. Actual TP2 native operands, NCCL arithmetic, GPU backward, optimizer/model state and formal timing remain unverified. An arithmetic match does not establish the physical NCCL protocol.

## Local validation

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_dense_reduction_replay.py
```

Expected: every actual local operand must match before replay; singleton buffers stay unchanged; all four ranks reconstruct a non-associative scalar sum with the same selected tree; changed local values, missing readiness, changed directory/step and an incorrect tree fail; a later-step candidate mismatch fails qualification. Existing DP2 and four-member ring buffer behavior must pass.

Observed: **33 PASS, 1 warning, 1.77 s**. The warning is the existing Torch TypedStorage deprecation. Synthetic scalar inputs `[1e20, -1e20, 3, 4]` reconstruct `7` with the qualified tree for each rank; a different addition order is refused. Absolute output error is zero, relative error zero for this nonzero synthetic reference. These are arithmetic checks, not simulator timing comparisons.

Python3.9 grammar, `git diff --check`, the native waiter's five CPU-qualified file hashes and its owner script are checked before commit. No GPU was submitted for this step; Dense65086/native76600/analysis87199 remain retained.
