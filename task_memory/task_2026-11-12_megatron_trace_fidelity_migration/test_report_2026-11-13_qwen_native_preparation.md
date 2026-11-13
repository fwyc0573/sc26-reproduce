# Qwen native timing control preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Reproduced actual chained-optimizer state failure; preserved each child state and prepared BF16 audit hooks. |
| 2026-11-13 | Reproduced BF16 tensor-identity failure and verified generic storage-byte hashing with legacy signed-zero behavior. |
| 2026-11-13 | Prepared the two approved eight-GPU native cases with existing capture/summary mechanisms and verified CPU commands. |

## Purpose and boundaries

Prepare native unperturbed step references and separate Nsight observation for both approved Qwen B topologies. Reuse `capture_old_dense_native_controls.py`, which calls the common pretrain_llama entry and counts actual native schedule/optimizer work. This preparation does not qualify native routing or matched tensor identity, GPU coverage, fake compute, overlap or simulator accuracy.

The existing `summarize_ranks` now accepts explicit world_size/microbatches, retaining4/4defaults for every current Dense caller. The Qwen runner supplies each case's retained8/8fields. Full rank coverage and each step's successful work remain mandatory; step maxima are formed across ranks before medians. The next supported case can use its recorded topology fields without another caller-specific counting branch.

## Exact command verification

Environment: `/usr/bin/python3`, Python3.10.6, isolated worktree. Command:

```bash
/usr/bin/python3 tests/integration/megatron_fidelity/run_old_qwen_native_controls.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_scoped_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_native_scoped_1113a.json --cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --repetitions 3 --dry-run
```

Actual **PASS**:12commands, two cases ×3repetitions ×off/NVTX. Every command launches8physical ranks, retains the accepted topology/model fields and8microbatches, disables CMD timing, uses no per-operation observer synchronization, and sets train-iters/lr-decay-iters15. This matches the shell's train-iters-dependent learning-rate schedule for a15-step fake capture; keeping the stored two-step decay setting would create a different optimizer workload. Exact output is `/data/ycfeng/tmp/megatron-qwen-native-controls-dry-run-1113.json`.

Actual **PASS**: all six retained Dense native summaries recomputed from primary `old_dense_native_scoped_1113b.json` remain exactly equal to their saved results. An eight-rank/eight-microbatch fixture qualifies; removing a rank or changing one forward count from8to7 raises the expected incomplete-work ValueError. These are CPU work-qualification fixtures, not Qwen measurements. Python3.9 AST and `git diff --check` pass.

## Prerequisites and next use

The corrected TP2 fake fit is submitted on oneH800; the original Dense matrix occupies oneH800. Do not submit these native controls while either GPU allocation remains live: an eight-GPU native job would exceed the accepted total8H800ceiling. No native Qwen GPU job was submitted by this preparation.

Before accepting matched Qwen measurements, capture and compare actual per-step/per-microbatch weights, pipeline operands, routing logits/indices/scores, dispatch counts and optimizer outcomes. The Dense identity-audit wrapper assumes an FP16 single optimizer; direct reuse for BF16 MoE needs inspection of BF16 tensor fingerprints and ChainedOptimizer handling. This is an owned P3 prerequisite, not a timing pass or a reason to change the agreed criteria.

## BF16 work-identity prerequisite

While the rank7 GPU diagnosis remained independent, the actual existing `audit_old_dense_work.tensor_identity` failed on a BF16 tensor: `TypeError: Got unsupported ScalarType BFloat16` at cpu.numpy(). The same failure occurred on scalar/noncontiguous BF16 tensors; FP16/FP32/integer cases passed. This blocks the accepted Qwen BF16 identity audit and is unrelated to the model gradient NaN.

Exact red command, environment Python3.12.13/Torch2.11.0+cu130:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_tensor_identity.py --tb=short
```

Actual **2 FAILED,3 PASSED in2.09s**. Log `/data/ycfeng/tmp/megatron-audit-bfloat16-red-1113.log`. The minimal fix hashes contiguous storage bytes viewed as uint8, normalizes floating signed zeros in Torch, then hashes the normalized bytes. It preserves shape/dtype and the existing two hash fields and adds no dtype-specific branch. Gain: the same identity mechanism supports the required BF16 workload without converting values to another floating dtype.

Exact green command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_tensor_identity.py tests/unit_tests/profiler/test_dense_state_comparison.py --tb=short
```

Actual **8 PASSED in1.97s**. Tests require raw hashes to match exact storage bytes, signed zeros to compare equal only in the normalized hash, original scalar/noncontiguous shapes, and unchanged legacy integer NumPy bytes; existing three Dense state-comparison tests pass. Log `/data/ycfeng/tmp/megatron-audit-bfloat16-green-1113.log`. Python3.9 AST and diff checks pass. Full Qwen identity-capture integration and ChainedOptimizer handling are still pending; the hash fix alone is not a work-identity pass.

## Chained optimizer audit prerequisite

The actual ChainedOptimizer class initializes param_groups from its children and leaves state=None. The existing optimizer_state_identities directly indexed optimizer.state and cannot observe MoE moments. A regression constructs the actual ChainedOptimizer class body with two Adam state-bearing children; optional GPU imports are excluded, but the real chain constructor is exercised.

Red command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_optimizer.py --tb=short`. Python3.12.13/Torch2.11.0+cu130; actual1FAILED/1PASSED in17.45s, TypeError at optimizer.state[param]. Log `/data/ycfeng/tmp/megatron-qwen-optimizer-audit-red-1113.log`.

Correction reads each existing child state's parameters/groups, preserving the flat existing report format and the single-optimizer path. Green command adds existing tensor identity and Dense state comparison checks; actual10PASSED in2.96s. Every main weight, step, exp_avg and exp_avg_sq is present; both distinct children remain distinguishable. Log `/data/ycfeng/tmp/megatron-qwen-optimizer-audit-green-1113.log`.

Inspected MixedPrecisionOptimizer only owns a live grad_scaler in the FP16 path; BF16 uses grad_scaler=None, and ChainedOptimizer does not expose child unscale methods. The audit now attaches those existing callbacks only when resolved.fp16 is true. Counts/history remain empty for BF16 and unchanged for FP16. It also includes expert_parallel_buffers in communication-issued and gradient-scaling summaries, matching DDP's actual finish_grad_sync traversal. These changes prepare supported BF16/MoE runtime observation; the full native/fake audit has not yet executed, so it is not qualified work identity, routing/dispatch coverage or GPU acceptance.
