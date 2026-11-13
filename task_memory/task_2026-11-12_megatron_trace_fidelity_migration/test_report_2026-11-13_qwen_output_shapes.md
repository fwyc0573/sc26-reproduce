# Qwen Logical Vocab and Output Sequence Regression

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded real native/fake evidence and the tokenizer padding regression. |

## Scope and Environment

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes`; base: `a8aa770`.
CPU interpreter: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`.
GPU baseline: old image Python3.9.18, Torch2.1.2, H800; no corrected GPU run yet.

## Tokenizer Padding

Observed actual Qwen shell arguments: `--vocab-size 49152 --make-vocab-size-divisible-by 128`.
Actual `_NullTokenizer` adds EOS and exposes vocabulary49153. NativeTP2 pads this to49408 and assigns24704 rows per shard; old fake physicalTP1 pads to49280 and assigns24640 rows. The completed native/fake audits independently show these actual embedding/output shapes.

Command: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_vocab_padding.py`.
Expected: the actual tokenizer padding function returns the same padded vocabulary for matching logicalTP1/2/8 and nativeTP1/2/8.
Before: **FAIL**,2failed/1passed in0.21s;49152/TP2 yields49280 instead of49408,151936/TP8 yields152064 instead of152576.
After: **PASS**,3passed in0.19s. Python3.9 AST and `git diff --check` pass.
Method: use `fake_tp` for the padding divisor during scaling; preserve native padding and checkpoint-provided `padded_vocab_size` behavior.
Temporary exact logs: `/data/ycfeng/tmp/megatron-qwen-vocab-{red,green}-1113a.log`.

The CPU result establishes the shape correction only. CUDA kernel duration, numerical equality, complete-rank coverage,5% compute and10% step acceptance are still pending.
