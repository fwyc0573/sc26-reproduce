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

## Ordinary Column Linear Sequence and Batch Fields

Expected native projection sequence256 fromlocal128/TP2. Actual custom autograd method before correction projects128 rows in fake physicalworld1; its ordinary fused sequence collectives bypass the already-correct logical mapping. The old batch path slices labels/masks to128 to fit that erroneous output.

Actual-method CPU command:
`/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_column_parallel_linear.py tests/unit_tests/profiler/test_scaling_tp_batch.py`.
Before: **FAIL**,18failed/8passed in4.30s, including all6supported fake sequence-linear variants and all12full-batch expectations. An earlier test matrix included2unsupported native fusion-off/deferred-wgrad cases: model_parallel_config.py explicitly rejects this combination. Restricted the test to reachable configurations before the reported red run; no core workaround was added.

Affected verification command adds `tests/unit_tests/profiler/test_scaling_vocab_padding.py tests/unit_tests/transformer/test_te_sequence_parallel_interception.py tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py`.
After: **PASS**,61passed in4.83s. NativeTP2 gather/async-backward/reduce-scatter handles and waits retained. FakeTP2 uses existing decorated first-dimension mappings for256-row forward/wgrad operands and128-row local dgrad; plain matrix multiplication independently verifies output, dgrad, wgrad and biasgrad. Fusion and supported deferred-wgrad are exercised with CPU kernel substitutes, not claimed as CUDA kernel validation. Nonsequence output/gradients retain local shape. Full256-row labels/loss masks and256x256attention masks retain actual dataset values, including allocator-poison cases. Removed the superseded batch slicing path.

Logs: `/data/ycfeng/tmp/megatron-qwen-sequence-{red,green}-1113a.log`.
Python3.9 AST and `git diff --check`: **PASS**.

Gain: restore native output-projection GEMM row count and backward workload using existing fake communication representation. Remote TP operands remain zero-filled by those existing mappings; complete native/fake numerical identity remains unqualified. No compute/step error or slowdown claim is made from CPU regression.

## Logical TP/EP RNG Selection

The existing bootstrap calls `model_parallel_cuda_manual_seed` before fake rank fields exist. Later `add_extra_args_kwargs` sets actual logicalTP/EP ranks but previously never initializes their RNG trackers. The actual seed function usesphysicalTP0/EP0; e.g.seed42/rank7logicalTP1/EP1 needsmodel2761/expert1167 but previously uses2760/1066. `_initialize_affine_weight_gpu` uses these trackers for shard/expert weights. The full native/fake audit observes25/56initial parameter mismatches onrank7,1/55onrank0; it does not yet prove how many mismatches this correction removes.

Command: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_rng.py`.
Before: **FAIL**,3failed/2passed in1.95s. Actual bootstrap/rank-selected source statements reproduce physical-seed persistence forlogicalTP/EP(1,0),(0,1),(1,1).
After: affected command fromtheprevioussection adds this file: **PASS**,66passed in6.09s. Exact tracker seed maps matchnative(0,0),(1,0),(0,1),(1,1). Bootstrap before rank selection and native standalone core usage remain supported. The actual fake rank transition reinitializes the trackers inside `torch.random.fork_rng`, preserving defaultCPU/CUDA RNG already advanced by JITwarmup. The CPU regression checks this preservation with a generator substitute. CUDA initialized parameter hashes remain to be compared in the affected GPU audit.

Logs: `/data/ycfeng/tmp/megatron-qwen-rng-{red,green}-1113a.log`.
Python3.9 AST anddiff: **PASS**.
Gain: apply native shard/expert initialization seeds once logicalrank exists, using the existing seed function andtracker; avoid resetting defaultwarmup state or adding a separate initialization mechanism.
