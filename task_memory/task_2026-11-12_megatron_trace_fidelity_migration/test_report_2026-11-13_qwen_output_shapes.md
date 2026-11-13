# Qwen Logical Vocab and Output Sequence Regression

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded actual H800 terminal proof and complete two-rank native/fake comparisons. |
| 2026-11-13 | Recorded real native/fake evidence and the tokenizer padding regression. |

## Scope and Environment

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes`; base: `a8aa770`.
CPU interpreter: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`; Python 3.12.13, Torch 2.11.0+cu130, pytest 9.1.1.
GPU verification: old image Python3.9.18, Torch2.1.2, H800; corrected two-rank audit completed as recorded below.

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

## Native Reference Incident and Corrected GPU Submission

Native reference `exp-1113-162740-083100`: eight H800, node0571, company image as above; worker 2026-11-13 16:38:48–16:40:20 HKT, exit1/restart0. Expert-replicas repetitions0/1 complete successfully: distributed step medians340.9174522385001 and352.21477411687374ms, ranges331.24370127916336–396.4738231152296 and327.22865510731936–365.68405386060476ms. These are actual step values only; prediction/absolute/relative errors are unavailable because matching simulated steps have not run. Third repetition emits all eight final rank files at16:40:14HKT, then rank2/PID6368 aborts with `double free or corruption (fasttop)`/SIGABRT at16:40:20HKT. The corrupting native component remains UNKNOWN. The three tensor-parallel commands are unexecuted. Formal reference: **FAIL/incomplete**, not reclassified from its partial measurements.

RCA command: `timeout 60s bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1113-162740-083100 --replica exp-1113-162740-083100-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-13T08:38:00Z --end 2026-11-13T08:43:00Z --timeout 25 --output /data/ycfeng/tmp/megatron-qwen-native-off-rca-1113a`.
Result: collector exit1 because both all-operation audits time out25s. Exact objects, live/historical Events and incident logs succeed; existing DeepScan count0. Selected original records are in `old_qwen_native_off_controls_1113a_rca.json`. Launcher cleanup occurs after failure at16:41:54HKT; it is not the initiating signal. No error suppression or teardown patch has been applied.

Corrected audit command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-output-shape-fit-launch-1113a.py`; dry-run and actual Qwen command builder passed. Exact prerequisite/source hashes and command vectors are in `qwen_output_shape_cpu_preflight_1113a.json`. This preflight also reuses the previously image-qualified CPython3.9 dataset helper after source/Makefile equality, avoiding CPU compilation inside the GPU allocation.
Submitted job `exp-1113-164832-263216`: one H800,16CPU,128GB,codesign, source commit0386c81 and current local output-shapes NFS. Scope: rerun66CPUchecks on the old worker, then actual CUDA fake rank0/7 audits with5warmup+10measured identities. Expected: complete steps, finite optimizer, native24704 vocab shard and256-row output, and native initial TP/EP weight hashes where their source state is matched. Native/fake remote communication values and numerical timing remain independently unqualified. Latest16:49:26HKT: Starting/Pending, no assigned node; **GPU verification pending**.

Third-repetition output recovery reuses `summarize_ranks` on all eight emitted final files: complete15-step data and finite successful optimizers; distributed step median380.32095693051815ms, range342.4401730298996–397.78308011591434ms. Expected successful subprocess exit remains unmet. The exact subprocess/job stay Failed; this is retained diagnostic data only. Exact source/file identities are in `old_qwen_native_off_third_step_1113a.json`. Read-only scan of `core*` in that exact cloud directory returns no file; faulting native library remains UNKNOWN.


## Completed Corrected CUDA Audit and Native Comparison

Exact job: `exp-1113-164832-263216`, one H800/16CPU/128GB/codesign, creator i-fengyicheng, node0002. Worker ran 2026-11-13 16:54:54–17:00:44 HKT; platform/replica Succeeded, exit0/restart0, launcher ended. Image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. NFS source `100.96.128.195:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes` is this local worktree. Seventeen recorded source/test hashes remain exact. Worker uses Python3.9.18/Torch2.1.2 and runs the six previously specified test files before the two CUDA commands; the combined subprocess completed successfully. Detailed stdout count is not independently retained here.

Expected: complete5warmup+10measuredsteps,8F/8B/1finalization/1finite successful optimizer, exact vocab/projection shapes and initial parameters. **PASS**: bothrank0/rank7 have15complete steps and all expected counts/outcomes. Corrected rank0 embedding24704x1024; rank7 output256x1x24704. Native/fake all552module-call input/output layouts are identical on every step. Initial parameters: rank0 exact55/55 (original1mismatch), rank7 exact56/56 (original25mismatches). No missing/extra parameters.

Comparison commands:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-output-shape-platform-1113a.py
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 60s python3 -' < /data/ycfeng/tmp/megatron-read-qwen-native-two-audits-1113b.py > /data/ycfeng/tmp/megatron-qwen-native-two-audits-1113b.json
python3 /data/ycfeng/tmp/megatron-compare-qwen-output-shapes-1113b.py
```

The last command reuses `compare_qwen_work_audits.compare_rank` on all15steps, checks all frozen hashes and writes selected evidence `old_qwen_output_shape_comparison_1113b.json` (including exact native/fake input hashes, parameter comparisons, counts, first MoE values, gradient differences and per-step optimizer norms). Independent platform evidence: `old_qwen_output_shape_fit_terminal_1113b.json`. Raw fake result is already durable at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_output_shape_fit_1113a/fit.json`; local22MB copy is an active comparison input, not a Git deliverable.

Remaining work identity: **FAIL**. Each rank has720MoE records; all1440routing indices, localexpert IDs and token-count vectors match. Input, scores, dispatched values, expert outputs and final outputs match0/1440records. All1440fake dispatched/expert/output values arezero, all1440native corresponding values nonzero. Rank0 batches match15/15steps; rank7 batches match0/15. Both pipeline-value comparisons match0/15. Initial-weight and shape fixes eliminate their demonstrated causes; native values differ earlier than EP exchange as well, so remaining differences cannot all be attributed to the all-to-all zero buffer.

Predicted compute/step values, absolute-ms errors and relative errors: **not measured in this audit**. Three-repetition5%/10%timing acceptance,14missingfakecase/ranks, true remote operands and native reference teardown recovery remain unqualified. Exact shapes alone do not imply a twofold error in totalF/Bcompute.


Follow-up inspection of all15steps x8microbatches: used batch values match15/15steps for both ranks. Rank0 uses tokens/position_ids/attention_mask; rank7 uses labels/loss_mask/attention_mask. Rank7 raw batch metadata differs because fake also returns tokens/position_ids, which its last pipeline stage does not consume. Preserve the raw0/15metadata comparison and distinguish this from a used training-input mismatch. No batch-core change is justified by this comparison alone; its extra input transfers can be examined if material in the compute measurement. Selected comparison now records the used-field counts explicitly. The meaningful remaining operand mismatches are pipeline activation/gradient, TP/EP results and later state.
