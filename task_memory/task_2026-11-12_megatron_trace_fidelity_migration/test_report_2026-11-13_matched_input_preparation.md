# Native Inputs for the Formal Dense Window

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified native window-dependent sampling and prepared matched15-step capture using existing strict capture boundaries. |

## Reason and expected result

The qualified strict audit contains2native steps. The formal off/Nsight reference uses15steps and different actual batches: native first-step norm572.283474 differs from the two-step588.074108. All six formal native norm sequences agree exactly on every rank and all15steps. Inspected `get_train_valid_test_num_samples` derives16 versus120 samples from train_iters*GBS8; the actual cyclic sampler permutes DP buckets of8 versus60. An AST extraction of the actual `MegatronPretrainingRandomSampler` class, Torch2.11/Python3.12.13, data_sharding=True, rank0/DP2/epoch0 gives first step indices[4,0,7,3] versus[44,49,19,3]: **PASS**, source-backed reason not to reuse the two-step tensors. Selected `dense_native_window_sampler_check.json`.

`capture_old_dense_matched_inputs.py` reuses old_dense_fit and the already-verified actual pipeline/reduction capture. It runs one four-rank native15-step capture, checks4F4B/finite successful optimizer/all4collectives on every step, and requires every norm to equal the completed unperturbed reference. It captures actual operands instead of copying reduced gradients. Full-state fingerprinting is not repeated in this input-only run. Its tensor transfers/hashes make it unsuitable as the timing denominator. Large operands remain in personal cloud storage.

## Exact command and CPU checks

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/capture_old_dense_matched_inputs.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_matched_inputs_1113a --local-report /data/ycfeng/tmp/megatron-matched-inputs-proposed.json --native-controls-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_controls_1112a.json --dry-run
```

Python3.9 AST compatibility and dry-run: **PASS**. Expected/actual native4processes/train_iters15/trace_start6/loss128/traceoff, true pipeline/reduction directories, no optimizer-state fingerprint flag. Three direct CLI fault probes (incomplete reference, wrong window, inconsistent off repetition norms) reject before workload execution: **3/3 PASS**. Exact commands/errors: `dense_matched_input_preflight_check.json`.

GPU expected4ranks*15steps,60rank-steps/240captured collectives, all norms equal measured native sequences, complete pipeline inputs and strict-replay-ready operands. Submission and GPU qualification remain pending. This is a P3 formal fake prerequisite; it does not qualify timing, overlap, Qwen or migration.
