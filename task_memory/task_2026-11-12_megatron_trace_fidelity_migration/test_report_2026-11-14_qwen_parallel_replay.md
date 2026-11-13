# Strict Qwen TP2/EP2 Input Replay

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Added and CPU-verified strict input-only reconstruction; company-runtime and GPU integration remain pending. |

P4 requires current local work to match native before replay supplies any missing peer contribution. The new tests/integration/megatron_fidelity/qwen_parallel_replay.py reuses the qualified assemble_collective implementation and existing capture format. It checks CPU readiness, native-work identity, per-group boundary order, file change metadata, local dtype/shape/value and all-to-all splits. It constructs each result from the current local send and original peer sends, verifies the result identity, and requires complete consumption. Saved native output tensors never enter reconstruction. No production timer, communication bypass, simulator schema, scaling factor or acceptance criterion changes.

New regression file: tests/unit_tests/profiler/test_qwen_parallel_replay.py. Exact final local command, Python3.10.6/Torch2.1.0+cu121:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_qwen_parallel_replay.py tests/unit_tests/profiler/test_parallel_collective_capture.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/performance/test_qwen_backward_observation.py -q
```

Actual **48 PASS / 13.68s**, including12new checks. Log: /data/ycfeng/tmp/megatron-parallel-strict-replay-cpu-1114d.log. Expected: both ranks reconstruct all-reduce/all-gather/reduce-scatter/all-to-all from sends, saved results are unused, incorrect local input/type/shape/op/group/splits and changed input files fail, incomplete or repeated boundaries fail, independent groups can run in different global order, and actual two-rank Gloo sends reconstruct exactly. Actual: all conditions PASS. The test removes saved output tensors from loaded payloads; both ranks still reconstruct all four operations. Real Gloo capture is reused from the existing test and verifies six rank-level outputs for reduction/gather/exchange. No actual Gloo reduce-scatter or NCCL claim follows. An initial selected-only run also passed10checks in6.23s; the final run adds group-order and actual Gloo verification.

Python3.9 grammar PASS for the new replay implementation. git diff --check PASS. Existing native waiter76600 remains in its Dense-resource wait with no job name. Dense65086 remains Running with6/72successfulcommands and276 unchanged source hashes. The five already qualified capture files and native owner script are unchanged.

Limits: this is a CPU reconstruction capability, not integrated complete TP2 fake training, optimizer-state identity or timing acceptance. Native TP2/PP2 has a four-member model-parallel group; optimizer scalar SUM/MAX and related reductions still require actual native inputs and arithmetic qualification. The existing TP1 runner explicitly rejects TP2. Its extension must use the new native capture and preserve current local work checks, existing pipeline/state mechanisms and strict equality. No CPU fixture qualifies that GPU call path. Company-runtime12checks are the next prerequisite, followed by actual native capture, CPU operand qualification and complete fake GPU replay/state. Formal5warmup/10measured/3repetitions,5%compute/10%step, migration, B/A and final skills remain pending. No predicted/actual timing errors apply to this CPU capability.
