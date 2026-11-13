# Qwen TP2/EP2 Native Operand Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Added complete-step native TP/EP operand capture and independent CPU reconstruction; local checks pass, company-runtime and GPU verification remain pending. |

The isolated embedding gate passed on H800 at commit4d47b30, but the current TP1 expert replay cannot verify the TP2 tensor exchanges. P4 therefore needs actual sends/results at TP and EP all-reduce, gather, reduce-scatter and all-to-all boundaries. This change reuses the existing native work audit, pipeline observation and DP reduction capture. It adds no production timer, simulator operation, calibration coefficient or core data format. Diagnostic output waits complete asynchronous collectives before observation; these runs cannot establish timing accuracy.

Files: tests/integration/megatron_fidelity/parallel_collective_replay.py, capture_qwen_parallel_inputs.py and qualify_qwen_parallel_inputs.py; existing run_old_qwen_native_work.py selects this entry only for the recorded TP2/EP2 native case. The capture retains the original local input before any in-place reduction, actual completed output, group members, per-group ordering and split counts. Independent assembly reads sends, reconstructs outputs and compares native identities. Recorded results serve only as an oracle and are not copied into the assembly. Per-group ordering allows independent TP and EP calls to occur in different global orders on different ranks.

Local environment: Python3.10.6, Torch2.1.0+cu121, /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python. Exact final command:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_parallel_collective_capture.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/performance/test_qwen_backward_observation.py -q
```

Actual36PASS in4.02s; log /data/ycfeng/tmp/megatron-parallel-capture-final-cpu-1114c.log. Expected: exact input-only assembly for all four primitives, BF16 SUM/MAX, original-input preservation, irregular all-to-all splits, mismatch refusal, asynchronous wait/handle preservation, private Torch aliases reaching the capture, restoration of original functions and real two-rank Gloo completion. The actual Gloo test qualifies six rank-level calls across all-reduce/all-gather/all-to-all. Reduce-scatter assembly and the actual alias dispatcher are checked with explicit CPU operands; no real CPU Gloo reduce-scatter or NCCL claim is made.

Original local regression:1FAIL/34PASS in4.24s. _all_gather_base delegates through distributed_c10d's own globals and bypassed the exported torch.distributed hook. Correcting both existing function bindings yields35PASS in1.89s. After adding the actual Gloo check and converting reachable NumPy split integers to JSON integers, final36PASS. Original log /data/ycfeng/tmp/megatron-parallel-capture-cpu-1114c.log, corrected log /data/ycfeng/tmp/megatron-parallel-capture-cpu-green-1114c.log. Capture behavior is unchanged outside the selected TP/EP groups, and original native calls/handles remain the source of results.

An optional systemd resource scope could not launch on this host: user scope reports no bus; system scope requires interactive authentication. Both refused before pytest ran. The actual small two-rank CPU probe ran with timeout60s and completed in3.88s. This does not grant a resource-scope exemption for later memory-heavy inspections.

Python3.9 grammar PASS for the three new native/qualification files and the affected runner. Native command construction dry-run is /data/ycfeng/tmp/megatron-qwen-tp2-native-command-1114c.json: one tensor_parallel case,8physical ranks,TP2/PP2/EP2,8microbatches, mock data/NullTokenizer, one warmup plus one later measured step, deterministic backward only, scheduler train-iters2/lr-decay-iters2. It records all TP/EP and DP operands, actual DP outputs, pipeline tensors and full optimizer/model state. This two-step diagnostic does not replace the formal5/10/3/default-algorithm gate.

Company-runtime CPU prerequisite launcher: /data/ycfeng/tmp/megatron-parallel-capture-preflight-launch-1114c.py; worker script /data/ycfeng/tmp/megatron-parallel-capture-image-preflight-1114c.py. Exact command: bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-parallel-capture-preflight-launch-1114c.py. The existing SDK serialization dry-run passed with0GPU/8CPU/64GB and required node exclusion of Dense0346. Local source, creator, business results and terminal consumption remain pending. Large native capture uses8H800 and cannot submit while Dense retains its oneH800 under the total eightGPU ceiling.

No predicted/actual compute milliseconds or simulated-step errors apply to this operand capability. Full native TP2 capture, input qualification, strict fake backward/state, default algorithms, formal timing, migration, B/A and final skills remain pending.
