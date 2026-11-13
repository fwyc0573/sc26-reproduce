# Strict Qwen TP2/EP2 Input Replay

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Consumed company-runtime12PASS, verified terminal/business/source identity and released8hashes. |
| 2026-11-14 | Added and CPU-verified strict input-only reconstruction; company-runtime and GPU integration remain pending. |

P4 requires current local work to match native before replay supplies any missing peer contribution. The new tests/integration/megatron_fidelity/qwen_parallel_replay.py reuses the qualified assemble_collective implementation and existing capture format. It checks CPU readiness, native-work identity, per-group boundary order, file change metadata, local dtype/shape/value and all-to-all splits. It constructs each result from the current local send and original peer sends, verifies the result identity, and requires complete consumption. Saved native output tensors never enter reconstruction. No production timer, communication bypass, simulator schema, scaling factor or acceptance criterion changes.

New regression file: tests/unit_tests/profiler/test_qwen_parallel_replay.py. Exact final local command, Python3.10.6/Torch2.1.0+cu121:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_qwen_parallel_replay.py tests/unit_tests/profiler/test_parallel_collective_capture.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/performance/test_qwen_backward_observation.py -q
```

Actual **48 PASS / 13.68s**, including12new checks. Log: /data/ycfeng/tmp/megatron-parallel-strict-replay-cpu-1114d.log. Expected: both ranks reconstruct all-reduce/all-gather/reduce-scatter/all-to-all from sends, saved results are unused, incorrect local input/type/shape/op/group/splits and changed input files fail, incomplete or repeated boundaries fail, independent groups can run in different global order, and actual two-rank Gloo sends reconstruct exactly. Actual: all conditions PASS. The test removes saved output tensors from loaded payloads; both ranks still reconstruct all four operations. Real Gloo capture is reused from the existing test and verifies six rank-level outputs for reduction/gather/exchange. No actual Gloo reduce-scatter or NCCL claim follows. An initial selected-only run also passed10checks in6.23s; the final run adds group-order and actual Gloo verification.

Python3.9 grammar PASS for the new replay implementation. git diff --check PASS. Existing native waiter76600 remains in its Dense-resource wait with no job name. Dense65086 remains Running with6/72successfulcommands and276 unchanged source hashes. The five already qualified capture files and native owner script are unchanged.

Limits: this is a CPU reconstruction capability, not integrated complete TP2 fake training, optimizer-state identity or timing acceptance. Native TP2/PP2 has a four-member model-parallel group; optimizer scalar SUM/MAX and related reductions still require actual native inputs and arithmetic qualification. The existing TP1 runner explicitly rejects TP2. Its extension must use the new native capture and preserve current local work checks, existing pipeline/state mechanisms and strict equality. No CPU fixture qualifies that GPU call path. Company-runtime12checks are the next prerequisite, followed by actual native capture, CPU operand qualification and complete fake GPU replay/state. Formal5warmup/10measured/3repetitions,5%compute/10%step, migration, B/A and final skills remain pending. No predicted/actual timing errors apply to this CPU capability.

Company-runtime verification completed, 2026-11-14: **PASS**. Job exp-1114-005801-623972 used0GPU/8CPU/64GB on node0451, excludedDense0346. Python3.9.18/Torch2.1.2/pytest8.4.1 gave12passed,1warningin3.65s; worker subprocess elapsed5.121897987s. Platform/replicaSucceeded, containerexit0/restart0; owner54923exit0 consumed by write_stdin. Personal API rechecked creator=i-fengyicheng, pinned company image, current local NFS, actual node affinity and8/8 unchanged source hashes. The eight-file source reader is released after business/terminal/owner/hash consumption. Native owner76600 and its original five CPU-qualified inputs remain unchanged.

Exact launcher command:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh -u /data/ycfeng/tmp/megatron-parallel-replay-preflight-launch-1114d.py
```

Worker script: /data/ycfeng/tmp/megatron-parallel-replay-image-preflight-1114d.py. Worker pytest command is recorded in qwen_parallel_replay_image_preflight_1114d.json; only tests/unit_tests/profiler/test_qwen_parallel_replay.py was selected. The pre-submission SDK dry-run, /data/ycfeng/tmp/megatron-parallel-replay-preflight-dry-run-1114d.json, qualified0GPU and the required node exclusion. Original capture preflight scripts were not changed. Personal CPU job submission did not change the task's one-GPU commitment.

Cloud evidence: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_parallel_replay_image_preflight_1114d/preflight.json and pytest.log. Authorized read-only SSH from the exact personal cloud path verified local/cloud business SHA25689ba8e63513d3cb9f917ba69924313bdefa5627af403c262bbca49bb2225a1cd; pytest.log SHA2567f86ef8ad5af1cc278546f7aef7efdd8d9c1c1193204e53068c0e57a6428fa2b. Selected terminal/readiness receipts retain these values. This verifies CPU readiness and send-based reconstruction under the actual company runtime, not integrated GPU training or formal timing.

The existing Dense analysis launcher has now started as owner87199 with no jobs, waiting for the unique Dense formal job and all72commands/48captures/24exports to succeed before compute/projection/90simulator comparisons. It does not recapture or allocate a GPU. Its receipt remains in the original Dense worktree; do not merge new core code into that checkout while a reader remains active. Dense65086 is still Running with6/72successfulcommands and276 unchanged source hashes. Native owner76600 observes Running/containers_ended=false and has no native job name. Complete GPU work and final migration/B/A acceptance remain pending.
