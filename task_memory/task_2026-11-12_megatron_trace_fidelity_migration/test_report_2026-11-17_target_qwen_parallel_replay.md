## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded target parallel replay CPU proof and strict fake preparation. |

# Target native-call parallel replay CPU validation

P5b CPU replay orchestration PASS. Real Qwen/CUDA/complete fake state/timing remains unverified.

## Command and environment

`bash /data/ycfeng/tmp/megatron-target-qwen-parallel-replay-1117r.sh > /data/ycfeng/tmp/megatron-target-qwen-parallel-replay-1117r.log 2>&1`

The script selects `/data/ycfeng/envs/megatron-core020-cu130/bin/python` and runs `tests/integration/megatron_fidelity/probe_target_qwen_parallel_replay.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-target-qwen-parallel-replay-1117r --report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_parallel_replay_cpu_1117r.json`. Python3.12.13/Torch2.11.0+cu130, actual two-process CPU Gloo, target mapping allocation explicitly CPU, no conda activation/GPU. Owner72482 exit0 consumed.

## Expectations and actual results

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Capture original sends/results | 28 complete native Gloo boundaries | 28 | PASS |
| Replay through same native calls | 28 exact local-plus-peer results | 28; no copied native outputs | PASS |
| Cached target gather/scatter aliases | 8 original native mapping boundaries covered | 8; native output buffers preserved | PASS |
| List all-gather async handles | Real native work handle retained and completed | Four calls completed, output lists match tensor gather | PASS |
| Actual AOT compiled gradients | Eager-exact CPU gradients under matching train_step determinism | 8 | PASS |
| Normal/exception lifetime | Restore native/Torch/mapping functions and caller False; propagate injected backward error | Exact restoration and original RuntimeError | PASS |
| CLI/AST for Qwen strict fake | Import/parse source and help exit0 | `bash /data/ycfeng/tmp/megatron-target-qwen-fake-cli-1117s.sh` exit0, AST PASS | PASS |
| Active native freeze | 1668 hashes unchanged | 1668 exact | PASS |

The new target context uses original TP/EP memberships and public Torch/cached native aliases, delegating native handles and filling native receive buffers. It checks the current local input before combining it with original peer sends. Its diagnostic deterministic context encloses train_step, matching the qualified target graph scope.

The prepared fake auditor restores native model/optimizer/RNG/scheduler, reuses strict pipeline inputs, checks all native reductions (including reductions also observed by the TP recorder), observes actual MoE input/routing/expert/output gradients, and compares existing coarse work/state boundaries with the unchanged identity contract. No native output, gradient, optimizer result or state is copied to manufacture equality. Native snapshots remain the reference; the candidate retains identities and selected verdicts instead of duplicate tensor dumps.

Evidence: `target_qwen_parallel_replay_cpu_1117r.json`, `target_qwen_strict_fake_preparation_1117s.json`, original log above. This proof uses declared CPU fixture operands. It does not establish actual native MoE, TE/CUDA gradients, initialized fake Qwen or timing. No predicted/actual timing values exist; relative timing error is not applicable.
