## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded actual successor and CPU operand qualification preparation. |

# Target Qwen original-operand qualification preparation

P5b preparation PASS; actual native operand and fake-state qualification remain pending.

The new qualifier supports the two selected target Qwen publications. It checks original initialized model/optimizer/RNG/scheduler, each pipeline receive against the peer send, MoE forward operand identities, four retained backward layouts, TP/EP input-only assembly and reduction input/output identities. The existing DP4 SIMPLE schedule is an unchanged hypothesis on the new NCCL/runtime; no protocol transfer is assumed. A scalar group must retain one matching tree across every call.

## Commands and environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port`.
- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13/Torch2.11.0+cu130. No conda activation.
- CLI/import: `bash /data/ycfeng/tmp/megatron-target-qwen-operands-preflight-1117n.sh`; expected parsable help/imports; actual exit0, PASS.
- Original regression: `bash /data/ycfeng/tmp/megatron-target-qwen-operands-cpu-1117n.sh`; actual1failed/2passed, exit1. The changed-input fixture was refused at unchanged native-size check because filename-based torch.save changed ZIP metadata. Production refusal worked; intended hash check was not exercised. Original fixture retained.
- Corrected fixture: `bash /data/ycfeng/tmp/megatron-target-qwen-operands-cpu-1117o.sh`; pytest selects `tests/unit_tests/profiler/test_target_qwen_operands.py`, basetemp `/data/ycfeng/tmp/megatron-target-qwen-operands-cpu-1117o`. Expected3 PASS; actual3passed in1.99s, exit0, PASS.
- AST/source check: Python3 ast.parse on qualifier, submitter and regression;1668 active native hashes exact, PASS.
- SDK dry-run: personal wrapper invokes `tests/integration/megatron_fidelity/submit_target_qwen_operands.py --native-submission task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_submission_1117l.json --native-work-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_native_work_business_1117l.json --case expert_replicas --ring-schedule task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_window0_qualified_ring_1115i.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_operands_1117p --submission-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_operand_submission_1117p.json --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_operands_1117p.json --threads 16 --chunk-elements 1048576 --dry-run`. Expected0GPU/16CPU/64GB/one replica/no submission; actual SDK exit0 and matching limits, PASS. Exact generated worker command: `target_qwen_operand_sdk_1117p.json`.

## Required distinctions

Different rank-local ordinals matched shared group occurrences in both steps. A changed original input was rejected. Two individually matching scalar sums with disjoint addition trees were rejected instead of being marked ready. Existing production recorder/replay/threshold/native code is unchanged.

Evidence: `target_qwen_operand_cpu_preflight_1117o.json`, `target_qwen_operand_sdk_1117p.json`, `target_qwen_native_platform_1117m.json`. No predicted/actual timing values exist for this preparation; relative timing error is not applicable. CPU fixtures do not establish real MoE/CUDA/fake-state or timing acceptance.
