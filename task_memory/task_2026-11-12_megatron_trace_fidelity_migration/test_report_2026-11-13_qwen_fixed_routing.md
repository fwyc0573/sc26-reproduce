# Qwen Fixed Routing Generation Diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Prepared the actual native/fake routing-table comparison and recorded pre-run hypotheses. |

## Scope and expected result

Exercise the actual `sim_routing` and `TopKRouterWrapper` at the retained tensor_parallel case: TP2, EP2, BF16, sequence256, MBS1, hidden1024,32experts,topk4,seed1234. Run native2processes then fake logicalTP0/TP1,one process each. This is a routing generation diagnostic, not full native work/state identity or timing acceptance. A nonmatching table is a valid diagnostic outcome rather than a worker execution failure.

H1 predicts matching router weights, hidden inputs and local gating logits, matching local selected indices, and differing nonlocal selected indices/counts due to the fake collective's zero-filled remote logits. H2 predicts a mismatch before the gather. H3 predicts that direct per-expert counts will match despite previously different reported dispatch totals. Preserve actual weights,inputs,logits,scores,indices in the personal cloud directory for comparison.

## Preflight

Command: `/usr/bin/python3 tests/integration/megatron_fidelity/probe_qwen_fixed_routing.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --case tensor_parallel --seed 1234 --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fixed_routing_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_fixed_routing_1113a.json --dry-run`.

Python3.10.6 command construction: PASS, exactly nativeTP2 plus fakeTP0/TP1. Python3.9 AST grammar: PASS. Worker runtime will use the already-qualified company interpreter `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18/Torch2.1.2/TE1.3.0+5b90b7f. GPU result, platform terminal state and routing comparisons remain pending. No timings are predicted or measured by this probe; absolute/relative timing errors are not applicable.

Cloud evidence: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fixed_routing_1113a/`.
