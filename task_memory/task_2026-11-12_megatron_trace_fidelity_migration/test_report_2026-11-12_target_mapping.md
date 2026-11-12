# Target Source Compatibility Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded fixed-target source/signature inspection and30 rank-group comparisons. |

Environment: CPU `/usr/bin/python3`3.10.6; no target import, CUDA execution, or package installation. Worktree branch trace-fidelity-megatron-upgrade; target identity and archive hash are in target_source.json. The archive was read from the official codeload endpoint recorded there. Initial extraction failed on `.agents/skills` symlink; explicit exclusion of all five links completed library/training extraction.

Inspected AST signatures for schedules, finalization, DDP/buffers, routing/dispatcher/experts, GPTModel, TP mappings, optimizer, parallel initialization and training. Expected: exact baseline/target source line numbers and reachable migration seams, with absent/changed APIs exposed. Actual: target_api_map.json plus target_compatibility.md identify the required changes. **PASS for P5a source mapping**, no runtime claim.

Repeatable command:

```bash
python3 tests/integration/megatron_fidelity/target_rank_groups.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_rank_groups_check.json
```

Expected: ordered membership of six relevant groups matches in each of five accepted configurations. Actual stdout:

```text
gpt67b PASS
qwen_replicas PASS
qwen_tp PASS
gpt175b_full_fake PASS
qwen_full_fake PASS
```

**30/30 group comparisons PASS**. JSON retains group sizes/counts. Scope: CP1, expert TP=TP, GTP remat1. Numerical predicted/actual compute/step values and absolute/relative timing errors: **NOT MEASURED**. The AST check cannot establish ProcessGroupCollection injection, physical collective suppression, model shard layouts, or native target runtime compatibility.

Baseline provenance limit: local Git starts at f43a051;0.7.0rc0 is a declared version only. The official API identified0.7.0/0.7.0.beta candidates but no exact upstream ancestor. Use the fixed local snapshot and report ancestry UNKNOWN.
