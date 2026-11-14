# Target MoE Module Boundary Observer Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded the removed-method failure and exact CPU native orchestration qualification. |

## Change and expected gain

`target_moe_work_audit.py` retains the existing MoE snapshot fields through native layer/router/experts forward hooks. The old observer reads removed dispatcher methods `token_permutation` and `token_unpermutation`; target now executes route, preprocess, dispatch, expert compute, combine and postprocess separately. Hooks preserve all native methods and coarse F/B semantics, while retaining input, routing scores/map, local expert operands/counts/output and their gradients. This is diagnostic operand capture, never formal compute timing.

## Command and environment

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-target-moe-audit-runtime-1115gr.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_moe_work_audit_cpu_1115gt.json
```

CPU host, Python 3.12.13, Torch 2.11.0+cu130, fixed target 685fb8b. Owner18359 exits 0 and is consumed. Log `/data/ycfeng/tmp/megatron-target-moe-work-audit-cpu-1115gt.log` ends `TARGET_MOE_WORK_AUDIT_CPU_PASS 4`. Independent read recomputes all four reported source hashes.

The fixture inherits unchanged native `MoELayer.forward` and `MoELayer.route`, invokes the actual target top-k function and uses native `TransformerConfig`. CPU dispatcher phase methods, parameter arithmetic and singleton group metadata remain declared fixtures: hidden8/eight tokens, 32 experts/top-k4. Two layers and two microbatches exercise successive active records and delayed backward gradients.

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Old observer | Refuses removed token method | AttributeError containing token_permutation | PASS for reproduction |
| Unobserved vs observed | Exact outputs/input gradients/parameter gradients | All equal | PASS |
| Boundary capture | Four snapshots with exact input, score/map, expert input/count/output, final output | All values and audited identities equal | PASS |
| Boundary gradients | Original input, routing scores, dispatched input, expert output and output gradients exact | All equal | PASS |
| Success/exception lifetime | All forward hooks removed, injected expert error propagates | Both pass | PASS |

Original attempt1115gr fails before observer execution because its CPU SimpleNamespace omitted `cuda_graph_impl` needed by the actual route decorator. Owner13654 exits1 and is consumed; original source/log/failure report are retained. Replacing only that fixture with actual native `TransformerConfig` gives1115gs (owner98861 exit0). The final1115gt adds exact per-layer original input/gradient checks; observer code remains unchanged from the first implementation. OriginalGS source is retained separately before that verification change.

## Limits and next gate

CPU PASS qualifies observer API/lifetime/value preservation only. Actual CUDA dispatcher/TEGroupedMLP, auxiliary-loss training, remote operands, strict target fake state and timing remain unqualified. The observer is not yet installed in complete target Qwen native training: the current Dense native audit has an explicit TP1/PP2/EP1 guard, and the two running GPU consumers freeze its source. Integrate supported Qwen audit coverage after relevant readers release; do not bypass that guard or rename ordinary compute operations.
