# Qwen fixed routing with tensor parallelism

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Reproduced the TP2 router failure at actual methods, restored the missing gather and verified CPU layout/gradient checks. |

## Failure and feedback loop

The original one-H800 Qwen fit on the primary branch failed at `MoELayer.forward -> TopKRouter.compute_scores_from_logits_and_indices -> torch.gather`. Fixed indices had256rows/top-k4, while logits had128rows/32experts. Original business log and platform RCA are retained on the primary branch in `old_qwen_failure_rca_1113a.json`. TP1 rank0/7 had already passed their two complete fake steps; TP2 rank7 was not executed after rank0 failed.

A CPU feedback loop loads the actual `MoELayer.forward` and `TopKRouter.compute_scores_from_logits_and_indices` method bodies with AST, without importing optional GPU runtime packages. Gating/communication/experts are substitutes; the real gather and score call sites are exercised. Direct full import on this CPU environment fails because transformer_engine is absent; this method-body check does not claim runtime or distributed execution qualification.

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13/Torch2.11.0+cu130. Initial command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py --tb=short
```

Expected: full256routing rows passed to the all-to-all dispatcher, with gradients returning to the128local rows. Original result: **4 FAILED in2.74s**, both TP ranks in scaling/native branches fail at the exact torch.gather seam with indices[256,4] versus logits[128,32]. Log: `/data/ycfeng/tmp/megatron-qwen-routing-red-1113.log`.

## Ranked hypotheses and observed cause

1. Fixed routing skipped the ordinary router's TP logits gather. Prediction: restoring that gather aligns256indices with256logits while preserving local router gradients.
2. Pre-generated routing gathered twice. Prediction: pre-routing input should already have256rows before the ordinary router gather, producing512indices.
3. Configured routing shape differs from the real sequence partition. Prediction: `routing_hidden_states_shape` and local hidden states have different row counts before routing.

Inspected `pretrain_llama.py` explicitly sets routing sequence length to seq_length/TP,128for the failing configuration. The default `sim_routing -> TopKRouter.routing` gathers those128logits once into256. The all-to-all dispatcher converts local128row hidden states to256rows with hidden width divided byTP before applying routing. Thus256fixed indices are required. The fixed branch alone omitted the same gather that `TopKRouter.routing` already performs. Evidence supports hypothesis1 and rules out the predicted shapes of2/3.

## Change and CPU verification

`megatron/core/transformer/moe/moe_layer.py` reuses `gather_from_sequence_parallel_region` after z-loss for TP>1/alltoall, resolving TP size through the existing scaling/native fields. It keeps full routing indices and existing dispatch counts. Gain: fixed routing uses the same token layout as ordinary routing and executes the supported TP2 Qwen path. No new configuration, trace format or scaling factor is introduced.

Final command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py tests/unit_tests/profiler/test_sim_routing_skew.py --tb=short
```

Actual **11 PASSED in2.21s**. Eight fixed-routing scenarios cover scaling/native TP2 ranks0/1, TP1 and allgather. Checks require unchanged routing indices and token counts, exact softmax scores, finite nonzero local gradients equal to the independently computed expected gradients, and one gather only for TP2/alltoall. Existing three routing-profile checks pass. Log: `/data/ycfeng/tmp/megatron-qwen-routing-green-1113.log`.

The integration runner copies the existing primary `run_old_qwen_fit.py` implementation and adds `--cases` to select an affected case from the retained native command report. This avoids repeating the already passed TP1 fit. Default case behavior is unchanged. The actual dry-run interface with `--cases tensor_parallel --ranks 0 7 --warmup-steps 1 --measured-steps 1` returns exactly two commands, one physical GPU, TP2/PP2/DP2/EP2,8microbatches, trace/overlap off. Native command-report bytes match the primary branch. Python3.9 AST and `git diff --check` pass. Exact dry-run JSON: `/data/ycfeng/tmp/megatron-qwen-tp2-corrected-fit-dry-run-1113.json`.

## GPU acceptance remaining

Rerun affected TP2 ranks0/7 on oneH800 from this isolated worktree, require two complete8F/8B/1finalization/1optimizer steps each and finite successful updates. This remains a functional fit, not formal5/10/3 accuracy, native routing identity or complete migration acceptance. Keep primary baseline source frozen until its original matrix ends; consolidate code and both branches' task records afterward.
