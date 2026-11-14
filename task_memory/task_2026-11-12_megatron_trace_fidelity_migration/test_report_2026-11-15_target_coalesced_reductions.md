# Target Native Coalesced Reduction Operand Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Reproduced premature output recording through actual target-imported native coalescing and two-process Gloo. |

Target remainscore_v0.20.0/685fb8bd970185e9ac3283fe32a5d6667bf4b268; CPU runtimePython3.12.13/Torch2.11.0+cu130. The actual Dense DDP buffer imports Torch `_coalescing_manager` and queues individual reductions inside that context. The native batch executes at context exit. The old `DenseReductionCapture.all_reduce` assumes a synchronous call has already completed and records an output immediately. This mismatch affects future target remote-operand qualification, independently of coarse F/B timing.

Exact red command:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_coalesced_reductions.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-target-coalesced-red-1115eo --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_coalesced_reduction_red_1115eo.json
```

Expected: recorder output identities equal the completed native two-rank SUM for both buckets on both ranks. Actual: owner76185exit1 with `Recorded coalesced outputs differ from completed native reductions`. All4recorded outputs fail equality; all4completed native SUM results are exact. Each rank has2records and queued counts[1,2], ruling out a missing observer. Tensor identities inside the native context equal original inputs, ruling out eager completion. The pre-recorded coalescing-completion hypothesis is confirmed.

Native expected values are[3,5] and[7,9]. Selected red report preserves original/inside/completed/recorded identities per rank, exact native arithmetic and source hashes. Small original CPU operands and per-rank reports remain `/data/ycfeng/tmp/megatron-target-coalesced-red-1115eo/`; raw log is `/data/ycfeng/tmp/megatron-target-coalesced-red-1115eo.log`. The failing script is committed before its integration correction. No GPU, native kernel, result replacement or acceptance threshold was used to make this reproduction fail.

Next preserve native batch execution/order and update recorded output identities only after its completed work. Reuse the existing operand file format and recorder. Actual target GPU operands, strict replay/state and communication timing remain unqualified by this CPU finding.
