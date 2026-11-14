# Target Native Coalesced Reduction Operand Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Qualified completion adapter with native synchronous/asynchronous coalescing, direct reductions and exact original operand-format preservation. |
| 2026-11-15 | Reproduced premature output recording through actual target-imported native coalescing and two-process Gloo. |

Target remainscore_v0.20.0/685fb8bd970185e9ac3283fe32a5d6667bf4b268; CPU runtimePython3.12.13/Torch2.11.0+cu130. The actual Dense DDP buffer imports Torch `_coalescing_manager` and queues individual reductions inside that context. The native batch executes at context exit. The old `DenseReductionCapture.all_reduce` assumes a synchronous call has already completed and records an output immediately. This mismatch affects future target remote-operand qualification, independently of coarse F/B timing.

Exact red command:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_coalesced_reductions.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-target-coalesced-red-1115eo --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_coalesced_reduction_red_1115eo.json
```

Expected: recorder output identities equal the completed native two-rank SUM for both buckets on both ranks. Actual: owner76185exit1 with `Recorded coalesced outputs differ from completed native reductions`. All4recorded outputs fail equality; all4completed native SUM results are exact. Each rank has2records and queued counts[1,2], ruling out a missing observer. Tensor identities inside the native context equal original inputs, ruling out eager completion. The pre-recorded coalescing-completion hypothesis is confirmed.

Native expected values are[3,5] and[7,9]. Selected red report preserves original/inside/completed/recorded identities per rank, exact native arithmetic and source hashes. Small original CPU operands and per-rank reports remain `/data/ycfeng/tmp/megatron-target-coalesced-red-1115eo/`; raw log is `/data/ycfeng/tmp/megatron-target-coalesced-red-1115eo.log`. The failing script is committed before its integration correction. No GPU, native kernel, result replacement or acceptance threshold was used to make this reproduction fail.

Next preserve native batch execution/order and update recorded output identities only after its completed work. Reuse the existing operand file format and recorder. Actual target GPU operands, strict replay/state and communication timing remain unqualified by this CPU finding.


## Completion correction1115es — PASS on CPU

`tests/integration/megatron_fidelity/target_reduction_capture.py` reuses `DenseReductionCapture` and patches the actual target DDP module's imported native coalescing manager. Native calls queue and execute unchanged. It retains each original send payload, then updates the in-memory output identity after native batch completion. It performs diagnostic waits for asynchronous batch or direct asynchronous work before reading outputs; native work handles and the original operand file schema remain unchanged. These waits and tensor copies are operand diagnostics, not formal timing measurements.

The committed red script is corrected to install this actual adapter around native calls. It preserves the original synchronous two-rank/two-bucket scenario and adds the reachable asynchronous coalescing case plus ordinary synchronous reductions to verify the same observer's paths. Exact green command:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_coalesced_reductions.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/megatron-target-coalesced-green-1115es --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_coalesced_reduction_green_1115es.json
```

Expected:6rank/case observations,12original send payloads and12completed native outputs exact; coalesced queue remains[1,2], tensors stay unreduced inside native context, original native functions restored, output tensors absent from original send files. Actual: owner81221exit0,all6cases/12sends/12outputsPASS, both synchronous/asynchronous queue/order checksPASS, ordinary reductionPASS, native alias/function restorationPASS. No output tensor replaces local computation; results are used only for equality checks. Report source identities match actual files. Raw log remains `/data/ycfeng/tmp/megatron-target-coalesced-green-1115es.log`; original small CPU tensors and rank reports remain in the named temporary directory.

This closes the CPU migration regression and leaves the passed harness unchanged. The adapter must still be integrated into a complete actual target native operand/audit entry and verified with GPU NCCL and strict fake/state before full migration acceptance. Existing live Dense366source identities remain unchanged. Neither a CPU PASS nor the independent native60rank-step qualification establishes target remote-operand or timing acceptance.
