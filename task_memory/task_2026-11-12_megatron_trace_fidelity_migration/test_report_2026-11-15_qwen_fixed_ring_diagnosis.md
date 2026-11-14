# Qwen Fixed Ring Arithmetic Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded actual one-collective mismatch; expert window qualification and fixed-layout diagnosis continue independently. |

The unchanged historical ring does not reconstruct the first reduction of the new15-step native window exactly. The failure is rank0 / step0 / ordinal0, DP group `[0,1,2,3]`, SUM, FP32,82,130,432 elements. This is numerical replay qualification; it is not a compute-time error or overlap-slowdown result.

Inputs and execution:

- Native work report and immutable SHA256 are recorded in `qwen_expert_window0_input_plan_1114fd.json`.
- Original rejected ring: `qwen_reduction_ring_schedule_1113ag.json`, SIMPLE /16channels /524288chunk elements /1024minimum chunk elements, group cycle `[0,1,3,2]`.
- One-collective script: `tests/integration/megatron_fidelity/inspect_qwen_reduction_mismatch.py`; exact argv/log/runtime are recorded by CPU job `exp-1114-235309-599371` / owner23846,0GPU/8CPU/64GB/codesign. Actual diagnostic subprocess used4CPU threads while the expert subprocess used4threads independently.
- Actual diagnostic artifact: `qwen_window0_reduction_mismatch_1114fi.json`; original `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_window_independent_1114fi/reduction_mismatch.json`.
- Runtime: company Python3.9.18/Torch2.1.2; native Torch2.1.2/CUDA12.1/NCCL2.18.6, matching the historical native runtime versions. NCCL algorithm/protocol/channel overrides are unset in the retained capture environment. This does not identify the physical executed algorithm.

Expected and actual:

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Peer operand integrity | Original identity and finite values on all four ranks | All four payloads match their native manifests | PASS |
| Native output integrity | Saved output matches native manifest | Rank0 output identity/shape/dtype matches | PASS |
| Historical arithmetic | Every output element equals native | 6,355,476/82,130,432 differing elements (7.738271729%) | FAIL |
| Absolute numerical error | Zero for strict equality | Maximum 1.1920928955078125e-07 | FAIL |
| Relative error at nonzero actual | Zero for strict equality | Maximum 4.672897235% | FAIL |
| Relative error at zero actual | Undefined |0mismatches with zero actual; convention retained | N/A |
| Native versus historical input identity | Checked before assuming reuse | All four rank inputs differ; shapes/dtypes match | OBSERVED |
| Expert step0 | All dispatch/combine/combine-gradient boundaries exact |384boundaries exact | PASS, partial window |

The old ring remains rejected for these operands. No tolerance is widened and no output is copied into replay. Different input values alone do not establish a physical algorithm change. Matching library versions alone do not establish matching channel layout or arithmetic order.

Next falsifiable check: reuse `inspect_qwen_reduction_inputs.py` and `inspect_qwen_reduction_chunks.py` on only this captured four-rank buffer. Test the old fixed chunk parameters over the full buffer, preserving all15 addition-tree masks for diagnosis. If each channel supports a common cycle while the old cycle is unsupported, the old cycle's applicability is disproven for these operands; if no channel-consistent cycle exists, the fixed chunk layout itself is disproven. This check publishes diagnostic candidates only. It must not select new arithmetic or publish input readiness.

The minimised diagnostic manifests point at original native tensors; no tensor is duplicated. Outputs/masks remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_channel_diagnosis_1114fk/`. CLI/Python3.9 grammar and personal SDK0GPU/8CPU/64GB serialization pass; actual CPU owner98847 is submitted for this check. Independent expert checks continue steps0–14 in owner23846. Both CPU owners remain active; terminal/source release is pending. NativeGPU92247 has completed all three expert-replicas windows and is proceeding to TP2 windows;355 sources remain frozen.


The independent expert window is now **PASS**: all15 steps /5760 boundaries re-read from the actual reports, with per-report SHA256 recorded in `qwen_expert_window0_independent_ready_1115a.json`. Owner23846 exit0 was consumed; `ended_owner_verification_1115a.json` independently verifies Succeeded/containerexit0/restart0, creator/image/localNFS and13 unchanged source hashes, releasing that reader. Local/cloud one-collective diagnostic SHA256 also matches.

The fixed chunk-layout diagnostic is now **PASS as diagnosis**: actual CPU job `exp-1115-000040-654380` / owner98847 ran the existing inspectors over four original input/output pairs in44.689750seconds. Every native input/output integrity check passed; all82,130,432 elements have at least one exact addition-tree candidate. Channels0–14 uniquely support `[0,1,2,3]`; channel15 supports `[0,1,2,3]` and `[0,2,1,3]`. Their intersection is uniquely `[0,1,2,3]`. The old `[0,1,3,2]` is unsupported by every channel. The full retained diagnosis is `qwen_window0_fixed_channel_diagnosis_1115b.json`.

This disproves reusing the old group cycle on the new native operands while retaining the old chunk parameters. It does not identify the executed physical NCCL algorithm or assert that the other DP group or later steps use the same arithmetic. Owner98847 exit0 was consumed and `ended_owner_verification_1115b.json` independently verifies Succeeded/containerexit0/restart0/creator/image/localNFS and9 unchanged source hashes, releasing that reader.

Next CPU owner21287 uses the existing inspector on group `[4,5,6,7]` atstep0. A candidate schedule may be formed only if each full group has exactly one cycle common to all its channels under the unchanged chunk parameters. It uses the existing schedule fields and replay arithmetic. The original rejected schedule remains unchanged. The existing full-window qualifier then checks all480 native payloads;steps1–14 are held out from cycle derivation. Readiness is published only after all480 comparisons are exact; passed960 pipeline tensors and5760 expert boundaries are reused. Exact worker: `/data/ycfeng/tmp/megatron-qwen-window-ready-worker-1115c.py`; launcher: `/data/ycfeng/tmp/megatron-qwen-window-ready-launch-1115c.py`; personal SDK serialization is0GPU/8CPU/64GB. Actual full-window qualification remains pending.
