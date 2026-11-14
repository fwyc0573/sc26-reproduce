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
