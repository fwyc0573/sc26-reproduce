# Native Qwen Forward Scalar Attribution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Preserved actual first-call projection and all measured first-profile forward attribution evidence. |

## Expected Behavior

Attribute CUDA launches inside the actual native wm/sd_mixed_forward_step call to its one observed forward CMD UID while retaining inner compute/comm/replay scopes. Multiple/missing UID owners must remain unresolved. Preserve complete GPU intervals and all kernel/memory activities; do not classify by kernel name/size. This is independent analysis of the existing coarse forward operation.

## Actual Projection and Candidate — PASS for the Selected Mechanism

Raw SQLite: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_nvtx_controls_1113f/expert_replicas_repetition0_nvtx.sqlite`. Retained actual projection: `tests/integration/megatron_fidelity/fixtures/native_qwen_forward_scalar_activities.json`.

Command:

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-native-forward-check-1113h.py
```

Python3.10.6; stdlib SQLite, existing parser/summarization functions. Actual first native call24030253852–24066491471ns contains one model CMD24031138236–24066338937ns, UIDcmd-d42ecadb7cfa. Scalar launches after the model CMD close are enclosed by this actual forward call and Torch aten::mul/aten::div ranges.

| Quantity in selected projection | Original | Candidate | Result |
| --- | ---: | ---: | --- |
| Activities retained |5|5|PASS|
| Unknown activities |3|0|PASS|
| Compute active ms |0.005440|0.009120|PASS, includes2 kernels+copy|
| Communication active ms |0.317279|0.317279|PASS, unchanged|
| Ambiguous-forward unknown activities |3|3|PASS, refused|

Original projection is unqualified; candidate qualifies only this selected projection. Evidence: `old_qwen_native_forward_projection_check_1113h.json`. Candidate source/patch remain `/data/ycfeng/tmp/megatron-qwen-native-forward-attribution-candidate-1113h.py` and `.patch`; production analyzer remains unmodified during its four-file freeze.

## All Measured Unknown Activities in the First Profile — PASS for Ownership Audit

```bash
timeout 60s ssh shai-ycfeng 'python3 -' < /data/ycfeng/tmp/megatron-qwen-native-first-forward-coverage-1113h.py > /data/ycfeng/tmp/megatron-qwen-native-first-forward-coverage-1113h.json
```

Read-only cloud analysis used the exact candidate ownership block and existing parse/interval-merge functions, retaining one JSON step object at a time. Input1415999060bytes and final size/mtime unchanged. All120 unique rank-step identities match8 ranks x15steps. Within the fixed5warmup/10measured contract, every1920 unknown activity across80 measured samples has one actual forward call/UID/rank/iteration owner. There are960 native calls but only640 measured forward envelopes have inner CMD labels because trace_start5. All measured owner identities pass.

Maximum added active computation is0.032640ms per measured rank-step, or0.0540105533% of its original active total. This small missing contribution is a coverage defect; it does not establish material fake timer bias. Phase unions and every sample are in `old_qwen_native_first_forward_coverage_1113h.json`.

An initial attempt correctly rejected an unlabelled initialization kernel in warmup0; the ownership audit was then scoped to the already agreed measured interval. No measured sample was trimmed. Original first-profile results stay unqualified and unchanged. This audit does not replace a full production reanalysis; the other five profiles, complete reference qualification, matched fake/native state and5%/10% acceptance remain pending.
