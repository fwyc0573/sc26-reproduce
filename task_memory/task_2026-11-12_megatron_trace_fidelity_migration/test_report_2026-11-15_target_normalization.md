# Target Dense Persistent LayerNorm Runtime

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Preserve actual GPU initialization failure, CPU constructor reproduction and native normalization preparation. |

The accepted target remains core_v0.20.0 / 685fb8bd970185e9ac3283fe32a5d6667bf4b268. Runtime is Python3.12.13, Torch2.11.0+cu130, TE2.20.2 and Triton3.6.0 under `/data/ycfeng/envs/megatron-core020-cu130`. Dense remains 32 layers, hidden4096, FFN16384, TP1/PP2/DP2, FP16, persistent LayerNorm and gradient accumulation fusion enabled.

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| exp-1115-033226-647168 native execution | 60 rank-steps,40 measured coarse rank-steps | Four-device native wgrad and Triton import pass; native model constructor fails before training | FAIL |
| Actual CPU norm constructor | Native persistent LayerNorm at hidden4096 | WrappedTorchNorm refuses persist_layer_norm=True | FAIL, reproduced |
| Independent platform/source verification1115cy | Personal creator,image,NFS,excluded Dense node,terminal,unchanged inputs | Failed/container1/restart0,1684 unchanged hashes,owner1 consumed and released | PASS |
| Failure collector1115cz | All8 native query sources retained | All8 pass; initiating manual stop actor/reason UNKNOWN | PASS for coverage |
| Native build preparation1115db/dc | Selected native declarations and generator prerequisite only | AST selector includes unrelated If blocks; NameError has_flag before compile. A failed local syntax edit led to one unchanged duplicate invocation | FAIL |

CPU red command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-target-layer-norm-constructor-1115da.py`. The exact parsed Dense configuration, native LocalSpecProvider and constructor reproduce the GPU assertion. Script/log paths and SHA256 are in `target_persistent_norm_constructor_red_1115da.json`.

Original cloud evidence: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_1115cv/{native.log,business.json}`. Selected business and native platform evidence are `target_dense_native_failed_business_1115cv.json`, `target_dense_native_failure_rca_1115cz.json` and `target_dense_native_identity_1115cy.json`. Triton actually passed on the GPU; LayerNorm is a new runtime prerequisite gap. Constructor checks cannot establish GPU arithmetic or formal accuracy.

Repair uses native Apex575968bc1f9127ccd61003a681472a83af4ff1a1 normalization CUDAExtension declarations through the existing `tests/integration/megatron_fidelity/prepare_target_weight_gradient.py`. Native source and compiler options remain unchanged. The exact generator_flag prerequisite now selects direct assignments, excluding native extension flag branches. Build1115de is in progress; CPU full-stage construction and GPU successor remain pending. No training flag or timing criterion was weakened.
