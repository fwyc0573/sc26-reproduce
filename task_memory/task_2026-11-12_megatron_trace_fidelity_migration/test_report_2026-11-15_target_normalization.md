# Target Dense Persistent LayerNorm Runtime

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Verified native normalization and actual stage constructors; retained failure evidence and cleaned regenerable build objects. |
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


CPU normalization repair and constructor results:

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Native normalization build1115de | Native Apex CUDA sources/options compile and required exported functions import | fused_layer_norm_cuda13,079,424bytes; fast_layer_norm18,373,032bytes; both imports/symbols pass | PASS |
| Apex Python identity1115dg | Every installed Python file equals pinned source | 116/116 exact | PASS |
| Same actual-config red loop1115dh | Native FusedLayerNorm,persist=True,hidden4096 | Same unchanged script passes,selected native FusedLayerNorm | PASS |
| First stage1115dp | Actual native Dense16layers/32persistentnorms | 3,440,181,248parameters; all native module constructors pass | PASS for construction |
| Last stage1115dp | Actual native Dense16layers/32persistentnorms and native finalnorm | 3,431,800,832parameters; TE final LayerNorm with2 CPU parameters | PASS for construction |
| Selected native optimizer imports | TE FusedAdam and TE clipping primitives remain native | transformer_engine optimizer,transformer_engine_torch L2norm/scale | PASS for imports |
| Unique successor SDK dry-run1115dq | 4H800/32CPU/256000Mi/1replica,codesign,excludeDense0195 | Exact payload and source/worker syntax pass | PASS,not submitted yet |
| Cleanup1115do | Remove only unused build products,retain live/required identities | 10files45,313,589bytes removed;366Dense hashes and required runtime/source/input hashes verified | PASS |

Exact build command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/prepare_target_weight_gradient.py --apex-source /data/ycfeng/tmp/megatron-apex-575968b/apex-575968bc1f9127ccd61003a681472a83af4ff1a1 --build-directory /data/ycfeng/tmp/megatron-normalization-build-1115de --cuda-arch 9.0 --build-jobs 2 --extensions fused_layer_norm_cuda fast_layer_norm --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_normalization_extensions_cpu_1115de.json
```

The existing builder supplies native CUDA13 compiler/include/library directories, MAX_JOBS2, the standard build-local libcudart link and worker-independent TMPDIR=/data/ycfeng/tmp. Build log: /data/ycfeng/tmp/megatron-normalization-build-1115de.log. Source/setup identities and final extension SHA256 are recorded in the build report. Installed Python recipe and exact116-file identity are in target_apex_python_install_1115dg.json. CPU install uses no-cache-dir/no-build-isolation/no-deps with CUDA_HOME set to the qualified wheel compiler and TORCH_CUDA_ARCH_LIST=9.0.

Exact constructor command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_model_constructors.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --ready-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_native_cpu_ready_1115bw.json --world-size 4 --temporary-directory /data/ycfeng/tmp --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_model_constructors_cpu_1115dp.json
```

This probe first executes the actual persistent norm constructor with CPU parameters. Full stage construction then uses two explicit native initialization overrides,use_cpu_initialization=True and init_model_with_meta_device=True,with the Torch meta allocation context. Native tied GPU embedding synchronization is deferred. TE selects CPU parameters explicitly under the CPU initialization branch. These checks prove real constructor compatibility and shapes; they do not prove GPU embedding synchronization, optimizer construction/arithmetic, remote values, gradients, full training or timing. Initial erroneous harness assertions are preserved in target_model_constructor_counter_failure_1115dj.json and target_model_constructor_device_failure_1115dk.json; their causes were verified at actual native selection/allocation lines before correction. The final run's9 source/runtime hashes match.

Successor dry-run command: bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-launch-1115dq.py --dry-run. Its worker uses the unchanged native Dense15step configuration and worker-local Triton/Inductor caches,with the verified TRITON_LIBCUDA_PATH. Existing GPU wgrad evidence is reused. Native real training and all formal comparisons remain pending.
