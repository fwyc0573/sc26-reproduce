# Target Dense Native Fused Softmax Runtime

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Qualified the missing official profiler header, unchanged native softmax build and identical actual-shape CPU loop; removed unused objects and prepared the successor. |
| 2026-11-15 | Preserved first-forward GPU failure, CPU availability reproduction and native build's missing profiler header. |

Target remains core_v0.20.0 /685fb8bd970185e9ac3283fe32a5d6667bf4b268, Apex575968bc and Python3.12.13/Torch2.11.0+cu130. Configured native Dense remains FP16/TP1/PP2/DP2 with hidden4096,32heads,sequence256,masked_softmax_fusion=True. No native kernel or training flag is changed.

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| exp-1115-035004-724641 native training | 60rank-steps,40measured coarse samples | GPU model construction completes; first local attention availability call imports absent scaled_masked_softmax_cuda | FAIL |
| Personal identity/terminal1115dr/dt | Creator,image,NFS,excluded Dense node,terminal,unchanged hashes | 1808unchanged hashes,Failed/container1/restart0,node0535,owner39909exit1consumed/released | PASS |
| Failure collector1115dw | Eight exact-object sources | All8 complete successfully; manual initiating actor/reason UNKNOWN | PASS for coverage |
| Configured CPU availability1115du | Actual native shape(1,32,256,256) is eligible for configured causal fused softmax | Same ModuleNotFoundError as GPU | FAIL,reproduced |
| Native CPU softmax build1115dv | Unchanged Apex masked/upper-triangular declarations compile/import | C++ frontend compiles; CUDA compile fails on missing cuda_profiler_api.h | FAIL,SDK prerequisite |

Original cloud files: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_1115dq/{native.log,business.json}`. Selected business and failure coverage are target_dense_native_failed_business_1115dq.json and target_dense_native_failure_rca_1115dw.json. Native target initialize._compile_dependencies prepares dataset helpers only; FusedScaleMaskSoftmax's eligible shape calls get_batch_per_block from scaled_masked_softmax_cuda before causal forward selects scaled_upper_triang_masked_softmax_cuda. Both native extension declarations exist in the same pinned Apex setup. These are actual required branches, not new kernel choices.

CPU red command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_fused_softmax.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --constructor-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_model_constructors_cpu_1115dp.json --world-size 4 --output /data/ycfeng/tmp/megatron-target-softmax-red-1115du.json
```

CPU build command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/prepare_target_weight_gradient.py --apex-source /data/ycfeng/tmp/megatron-apex-575968b/apex-575968bc1f9127ccd61003a681472a83af4ff1a1 --build-directory /data/ycfeng/tmp/megatron-softmax-build-1115dv --cuda-arch 9.0 --build-jobs 2 --extensions scaled_masked_softmax_cuda scaled_upper_triang_masked_softmax_cuda --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_softmax_extensions_cpu_1115dv.json
```

Both red evidence and first build are preserved in target_fused_softmax_red_1115du.json and target_softmax_build_header_failure_1115dv.json,with exact log/setup SHA. The build uses the existing native CUDA13 include/library recipe and source/options. Compiler error is fatal error:cuda_profiler_api.h:No such file or directory. Next repair the missing CUDA13 SDK header component on CPU,then import and actual configured kernel-availability checks. No successor is submitted while dependency preparation is incomplete. GPU arithmetic,complete native training,matched fake/state and formal timing remain unqualified.


The header repair and native CPU build are complete. The installed `nvidia-cuda-profiler-api==13.0.85` header matches the CUDA13.0.2 official redistributable archive byte for byte. `target_cuda_profiler_header_cpu_1115ed.json` retains manifest/archive/header identities and the successful installation log. Runtime remains Python3.12.13, Torch2.11.0+cu130, TE2.20.2 and Triton3.6.0. Native Apex source, CUDA kernel flags and `masked_softmax_fusion=True` are unchanged.

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Missing CUDA SDK component | Installed header equals official CUDA13 archive | Header SHA256 `bb8e03c217df1309ccfe3249c4fac1bcd577bdcff5c65944217548195204118e`, byte equality true | PASS |
| Native CPU build/import1115ef | Both configured declarations compile/link and expose native symbols | Owner93741 exit0; masked11,568,680bytes, causal13,413,328bytes; forward/backward and availability symbols present | PASS |
| Identical CPU red loop1115eg | Actual Dense `(1,32,256,256)` is eligible without changing fusion | Owner69480 exit0; causal_kernel_available=true, batch_per_block=4, both native forward/backward imports callable | PASS |
| Current Dense source1115eh | Existing capture continues with original frozen sources | Personal API Running; all366 hashes unchanged; node0195 | PASS for identity only |
| Native successor AST/SDK1115ei/ej | Single replica,4H800/32CPU/256000Mi,codesign, excludes live Dense node | AST and SDK dry-run exit0; requested limits/requests match, combined allocation5<=8 | PASS for preparation only |
| Task-only cleanup1115ek | Remove unused objects without changing protected source/runtime/input | 8files,37,176,012bytes removed;552 protected hashes unchanged | PASS |

The first submission dry-run was launched concurrently with the status file writer it depended on and failed with `FileNotFoundError`. The same dry-run passed after the writer completed, in sequence. A subsequent one-off inspection compared SDK resource strings with integers; the inspection was corrected to the actual payload strings. Neither failure created an RJob or changed resources. Both are retained in `target_dense_native_preflight_1115ei.json`.

CPU installation and resumed build commands:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pip install --no-deps --no-cache-dir nvidia-cuda-profiler-api==13.0.85
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/prepare_target_weight_gradient.py --apex-source /data/ycfeng/tmp/megatron-apex-575968b/apex-575968bc1f9127ccd61003a681472a83af4ff1a1 --build-directory /data/ycfeng/tmp/megatron-softmax-build-1115dv --cuda-arch 9.0 --build-jobs 2 --extensions scaled_masked_softmax_cuda scaled_upper_triang_masked_softmax_cuda --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_softmax_extensions_cpu_1115ef.json
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_fused_softmax.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --constructor-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_model_constructors_cpu_1115dp.json --world-size 4 --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_fused_softmax_green_1115eg.json
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-launch-1115ei.py --dry-run
```

Selected CPU logs remain `/data/ycfeng/tmp/megatron-softmax-build-1115ef.log` and `/data/ycfeng/tmp/megatron-target-softmax-green-1115eg.log`. The existing preparation script now classifies required symbols in one `EXTENSION_SYMBOLS` table, covering the three previously required extensions and the two newly demonstrated softmax dependencies. No non-causal-only extension or unused kernel is added.

The original first-forward GPU failure is not rerun. Reuse passed normalization, constructor, bootstrap, input and historical GPU weight-gradient evidence. The successor performs actual GPU native training; CPU eligibility does not establish softmax arithmetic, complete training, communication attribution, fake/state equality or formal timing accuracy. Large traces remain in personal cloud storage. The420MB shared initialization input remains required and is retained.
