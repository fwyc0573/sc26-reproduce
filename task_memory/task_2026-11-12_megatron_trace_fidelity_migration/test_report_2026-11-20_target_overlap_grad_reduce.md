# Target `--overlap-grad-reduce` CPU and Runtime Preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Re-ran the selected regression suites and 16-case bucket probe; verified and enforced the CPU-only local fallback boundary. |
| 2026-11-20 | Recorded the target overlap-gradient-reduction CPU/runtime regression and gradient-bucket probe. |

## Result and scope

The B.3 CPU/runtime preflight passes. The pinned target gradient-bucket methods preserve overlap calls, coalescing, gradient scaling, CUDA-ready-event waits, padded transport sizes, and participant metadata across 16 fixture cases. The related target profiler and overlap-schema regressions also pass (`40 passed`).

This report qualifies the reachable target API and the existing capture/parser seam. It does not qualify GPU overlap timing, native/fake overlap intervals, communication slowdown, complete finalization behavior, or simulator accuracy. No GPU job was submitted for this slice.

## Runtime and source identity

- Target source: `/data/ycfeng/tmp/megatron-target-685fb8b`
- Target commit: `685fb8bd970185e9ac3283fe32a5d6667bf4b268` (`core_v0.20.0`)
- Python executable: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Apex: present
- Transformer Engine: `2.20.2`
- `amp_C`: unavailable (`ModuleNotFoundError`)
- CUDA visibility: empty for the CPU checks

The target and worktree both expose the namespace package `megatron`. A complete `PYTHONPATH` replacement would select the wrong profiler/CMD seam for these tests. The checks therefore use the existing mixed boundary: target modules are imported from the pinned target source, while the worktree profiler/CMD modules and simulator are loaded explicitly where the B.3 capture contract requires them. This is an import-boundary constraint observed from the repository layout, not a production behavior change.

## Required fallback boundary

The target optimizer and gradient-clipping modules import `amp_C` unconditionally, but the qualified runtime has Apex and Transformer Engine without the `amp_C` extension. The current worktree adds a local PyTorch fallback in:

- `megatron/core/utils.py`
- `megatron/core/optimizer/optimizer.py`
- `megatron/core/optimizer/clip_grads.py`

The fallback keeps the existing `amp_C.multi_tensor_l2norm` / `multi_tensor_scale` and Apex-applier call shapes through a `SimpleNamespace` adapter. It performs the required local tensor norm and paired scaling operations for CPU/runtime qualification. It does not install or fake a CUDA extension, change target source files, add arbitrary scaling, or claim GPU performance equivalence. The fallback warning is visible in the test output.

## Commands and acceptance evidence

### Related target tests

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
PYTHONPATH=.:/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/megatron-sim-engine \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider \
tests/unit_tests/test_trace_ddp_grad_overlap_args.py \
tests/unit_tests/distributed/test_ddp_overlap_trace.py \
tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py \
tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py \
tests/unit_tests/profiler/test_optimizer_scalar_trace.py \
tests/unit_tests/profiler/test_native_compute_scopes.py
```

Expected: all selected argument, DDP overlap, scaling, CMD schema, optimizer scalar, and compute-scope regressions pass. Actual: `40 passed, 21 warnings in 5.14s`. Result: **PASS**.

Warnings were existing PyTorch/package deprecations plus the explicit local Apex/`amp_C` fallback warnings. No test failure was suppressed.

### Target gradient-bucket probe

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
PYTHONPATH=.:/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/megatron-sim-engine \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
tests/integration/megatron_fidelity/probe_target_gradient_buckets.py \
--target-source /data/ycfeng/tmp/megatron-target-685fb8b \
--output /data/ycfeng/tmp/target_gradient_buckets_b3_resume_20261120_retry.json
```

Expected: all target bucket transport and parser assertions pass, including overlap on/off, metadata-only/scaling, singleton/two-member groups, coalescing, ready-event waits, launch/completion ordering, participant matching, and padded bucket byte sizes. Actual: `TARGET_GRADIENT_BUCKETS_PASS 16`; the output reports `execution_completed=true`, `passed=true`, `16` cases, `8` overlap-on cases, and `8` metadata-only cases. Result: **PASS**.

The probe records two native bucket transport calls and one coalescing wait per case. Synchronous cases expose two bucket sub-operations to the parser with the expected 24-byte and 40-byte FP32 transport payloads. Overlap cases preserve native async invocation, ready-event waits, scaling, and handle completion while intentionally leaving the collective metadata under native overlap behavior.

## Verification limits and next route

The following remain unqualified:

- GPU native overlap intervals and overlap slowdown;
- matched native/fake `--overlap-grad-reduce` timing;
- complete gradient-finalization collectives and distributed numerical outcomes;
- simulator prediction of overlapping collectives and compute;
- full-model functional execution.

The next B.3 action is to prepare the smallest bounded native/fake overlap-on workload after CPU admission, record bucket layout plus launch/completion/wait order, and inspect the resulting overlap intervals and attribution. B.4 full-model functional entry qualification is independent and remains pending. The strict Qwen B.2 Q6 failure remains unchanged and is not reclassified by this CPU preflight.

## Follow-up Boundary Verification

The following checks were run after adding an explicit CPU-device boundary to `local_multi_tensor_applier` in `megatron/core/utils.py`.

### Selected target regressions

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=.:/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/megatron-sim-engine /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/test_trace_ddp_grad_overlap_args.py tests/unit_tests/distributed/test_ddp_overlap_trace.py tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py tests/unit_tests/profiler/test_optimizer_scalar_trace.py tests/unit_tests/profiler/test_native_compute_scopes.py
```

Expected: all six selected suites pass. Actual: `40 passed, 21 warnings in 5.65s`. Result: **PASS**.

### Target bucket probe

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=.:/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/megatron-sim-engine /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/probe_target_gradient_buckets.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/target_gradient_buckets_b3_resume_20261120_final.json
```

Expected: all 16 fixture cases pass. Actual: `TARGET_GRADIENT_BUCKETS_PASS 16`; the JSON reports `execution_completed=true`, `passed=true`, and 16 cases. Result: **PASS**. The task-local `target_gradient_buckets_b3_resume_20261120.json` retains the earlier complete case records; the fresh rerun JSON remains in `/data/ycfeng/tmp`.

### Local fallback device boundary

The pinned interpreter executed a short assertion check that applies the local scale and L2-norm implementations to CPU tensors, then passes a `meta` tensor through the adapter and expects the CPU-only `RuntimeError`. Expected: both CPU results match exactly and non-CPU input is rejected. Actual: `CPU_FALLBACK_PASS python=3.12.13 torch=2.11.0+cu130 cuda_devices=0`. Result: **PASS**. This confirms the local guard and CPU path only; CUDA execution and performance remain unqualified.
