# Dense B Fit and DDP Execution Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Preserved the initial fit failure, passing DDP regressions, and build-interpreter RCA. |
| 2026-11-12 | Recorded successful helper repair, empty-evaluation sampler failure, and its CPU reproduction. |
| 2026-11-12 | Archived successful fit and four-rank workload audit; recorded unmatched work and gradient state. |
| 2026-11-12 | Verified restored mixed-precision preparation and initial shared-weight replay on four H800s; retained remaining workload failures. |

## Scope and Expectations

Qualify the approved dense GPT configuration before formal 5-warmup/10-measured/3-repetition comparisons. This run checks execution and memory fit; it does not qualify timing accuracy. The two native training steps must execute on TP1/PP2/DP2 with four microbatches per step; fake rank0 must execute one warmup and one profile iteration without actual distributed collectives.

The DDP fix separates fake execution from active timing. Trace off, warmup and NVTX-only fake execution must bypass both all-reduce and reduce-scatter while preserving launch state. Existing training setup sets the independent `CMD` profile sign before model construction and warmup. `_get_trace_enabled_cmd` uses the existing timing predicate.

## Environment and Commands

Source: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`. Worker interpreter: `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18, Torch2.1.2, CUDA12.1; same image digest as `runtime_probe_megatron_env.json`. Job `exp-1112-192850-442534`, creator `i-fengyicheng`,4 H800/codesign,32 CPU/256GB, local NFS100.96.128.195. Exact native/fake argument vectors are in `old_dense_fit_1112a.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-fit-1112a-launch.py
/opt/conda/envs/megatron_env/bin/python -m pytest -q tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py --junitxml=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112a/scaling_regressions.xml
python3 tests/integration/megatron_fidelity/old_dense_fit.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112b --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_fit_1112b.json --dry-run
```

## Results

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Affected high-level suite1112b | No failures |44/44 passed,6.845s; platform/replica Succeeded,exit0/restart0 | PASS |
| Updated scaling fixture in dense fit1112a | Both collective variants disabled outside timing |9/9 passed,7.586s | PASS |
| Native dense execution1112a | Model construction and two complete steps | Dataset helper compilation failed before construction | FAIL |
| Fake execution1112a | One warmup and one profile iteration | Not reached | NOT RUN |
| Host fit dry-run after PATH repair | Exact vectors parse without GPU imports | Exit0,Python3.10.6; `/data/ycfeng/tmp/megatron-dense-fit-1112b-dryrun.json` | PASS |

Original error: `/opt/conda/bin/python3: No module named pybind11`; `helpers.cpp:11:10: fatal error: pybind11/pybind11.h: No such file or directory`. The dataset Makefile invokes `python3` and `python3-config` by PATH. Selecting the absolute training interpreter did not select those build commands. Ranks1–3 then reported NCCL-store `Connection reset by peer` after rank0 exited; this is a consequence in the observed sequence, not evidence of an independent NCCL root cause. The fit wrapper now prepends its interpreter directory to subprocess PATH and records resolved build interpreters. No dependencies or model fields changed.

Native rank0 exit1 was observed at11:33:12Z; worker command exit1 at11:33:13Z; platform Failed and critical-task cleanup at11:33:17Z; launcher stop afterward at19:33:18+08:00. Exact job/replica evidence is `old_dense_fit_1112a_rca.json`. Six source queries succeeded, both all-operation audit reads timed out after25s, existing DeepScan count0. Initiating manual stop actor/reason/request time remain UNKNOWN. Returned evidence contains no positive OOM/preemption finding; this limited coverage does not exclude unobserved incidents.

## Evidence and Limits

Raw native log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112a/native.log`; selected local raw copy: `/data/ycfeng/tmp/megatron-dense-fit-1112a-native.log`. Original cloud logs and report remain intact. No predicted/actual model durations or absolute/relative errors are available. The repaired build PATH still requires actual worker confirmation and complete native/fake execution.

## Iteration1112b: Build Repair Confirmed; Sampler Configuration Failure

Job `exp-1112-193654-005997` used the same image/source/resources. Helper compiled with the prescribed Megatron interpreter's pybind11 include path in8.223s; fused kernels loaded in1.878s. Model constructed:3,432,325,120 parameters per PP shard. DDP scaling module again passed9/9. Thus the previous build-interpreter repair is PASS. Native workload failed at dataloader setup with `AssertionError: no sample to consume: 0`; fake was not reached. Platform/replica Failed,container exit1/restart0. Exact evidence: `old_dense_fit_1112b.json`, `old_dense_fit_1112b_rca.json`.

CPU Python3.10.6 executed the unchanged AST of `get_train_valid_test_num_samples` and `MegatronPretrainingRandomSampler.__init__`. With train_iters2/GBS8/eval_interval100000, eval_iters0 gives sizes(16,0,0) and reproduces the actual assertion; eval_iters1 gives(16,8,8) and all sampler constructors pass. This is the reached constructor path, not full dataset/runtime qualification. The input now uses eval_iters1; inspection of the old pretrain/train entry shows no evaluation invocation, so native training remains two steps and16 training samples. Fit1112c preserves source/image/model/topology and uses a new cloud output directory.

First1112b native failure observed at11:38:07Z. Original log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_fit_1112b/native.log`. Six RCA reads succeeded; both audits timed out25s; DeepScan count0. No model timing, weight/optimizer identity or accuracy pass is available.

## Iteration1112c and Work1112a: Execution PASS; Workload Qualification FAIL

Fit `exp-1112-193954-713351` completed the native two-step and fake rank0 warmup/profile workloads; every command returned0. Work audit `exp-1112-194701-226668` completed native ranks0–3 then sequential fake logical ranks0–3; every command returned0. Both used four H800/codesign, the same image and mounted local source, and both launcher processes reported succeeded. Exact terminal snapshots are `old_dense_fit_1112c_terminal.json` and `old_dense_work_1112a_terminal.json`. The work audit copies input tensors to CPU and is not a timing oracle.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-fit-1112c-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-work-1112a-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-dense-terminal.py
```

| Work qualification | Expected | Observed | Status |
| --- | --- | --- | --- |
| Parameter names/shapes/dtypes, each corresponding rank | Exact match | All four match | PASS |
| Forward/backward counts per complete step | Native4/4 and fake4/4 | Native4/4, fake1/1, both observed rounds | FAIL |
| Finite gradients and consistent optimizer decisions | Finite gradients, matching success/skip | All native norms NaN, updates still successful; fake ranks0/1 finite1174–1204, ranks2/3 zero, updates successful | FAIL |
| Loss scaling | Same configured semantics | Both report4294967296; native grad_scale_func set, fake unset | FAIL |
| Step/microbatch input identity | Profile input matches corresponding complete native step | Fake warmup matches native step0/microbatch0; fake profile matches step0/microbatch1 rather than step1/microbatch0 | FAIL |

Some random inputs repeat within native step0, so fingerprints can have multiple matching indices. `old_dense_work_1112a_result.json` preserves all matches and uses step ordinals; mutable Megatron `args.iteration/current_iter` alone do not identify native steps. Shape agreement does not establish initial weight, optimizer, activation or gradient identity. Native nonfinite gradients are not attributable to timers from this audit.

Raw audits remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_work_1112a/{native_audit,fake_rank0_audit,fake_rank1_audit,fake_rank2_audit,fake_rank3_audit}/rank*.json`; selected raw local copies are `/data/ycfeng/tmp/megatron-dense-work-1112a-evidence/`. Command vectors and GPU identities are in `old_dense_work_1112a.json`. No model timing error or accuracy PASS is claimed. Multiplying the fake whole iteration by4 would incorrectly multiply the optimizer occurrence.

## Work1112b: Model Confirmation of Minimized Causes

Job `exp-1112-200544-974918` repeated the same two native steps and four sequential fake rank workloads under the original training implementation. Actual per-rank initial shared weights are norm290 for native ranks0–3 and fake ranks0/1, norm0 for fake ranks2/3. Native and fake optimizer callbacks reported zero unscale invocations and zero grad-scaler updates across both rounds. Thus the disabled mixed-precision preparation and absent last-stage shared initialization are confirmed in the actual approved model, beyond the CPU minimized path. Every business command returned0; terminal status is archived separately.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-work-1112b-launch.py
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-probe-training-state.py
```

Selected values are in `old_dense_work_1112b_result.json`; cloud raw audits are under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_work_1112b/`. CPU production-method probe `old_training_state_original.json` verifies unscaled finite gradients remain[8,-4] at loss scale4 and nonfinite gradients still update. It also executes actual LanguageModule initialization with mocked placement/single-rank identity collective and real CPU autograd, producing head norm0 and input-gradient norm0. The explicit finite-unscale assertion fails as expected. CPU Torch2.11.0 is used only for this minimized arithmetic, not qualified as the target runtime.

Correct native nonfinite handling must skip updates. Correct fake shared initialization must use the matching first-stage initial weight and reload FP32 main parameters; retaining an arbitrary independently initialized output head cannot establish shared-weight identity. Complete microbatch accumulation, logical scaling and native replay remain separate unfinished acceptance prerequisites.

## Work1112c/1112d: Two Training-State Corrections Verified

Job `exp-1112-201710-226224` failed in the affected suite: 50 passed, 3 failed, 7.650 seconds. New unscale tests used CPU tensors; image Torch 2.1.2 does not implement that AMP operation on CPU. Native/fake audits were not reached. Only test tensors were corrected to CUDA. Worker exit1 at12:17:41Z preceded critical-task cleanup/Failed at12:17:43Z. Selected RCA is `old_dense_work_1112c_rca.json`; raw collector output is `/data/ycfeng/tmp/megatron-work1112c-rca/`. Six queries succeeded; both audit queries timed out after15s; existing DeepScan count0. Initiating manual-stop actor/reason/time remain UNKNOWN. No OOM/preemption finding is inferred.

Corrected job `exp-1112-201951-282928` used four H800/codesign and the unchanged image/interpreter/local worktree mount. The suite passed **53/53, no failures/errors/skips, 7.426 seconds**. Native plus all four fake rank commands returned0. Personal Python API verifies creator `i-fengyicheng`, local NFS `100.96.128.195:<worktree>:<worktree>`, platform/replica Succeeded, container exit0/restart0, node `gpu-h800-0086`. Four H800 identities and exact vectors are in `old_dense_work_1112d.json`; terminal proof is `old_dense_work_1112d_terminal.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-work-1112d-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-work-1112d.py
```

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Real AMP unscale regression | Finite [8,-4] at scale4 -> [2,-1]; NaN/Inf skip optimizer/copy/clip | All CUDA cases and unscaled BF16 case passed | PASS |
| Native unscale/scaler preparation | Once per complete step; nonfinite gradients skip update | All four ranks: totals1,2; scaler flags[True,True]; update_successful=False | PASS |
| Fake last-stage initial shared weight | Corresponding first-stage initial weight, not zero | Ranks2/3: norm0 before replay ->290 afterward; first16 values match first stages | PASS |
| Fake FP32 main parameters after replay | Full tensor equality with model.float() | True on all four fake ranks | PASS |
| Complete native/fake work | Four F/B each and consistent optimizer decision | Native4/4+skip; fake1/1+update | FAIL |
| Fake loss-scale semantics | Same configured scaling as native | grad_scale_func unset; fake unscaled norms about2.73e-7–2.80e-7 on first stages,2.97e-8–3.72e-8 on last stages | FAIL |

Selected audit values are in `old_dense_work_1112d_result.json`; raw audits and JUnit remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_work_1112d/`. Native starts at the unchanged default loss scale2^32; its second nonfinite step lowers the scale to2^31. Restoration fixes optimizer preparation, not finite reference qualification. Full gradient/state equality, microbatch replay, and timing errors remain unverified. No predicted/actual timing values are produced by this tensor-copy audit; relative timing error is unavailable.
