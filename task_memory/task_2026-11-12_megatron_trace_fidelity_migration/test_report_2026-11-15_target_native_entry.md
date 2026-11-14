# Target Native Entry Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Native Dense completes60rank-steps/480measured coarse operations; independent GPU/source release passes after softmax repair. |
| 2026-11-15 | Verified the same-image native Triton link cause/fix and prepared the unchanged four-H800 training successor. |
| 2026-11-15 | Recorded actual four-H800 native arithmetic PASS, training initialization FAIL, independent source release and zero-GPU link diagnosis. |
| 2026-11-15 | Added exact full-size fusion constructor identity and four-H800 serialized submission checks. |
| 2026-11-15 | Recorded native CPU dataset, coarse seam checks, required fusion build and cleanup; GPU training remains pending. |

Target: `core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. Branch: `trace-fidelity-native-mp-analysis`, baseline `85b72fd`. Python: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130, TE2.20.2. Temporary files, logs and caches are under `/data/ycfeng/tmp`; GPU artifacts will remain in the personal cloud volume.

## CPU input preparation — PASS

Exact command:

```bash
RANK=0 WORLD_SIZE=4 TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/capture_target_native.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-core020-dense-ready-1115bw --warmup-steps 5 --timing-mode on --prepare-only --num-layers 32 --hidden-size 4096 --ffn-hidden-size 16384 --num-attention-heads 32 --seq-length 256 --max-position-embeddings 2048 --micro-batch-size 1 --global-batch-size 8 --train-iters 15 --lr 0.00015 --min-lr 0.00001 --lr-decay-iters 320000 --lr-decay-style cosine --weight-decay 0.01 --lr-warmup-fraction 0.01 --clip-grad 1.0 --fp16 --mock-data --dataloader-type cyclic --tokenizer-type NullTokenizer --vocab-size 51200 --make-vocab-size-divisible-by 128 --log-interval 1 --eval-iters 1 --eval-interval 100000 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 --transformer-impl local --data-cache-path /data/ycfeng/tmp/megatron-core020-dense-cache-1115bs
```

Expected: unchanged native parser/config/runtime services pass; 4 microbatches; two exact C++ helper outputs; every required input has sequence shape256, vocabulary range[0,51200), and finite masks. Actual: PASS for120train/8valid/8test samples. Native full-epoch capacities are266368/266248/266746; requested sample count is a lower bound on available capacity. Cache files were built on CPU and subsequently loaded by the same native provider. LocalSpecProvider selected `WrappedTorchNorm` through its native availability rule. Evidence: `target_native_cpu_ready_1115bw.json`; raw log `/data/ycfeng/tmp/megatron-core020-dense-ready-1115bw.log`.

The native helper was compiled using `compile_helpers()` and the unchanged Makefile with PATH selecting the qualified Python3.12 interpreter and `python3-config`. Binary: `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/datasets/helpers_cpp.cpython-312-x86_64-linux-gnu.so`. Build log: `/data/ycfeng/tmp/megatron-target-helpers-build-1115br.log`.

Preserved preliminary errors: interactive import selected the original repository from cwd and failed on six; corrected source selection avoided an unrelated package install. The first complete entry command lacked WORLD_SIZE4 and failed native world/PP divisibility. Native pybind helper requires seven explicit arguments; C++ defaults are not exposed. The first dataset assertion incorrectly equated requested samples with full-epoch capacity. These are CPU preparation errors; no GPU was allocated for them.

## Native coarse seams — PASS within CPU limits

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/megatron-target-capture-cpu-1115ca.json
```

Actual: all four off/on × first/last-stage cases pass. Each executes native CPU forward/loss/backward with4F/4B/1root optimizer and one finalization. Trace-off emits zero operations; trace-on emits10first-stage or14last-stage operations, including4last-stage loss records. Native function and instance methods are restored. Serialization uses the existing CMD representation; global parent/event subop modes are explicit. Backward reuses CMD autograd provenance.

Evidence: `target_capture_cpu_1115ca.json`; raw log `/data/ycfeng/tmp/megatron-target-capture-cpu-1115ca.log`. CUDA events are synthetic, and the step body is a CPU fixture. This does not verify GPU timing, distributed schedule execution, communication attribution, or remote operand correctness. The incomplete synthetic Clock initially caused a missing-duration failure; the failure was preserved and its required synchronize interface was corrected.

## Required native weight-gradient extension — CPU build/import PASS

Actual Dense config has `gradient_accumulation_fusion=True`, and target ColumnParallelLinear refuses that configuration when `fused_weight_gradient_mlp_cuda` is unavailable. Apex source is fixed at `575968bc1f9127ccd61003a681472a83af4ff1a1`. Only the native CUDAExtension declaration and its unmodified sources are built; Apex LayerNorm is not installed or substituted.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/prepare_target_weight_gradient.py --apex-source /data/ycfeng/tmp/megatron-apex-575968b/apex-575968bc1f9127ccd61003a681472a83af4ff1a1 --build-directory /data/ycfeng/tmp/megatron-weight-gradient-build-1115bx --cuda-arch 9.0 --build-jobs 2 --output /data/ycfeng/tmp/megatron-weight-gradient-build-1115cc.json
```

All three objects compiled unchanged. Initial link failed `cannot find -lcudart`: the CUDA13 wheel supplies `libcudart.so.13`, without the unversioned development name. A build-local `libcudart.so` link and library directory allowed linking the existing objects; Ninja reported `no work to do`. Final import and both native wgrad entry points pass. Logs: `/data/ycfeng/tmp/megatron-weight-gradient-build-1115bx.log` and `/data/ycfeng/tmp/megatron-weight-gradient-build-1115cc.log`. GPU arithmetic and full model training remain pending.

## Cleanup and current Dense reader

Removed457task-created target bytecode files,9,218,386bytes,76empty bytecode directories and2empty failed readiness directories. Preserved source, compiled helper, runtime and required inputs. Evidence: `target_bytecode_cleanup_1115cb.json`.

After merge, all366 Dense frozen source hashes matched. Personal API1115br confirms Running, pinned image, local NFS and restart0. Independent cloud1115bt confirms rank2 repetition0off/on/nvtx captures and nvtx export returned0; on_nvtx was still running. Launcher4294 remains alive. Full24captures, same-CMD activity/CPU scheduling, formal timing and source release are pending. Historical forward7.121255760% and default step15.589188276% failures are retained.

## Full-size native constructor and submission preparation — PASS within CPU limits

Exact CPU command: `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/tmp/megatron-target-fusion-constructor-1115cd.py`. Actual native QKV constructor passed with weight shape[12288,4096], FP16, gradient_accumulation_fusion=True and initial_loss_scale128. Extension size10,578,496bytes, SHA256`cc62fc70cfa64926a3f5f5baa1ce5b9b6c99028b89a23f95d9f6cb7f0699aa1f`. Evidence: `target_fusion_constructor_cpu_1115cd.json`; raw log `/data/ycfeng/tmp/megatron-target-fusion-constructor-1115cd.log`. No GPU arithmetic or training is inferred.

Exact submission dry-run: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-launch-1115ce.py --dry-run`. Owner46107 completed; serialized payload has4H800/32CPU/256000Mi/single replica and required node exclusion for live Dense0195. Worker/launcher AST checks passed. Output: `/data/ycfeng/tmp/megatron-target-dense-dry-run-1115ce.json` and `.log`. This is a single-node four-device native training qualification, so the runbook multi-node RDMA requests and eight-device replica geometry are not exercised. Actual admitted placement, creator, mounts, device arithmetic, training outputs and terminal state remain to be verified. The worker reuses all136CPU-validated inputs and the completed native extension without dependency preparation. Its one repetition of5warmup+10measured does not satisfy formal timing acceptance.

## Actual target Dense qualification — GPU arithmetic PASS; native training FAIL

Launch command: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-launch-1115ce.py`; owner13604exit1. Actualjob`exp-1115-031931-192266` ran4H800/32CPU/256000Mi/single replica/codesign onnode0256, separated from Dense0195. All4devices pass exact native FP32/FP16 wgrad accumulation. Native training fails during Triton driver extension import with `undefined symbol: cuModuleGetFunction`; no complete rank-step or timing pass. Original log remains `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_1115ce/native.log`; selected business and identity are `target_dense_native_failed_business_1115ce.json` and `target_dense_native_identity_1115cm.json`.

Personal API independently verifies creator/image/localNFS/required exclusion/restart0/Failed/containerexit1 and all1677source hashes unchanged. Reader released only after this verification. Container ended2026-11-14T19:20:56Z(2026-11-15T03:20:56HKT); later launcher cleanup03:21:00.270HKT is not the initiating failure. All8failure collector queries succeed; complete9RJob/1replica audits retained, no existingDeepScan. No manual-stop actor/reason is inferred. Evidence: `target_dense_native_failure_rca_1115ck.json`; collector command: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1115-031931-192266 --replica exp-1115-031931-192266-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-14T19:19:00Z --end 2026-11-14T19:22:00Z --timeout 45 --output /data/ycfeng/tmp/megatron-target-dense-rca-1115ck`. Raw files remain in that directory.

CPU native extension loop `/data/ycfeng/tmp/megatron-triton-link-baseline-1115cl.py` using the same mountedPython3.12/Torch2.11/Triton3.6 and compatibility library passes compilation/import on localhost, with `/usr/bin/gcc` and compatibilitylibcuda. This narrows the issue to the worker environment but does not prove which difference caused it. Hypotheses recorded before the same-image CPU run: missing libcuda ELF dependency, a different driver library, or stale compiler cache. Next zeroGPU/8CPU/32000Mi job uses freshworker-local caches, retains actualcompiler/library/symbol/ELFmetadata, and compares inherited versus native`TRITON_LIBCUDA_PATH` selection. Its actual native entry script and training configuration stay unchanged.

Cleanup:6completed task-owned fusion build files/16,908,192bytes removed after verifying all2042distinct current frozen files and finalextension identity. Source, buildsetup, originalsuccess/failurelogs, extension and inputs retained. Evidence: `target_fusion_objects_cleanup_1115ch.json`.

## Same-image Triton link RCA — PASS on CPU

Exact commands: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-triton-launch-1115cn.py --dry-run`, followed by that command without `--dry-run`. Actualjob`exp-1115-032438-827443` uses0GPU/8CPU/32000Mi/single replica/codesign and the unchanged companyimage. Owner89442exit0; independent personalAPI1115ct verifiesSucceeded/containerexit0/restart0/creator/image/localNFS and6unchanged sources before release. Independent cloudbusinessSHA matches local`ef8017bb293c159c8efc50ac9cfe0782b3d6716102024d9dc53dcea4abb3e67a`.

Both subprocesses use Python3.12.13/Torch2.11.0+cu130/Triton3.6.0, `/usr/bin/gcc`, unchangeddriver.c and freshworker-localcache. InheritednativeTritonlibrary selection prefers the image`/lib/x86_64-linux-gnu` fromldconfig; its`libcuda.so.1` resolves to595.71.05 and exposes no`cuModuleGetFunction`. The compiledextension has onlylibc inELFNEEDED and reproduces the exactundefinedsymbol. Changing only native`TRITON_LIBCUDA_PATH` to the already qualifiedcompatibilitydirectory selects580.178.04 withtheactualsymbol; the rebuiltextension hasELFNEEDEDlibcuda.so.1 andimports. Therefore anoldcache ordifferentcompiler is notnecessary for thisfailure. The library-selection hypothesis is verified. Full raw pairedresults are `target_triton_link_business_1115cn.json`; independentassertions are `target_triton_link_verification_1115cu.json`.

The existing `tests/integration/megatron_fidelity/target_runtime_probe.py` now exposes the same native driver-import check. The actual Dense worker reuses it. Local directCPUinvocation with configuredcompatibilitypath andexistingCPUcache returns `native_extension_import_passed=True`; noGPUbootstrap, dataset orfusionconstructor rerun. This check closes a demonstrated omission in runtime qualification ratherthan adding another kernel substitute.

Prepared successor `megatron-target-dense-launch-1115cv.py` retains4H800/32CPU/256000Mi/one replica/node0195exclusion and the same native Densearguments/model/timer. It binds the verifiedTritonpath and putsTriton/Inductorcaches inworker-localtmp. Launcher/workerAST andchangedSDKserializationpass. CPUprerequisite/source release passed beforeGPUsubmission. Native GPUsteps,coarserecords and matchedfake/formal/communication acceptance remain pending.


## Actual target Dense qualification1115ei — PASS for complete native work

Exact launch: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-launch-1115ei.py`. Job `exp-1115-040441-059169` uses4H800/32CPU/256000Mi/one replica/codesign, company image and current-machine NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. It runs onH800node0535, excluding live Dense0195. Runtime is Python3.12.13/Torch2.11.0+cu130/TE2.20.2/Triton3.6.0, unchanged native target685fb8b and Apex575968bc. CPU prerequisites were completed before submission; no worker package installation or repeated bootstrap/input qualification was added.

Expected:5warmup+10measured steps on each of4ranks,4F/4B/1successful optimizer/finite grad norm each step, correct10first-stage or14last-stage coarse operations per measured step, independent actual business/source/terminal confirmation. Actual: native launch return0, owner45416 exit0, platform/replicaSucceeded, containerexit0/restart0;60complete rank-steps,40measured rank-steps,480measured coarse operations. All measured durations are finite/nonnegative and last-stage loss counts are4 per step. Independent cloud verifier1115er reads all four original rank reports, matches their business SHA bindings and recomputes the distributed step maxima before the median. Business SHA is `c896261484a27b93583308ac1834dcbb53df6f0ce5bad7e872f6a7f6cf8b0038` and matches the local selected business. Independent personal read86547/1115eq confirms creator/image/NFS/admitted node exclusion/all1815unchanged source identities/terminal containers; the receipt then releases only this reader. The initialStarting device-plugin wait for spot GPUs resolved without another submission.

| Rank | Complete/measured steps | Measured coarse ops | F elapsed median(ms) | B elapsed median(ms) | Finalization elapsed median(ms) | Root optimizer elapsed median(ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 15/10 | 100 | 95.265 | 69.840 | 50.210 | 82.825 |
| 1 | 15/10 | 100 | 90.025 | 68.015 | 50.405 | 82.885 |
| 2 | 15/10 | 140 | 93.595 | 69.285 | 67.595 | 82.780 |
| 3 | 15/10 | 140 | 96.225 | 69.420 | 67.910 | 82.800 |

Last-stage loss elapsed medians are0.885/0.895ms forranks2/3. These are individual medians, not additive median totals. CMD-on distributed step median is351.03607550263405ms. There is no matched fake prediction for this current target qualification, so absolute/relative simulation errors are not yet available. Finalization includes native communication, and optimizer communication has not been attributed. This single repetition establishes complete native work and valid coarse records; it does not establish pure-compute, unperturbed-step, formal5%/10%, migrated fake/state or complete B/A acceptance.

Selected evidence: `target_dense_native_submission_1115ei.json`, `target_dense_native_business_1115ei.json`, `target_dense_native_identity_1115el.json`, `target_dense_native_identity_1115eq.json`, `target_dense_native_verification_1115er.json`. Canonical raw logs and rank JSON/text remain `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_1115ei/`. No large trace/operand file is copied to the local host.
