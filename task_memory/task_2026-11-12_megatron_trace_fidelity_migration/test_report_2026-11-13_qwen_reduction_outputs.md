# Qwen Native Reduced Outputs and Chunk Arithmetic

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified all eight ranks and both complete native steps with exact optimizer/model state, terminal evidence and source release. |
| 2026-11-13 | Consumed actual64payload pairs; recorded LL/SIMPLE whole-buffer results and fixed-schedule follow-up. |
| 2026-11-13 | Qualified native outputs and installed NCCL2.18.6; started CPU64-pair analysis and prepared explicit LL/SIMPLE source hypotheses. |
| 2026-11-13 | Recorded CPU exact-mask verification and the existing queued native capture; actual payload validation is pending. |

## CPU Analysis Verification

The existing `inspect_qwen_reduction_inputs.py` now verifies actual reduced payload sizes, metadata and identities. For each four-member FP32 SUM, it records different-element counts and maximum absolute differences for all fifteen binary addition trees and saves per-element candidate sets as uint16 masks. The comparison retains existing `tensor_identity` equality, including signed-zero normalization. Masks are diagnostic evidence; replay must use a source-derived chunk schedule and local/peer operands, never select arithmetic per element from the native output.

Environment: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6, Torch2.1.0+cu121, NumPy1.24.3, zero GPUs. `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`.

Direct CPU command imported `four_member_sums`, formed all fifteen candidates from FP32 vectors containing finite values, signed zeros and cancellation, verified each candidate bit against its own result, and round-tripped every mask through NumPy uint16 `.npy`. Expected fifteen distinct names and exact mask roundtrips; actual **PASS** for all fifteen. Existing signed-zero equality and separate raw fingerprints **PASS**. Python3.9 grammar and script `--help` **PASS**. Exact check command: `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-reduction-mask-cpu-check-1113ab.py`; no native-output arithmetic result is claimed.

## Native Job and Pending Checks

The existing native job is `exp-1113-222840-328883`, source `d0122b0`, launcher97968. It requests eight H800/64CPU/256GB on codesign with the fixed company image and current local NFS. Consumer `/data/ycfeng/tmp/megatron-consume-native-reduced-outputs-1113z.py` verifies21 frozen files; none changed. At14:40:09Z on November13,2026, the replica had no assigned node, `PodScheduled=False`, reason `Unschedulable`, message containing `coscheduling ... member gap 1`. The queue is `codesign-default`. This is scheduling evidence, not a worker or workload failure. Launcher remains alive; do not submit a duplicate.

After successful native business/platform/owner completion and freeze release, prepared CPU launcher `/data/ycfeng/tmp/megatron-qwen-reduced-output-validation-launch-1113aa.py` validates64 input/output pairs and persists four chunk masks under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_reduction_chunk_masks_1113aa`. Installed NCCL version, actual output identities, DP4 schedule and full fake state remain unverified.

## Verification Limits

This CPU code check does not pass formal compute or step timing, complete optimizer state, migration, B/A or final skills. Preserve the5%/10% criteria and5warmup/10measured/3repetitions.


## Native Output Capture and Actual Runtime

`exp-1113-222840-328883` **PASS**: platform/replicaSucceeded, containerexit0/restart0, launcher97968exit0. Container ran14:49:47Z–14:51:43Z on November13,2026, node0221. Exact company image, personal creator/current local NFS and eight actualH800 identities pass. All8ranks have2complete steps with8F/8B/onefinalization/oneoptimizer each;64reductions have actual input and output manifests. All21source/input hashes were rechecked unchanged before the freeze was released. Native runtime is Python3.9.18/Torch2.1.2/CUDA12.1/**NCCL2.18.6**; selected NCCL env settings remain unset and were not modified. This qualifies capture completion, not payload contents or fake state. Receipt/business: `qwen_native_reduction_outputs_submission_1113z.json`, `qwen_native_reduction_outputs_work_1113z.json`.

Independent0GPU/2CPU/8GB fixed-image query `exp-1113-224552-424241` **PASS**: node0496, Succeeded/container0/restart0/launcher20784exit0, Python3.9.18/Torch2.1.2/CUDA12.1/NCCL2.18.6, cuda_availableFalse. Exact command and validated creator/image/local NFS/terminal are in `image_nccl_runtime_submission_1113ac.json`; business `image_nccl_runtime_1113ac.json`. The same version is confirmed in the actual native GPU process. A4-minutecold-imagePulling Event preceded the CPU command; no workload failure occurred.

## CPU Payload Analysis in Progress

The local automatic continuation `/data/ycfeng/tmp/megatron-native-outputs-to-cpu-1113ad.py` waited for native success AND owner terminal, invoked the existing native consumer once, then submitted only `exp-1113-225230-290490` for64input/outputpairs. Launcher45147 stays alive. The CPU job is0GPU/8CPU/32GB on codesign, fixed image/current local NFS, node0206; container started14:57:30Z. Five source/input files remain frozen. Do not re-run a consumer that modifies the nativeZreceipt until the CPU freeze ends.

## Source-Derived Arithmetic Hypotheses

Official NCCLv2.18.6-1 source was read from primary raw GitHub URLs after the web tool returned no content. Source paths, hashes, evidence and parameter derivations are retained in `qwen_nccl_ring_source_1113ae.json`. Candidate2.18.1 does not establish the actual installed version. The actual2.18.6 `common.h` generates only LL inline CUDA entry kernels and dispatches other work.funcIndex values through the device function table. Thus the Nsight `_LL` entry label does not establish LL as the executed protocol. The earlier kernel-name observation remains literal evidence only.

Predictions recorded BEFORE reading actual masks: LL16channels/8192FP32elements perchunk/minimum1024 with interleaved chunk/channel offsets; SIMPLE16channels/524288elements perchunk/minimum1024 with channel-major offsets. Both parameter sets come from their source formulas and existing launch observations; actual configuration must be tested. `inspect_qwen_reduction_chunks.py` checks complete-mask intersections for each channel/chunk, six possible four-member ring cycles, and later-step preservation. Its24ring-to-tree mappings, Python3.9AST and CLIhelp **PASS** on localPython3.10.6/Torch2.1.0+cu121. No native-mask or arithmetic pass is claimed yet.

Exact source-record check: `python3 /data/ycfeng/tmp/megatron-record-nccl-ring-source-1113ae.py`. An initial temporary probe asserted literal `ALLREDUCE_CHUNKSTEPS 4` and failed because the inspected source defines it as `(NCCL_STEPS/2)`. The source defines NCCL_STEPS8, so the value remains4; correcting the source guard **PASS**. No arithmetic behavior, failure handling or tolerance was changed.

A bounded read-only personal cloud NumPy preflight **PASS** on shai-ycfeng: Python3.12.3/NumPy2.4.6, allowing mask analysis without anotherGPU or image pull. All analysis remains confined to the personal task cloud directory and outputs are retained locally.


Actual CPU qualification and chunk diagnosis, 2026-11-13

- Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-reduction-outputs-1113aa.py`. Existing job `exp-1113-225230-290490` succeeded, owner45147 exit0, container0/restart0. Creator/image/current local NFS and allfive frozen hashes PASS; freeze released. Worker Python3.9.18/Torch2.1.2.
- Payload expected/actual:64inputs,64outputs,28completegroups;PASS.24DP2groups reconstruct forbothmembers (48exact comparisons);PASS. FourDP4globaltree tests remainFAIL;allmaskelements match at leastone ofthe15trees, zero_candidate_elements0. Each candidate's different-element count and maximum absolute difference are retained in `qwen_reduction_outputs_ready_1113aa.json`; maximum observed difference is1.1920928955078125e-7. These are tensor errors, not timing errors.
- Metadata-only comparison to prior qualified1113y:64/64inputidentities exact;48/64outputidentities exact. All16differentoutputs areDP4. Observation: identical qualifiedinputs do not imply the same output across differentnativejobs. Inference: native arithmetic schedule/provenance must be bound to the reference run; this does not identify a timer defect. Evidence `qwen_reduction_recapture_identity_1113af.json`.
- Command: `python3 /data/ycfeng/tmp/megatron-readonly-chunks-1113af.py`; remote `timeout60s systemd-run --user --scope -p MemoryMax=30G python3 -` through readonlypersonalSSH. Python3.12.3/NumPy2.4.6. Everyelementof fourbuffers inspected using masks, with noremoteoutput writes.
- LL:16channels,8192elements/chunk,1024minimum,interleaved layout; expected fullcoverage/compatiblefixedcycles;actualfourgroups incompatible,FAIL.
- SIMPLE:16channels,524288elements/chunk,1024minimum,channel-major layout; fullcoverageand compatiblecycles in allfourbuffers,PASS. Channel15 ofgroup[0,1,2,3] permits two cycles;other31channels are unique. Per-channeluniqueness FAIL. Candidate sets unchanged atstep1 forbothgroups,PASS. The original `held_out_cycles_equal` aggregate remainsfalse because it also requiresper-channeluniqueness.
- Recorded nextprediction `qwen_reduction_fixed_schedule_hypothesis_1113ag.json`: one fixed groupcycle[0,1,3,2],uniquelycommon toallchannels, must reconstructbothfulloutputs fromonlylocal/peerinputs. This has notyetexecuted. Physicalprotocol/channel15ring remainunidentified; compatibility with an arithmetic model is not runtimeprotocol evidence.
- Original remoteinspection failedwith `OSError:[Errno19]No such device` atnumpy memorymapping onthepersonalcloudmount. Ordinaryload resolvedthis observed filesystem limitation; analysis rerunPASS. No simulationtiming oroptimizerstateacceptance follows fromthese checks.


Fixed arithmetic reconstruction, 2026-11-13

The existing `DenseReductionReplay` now accepts an explicit schedule for the measured four-member FP32 SUM case. It checks exact local input and peer metadata, computes every chunk from those operands, and preserves the native output fingerprint check. The schedule is bound to the native input directory. Existing two-member SUM/MAX behavior remains covered by the original tests. This capability is needed to verify complete fake optimizer state; the earlier two-member implementation could not reproduce native DP4 arithmetic. No simulator operation, timing semantics or strict equality was changed.

Commands and evidence:

- `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_dense_reduction_replay.py -q`: expected strict replay, chunk/tail behavior, and wrong-schedule rejection; actual **20 PASS in 1.65s**. Environment Python3.10.6/Torch2.1.0+cu121. A first attempt selected the StepMind launcher environment, which lacks pytest; no test executed there.
- `python3 /data/ycfeng/tmp/megatron-readonly-ring-verify-1113ag.py`: bounded personal SSH reads using `timeout 60s systemd-run --user --scope -p MemoryMax=30G python3 -`, one call per complete DP4 buffer. Remote Python3.12.3/Torch2.5.1+cu124, eight CPU threads, zero GPU allocation and no remote writes. The source is the unchanged replay implementation; the access shim maps only personal cloud paths.
- Expected: all four complete DP4 buffers at steps0/1, all four members each, produce the native output fingerprint from local/peer inputs under the fixed schedule. Actual: **16/16 exact comparisons, PASS**. Output `qwen_reduction_ring_reconstruction_1113ag.json`; schedule `qwen_reduction_ring_schedule_1113ag.json`. The replay does not read reduced-output payloads or candidate masks. Existing 48 exact DP2 comparisons are reused rather than repeated.
- Source hashes were checked after each remote call. Python3.9 grammar checks and `git diff --check` PASS. CPU reconstruction uses a different Torch version from the native GPU run; actual GPU fake-state qualification remains required.

Observed: one fixed group-level ring and source-derived chunk layout reproduces the entire retained output at both steps. This supports a usable exact arithmetic replay for this matched run. It does not identify the executed physical protocol or resolve channel15 topology. Full fake F/B, optimizer moments, nonzero-LR later steps, all-rank coverage and formal timing remain unfinished.


Original-image qualification and first-step integration, 2026-11-13

CPU job `exp-1113-231544-681639` succeeded with owner48567 exit0, container0/restart0, creator/image/current local NFS verified. Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-reduction-operands-launch-1113ah.py`; worker `/data/ycfeng/tmp/megatron-qwen-reduction-operands-worker-1113ah.py`. Zero GPUs, eight CPUs,32GB/codesign. Actual Python3.9.18/Torch2.1.2 in the fixed original company image.

Expected/actual:128 pipeline tensors across two steps,384 expert boundaries at each step (768 total), and16 fixed-ring full-buffer comparisons. All PASS. `qwen_reduction_ring_reconstruction_1113ah.json` confirms the original runtime also reproduces all16 native output fingerprints exactly. All12 source/input hashes remained unchanged and were released after owner terminal and consumer verification. Consumer command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-reduction-operands-1113ah.py`.

The existing strict expert replay can now also replay gradient buckets with the measured logical dense/expert-replica groups and optimizer scalars with the logical MP group. It compares exact local work before every reduction and reports the complete first-step gradients, optimizer moments/main parameters, model weights, scheduler and scalar decisions through the existing state comparator. A failed state check returns failure. No training-core behavior, operation format or timing criterion was changed. Actual GPU state remains unverified.

CPU checks:

- `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_dense_state_comparison.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/performance/test_qwen_backward_observation.py -q`: **28 PASS in1.87s**.
- Python3.9 grammar for both integration scripts: PASS.
- `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-strict-state-launch-1113ai.py --dry-run`, then the generated runner command using the CPU test interpreter and `--dry-run`: PASS. Exactly one fake rank, actual native inputs/readiness from1113z/1113ah, both reduction arguments, optimizer-state fingerprints, deterministic backward and preserved native two-step scheduler (`train-iters=2`, `lr-decay-iters=2`) were verified. Only native step0 is measured by this diagnostic; no nonzero-LR later-step pass is claimed.

The next GPU run tests the concrete prediction that previously exact pre-DP work plus qualified DP4/DP2/MP arithmetic yields exact first-step post-DP gradients and optimizer state. Formal5/10/3 timing, all-rank and later-step state, migration, overlap, B/A and skills remain pending.


First-step actual GPU state, 2026-11-13

Command: bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-strict-state-launch-1113ai.py. Exact generated workload and environment are in qwen_strict_state_submission_1113ai.json; worker Python3.9.18/Torch2.1.2 on one H800,8CPU/64GB/codesign with the fixed company image/current local NFS. Job exp-1113-232011-309919 and replica Succeeded; owner30669exit0, containerexit0/restart0. All37 source/input hashes PASS and freeze released. Container ran15:21:54Z–15:22:56Z on November13,2026.

Expected: one complete matched rank0 native step,8F/8B/onefinalization/oneoptimizer,192exact expert exchanges, exact gradients before/after DP, optimizer moments/main weights, model weights, scheduler and scalar decisions. Actual: all PASS, execution_completed=true and exact_state=true in qwen_strict_state_1113ai.json.55 initial parameters exact; all14 state checks PASS. This is a state comparison, not a predicted/actual time comparison; no timing pass follows. Step0 LR0 means nonzero-LR subsequent steps and other ranks remain unverified.

Exact query command: bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-strict-state-1113ai.py. Events query used megatron-strict-state-events-1113ai.py. A literal Failed/configmap-not-found Event was observed after completion; exact business/platform remain Succeeded. Initiating Event time/cause is UNKNOWN. No duplicate job or failure-recovery substitute was submitted.


Complete native-step replay CPU checks, 2026-11-13

Both integration scripts now consume the qualified native step window and expert readiness for every included step. Existing reductions are instantiated per current_iter; optimizer reports and EP exchanges retain their step. Whole-window native/fake state is compared. This replaces the successor's fixed step0 restriction. The earlier first-step result remains immutable evidence.

- Same28 regression command recorded above: **28 PASS in1.78s**, local Python3.10.6/Torch2.1.0+cu121.
- Python3.9 grammar for both scripts and git diff --check: **PASS**.
- CPU generated command: same1113ai arguments, plus step1 readiness, successor cloud/report paths and --dry-run. Expected/actual train-iters2,lr-decay-iters2,profile-iters2,warmup-iters0 and both step readiness paths: **PASS**. Exact generated check at /data/ycfeng/tmp/megatron-qwen-two-step-command-check-1113ak.json.
- Removing step1 readiness from that exact dry-run: expected refusal before any GPU; actual ValueError, 'Expert readiness must qualify every complete native step exactly once', **PASS**.

Actual second-step GPU state and all-rank coverage remain pending.


Actual complete-step verification in progress, 2026-11-13

Command: bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-two-step-launch-1113ak.py; worker /data/ycfeng/tmp/megatron-qwen-two-step-worker-1113ak.py. One H800/8CPU/64GB/codesign, same fixed original image, Python3.9.18/Torch2.1.2,currentlocalNFS. Uniquejob exp-1113-233725-518729/owner31971 Running onnode0162; required serialized/actualnodeAffinity excludesDense0346.40source/input files remainfrozen. CPUcommand qualificationcoversall8logicalranks,twoactualnative schedulersteps,per-stepEPreadiness andstrictDP4/DP2/MPstate replay.

Rank0 observedPASS: two complete steps,384exactEPexchanges, all13statechecksperstep exact, complete native/fake optimizer/model state. Selectedactualauditmetadata qwen_two_step_rank0_lr_state_1113an.json confirms allthreegroupLRs0 atstep0 and0.00012 atstep1,schedulersteps0/32,andchangedmodelweightsafterstep1inbothnative/fake. The previousLR0 limitation isresolvedforrank0; allotherranksmustqualifyindependently. Fullrawreport `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_two_step_state_1113ak/rank0/expert_receive_probe.json`.

Overalljob completion/terminal/source-release, allranks, TP2, default-algorithm formal5/10/3timing,migration/B/A/skills remainpending.


All-rank two-step GPU state verification, 2026-11-13

Exact launch: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-two-step-launch-1113ak.py`. Exact consumption query: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-qwen-two-step-1113ak.py`. The immutable command manifest and 40 source/input hashes are in `qwen_two_step_state_submission_1113ak.json`. Source at submission was d0983ab; no source file changed during execution.

Job exp-1113-233725-518729 used oneH800/8CPU/64GB/codesign, sequentially executing all eight logical TP1/PP2/DP4/EP2 ranks. Actual node0162 differs from the excluded Dense measurement node0346. Personal API verifies creator i-fengyicheng, current local NFS100.96.128.195:/data/ycfeng:/data/ycfeng and the pinned old company image. Worker Python3.9.18/Torch2.1.2. Platform/replica Succeeded, owner31971 exit0, containerexit0/restart0, start15:37:59Z and finish15:49:22Z on November13. All40 frozen hashes were independently rechecked and released after consumption. Dense's independent276-file freeze remains active.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Complete rank-steps | Eight ranks × two steps =16 |16, all subprocesses exit0 | PASS |
| F/B/finalization/optimizer per rank-step |8/8/1/1 | All16 work and state comparisons qualify | PASS |
| Strict EP exchanges |384 perrank,3072 total | All3072 exact; no rejection | PASS |
| Full state checks |13 perrank-step |208/208 true, including pre/post-DP gradients, moments/main weights, model weights, scheduler and scalars | PASS |
| Actual rank0 learning rates | Native/fake match each step | Step0[0,0,0], step1[0.00012,0.00012,0.00012] | PASS |
| Actual rank0 weight update | Both second-step states differ from first | All55 weight identifiers compared; native/fake second-step state exact | PASS |
| Source, owner and platform evidence | Unchanged hashes and successful actual terminals |40/40, owner0, container0, Succeeded | PASS |

Business evidence: `qwen_two_step_state_1113ak.json`; independent learning-rate evidence: `qwen_two_step_rank0_lr_state_1113an.json`. Full audits remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_two_step_state_1113ak/rank0` through `rank7`; native operands remain tied to1113z/1113ah and the fixed arithmetic schedule1113ag.

This verifies deterministic-backward two-step work/state on TP1/EP2. It supplies no predicted/actual milliseconds or formal timing error, does not cover TP2 or default algorithms, and does not establish5warmup/10measured/3repetitions, profiler perturbation, overlap, simulator accuracy, migration, full-model B/A or skills.
