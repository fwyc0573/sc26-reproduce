# Fake All-to-All Self Contribution Regression

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Reconstructed all eight actual first-dispatch native peer payloads and matched fake self-only results. |
| 2026-11-13 | Recorded worker89-check PASS and live all-rank/CPU-stage status; CUDA diagnosis remains pending. |
| 2026-11-13 | Recorded actual autograd red/green checks and prepared all-rank CUDA work verification. |

## Cause and Scope

The completed corrected native/fake comparison observes exact initial parameters and every module layout for Qwen TP2 ranks0/7, but all1440fake dispatched inputs, expert outputs and MoE outputs arezero. The variable-split fake all-to-all allocates a zero buffer without retaining its available self-sent payload. Equal-split fake all-to-all instead returns the entire sender buffer, which places chunks intended for peers in this receiver's output. Both differ from actual sender/receiver split order. Remote operands are independently unavailable; a self contribution correction cannot establish complete native numerical equality.

Fix gain: preserve the known self contribution in its true receiver position for TP/expert forward and backward. Reuse `_AllToAll` and logical rank fields; retain zero placeholders only for unavailable peer contributions. Local materialization stays inside the recorded communication operation. Native contiguous collective calls remain unchanged. No simulator format/interface, calibration factor or timing criterion changes.

## CPU Regression

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13, Torch2.11.0+cu130, pytest9.1.1.

Command:

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_all_to_all.py
```

Expected: actual production autograd forward/backward equals an independent three-sender all-to-all assembly with unavailable peer payloads zeroed. Cover equal TP/expert splits, unequal expert splits with different sender/receiver offsets, a zero-token self block, singleton identity, logical rank distinct from physical0, SP/HP round trip and native contiguous collective invocation.

Before: **FAIL**,11failed/3passed in2.85s. After: **PASS**,14passed in2.62s. Exact logs: `/data/ycfeng/tmp/megatron-qwen-all-to-all-{red,green}-1113b.log`. The initial shell attempted to store pytest exit status in zsh's read-only `status` variable; pytest had run and its exact failures remained in the log. Subsequent reads/commands avoided that shell variable; no test failure was suppressed.

Affected command adds `test_scaling_rng.py`, `test_scaling_column_parallel_linear.py`, `test_scaling_tp_batch.py`, `test_scaling_vocab_padding.py`, `test_te_sequence_parallel_interception.py`, and `test_fixed_routing_sequence_parallel.py` under their previously recorded test directories: **PASS**,80passed in6.38s. Exact combined log: `/data/ycfeng/tmp/megatron-qwen-all-to-all-affected-1113b.log`.

Updated the three existing `test_mappings_moe_api.py` all-to-all cases to use valid self counts and actual sender/receiver placement. The earlier first case had inconsistent self send1/receive2, which no real collective can execute. Its old whole-input-copy expectations also did not match the current zero/identity code. Native CPU-input fixture now allocates its output on CPU. These existing API checks were subsequently executed in the old worker's complete imported runtime together with the affected checks: **PASS**,89passed/1warning in9.78s. This is worker regression validation; actual case/rank audits remain a separate check.

Python3.9 AST and `git diff --check`: **PASS**.

## All-Rank CUDA Preparation

`tests/integration/megatron_fidelity/run_old_qwen_fake_work.py` reuses `run_old_qwen_fit.py` on one independent physical GPU per logical rank. Both approved Qwen cases cover ranks0–7,16case/ranks,5warmup+10measuredsteps and8microbatches perstep. Each child retains raw results in personal cloud; the local report contains only paths, source hashes, counts and outcomes. Parallelism verifies work and values, not timing isolation. Existing fake/native comparator and independently collected native audits remain the value reference.

CPU dry-run executes all eight child command builders and validates all16actual case/rank command vectors, physical world1, rank identities and5/10windows. Exact commands and selected results: `qwen_self_exchange_cpu_preflight_1113b.json`. **PASS**,16case/ranks; no GPU execution yet.

Planned resources: eight H800 total, one local-source codesign RJob,64CPU/512GB, company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. The previous audit and native reference have terminated. Reuse the qualified CPython3.9 dataset helper and image interpreter; no worker dependency installation or CPU preparation queue.

CUDA acceptance for this correction: exact expected case/rank identities, every15complete8F/8Bstep, finite successful optimizers, native-equivalent layouts/initial parameters where matched, and observed self contributions/nonzero expert work. Remaining remote operands, rank7 batch mismatch and complete numerical equality must be recorded rather than treated as a pass. Predicted/actual compute, absolute-ms and relative errors are not available from this work audit. Full5%compute/10%step,three repetitions,migration,overlap andA remain pending.

## Worker Execution Status

At2026-11-13T10:00:51Z(18:00:51HKT), personal Python API confirms `exp-1113-174002-141817` Running on `gpu-h800-0320.host.platform.shaipower.com`, container started09:54:05Z/restart0, creator `i-fengyicheng`, current-local NFS `100.96.128.195` and approved image digest. Selected logs report89passed/1warning in9.78s. Exact command: `timeout 60s bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-self-and-pipeline-status-1113b.py`. Selected live snapshot: `qwen_self_and_pipeline_platform_1113c.json`. No terminal success or complete16case/rank claim follows from this snapshot.

CPU-only staging `exp-1113-175244-157518` has the same creator/NFS/image configuration; actual node0174 is assigned but container remains ContainerCreating. No READY or content-validation pass yet. Keep both existing launchers alive; no duplicate submission.

## Expert-Replicas CUDA Value Diagnosis

At18:03HKT on2026-11-13, all eight expert-replicas audit files are complete while the same eight-GPU job proceeds to the tensor-parallel case. Selected result: `old_qwen_self_expert_comparison_1113c.json`. This does not assert complete16case/rank business success or platform success.

Exact bounded read: `timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 55s python3 -' < /data/ycfeng/tmp/megatron-qwen-self-audits-read-1113c.py > /data/ycfeng/tmp/megatron-qwen-self-audits-1113c.jsonl`. Remote reads stay in `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_self_exchange_work_1113b/`. Local Python3.10.6 imports existing `compare_qwen_work_audits.compare_rank`, compares each completed fake audit with the retained exact native case/rank, and retains source audit hashes, aggregated checks and every first-step MoE record. Command uses timeout60s/RLIMIT_AS30GiB; peak local RSS421304KiB. Native inputs: `/data/ycfeng/tmp/megatron-qwen-native-other-audits-1113b.jsonl`; raw fake JSONL remains temporary, selected output424608bytes is retained.

Expected correction behavior: keep actual available self contributions, preserve native shapes/initial parameters/routes, remove all-zero expert work when self tokens are present, and retain unavailable remote-value differences explicitly.

Observed: **PASS for this correction in the expert-replicas case**. All444initial parameter records are exact across ranks0–7. Every rank completes15steps with native-equivalent module layouts, batches,48MoE identities and8F/8B/1finalization/1finite successful optimizer. All5760MoE records have nonzero dispatched input, expert output and final output; corresponding native records are also nonzero. Fixed routing indices, expert IDs and token counts match5760/5760records.

Native numerical identity remains **FAIL**. No complete MoE record matches all values; dispatch/expert/final-output identities match0/5760. First-stage ranks0–3 match the first-layer input/routing scores on16/720records perrank; first-stage microbatch0/layer0 inputs are exact, but divergence first appears at dispatch. This is evidence for missing remote expert payloads. Last-stage inputs are already different, consistent with the independently observed pipeline operand mismatch. Every first-step parameter gradient differs and optimizer state differs. These are observed work/state failures, not a measured timing error.

Absolute/relative compute errors and simulator step errors are unavailable from this perturbed audit. Tensor-parallel all-rank qualification, native pipeline replay, full numerical/state qualification and successful5/10/3timing remain unfinished. No numerical thresholds or native collective behavior were changed.

## Complete All-Rank CUDA Result

The existing audit `exp-1113-174002-141817` is now **Succeeded**, worker exit0/restart0; its owner completed creator, current-local NFS, eight H800 identities, image digest and21frozen source/test/helper hashes before releasing the source freeze. Terminal evidence: `old_qwen_self_exchange_submission_1113b.json`. Business manifest: `old_qwen_self_exchange_work_1113b.json`,16case/ranks, each15complete8F/8Bsteps and finite successful optimizers. Selected actual comparison: `old_qwen_self_exchange_comparison_1113c.json`; exact local comparison command: `timeout 60s python3 /data/ycfeng/tmp/megatron-qwen-self-full-compare-1113c.py`, Python3.10.6, peakRSS411916KiB. Tensor-parallel raw read uses `/data/ycfeng/tmp/megatron-qwen-self-tp-audits-read-1113c.py` with the same bounded personal SSH command recorded above.

All888initial parameter records and every rank's15module layouts are exact. All11520routing-index/expert-ID/token-count records match. Expert-replicas all8ranks and tensor-parallel ranks0/2/4/5/6/7 have nonzero dispatch/expert/output values. Tensor-parallel ranks1/3 each retain720zero input/dispatch/expert/output records; native records are nonzero. Thus self correction removes the discarded local payload, but unavailable TP inputs can already zero the MoE input before expert dispatch. This is evidence for the next remote-operand investigation; it does not identify one TP collective as the sole cause. All16ranks retain unmatched pipeline values and complete numerical/state differences.

Compute/step timing acceptance is still unmeasured. The former broad report sentence about a rank7 batch mismatch means only unused raw metadata fields in the retained TP2 comparison; actually used batch fields were verified separately. No input-core behavior or comparator rule was changed.

## Remaining TP2 Zero-Input Cause

The full retained comparison observes720zeroMoEinputs perrank onTP2ranks1/3. All16case/ranks' actuallyusedbatchfields are exact15steps x8microbatches: `qwen_self_used_batch_comparison_1113c.json`. Directcommand `timeout 60s python3 /data/ycfeng/tmp/megatron-qwen-self-used-batch-compare-1113c.py`, Python3.10.6. TP2ranks1/3rawbatchdifferencesareunusedlabels/loss_mask;TP2ranks5/7haveunusedtokens/position_ids. Rawfalse remainsunchanged. There is no evidenced used-token/label error.

`MockGPTDataset.__getitem__` suppliesonlytokenIDs0/1/2 andthelengthsentinelin[0,seq_length);atseq256,everyIDis<256. Their native-equivalentTP1embedding shardstarts24704. Actual `VocabParallelEmbedding.forward` masksalltheseout-of-shardpositions tozero. The fake `reduce_wrapper` returns thatlocaltensor andomitspeer0'sembeddingcontribution. Therefore these two first-stageTP1ranksremainzero beforeMoEdispatch evenafterself-exchangecorrection. This is a demonstratedmissingremote-inputcause,not an all-to-allself-offsetregression orrandombatcherror.

CPUactual-production-method command: `timeout 60s /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-qwen-vocab-self-rca-1113c.py`, Python3.12.13/Torch2.11.0+cu130. It executes theactualAST-extracted`VocabParallelEmbedding.forward` on everyreachabletokenID0–255 withnativevocab-shards24704rows anddiagnostic hidden2/onesweights. Expected/actual: ownerTP0nonzero512elements;fakeTP1nonzero0elements;truepeer-sum nonzero512elements. **PASS**. Selected sourcehash/results: `qwen_tp_embedding_self_rca_1113c.json`. This reducedCPUfixture proves mask/reductionsemantics,notfullmodeltiming. No nativeembeddingsnapshot was replaced, nozero/randomsubstitute was added, andallcurrentruntimefiles remainfrozen.

Next: consume actualpipelineworkresults,then use actualremote TP/EP operands toqualifyremainingwork. A compute-durationbias cannotbe quantifiedfromthiszero-valueobservationalone.


## Actual First-Dispatch Peer Reconstruction

The recorded hypothesis was tested by CPU-only `inspect_qwen_expert_peer_values.py`: assemble each local expert's token rows in the actual native sender order from the native input tensors and routing indices. The complete assembly must match native dispatch; preserving only the target rank's rows must match actual fake dispatch. This directly distinguishes missing peer values from a wrong local offset or permutation.

Exact launcher `/data/ycfeng/tmp/megatron-qwen-expert-peer-launch-1113d.py`, job `exp-1113-185141-645929`,0GPU/8CPU/16GB/codesign/company image/local parent NFS. Platform/replica Succeeded, worker exit0/restart0; creator, local parent NFS, image and four source hashes verified before owner ended. Worker Python3.9.18/Torch2.1.2. Native groups are derived through the actual RankGenerator: `[0,1]`, `[2,3]`, `[4,5]`, `[6,7]`. Eight existing native step0 snapshots and eight completed pipeline-replay fake audits passed exact size/completion preflight before submission. No new GPU capture, native execution or training behavior change.

Actual query command vectors and four source hashes are in `qwen_expert_peer_submission_1113d.json`. Selected results and exact native/fake audit/snapshot paths are in `qwen_expert_peer_diagnosis_1113d.json`; raw result is in the personal cloud. Every selected native input/routing/dispatch tensor was checked against its own audit identity before assembly. **PASS8/8** for full native assembly and actual fake self-only assembly. Input/routes also match at this first boundary.

| Rank | Native dispatch rows | Peer rows missing from fake | Nonzero elements missing from fake | Native full assembly | Fake self assembly |
| --- | ---: | ---: | ---: | --- | --- |
| 0 | 998 | 495 | 506694 | PASS | PASS |
| 1 | 1050 | 521 | 533367 | PASS | PASS |
| 2 | 998 | 495 | 506733 | PASS | PASS |
| 3 | 1050 | 521 | 533345 | PASS | PASS |
| 4 | 998 | 495 | 506562 | PASS | PASS |
| 5 | 1050 | 521 | 533132 | PASS | PASS |
| 6 | 998 | 495 | 506616 | PASS | PASS |
| 7 | 1050 | 521 | 533169 | PASS | PASS |

Across eight ranks,4064 of8192 first-dispatch rows come from peers and are replaced by zeros in fake execution. The known local contribution is in the correct rows and order. This identifies missing remote EP payload as the cause of this first dispatch value difference; correcting local offsets again would not supply it. The measured native/fake equality is limited to the first step's first MoE layer/microbatch. Later values, gradients/state and timing remain unqualified. These counts do not quantify a compute-duration error.

Next implementation must supply actual peer receive values while retaining the original local computation and communication metadata. The existing pipeline replay handles pipeline tensors only. Native TP collectives and gradient synchronization also remain separate qualification work. No tolerance, comparator rule or scaling constant was changed.
