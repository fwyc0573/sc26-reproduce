# Qwen fixed routing with tensor parallelism

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified exact corrected H800 routing tables and complete fake work/communication metadata. |
| 2026-11-13 | Added the native/fake routing-generation diagnostic; preserved earlier layout and failure evidence. |
| 2026-11-13 | GPU rank0 passed both complete steps; rank7 failed native NaN validation and enters autograd diagnosis. |
| 2026-11-13 | Reproduced the TP2 router failure at actual methods, restored the missing gather and verified CPU layout/gradient checks. |

## Failure and feedback loop

The original one-H800 Qwen fit on the primary branch failed at `MoELayer.forward -> TopKRouter.compute_scores_from_logits_and_indices -> torch.gather`. Fixed indices had256rows/top-k4, while logits had128rows/32experts. Original business log and platform RCA are retained on the primary branch in `old_qwen_failure_rca_1113a.json`. TP1 rank0/7 had already passed their two complete fake steps; TP2 rank7 was not executed after rank0 failed.

A CPU feedback loop loads the actual `MoELayer.forward` and `TopKRouter.compute_scores_from_logits_and_indices` method bodies with AST, without importing optional GPU runtime packages. Gating/communication/experts are substitutes; the real gather and score call sites are exercised. Direct full import on this CPU environment fails because transformer_engine is absent; this method-body check does not claim runtime or distributed execution qualification.

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13/Torch2.11.0+cu130. Initial command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py --tb=short
```

Expected: full256routing rows passed to the all-to-all dispatcher, with gradients returning to the128local rows. Original result: **4 FAILED in2.74s**, both TP ranks in scaling/native branches fail at the exact torch.gather seam with indices[256,4] versus logits[128,32]. Log: `/data/ycfeng/tmp/megatron-qwen-routing-red-1113.log`.

## Ranked hypotheses and observed cause

1. Fixed routing skipped the ordinary router's TP logits gather. Prediction: restoring that gather aligns256indices with256logits while preserving local router gradients.
2. Pre-generated routing gathered twice. Prediction: pre-routing input should already have256rows before the ordinary router gather, producing512indices.
3. Configured routing shape differs from the real sequence partition. Prediction: `routing_hidden_states_shape` and local hidden states have different row counts before routing.

Inspected `pretrain_llama.py` explicitly sets routing sequence length to seq_length/TP,128for the failing configuration. The default `sim_routing -> TopKRouter.routing` gathers those128logits once into256. The all-to-all dispatcher converts local128row hidden states to256rows with hidden width divided byTP before applying routing. Thus256fixed indices are required. The fixed branch alone omitted the same gather that `TopKRouter.routing` already performs. Evidence supports hypothesis1 and rules out the predicted shapes of2/3.

## Change and CPU verification

`megatron/core/transformer/moe/moe_layer.py` reuses `gather_from_sequence_parallel_region` after z-loss for TP>1/alltoall, resolving TP size through the existing scaling/native fields. It keeps full routing indices and existing dispatch counts. Gain: fixed routing uses the same token layout as ordinary routing and executes the supported TP2 Qwen path. No new configuration, trace format or scaling factor is introduced.

Final command:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py tests/unit_tests/profiler/test_sim_routing_skew.py --tb=short
```

Actual **11 PASSED in2.21s**. Eight fixed-routing scenarios cover scaling/native TP2 ranks0/1, TP1 and allgather. Checks require unchanged routing indices and token counts, exact softmax scores, finite nonzero local gradients equal to the independently computed expected gradients, and one gather only for TP2/alltoall. Existing three routing-profile checks pass. Log: `/data/ycfeng/tmp/megatron-qwen-routing-green-1113.log`.

The integration runner copies the existing primary `run_old_qwen_fit.py` implementation and adds `--cases` to select an affected case from the retained native command report. This avoids repeating the already passed TP1 fit. Default case behavior is unchanged. The actual dry-run interface with `--cases tensor_parallel --ranks 0 7 --warmup-steps 1 --measured-steps 1` returns exactly two commands, one physical GPU, TP2/PP2/DP2/EP2,8microbatches, trace/overlap off. Native command-report bytes match the primary branch. Python3.9 AST and `git diff --check` pass. Exact dry-run JSON: `/data/ycfeng/tmp/megatron-qwen-tp2-corrected-fit-dry-run-1113.json`.

## GPU acceptance remaining

Rerun affected TP2 ranks0/7 on oneH800 from this isolated worktree, require two complete8F/8B/1finalization/1optimizer steps each and finite successful updates. This remains a functional fit, not formal5/10/3 accuracy, native routing identity or complete migration acceptance. Keep primary baseline source frozen until its original matrix ends; consolidate code and both branches' task records afterward.

## GPU regression result and next failure

Job `exp-1113-125007-491543`, launcher89656,1H800/16CPU/128GB/codesign, source8cc2f29, expected local NFS and pinned image verified on node0240. Worker Python3.9.18/Torch2.1.2+cu121. Invocation: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-tp2-corrected-fit-launch-1113.py`; its receipt `old_qwen_tp2_corrected_fit_submission_1113a.json` contains exact worker arguments/source hashes.

| Case/rank | Expected | Actual | Result |
| --- | --- | --- | --- |
| TP2/rank0 | Two complete8F/8B/1finalization/1optimizer steps | Both match, successful updates, finite norms268.8209208748456 and273.43770714277866 | PASS, functional fit only |
| TP2/rank7 | Same complete work | First finalization rejects NaN local grad norm before DP communication | FAIL |

Rank7 passed the earlier router seam, then failed in `param_and_grad_buffer.py:255`. This is the first observed rank7 outcome, not evidence that the gather change introduced NaN: rank7 was never reached in the original failing run. Preserve the successful rank0 without averaging away rank7.

Original rank7 traceback: `/data/ycfeng/tmp/megatron-qwen-tp2-rank7-failure-1113.log`; raw cloud log is `old_qwen_tp2_corrected_fit_1113a/tensor_parallel_rank7.log` under the task cloud root. Business/terminal JSON are retained locally. Container exit1/restart0 at12:52:12HKT precedes system stop12:54:10HKT. Collector used exact job/replica,04:51:30Z–04:54:30Z incident window and40s timeout; raw output `/data/ycfeng/tmp/rca-exp-1113-125007-491543`. Selected evidence `old_qwen_tp2_corrected_failure_rca_1113a.json` preserves positive workload evidence and both audit timeouts; initiating controller actor and numerical root cause remain UNKNOWN.

A separate one-H800 expected-failure diagnostic is submitted as `exp-1113-125911-178693`, launcher84366. It runs the same rank7 command with autograd anomaly detection and separate output/cache paths. It preserves native NaN validation. The diagnostic can pass only when the model exits nonzero and names a backward function returning NaN; such a diagnostic pass is never a functional fit pass. CPU CLI/command/Python3.9AST checks pass; first-NaN GPU result is pending. Source `tests/integration/megatron_fidelity/probe_qwen_autograd_nan.py`; exact dry-run `/data/ycfeng/tmp/megatron-qwen-rank7-anomaly-dry-run-1113.json`.

## Fixed-routing generation identity follow-up

### Scope and expected result

Exercise the actual `sim_routing` and `TopKRouterWrapper` at the retained tensor_parallel case: TP2, EP2, BF16, sequence256, MBS1, hidden1024,32experts,topk4,seed1234. Run native2processes then fake logicalTP0/TP1,one process each. This is a routing generation diagnostic, not full native work/state identity or timing acceptance. A nonmatching table is a valid diagnostic outcome rather than a worker execution failure.

H1 predicts matching router weights, hidden inputs and local gating logits, matching local selected indices, and differing nonlocal selected indices/counts due to the fake collective's zero-filled remote logits. H2 predicts a mismatch before the gather. H3 predicts that direct per-expert counts will match despite previously different reported dispatch totals. Preserve actual weights,inputs,logits,scores,indices in the personal cloud directory for comparison.

### Preflight

Command: `/usr/bin/python3 tests/integration/megatron_fidelity/probe_qwen_fixed_routing.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --case tensor_parallel --seed 1234 --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fixed_routing_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_fixed_routing_1113a.json --dry-run`.

Python3.10.6 command construction: PASS, exactly nativeTP2 plus fakeTP0/TP1. Python3.9 AST grammar: PASS. Worker runtime will use the already-qualified company interpreter `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18/Torch2.1.2/TE1.3.0+5b90b7f. GPU result, platform terminal state and routing comparisons remain pending. No timings are predicted or measured by this probe; absolute/relative timing errors are not applicable.

Cloud evidence: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fixed_routing_1113a/`.

### First diagnostic execution and rendezvous correction

Job `exp-1113-140114-427555`, launcher76334: nativeTP2 processes exit0 and preserve their inputs/logits/routes; fakeTP0 exits1 before routing at `torch.distributed.init_process_group` because TCPStore cannot bind39477 (address already in use). Native routing identity is not claimed; no native/fake table comparison exists. The worker is on node0401; launcher observes Failed and exits after14:04:02HKT. Exact traceback is retained at `/data/ycfeng/tmp/megatron-routing-fake-business-1113a.log`; collector output `/data/ycfeng/tmp/rca-exp-1113-140114-427555` is being read.

Correction applies only to this isolated single-node harness: each subprocess group uses a distinct worker-local FileStore with explicit physical rank/worldsize. Model config and NCCL operations are unchanged. CPU test deliberately holds MASTER_PORT occupied, then initializes the actual FileStore/Gloo world1 and completes an exact all-reduce: PASS withTorch2.11.0+cu130. This checks port independence, not GPU routing. Python3.9grammar and command construction remain PASS; preparing a fresh1113b output without overwriting1113a evidence.


Collector complete with partial coverage: objects/live and historical Events/incident logs/existing DeepScan reads succeeded; both all-operation audit queries timed out18s. DeepScan count0. Platform and replica Failed, containerexit1/restart0 at06:03:58Z; system critical-task cleanup06:03:59Z and launcher stop06:04:02.440Z follow the fake subprocess error06:03:25Z. Initiating manual-stop actor/time remain UNKNOWN. Selected record `old_qwen_fixed_routing_failure_1113a.json`; no OOM/preemption cause inferred.

CPU regression command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py --tb=short`. Actual real generator/router/gating/topk method bodies with CPU tensor and collective substitutes: **2FAILED/10PASSED in3.09s**, only fakeTP2/alltoall logical ranks0/1 fail exact indices identity. Fake remote zero-logit half selects the same four experts on every row; TP1/allgather controls pass. This is a method-body regression, not BF16/GPU evidence. An initial test fixture omitted `num_experts`; that fixture error was corrected before recording this actual failure. GPU1113b remains in progress from3240f7a.


### Native/fake generation result

`exp-1113-140529-307680` from3240f7a: nativeTP2ranks0/1 andfakeTP0/TP1 subprocesses allreturn0; business comparison completes. ForbothlogicalTPranks, actual routerweights/hidden inputs/local gating logitsmatch, andnativeTP0/TP1gating logitsmatch. Local selectedindicesmatch. Onlyremotehalf differs:509indices forEPinput0 and511forEPinput1; scoresdiffer andnative/fake tableidentityFAIL. Shapesmatch256x4.

| EP input | Native expert-rank0/rank1 rows | Fake expert-rank0/rank1 rows |
| --- | --- | --- |
| 0 | 508 / 516 | 766 / 258 |
| 1 | 488 / 536 | 756 / 268 |
| Total | 996 / 1052 | 1522 / 526 |

The fake totals exactly reproduce the1522/526dispatched rows observed in the originalTP2 audit. Absolute rowdifferences526and526; relative errors52.81124498%and50.0%. These are workload errors, not measured timingerrors. Bothmodes keep2048totalassignments, so a cross-rank total canhide the per-rank mismatch.

Causeconfirmed: actualfixedgenerator createsidenticalper-TP inputsusingseed+EPandidenticalrouterweights; nativegathers replicated logits, whilefakegather replacesremote logitswithzeros. That changesremote top-kassignments andexpertloads beforetraining. H1supported; H2/H3predictionsruledoutfor this generation scope. The correction will compute each generatedlocal routeonce witha copiedrouterconfig havingfake_tp1, thenrepeatits actualscores/indicesacrossthelogicalTPchunks. Preservethelocalhidden inputandoriginalmodelconfig. This uses the generator's demonstratedreplicated inputs; itdoesnotclaim arbitrary realmodelremote valuesareidentical.


### Correction and CPU verification

Afteralloriginalsubprocessesfinishedandlauncher31947exited0,platform/replicaSucceeded,node0401,exit0/restart0,creator/localNFS/imageandsourcehashesmatch. Preservedoriginal1113bcomparisonandterminalreceiptbeforeeditingcore.

`sim_routing` nowusesacopiedrouterconfigwithfake_tp1onlyforfakealltoallTP>1fixedgenerator. Itcomputeslocalactualscores/indicesandrepeatsthoseTPchunks,matchingthegenerator's native replicated inputs. Originalmodelconfigandlocalhiddenstatesarepreserved; nativegeneratorusestheexistingrouter/gather. Gain: correctper-expertrankworkloadswithoutzero-logittopkcontamination. Thisexistingfakegathercannotknowthegenerator's deterministicallyreplicatedremotevalues,soonlythegeneratorreconstructsthem; no newtraceformat,scalingfactororordinaryroutingpolicy.

Exactcommand: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py tests/unit_tests/profiler/test_sim_routing_skew.py tests/unit_tests/transformer/test_te_sequence_parallel_interception.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py --tb=short`.

Actual **71PASSED in3.59s**,Python3.12.13/Torch2.11.0+cu130. Thenew4generatorcasesrequireexacthidden/indices/scoresidentitywithnativeTPinputsandunchangedoriginalfake_tp;existingTE/RoPE/CMD/NVTXandroutingchecksalsopass. Python3.9ASTgrammaranddiffchecksPASS. PreparingfreshcorrectedGPUtablecomparisonand15complete-stepregression;GPUcorrectionvalidationandfullnative8rankidentity/timingremainpending.

## Corrected H800 generation and complete-step results

Table comparison: `exp-1113-141302-877189`, two H800/codesign, node0401, platform/replica Succeeded, container exit0/restart0, launcher49278 exited0. Invocation: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-fixed-routing-launch-1113c.py`. Exact worker commands and full comparison: `old_qwen_fixed_routing_1113c.json`; resource/source/terminal receipt: `old_qwen_fixed_routing_submission_1113c.json`. Company interpreter Python3.9.18/Torch2.1.2, pinned old image, creator i-fengyicheng and current local NFS verified; every recorded source SHA256 matches.

Expected exact native/fake router weights, generated hidden inputs, local logits, selected scores/indices and per-expert counts for both logical TP ranks and both EP inputs. Actual all equal, different_indices=0 in all four comparisons: **PASS for fixed-generator identity**. Native TP logits are equal. Per expert-rank row totals:

| Expert rank | Native rows | Original fake rows | Corrected fake rows | Corrected absolute error | Corrected relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 996 | 1522 | 996 | 0 | 0% |
| 1 | 1052 | 526 | 1052 | 0 | 0% |

Complete-step audit: `exp-1113-141302-026097`, one H800/codesign, node0240, platform/replica Succeeded, exit0/restart0, launcher66506 exited0. Invocation: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-fixed-routing-fit-launch-1113c.py`. Exact worker argv and small per-step evidence: `old_qwen_fixed_routing_fit_summary_1113c.json`; resource/source/terminal receipt: `old_qwen_fixed_routing_fit_submission_1113c.json`. Both logical ranks0/7 return0; each15steps (5warmup/10measured), each8F/8B/1finalization/1successful finite optimizer,48MoE boundary observations,3Adam parameter groups. All720MoE records perrank have996/1052 dispatched rows and matching token-count sums. Gradient norm ranges223.23458443417766–276.2301887692582 (rank0) and0.04749754918200562–0.5617601774640864 (rank7). These gradients use generated fake pipeline/remote values; matching native gradients are not inferred.

The trace parser selects10complete steps perrank with no leftover records. Eachstep has8forward/8backward/1dp_allreduce/1optimizer and retains48forward/96backward TE gathers at[128,1024],48forward/48backward TE reduce-scatters at[256,1024]. All comm durations are0, group/dtype/functions match. MoE TP gather and EP all-to-all payloads now carry the corrected996/1052 row shapes. Parser and analysis commands: `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -' < /data/ycfeng/tmp/megatron-qwen-routing-fit-trace-query-1113c.py > /data/ycfeng/tmp/megatron-qwen-routing-fit-trace-summary-1113c.json`, then `python3 /data/ycfeng/tmp/megatron-qwen-routing-fit-archive-1113c.py`. Existing repository trace parser is embedded unchanged for the read-only cloud query. Explicit assertions verify the expected counts, finite optimizer, source hashes and rows before the summary is written: **PASS**.

Raw audit: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fixed_routing_fit_1113c/fit.json`,22,481,750bytes,SHA256 `a013da26da7b6d5f46b782d70c4edb902e0c966196d82e9c6a2c4754caea1d25`; local duplicate agrees. Raw traces and audits remain in the same personal cloud directory. Keep the local raw report while the conditional native launcher reads its completion flags; do not add it to Git.

Limit: this closes the demonstrated fixed-generator workload correction and affected fake capability/metadata regression. Full8-rank native model values, state, ordinary routing, per-phase compute5% and simulated step10% remain unqualified. No compute timing errors are calculated from row counts.
