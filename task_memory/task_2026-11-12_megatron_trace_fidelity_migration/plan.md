# Plan

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified the completed backward-only native job and prepared a one-GPU strict fake continuation with matched scheduler and input provenance. |
| 2026-11-13 | Recorded actual TP/backward branch milestones and the next matched deterministic native/fake work audit. |
| 2026-11-13 | Updated completed reader freezes and recorded independent native Nsight capture before the serial EP GPU probe. |
| 2026-11-13 | Recorded completed output-shape audit and removed its expired runtime freeze; values/timing remain P3/P4. |
| 2026-11-13 | Corrected completed worktree-merge roles and recorded the two-case eight-rank native analysis prerequisite. |
| 2026-11-13 | Activated the user-approved original Dense stop and native Qwen continuation route while preserving partial baseline status and full corrected acceptance. |
| 2026-11-13 | Prepared native MoE tensor evidence within the existing work-identity audit and resource sequence. |
| 2026-11-13 | Isolated the measured TE sequence-parallel correction while the Dense baseline and Qwen audit retain their sources. |
| 2026-11-13 | Isolated the evidence-backed replay timer correction so the running baseline matrix keeps its original source. |
| 2026-11-12 | Established the interview phase and a provisional execution sequence. |
| 2026-11-12 | Marked the three-way measurement reference as accepted; migration target remains the next interview decision. |
| 2026-11-12 | Fixed the accepted target at core_v0.20.0 / 685fb8b and split model-family scope from configuration/resource selection. |
| 2026-11-12 | Limited mandatory acceptance to GPT and Qwen per Q3; Q4 now selects full-size versus smaller real-reference scope. |
| 2026-11-12 | Applied Q4's B-before-A order and separated the smaller-resource milestone from full-model real validation and final delivery. |
| 2026-11-12 | Fixed the accepted B-stage ceiling at eight concurrent H800 GPUs across all jobs; retained the pending matrix and accuracy decisions. |
| 2026-11-12 | Applied Q6 numerical targets: 5% total/phase compute and 10% whole-step error for each required case/rank. |
| 2026-11-12 | Assembled the concrete B-stage matrix, independent measurement protocol, and owned prerequisite recovery for final shared understanding. |

## Current Scope

The user confirmed “continue” after the concrete B-stage direction was shared. The interview is complete; execution now starts with qualifying the measurement controls and runtime prerequisites. No tickets were requested.

Accepted target: NVIDIA/Megatron-LM `core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during this task. Mandatory families are dense GPT and Qwen3 MoE; DeepSeek is outside this task's acceptance claims. Q4 requires stage B first, then A because of resource constraints. Q5 fixes the B-stage ceiling at eight H800 GPUs concurrently across all task jobs. The proposed B-stage topology/per-run allocations are specified below. A-stage resources remain to be established after B.

- **Stage B:** GPT-6.7B and smaller Qwen matched real/fake accuracy, justified capture corrections, migration, and GPT-175B/Qwen full fake functional regression. Record verified experience as it is acquired.
- **Stage A:** matched real/fake accuracy at GPT-175B and Qwen full dimensions after B, with a separately established feasible resource scope. B does not qualify large-model timing or complete the entire task.

| Step | Status | Deliverable and completion condition |
| --- | --- | --- |
| P1: Establish baseline and worktree | completed | Record clean source identity, isolated branch, timing implementation, existing evidence limits, and observable upstream release/main identities. |
| P2: Resolve task decisions | completed | Q1–Q6 and proceeding with the concrete B protocol are recorded; ordinary implementation choices follow evidence and existing mechanisms. |
| P3: Measure and diagnose old implementation | in-progress | Qualify trace-off/NVTX-only controls and runtime/input prerequisites, then run B-stage baseline pairs with full operation accounting; distinguish measured causes from hypotheses. Preserve original capture behavior for the trace-on baseline. |
| P4: Correct demonstrated capture errors | in-progress | Make the smallest justified changes; rerun affected measurements against agreed criteria and commit verified changes. A measured finding of no required change is valid. |
| P5a: Map target compatibility | completed | Compare pinned upstream APIs, execution semantics, dependencies, and existing integration points; identify reuse and required migration changes. |
| P5b: Migrate integration | pending | Port the agreed capture/simulation capabilities onto the pinned target with verified source/runtime provenance. |
| P6B: Validate the B-stage milestone | pending | Pass the approved smaller-model accuracy/overlap matrix, qualify the matching slowdown pair, and run full-model fake functional regressions on the migrated version; commit results and observed migration lessons. Keep A explicitly unfinished. |
| P6A: Validate full-model accuracy | pending | After B, establish feasible resources and matching configurations, then measure old/new full-model real/fake accuracy; resolve demonstrated in-scope regressions and record limits. |
| P7: Deliver skills and completion archive | pending | Finish reusable skills from verified B/A experience, report all required validation, and commit the English completion archive on the final work branch. |

## Dependencies

Completed integration, 2026-11-13: the Qwen audit and verified TE/RoPE correction are consolidated on `trace-fidelity-replay-timing`; their merged CPU checks passed. The original Dense source `5664818` is preserved on `trace-fidelity-megatron-upgrade`, and its job/owners have ended after the approved stop. Its first repetition and later partial artifacts remain diagnosis evidence.

P4 TE sequence-parallel worktree role: `trace-fidelity-te-sequence-parallel` preserves the demonstrated TE internal gather/reduce-scatter correction, which is already merged with its task records into the replay branch. The two-case eight-rank native Qwen audit and zero-GPU comparison have completed. The later eight-rank native off reference failed after publishing its third expert-replicas repetition. Preserve these source versions as evidence; no reader from those three jobs remains active, and no TE merge is pending.

P4 replay-timing worktree role: `trace-fidelity-replay-timing` contains the verified exclusion of explicitly marked experiment replay and the combined Qwen corrections. The stopped original matrix remains in `trace-fidelity-megatron-upgrade` as partial evidence. The current branch also owns the CPU analysis prerequisite for both eight-rank Qwen timing cases: reuse native launch attribution and coarse F/B/optimizer summaries with recorded case/rank/repetition identities. This analyzer does not alter the running native auditor. Final branch consolidation remains required after the current readers finish. Full-matrix corrected validation, ordinary launch-gap diagnosis and P5b remain pending under the dependencies below.

P4 output-shapes worktree role: `trace-fidelity-qwen-output-shapes`, base `a8aa770`, contains CPU/CUDA-verified vocab/sequence/RNG corrections. One-H800 audit `exp-1113-164832-263216` has completed with Succeeded/exit0/restart0; no runtime reader remains. Native-equivalent initial weights and all module layouts pass for tensor_parallel ranks0/7; numerical values and timing remain pending. The replay-branch native off reference has ended with a retained SIGABRT failure. The completed zero-GPU comparison and actual native audit are retained as immutable evidence; the replay source is retained as the measured native version. All-rank fake work audit `exp-1113-174002-141817` andCPU pipeline-replay preparation `exp-1113-175244-157518` bothSucceeded;ownersverifiedfrozenhashesandended,so theirsourcefreezesare released. All888initialparams/layoutspass;TP2ranks1/3stillhavezeroMoEinputs. CPUREADYqualifies1920actualpipelineoperands. Thisworktreeowns theexistingreplayintegration andnextactualpipelineworkaudit;freeze itsnewrecordedsourcefilesduring thatrun. NativeexitdebuggerqualificationisindependentCPUworkunderP3. Consolidate code and task records after runtime readers finish.

P3/P4 current evidence, 2026-11-13: original six-profile analysis is complete and preserved; the corrected read-only SQLite reanalysis has completed with720rank-steps/480measured, complete attribution and its five-file freeze released. Actual TP finalization primitive and local backward branch probe have ended successfully and released their seven/nine-file freezes. The latter verifies repeat variation in the default expert-gradient branch with stable router gradients; deterministic local branches repeat exactly but do not equal the old default native gradient. The next owned P4 verification uses native and fake backward-only deterministic algorithms together, beginning with a two-step expert-replicas native work audit under the unchanged eight-H800 total ceiling. This is causal work validation, not formal timing acceptance. Downstream backward, DP/TP/optimizer state and all three formal repetitions remain pending.

```text
P1 -> P2 -> {P3, P5a}
P3 (original evidence for each cause) -> P4 (correction for that cause)
{P3 complete, P4 complete, P5a} -> P5b -> P6B
{P6B, feasible A-stage resources} -> P6A -> P7
```

P3 and P4 form a diagnosis/correction loop per demonstrated cause: preserve original evidence before its correction; other baseline cases may remain in progress. Both must complete before source migration. This clarifies the dependency without changing acceptance or scope. P3 and P5a can advance independently after the relevant interview decisions. The B-before-A edge records the user's resource-driven sequence. No A-stage GPU allocation is assumed. Read-only target discovery already belongs to P1. No sub-agents are requested. Independent file reads and public metadata queries may run concurrently.

## Verification Contract

- Accepted in Q1: compare fake runs with/without timing instrumentation, fake computation versus matched real distributed computation, and simulated versus real step time. The proposed matched accounting is specified below; Q6 fixes the numerical thresholds.
- Accepted in Q2: use the fixed stable-release target above; preserve the public-source identity evidence in `upstream_metadata.json` and record runtime provenance separately.
- Accepted in Q3: run the required acceptance matrix for GPT and Qwen only. Do not claim DeepSeek qualification from their results.
- Accepted in Q4: verify smaller-model accuracy and full-model fake functionality in B before full-model real accuracy in A. Do not extrapolate B's measured timing accuracy to the larger models.
- Accepted in Q5: keep total concurrent B-stage GPU allocation at or below eight H800s, using one/four-GPU allocations where sufficient. Coordinate independent work within the total ceiling.
- Accepted in Q6: each case/rank must meet 5% total and phase compute error plus 10% whole-step error; do not average away component failures.
- Freeze the existing branch at `f43a0510bf2468c615f53e0848041f63c1f74748`; resolve its exact upstream ancestry rather than equating a package version string with a commit.
- Match workload, topology, precision, kernels, input/routing behavior, warmup, and measurement interval before comparing fake and real runs.
- Separate recorded compute totals, compute kernel durations, the union of active compute intervals, host/launch gaps, communication/waits, and end-to-end step time where needed to explain the result.
- Measure profiler perturbation with paired runs and preserve an independent reference; the same timer implementation must not be its own sole correctness oracle.
- Reuse `CMD` NVTX labels, existing trace parsers, Nsight extraction, and the distributed-reference workflow when they meet the agreed measurement contract.
- Diagnose baseline compute before interpreting overlap slowdown; validate the agreed overlap behavior afterward.
- Record exact commands, environment, outputs, pass conditions, observed values, and limits in the task test report. Do not treat a successful exit or functional replay as accuracy evidence.
- Apply `check-progress` after milestones and before closing the task; reread `requirements.md` before completion.

## Preconditions for GPU Work

P2 owns the final shared understanding of the concrete experiment matrix; the B-stage total ceiling is already accepted in Q5 and does not require repeated approval. Before platform operations, read the required StepMind handbook and applicable skill. Use the personal RJobBackend identity, approved resources, local workspace mount, and cloud artifact placement required by the user. Verify the supplied company image tag/digest and runtime before relying on it. The concrete protocol is confirmed; submissions follow control/runtime qualification within the accepted B resources.


## Concrete B-Stage Execution Protocol — Proceeding after User Confirmation

Use one-node H800/codesign jobs, at most eight GPUs concurrently across all B-stage work. Real references need four/eight GPUs; each fake rank needs one. Initial fit/protocol runs precede repeated measurement. Timing runs must not share a measurement GPU or compete for the same node's host resources; independent CPU compatibility investigation can proceed while jobs run. Do not infer wall time/GPU-hour cost from unexecuted scripts; record actual costs after the first bounded run and request only the needed allocation.

### Workload Matrix

All rows use CP=1, MBS=1, seq=256. Match real/fake resolved model fields, weights, optimizer state, inputs, and local tensor layouts within each source/runtime. Use the existing MockGPTDataset/NullTokenizer mechanism on both sides; this is a declared synthetic diagnostic workload, not reproduction of the absent GPT2-data run.

| Case | GPUs / logical world | TP | PP | DP | EP | GBS | Microbatches / real step | Model fields and capability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Dense GPT-6.7B | 4 | 1 | 2 | 2 | 1 | 8 | 4 | Existing32 layers/hidden4096/FFN16384/32heads/FP16/local transformer; vocab51200 from existing GPT mock path. |
| Qwen smaller, expert replicas | 8 | 1 | 2 | 4 | 2 | 32 | 8 | Existing smoke12 layers/hidden1024/32experts/top-k4/BF16/TE; pipeline, expert exchange, two-rank expert replica groups. |
| Qwen smaller, tensor parallel | 8 | 2 | 2 | 2 | 2 | 16 | 8 | Same smoke dimensions; TP/PP/EP with singleton expert replica groups. |

Capture all logical ranks in these small cases (4+8+8), avoiding an unproved representative-rank equivalence. Inspect all real ranks. Preserve distinct pipeline states, TP shards, expert identities, DDP last-microbatch launches, and optimizer outcomes. Full-model functional regression retains existing GPT-175B/Qwen-full dimensions, logical topology, and representative sets from `SC26-AE/lib/task1_trace.sh` (8/32 representatives respectively); these are one-GPU captures, not large physical allocations. Full functional coverage includes capture -> communication metadata -> simulator -> existing overlap path.

### Measurement and Accounting

1. **Qualify controls before GPU comparisons.** Reuse `--do-trace` and existing NVTX flags; make trace off remove CMD/decorator timing events, forced synchronizations, records, and leaked current-CMD state. Retain an NVTX-only observation mode for independent GPU attribution, with boundary synchronization `none`. Check native off versus NVTX-only/profiler runs for perturbation. Preserve the original trace-on timer path, rounding and synchronization defaults for the first baseline measurement; record this control correction separately from later fidelity improvements.
2. **Freeze and audit workload identity.** Archive resolved arguments and actual per-rank shard/operator shapes, dataset sample IDs, attention/position tensors, routing counts, optimizer success/skip decisions, and step/microbatch/state identities. The existing native work audit also retains actual MoE input/routing/dispatch/expert/output tensors under its native replay directory so a first value mismatch can be diagnosed without another allocation. Same seed or model name is insufficient. Reuse replay paths where supported; real-reference snapshots and any necessary replay extension must distinguish actual step/microbatch. Baseline cache/random fallbacks remain visible findings. An unmatched tensor/route/operation is a qualification failure rather than a numerical timing pass.
3. **Separate the three Q1 comparisons.** Measure fake trace on versus genuine off with the same fake workload; compare fake compute to corresponding real-rank work; compare simulator step to the matched real step. Initially record the existing fake one-F/B-per-optimizer behavior as observed. Expand F/B occurrence counts to the real schedule (4/8/8), retain exactly one real-step optimizer occurrence, and verify accumulated gradients and optimizer state separately. Multiplying a fake whole-iteration total by microbatch count is invalid. Diagnose loss scaling and replay/workload differences before attributing residual errors to timers.
4. **Use independent GPU evidence with complete coverage.** Reuse `analyze_nsys_cmd_kernel_breakdown.py` and trace utilities; extend their attribution only as required to link CUDA launches/kernels to operation identities and actual streams. Include loss, local permutation/copy, gradient finalization, optimizer, and any other computational work inside the matched step. Avoid duplicate parent/child counting, shared-name filtering, single-primary-stream assumptions, and host-window clipping of asynchronous kernels. Identify actual communication from its launch/operation provenance, using existing domain/communication classifications. An unresolved kernel or boundary spill remains explicitly unqualified.
5. **State the time quantities.** For each rank/complete step, report trace compute durations, GPU compute-kernel duration sum, union of active compute intervals across streams, compute execution spans/launch gaps, actual communication/wait intervals, and complete step elapsed. Use the active-compute union as the proposed actual-compute elapsed oracle, with separate forward/backward/optimizer unions and all-step total; kernel sums and spans explain concurrency/gaps. Compare simulator computation duration against this same quantity, and account for material launch gaps in the step diagnosis rather than hiding them in communication or arbitrary factors. Phase totals can overlap, so compute total is formed independently from complete-step intervals. If simulator's duration semantics cannot represent the verified quantities without a material interface/format change, prepare evidence and the concrete change before seeking that expanded approval.
6. **Preserve the unperturbed step reference.** Reuse real step boundaries; obtain per-rank synchronized complete-step wall time without per-command drain, and report the maximum rank completion for the distributed step. Keep matching start/end coverage for the simulator. Nsight is an independent compute oracle, not automatically an unperturbed runtime; compare corresponding native/profiler runs and report its effect and uncertainty. Do not treat a CMD-on real trace as the final unperturbed reference.
7. **Repeat stable windows.** B starts with five complete warmup steps and ten complete measured steps/iterations per run, with three independent repetitions for reported acceptance. Fake one-operation baseline samples remain labelled as such until complete-step semantics qualify. Preserve all samples; form complete-step totals before taking within-run/across-run medians, and report spread and measurement uncertainty. Change warmup/window only when recorded evidence shows initialization or unstable execution remains, then rerun both sides. No silent trimming or tolerance changes.
8. **Run overlap off, then on.** First settle baseline compute/RCA with overlap disabled. Then use existing `--overlap-grad-reduce` / DDP tracing and slowdown mechanisms to validate launch order, finalization, communication metadata, compute slowdown, and whole-step prediction. Reuse the existing10,000,000-element dense DDP bucket from the reference; freeze actual bucket layout and make any Qwen bucket selection an explicit measured-case input. Missing/unqualified slowdown artifacts affect overlap acceptance, not initial overlap-off measurements.
9. **Apply Q6 per case/rank.** Corrected/migrated total and forward/backward/optimizer errors each <=5%; simulated step error <=10%. Report actual/predicted/absolute-ms/relative error, with undefined relative error at actual0. No rank/phase cancellation or incomplete work can pass. Original measurements may fail and serve RCA. Instability or profiler uncertainty that prevents distinguishing pass/fail must be investigated, not averaged away.

### Routing, Runtime, and Artifact Prerequisites

- **Routing:** old branch `default` is controlled fixed-index routing for EP>1. Record that baseline honestly and verify per-layer/per-rank token loads and dispatch/gradient work. On the target, qualify ordinary model top-k routing against its corresponding real run, replaying observed routes/remote inputs only where required by fake capture. Existing explicit controlled profiles remain diagnostic inputs; a controlled-routing-only pass does not establish ordinary-routing support. No unrelated DeepSeek fix or deletion is planned.
- **Runtime:** use verified company `v1.2-ae` image/digest for applicable baseline work, inspect actual interpreter/torch/CUDA/TE/grouped-GEMM/nsys/ncu versions and GPU visibility first. Target declares Python>=3.12/Torch>=2.6. Prepare a complete pinned target environment on the CPU host's persistent `/data` tree, based on inspected upstream dependency declarations and verified imports, then mount/select it by absolute path for target GPU checks. Avoid worker-side dependency installation loops. A required new image publication remains a separately reviewable external action if mounted environments cannot satisfy the target.
- **Slowdown:** first recover a model/scaler pair from the same source/capture with verified provenance. Current local model/dataset differ from archived task2; do not splice the archived scaler onto them. If no matching pair can be recovered, use existing `Echo-slowdown/training_testing/train.py` to generate a new qualified pair in task-owned output, validate held-out predictions, label it rebuilt, and freeze the same pair for old/new comparisons. No arbitrary constants or post-hoc rescaling.
- **Platform/storage:** read required runbook before operations; personal local Python RJobBackend, local worktree/persistent runtime mounts, company image, dynamically mounted personal cloud volume, live launcher, and exact-job creator/mount/GPU/output/terminal evidence. Store large/raw completed artifacts under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`; worker-local scratch for temporary/high-frequency files; selected evidence/task records locally. Stop through the prescribed `rjob_stop.sh` path.

### Migration and Delivery

P3 baseline measurement and P5a read-only pinned-target compatibility mapping can advance independently after shared understanding. P4 changes only demonstrated causes and reruns affected pairs; preserve original numbers. Port the established capture/communication/simulator integration onto the fixed target, accounting for API and execution-semantic changes rather than relying on package version alone. Native target real runs are their own reference; differing old/new runtimes are explicit, so their absolute speeds alone cannot identify capture bias.

Commit verified code steps and task evidence promptly on `trace-fidelity-megatron-upgrade`. After B, report its accuracy/functionality and remaining A resource dependency explicitly. A requires full-dimension matched real/fake runs with resources established separately. Create repository-local `.agents/skills/megatron-migration/SKILL.md` and supporting verified lessons from actual migration/test experience, using skill-creator/writing-for-agents at that point; do not install globally or publish without a separate request. Complete P7/English archive only after required A evidence exists.


## Approved Resource Route — Original Dense Stop and Native Qwen Continuation

The all-rank first original repetition now has16captures/8exports,80qualified GPU samples and32active comparisons with maximum0.287120750%difference. The160measured fake steps spent3.387453672wall-hours, while rawCMD totals59–74seconds contain known replay contamination. Evidence: `test_report_2026-11-13_dense_original_repetition.md` and `old_dense_original_repetition0_1113a.json`.

Approved by the user's `continue`: preserve the completed first original repetition and partial later artifacts; stop`exp-1113-093713-924416`; keep actualStopped and incomplete original coverage; then replace the unsubmitted native owner only after it records its truthful dependency failure, using the unchanged two-case nativeworkcommand with8H800/64CPU/256GB. Validate all old GPU containers ended before submission. The executed continuation is `/data/ycfeng/tmp/megatron-qwen-native-work-after-approved-baseline-stop-1113b.py`. It preserves the earlier failed attempt and verifies the exact stopped replica, no active task count, object UIDs and the post-stop worker-exit log because the platform retains a stale Running container snapshot. Its command and five negative stop-evidence guards pass. The reviewed dry-run preceded approval; actual stop request and subsequent platform observations are recorded in `progress.md`.

This approved route changes original-baseline repetition coverage and the native waiter's successful-Dense dependency. Record authority in `old_dense_baseline_stop_approval_1113a.json`, stop only the specified job, verify its containers ended, and preserve both old waiters' real dependency-failure receipts before launching the reviewed replacement owner. Corrected/migrated5warmup/10measured/3repetitions,5%compute/10%step, fixed target, B-before-A, final scope and eight-GPU B ceiling do not change. No formal validator may accept the partial original matrix as complete. Approval is recorded in requirements; execution must record actual platform and owner states rather than inventing completion flags.


Resource route execution, 2026-11-13: original Dense is Stopped with worker exit at15:42:57HKT and replica finish at15:47:53HKT. Its selected retained coverage is18captures/8exports, with only repetition0 complete. Native job `exp-1113-155151-483041` is submitted under the unchanged8-H800 ceiling; owner receipt `old_qwen_native_work_after_baseline_stop_1113b.json` records source hashes and the verified stop evidence. Original owners and the failed pre-submission attempt retain truthful failures. A zero-GPU comparison launcher waits for native Succeeded and complete work before reading the actual native/fake audits. Three-repetition corrected/migrated timing, overlap, B full fake, A and final skill remain pending.


P3/P4 reader update,2026-11-13: pipeline, peer query, native GDB and native off owners have ended with verified unchanged files; their source freezes are released. The first-step exchange CPU validation also completed Succeeded with six unchanged source hashes. Native Nsight job `exp-1113-191433-477177` has completed Succeeded with owner exit0 and15 unchanged source/input hashes; its freeze is released. All six profiles and48 processes/720 rank-steps are qualified for complete work. The prepared eight-GPU EP receive probe and zero-GPU native attribution can now run concurrently, retaining total B GPUs≤8. Source branches and native sources remain separate; final consolidation is pending. Scope, acceptance and dependencies are unchanged.


P3/P4 reader update,2026-11-13: original EP probe exp-1113-193724-980744 is Failed/worker exit1/owner75036 exit1, all26 hashes verified unchanged and its freeze released. The minimum native auxiliary-scale correction is CPU-verified; its actual GPU effect remains pending. Existing zero-GPU analyzer exp-1113-193717-443959/owner68990 remains Running; preserve its4-file freeze and original unqualified attribution outputs. No scope, resource ceiling, acceptance threshold or fixed-target change.


P3/P4 reader update,2026-11-13: corrected EP exp-1113-202234-211908/owner53434 ended Failed/exit1. All28 hashes verified unchanged and released; auxiliary-scale correction did not eliminate the same exact backward refusal. Existing zero-GPU native analyzer remains active with four frozen source/input files; four projections are complete and TP repetition1 is exporting. P4 next tests backward permutation repeatability with retained native tensors before a further whole-model retry. Scope, fixed target, resources and tolerances are unchanged.


P3/P4 reader update,2026-11-13: originalnative analyzer now has5projections complete and lastTPexportinprogress; its4source/inputfilesremainfrozen. TP0originalcoveragehas2600measured activities beyond the scalarforwardcandidate,proven inside realTPgradientfinalization,so scalar-onlyreanalyzerdelivery isinsufficient. P3/P4 owns minimumTPfinalization metadata/compute correctionviaexistingCMDandTPwrapper. Single-rankgradientobservation failedbeforemodel for missingprescribedCUDA_DEVICE_MAX_CONNECTIONS;7hashesreleased,originalerrorretained,correctenvironmentbeforeanyretry. Scope/acceptance/resources unchanged.


P3/P4 reader update,2026-11-13: original native analyzer endedSucceeded with all6complete profiles and4hashesreleased before applying scalar/native-finalization attribution. Reanalysis exp-1113-210237-533668/owner2867 uses only existing read-onlySQLite,0GPU/8CPU/32GB,5files frozen. Do not edit these files or repeatexports while it runs. First-gradient observer endedFailed at its preserved strict refusal and released7hashes; actual layer5 input-gradient difference isolated while score/expert gradients are exact. SharedTPfinalization and fakecaller correction now pass6host,6actual-company-module and104related/simulator checks. Module owner56833 endedSucceeded and released7files. Next actual1H800 primitive checks localwork/metadata, then complete-model matched-state diagnosis and formalaccuracy. P3/P4remainin-progress; migration/fullfake/overlap/B/A/skill stillpending; scope/resources/tolerances unchanged.


P4 control scope correction,2026-11-13: the initial global deterministic native admission was intentionally stopped, without a native work result, because reachable forward histc is documented as incompatible. Its source/stop receipt remains intact. The successor enables deterministic algorithms only inside the existing actual native/fake backward observer, records each mode and restores the prior state. All five CPU scope/failure checks passed. The whole task still requires complete state, formal timing, migration, B, A and final skills; this two-step work reference does not satisfy those criteria.

P4 deterministic native milestone,2026-11-13: exp-1113-213051-270158/owner28344 endedSucceeded/exit0, all12hashes verified and released. All8ranks have two complete steps with8F/8B/onefinalization/oneoptimizer and successful updates. CPU operand validation1113u is submitted after its prerequisite dry-run; retain its8-filefreeze until terminal/hash checks. The existing strict expert probe now uses the actual native step window/mode and input provenance and can select rank0 on oneH800. Its six CPU command checks pass; actual fake/state/timing remains pending.
