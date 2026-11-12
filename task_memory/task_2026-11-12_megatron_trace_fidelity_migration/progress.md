# Progress

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded completed baseline discovery, new worktree, and pending interview. |
| 2026-11-12 | Recorded Q1 acceptance, prepared Q2 from verified upstream evidence, and refreshed the phase checkpoint. |
| 2026-11-12 | Recorded Q2 acceptance and prepared the model-family decision from existing code and manifests. |
| 2026-11-12 | Recorded Q3 choice B and prepared Q4 on model-size accuracy coverage. |
| 2026-11-12 | Recorded Q4's B-before-A sequence; retained A as unfinished scope and moved B-stage resource limits to the next decision. |
| 2026-11-12 | Recorded Q5's eight-H800 total ceiling and began preparing numerical accuracy acceptance from existing comparison code. |
| 2026-11-12 | Recorded Q6 acceptance and continued source/environment investigation toward the concrete execution protocol. |
| 2026-11-12 | Archived Q6 acceptance and resumed investigation; narrowed the final interview to the concrete protocol. |
| 2026-11-12 | Resumed implementation, archived first-probe RCA coverage, and submitted the corrected interpreter probe. |

## Current State

- **completed — P1:** Inspected baseline source, timer paths, reference tools, and existing AE evidence; queried upstream public metadata; created the requested independent worktree.
- **completed — P2:** Q1 accepted: real distributed compute is the reference. Q2 accepted: stable `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during the task. Q3 accepted: GPT and Qwen only. Q4 accepted: B first, then A because of resources. Q5 accepted: at most eight H800 GPUs concurrently across B-stage jobs. Q6 accepted: compute total/phase errors at most 5%, step error at most 10%. The concrete protocol is recorded and the latest “continue” confirms entering implementation; runtime/input qualifications precede timing acceptance.
- **in-progress — P3; completed — P5a; pending — P4/P5b/P6B/P6A/P7:** GPU measurements, RCA, any code correction, migration, B-stage validation, subsequent A-stage real accuracy, and experience-based skills. The first 1-H800 probe failed before compute. The interpreter correction is committed in bfb4d6a; corrected probe exp-1112-191356-660772 passed runtime/GEMM and launcher returned succeeded. Baseline Nsight diagnostic passed; initial high-level suite exposed a DDP mode/control coupling, corrected suite44/44 passed. Dense fit job exp-1112-192850-442534 is active (session40289),4 H800. Model timing remains unmeasured.

## Actions and Evidence

1. Read the supplied `grill-with-docs` skill and the available `grilling`, `domain-modeling`, glossary format, and `check-progress` skills. Purpose: conduct the requested evidence-based interview and preserve decisions. Result: one decision per question; implementation awaits shared understanding.
2. Ran `git status --short --branch`, `git log -5 --oneline`, and `git submodule status` in the original repository. Result: clean `sc26-ae-functional`, baseline `f43a0510bf2468c615f53e0848041f63c1f74748`, no listed submodules.
3. Read `CMD`, trace arguments, scaling entry points, communication wrappers, AE manifests/reports, and existing reference comparison/extraction code. Reason: establish observable behavior before suggesting changes. Result: findings and hypotheses are separated in `notes.md`; no runtime bias is asserted.
4. Queried official GitHub release/main metadata. Initial `python` command failed because the host has no `python` alias. The same read-only query using `/usr/bin/python3` 3.10.6 succeeded. Result: release `core_v0.20.0` and exact observed main SHA recorded; target selection remains pending.
5. After the user's explicit worktree instruction, checked existing worktrees/branch names and ran `git worktree add -b trace-fidelity-megatron-upgrade /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade HEAD`. Result: isolated worktree at the unchanged baseline commit.
6. Added task records and a glossary containing established domain terms. Reason: preserve the original request and prevent unresolved choices from becoming assumed requirements. No ADR was created because no qualifying architecture trade-off has been decided.
7. Committed the initial investigation as `548f636`; verified the new worktree was clean and the original branch had no tracked changes.
8. Recorded the user's Q1 answer “采纳，继续” in `requirements.md` and the accepted meaning of actual compute time in `GLOSSARY.md`. Reason: make the reference contract explicit before the next decision. This accepts measurement scope, not the remaining migration/resource decisions.
9. Requeried release/main metadata, resolved the stable tag, and downloaded a scoped release/main comparison plus both package manifests/version files through Python `urllib.request`. Result: stable `core_v0.20.0` versus current main `4a9e326`; both require Python >=3.12 and PyTorch >=2.6.0. API history is divergent and the returned commit list is partial; limits are recorded in `notes.md` and `upstream_metadata.json`.
10. Self-check after Q1 documentation: kept the current frontier at P2, updated stale Q1-pending text, and prepared exactly one next question. No code changes, GPU submission, or extra target implementation was introduced.
11. Committed Q1 acceptance and upstream evidence as `82e989c`; verified a clean worktree. The user then answered Q2 with “a”, selecting the stable release and fixed commit policy.
12. Inspected existing GPT, Qwen, and DeepSeek scripts plus the AE manifests. Result: the branch contains both actual MLA/shared-expert code and a separate simplified DeepSeek proxy. Recommended Q3 covers the three existing families; a narrower two-family acceptance scope remains a real alternative. No scripts were executed.
13. Recorded Q2 in requirements/plan and Q3 evidence in notes. Self-check kept model-family choice separate from full model size and allocation, avoiding an implicit commitment to the 1024/256 logical-rank AE topologies as real GPU jobs.
14. Committed Q2 and Q3 investigation as `d022d47`; verified a clean worktree. The user answered Q3 with “b”, selecting GPT and Qwen as mandatory acceptance families.
15. Inspected the selected families' full/smaller model configurations, fake/real entry points, and existing capture memory/topology records. Reason: present a model-size decision grounded in actual supported inputs. Result: prepared Q4 with explicit limits separating full-model real accuracy from full-model fake functional regression; no platform or training commands were run.
16. Self-check after Q3 recording: removed DeepSeek from mandatory scope and did not pursue further DeepSeek investigation. Kept the full-size option conditional on a feasible, matched topology and later resource approval; did not infer a 1024/256-GPU allocation from existing fake traces.
17. Resumed from clean worktree HEAD `ca3ac31` and checked the actual requirements/plan/progress against the handoff. Recorded the user's Q4 answer “先b再a（因为资源限制）”. Reason: preserve full-model accuracy as a later requirement while prioritizing a smaller-resource deliverable. Updated the dependency graph and made B-stage GPU limits the next interview decision; no implementation or allocation was started.
18. Read real/fake parallel-group initialization, expert-gradient DDP wiring, and configurable launch arguments. Ran a CPU-only `python3` heredoc against the existing simulator group initializer: six layouts passed expected group sizes and complete rank partitions; the real/sim rank-generator ASTs matched. Result: eight GPUs can combine pipeline/expert exchange/expert-replica synchronization; four can split those checks across configurations. Runtime, fit, and timing remain unverified. Prepared eight/four-GPU ceiling options in `notes.md` without recording either as accepted.
19. Applied `check-progress` after Q4 recording and resumption. Result: retained P2 as the frontier, separated P6B from P6A, and kept GPU allocation and numerical criteria unresolved. The next action is the single resource-ceiling question, not additional release/model-family exploration.
20. Verified the previous documentation commit `e94d928` and a clean worktree. Recorded Q5 answer “a”: eight concurrent H800 GPUs across all B-stage jobs, allocating fewer where sufficient. This resolves the ceiling only; A-stage resources and the final experiment matrix remain open.
21. Located existing Qwen Nsight/trace comparison and command/kernel breakdown tools. Inspected thresholds, kernel selection, reductions, and DDP report scope. Ran two CPU-only synthetic cases through existing functions: shared-only filtering hid a constructed 10% full-compute difference, and a constructed 0% total hid 10%/20% component errors. Reason: propose acceptance that measures the user's full compute target and reuses existing tools. No measured runtime bias or implementation fix is claimed.
22. Refreshed `check-progress` after Q5: eight GPUs is accepted, Q6 remains a proposal, and exact metric accounting/repeats still belong to P2. Kept the next action at one numerical-target question; did not run the old performance scripts as if their outputs already satisfied Q1.

23. Recorded Q6 acceptance and completed pending manifest session; resumed scoped source inspection. No GPU operation/code edit occurred.
24. CPU mocks reproduced unchanged CMD trace-off/inactive-parent defects. Reason: Q1 needs a real instrumentation-off control. Counts/command retained in JSON/test report; GPU overhead remains unmeasured.
25. Inspected active input/replay, microbatch loss scaling, fixed routing/dispatcher counts. Result: fake iteration differs from accumulated real step; branch-real default Qwen is controlled routing. These inform protocol qualification rather than measured RCA claims.
26. Verified company image manifest/config SHA256 and old runtime build declarations. Initial blob401 resolved through standard Bearer read-token flow; no daemon repair/pull/build/push. Runtime unexecuted.
27. Verified missing dense inputs/scaler and model/dataset identity mismatch against archived shared-task2. Existing mock inputs can support declared diagnostics; recover a matching slowdown pair before overlap acceptance. Own prerequisites under P3/P6B; initial overlap-off compute work remains independent.
28. Completed the concrete B protocol in `plan.md`: three matched topologies, all small logical ranks, true trace-off/NVTX-only controls, complete-step/phase accounting, repeated independent windows, overlap sequence, runtime/scaler recovery, and repository-local skill delivery. Q1–Q6 are fixed; one final shared-understanding confirmation remains. No implementation or GPU measurement has started.
29. Applied `check-progress` to the resumed task records and actual Git/source evidence. Removed the stale Q6-pending checkpoint and stale image-unverified claim; owned missing prerequisites in the existing plan. Kept P2 as the frontier and reduced the next interaction to the invoked skill's final shared-understanding step.
30. The user sent “continue” after the concrete B-stage direction was shared. Recorded this as confirmation to close the interview and enter implementation; P2 completed. No repeated permission question is needed for the accepted B work. A allocation and material interface/publication expansions remain separate.

31. Resumed clean HEAD cae8b40 and read current requirements/plan/progress and diagnosing-bugs/check-progress. P3 control correction is the current implementation frontier; no repeated interview.
32. Created an isolated CPU test venv. Initial ensurepip failure was resolved with --without-pip and existing pip; fixed pytest8.3.5 installed within the venv, system Torch reused. No system dependency changes.
33. Added the regression at actual CMD/set_current_cmd/decorator/async seams. Original source:9 failed/4 passed. Ranked hypotheses: missing do_trace parent gate, missing decorator/async window gate, independent NVTX boundary sync. Each failed assertion identifies the respective entry point.
34. Implemented the minimum existing-control correction: common window/timing predicates, active CMD installation and cleanup, metadata-update/async gating, NVTX-only without drain, fake output guard. Gain: valid off/NVTX-only measurement controls; existing timers alone could not supply them. No timing rescale or capture format change.
35. After correction27 CMD tests passed. Higher-level DDP/training tests produced4 collection errors from absent transformer_engine on the CPU host; mark pending baseline runtime, not a behavior failure or pass. See test_report_2026-11-12_trace_controls.md for commands and limits.

36. Committed the verified control correction as687a806. Prepared task-specific1-H800 runtime probe and Python RJobBackend submitter; CPU dry-run and Python AST checks passed. Fixed image by the previously verified manifest digest; local source and personal cloud volume are explicit. No worker installation is in this path.
37. Read stepmind-gpu-worker and the current RJob runbook before auth/inspection. Personal local Python query of codesign inventory succeeded:62 Running job records/137 requested GPUs and2 Pending/16 requested GPUs. This inventory exceeds the stated128 capacity and is not actual available quota; do not infer free capacity or gate the authorized submission from it. Exact inventory is quota_inventory.json.

38. Committed probe scripts asba2cc24 and submitted through the current host personal Python RJobBackend. Exact job exp-1112-190104-281061; launcher session6982 remains alive. Creator i-fengyicheng and NFS source100.96.128.195:<this worktree>:<this worktree> verified. At11:05:30Z the pod was scheduled to gpu-h800-0162, container waiting ContainerCreating with Pulling event for the fixed image; no worker output yet. Evidence:runtime_platform_status.json.
39. Downloaded the fixed official target archive, recorded SHA256 and excluded symlinks in target_source.json. Initial extraction stopped on a skill symlink; scoped repeated extraction excluded links and preserved library/training files. No source replacement in the development repository.
40. P5a completed source/API/dependency/execution mapping in target_compatibility.md and target_api_map.json. Read target's AGENTS and relevant build/dependency/testing skills as required context; company's authorized platform/runtime rules remain controlling. Exact old upstream ancestry cannot be inferred from this repository's root snapshot or declared0.7.0rc0; recorded UNKNOWN, not an assumed release commit.
41. Compared unchanged target RankGenerator AST with existing sim initializer. All30 ordered group comparisons PASS across3 B and2 full fake topologies. Retained reusable experiment under tests/integration/megatron_fidelity/target_rank_groups.py and results/report. This verifies group structure, not CUDA/process-group injection or timing. Required new seams include config container, explicit group collection, DDP bucket groups and MoE probability all-to-all.

42. First probe completed with business marker BASELINE_RUNTIME_PROBE_FAIL and container ExitCode1; exact platform/replica Failed. Runtime report shows H800, CUDA12.1.105, NSys2024.4.2.133, NCU2024.3.0.0, source mount and Python3.9.18. Torch/TE/apex/grouped_gemm/pytest absent from selected /opt/conda/bin/python. No GPU compute measurement ran.
43. RCA source evidence: SC26-AE/setup-gpu.sh:16 explicitly fixes /opt/conda/envs/megatron_env/bin/python. The new launcher incorrectly used PATH python (conda base), an agent implementation error. Changed only the host submitter to the existing absolute interpreter; retain original runtime_probe.json and give corrected probe its own output path. No worker dependency install or image change. Failure evidence collector invoked for exact job/replica11:01–11:12Z; inspect coverage before final RCA archive.

44. Resumption checked clean HEAD bfb4d6a and actual task/source artifacts. First-probe collector objects confirm user command exit1 at11:05:42Z followed by critical-task-failed cleanup at11:05:46Z. Both audit reads timed out after45 seconds; existing DeepScan count0. Selected records are runtime_probe_first_rca.json; initiating manual-stop fields remain UNKNOWN. No preemption/OOM cause is inferred.
45. Submitted corrected probe exp-1112-191356-660772 through the personal local Python RJobBackend, same pinned image/NFS source,1 H800/codesign. Hypothesis before submission: image-prescribed /opt/conda/envs/megatron_env/bin/python supplies baseline imports and GPU GEMM; success requires business report and terminal evidence, not placement alone. Launcher session67531 remains alive; original outputs are preserved.

46. Corrected runtime probe PASS: Python3.9.18 at the prescribed interpreter, Torch2.1.2+CUDA12.1, TE1.3.0+5b90b7f, apex0.1, grouped_gemm0.0.1, pytest8.4.1, and current training imports succeeded. One H800 visible; GPU GEMM exact. Launcher returned succeeded and exited0. See runtime_probe_megatron_env.json and runtime_submission_megatron_env.json. No worker dependencies were installed; NCU version mismatch remains a qualification limit.
47. Prepared the minimum P3 independent-oracle diagnostic and pending higher-level suite. CPU AST/--help and personal submitter dry-run passed. Submitted1-H800/codesign job exp-1112-192021-838996 from the same NFS source; session55887 alive. Pre-run hypothesis: launch-correlation records should recover all54 intentional compute kernels across two streams and three phases, including GPU execution after host NVTX ends; export schema and any omissions will determine the parser change. This diagnostic is not model timing acceptance.

48. Initial high-level image suite:1 failed/36 passed. Failure is actual Bucket behavior: when CMD is inactive, start_grad_sync loses the fake execution mode and attempts real all_reduce. Fixed the cause using the existing independent fake-profile sign; trace eligibility reuses CMD's timing predicate. Both fake all-reduce/reduce-scatter and off/warmup/NVTX states are covered. Initial failure evidence and audit40s timeouts retained in baseline_oracle_1112a_rca.json.
49. Affected suite job exp-1112-192445-539525:44 passed,0 errors/failures/skips,6.845s. Same image/interpreter/source; creator/NFS/GPU terminal evidence in baseline_regressions_1112b_status.json, JUnit selected result in baseline_regressions_1112b_result.json. Platform/replica Succeeded, container exit0/restart0. Refined the off/NVTX test flags afterward to mirror argparse's do_trace/trace_ddp constraint; dense fit reruns that module before training.
50. Actual Nsight schema/projection shows54 intentional kernels uniquely launch-correlated across streams7/13 and3 phases;6 outlive host CMD. Existing host clipping records0.385458/0.374856/0.350954ms versus actual per-phase unions5.232710/5.208008/5.207110ms. These are artificial asynchronous diagnostics, not Megatron bias. Independent whole-step union15.354136ms differs from kernel/phase sum15.647828ms; preserve that distinction.
51. Added task-specific analyze_nsys_launches.py, reusing existing labels/union logic and explicit phase provenance, complete intervals and missing/ambiguous correlation rejection. Retained12,864-byte selected actual fixture. CPU replay regression3/3 PASS (Python3.10.6/pytest8.3.5); committed oracle/probe/fixture/result as7dda402. No kernel-name-only communication oracle, timing rescale, or simulator format change.
52. Submitted dense fit/protocol job exp-1112-192850-442534,4 H800/codesign,32CPU/256GB, same company image and local NFS source. Native PP2/DP2 with4 microbatches and fake rank0 execute2 training/one warmup+one fake profile iteration respectively, with timing disabled and overlap off. This qualifies fit/control/execution, not the5/10/3 timing protocol. Creator/source/node0083 verified; ContainerCreating snapshot; launcher40289 alive. Durable logs/replay under cloud old_dense_fit_1112a/. Test command vectors and CPU dry-run retained.
53. Scoped persistent target prerequisite check found CPU-host CPython3.12.13 at /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python. Existing miles-agent-opd-cpu has Torch2.11.0/packaging25.0/numpy2.2.6/pytest9.1.1 but no TE/native extension. These are metadata observations only, not a selected/qualified Megatron runtime; no unrelated env was changed. Target runtime preparation remains necessary.

54. Dense fit1112a failed before model construction. Nine updated DDP scaling cases passed in7.586s. Dataset Makefile selected /opt/conda/bin/python3 via PATH, missing pybind11/includes; native rank0 exited1 at11:33:12Z, worker exit1 at11:33:13Z, platform critical-task cleanup11:33:17Z, launcher stop afterward. Exact objects/events/logs and audit25s timeouts retained in old_dense_fit_1112a_rca.json; no GPU timing result exists.
55. Corrected fit subprocess PATH by prepending the already selected interpreter directory. This preserves the existing Makefile and image dependency set. CPU Python3.10.6 dry-run passed; next hypothesis test uses identical dimensions/image/resources and must reach model execution with the prescribed python3/python3-config. The44-case GPU suite and updated9-case fixture now qualify the independent fake-profile-sign DDP fix for commit.

56. Fit1112b confirmed PATH fix: helper compiled8.223s with prescribed pybind11 includes; model has3,432,325,120 local parameters per PP shard. Nine scaling cases again passed. An independent configuration failure occurred: eval_iters0 yields mock validation/test sizes0, yet cyclic samplers assert nonempty. CPU exact-constructor reproduction gives0 -> FAIL and1 -> PASS. Set only fit eval_iters1; old train entry never invokes evaluation. Exact RCA retained; audits25s timeout/no DeepScan do not justify speculation.
57. Submitted fit1112c exp-1112-193954-713351,4 H800/codesign, same image/model/local NFS. Latest snapshot: Starting/ContainerCreating on gpu-h800-0086,creator/source verified; launcher82191 alive. Keep one submission and wait for original run, no duplication. Added pending audit_old_dense_work.py to observe native/fake operation counts, input tensor fingerprints, grad norm and actual loss scaling; AST/--help PASS, runtime not yet tested. It is explicitly a perturbed work audit, not an accuracy oracle.

## Investigation Command Issues

- `python` was absent from PATH; `/usr/bin/python3` 3.10.6 was available and used successfully. No environment change was required.
- A zsh test-file glob matched no files; subsequent discovery used `rg --files` with filtering. No code failure was involved.
- Broad initial reads exceeded output limits; follow-up reads targeted relevant line ranges and symbols.
- The web tool supplied no usable results; public GitHub API reads supplied the recorded upstream metadata.

58. Resumption archived fit1112c and work1112a actual outputs and personal API terminal snapshots: both platform/replica Succeeded. Fit native/fake commands returned0; work audit native plus all4 fake ranks returned0. Build interpreters resolve to the image's Megatron environment. No task GPU job remains active.
59. P3 work qualification FAIL: all4 corresponding parameter names/shapes/dtypes match, but native4F/4B versus fake1F/1B per round; native all-rank norms NaN while updates succeed; fake ranks0/1 finite and ranks2/3 zero. Native config.grad_scale_func is set, fake unset, both reported loss scale2^32. Fingerprints match native step0 microbatches0/1 rather than matching complete steps. Selected evidence old_dense_work_1112a_result.json; raw CPU copies in /data/ycfeng/tmp/megatron-dense-work-1112a-evidence. Tensor-copy audit is not timing acceptance.
60. P3 next falsifiable diagnosis: disabled mixed-precision unscale/nonfinite/skip path predicts native NaN still updates; last-stage shared output is explicitly zeroed before a world1 all-reduce, predicting zero fake decoder input gradients. Measure original fake controls first, and probe initial weights/gradients separately before changes. Each issue is owned by P3/P4; no whole-iteration rescale or model accuracy claim.

61. P3 prepared original dense on/off/NVTX diagnostic for all4 fake ranks,1 warmup/1 measured each,1 H800. CPU AST and dry-run PASS. Pre-run hypotheses: original rounded CMD/sub-op totals can differ from independent launch-correlated GPU active intervals; per-CMD synchronizations can increase on/off wall duration. All results remain one-F/B sampling, not matched native or formal5/10/3 acceptance. Source training/timer behavior remains unchanged at ff6f140.

62. P3 CPU red-capable production-method probe ran under Python3.12.13/Torch2.11.0+cu130: original optimizer leaves[8,-4] unchanged at loss-scale4 and updates NaN gradients; no scaler update occurs. Actual LanguageModule setup on CPU with single-rank identity all-reduce zeros a nonzero shared head, and real autograd decoder input gradients are0. Selected old_training_state_original.json; command /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-probe-training-state.py exits1 at explicit expected-unscale assertion. This confirms code-path causes with mocked collective/GPU placement, not timing or full model equivalence. Original GPU controls still await image creation; training source unchanged.

63. P3 prepared one additional four-H800 actual-model audit to confirm the minimized CPU causes: capture initial shared-weight norms/small leading values and count actual unscale/scaler-update calls without modifying training behavior. Expect native last head nonzero, fake last head0, and original optimizer unscale/update counts0. Runs independently of the1-H800 original timer diagnostic under total5<=8; both write separate replay/evidence paths. No numerical timing acceptance.

64. Original rank0 diagnostic produced off140.556564ms, on132.718877ms and NVTX141.902236ms; on F/B/optimizer18.33/15.93/75.02ms. Single measured sample cannot determine perturbation or formal accuracy. Independent SQL extraction caught a harness range-stack bug: sample1 NVTX host37.836430ms versus actual wrapper141.902236ms, containing only FWD kernels because caller range_pop closed the nested sample range. All Nsight projections remain unqualified; not a compute-bias claim. Replace sample push/pop with independent range_start/range_end and rerun only affected NVTX modes; original off/on timers/source remain unchanged.

65. Actual-model work1112b confirms both CPU causes: native all4 shared norms290; fake first ranks0/1 norms290 and last ranks2/3 norms0. All original optimizer unscale/scaler-update counts0. All commands returned0; launcher succeeded. Use existing replay cache for first-stage initial shared weight and optimizer.reload_model_params after last-stage copy; no arbitrary random replacement. Preserve source until the corrected original Nsight boundary run finishes.

66. Corrected original Nsight sample boundary1112b completed all4 ranks; measured host ranges135.308/155.554/133.840/138.045ms contain1795/1795/1645/1645 launch-correlated kernels with no orphans. Kernel active sums96.660/96.500/86.021/86.021ms are all launched kernels, not qualified compute: missing cross-thread backward provenance/compute phases still leaves unknowns, and memcpy/memset are not included. Independent source observed187/186/63/63 kernels outlive their host CMD; never use host clipping as the oracle. Both old-model GPU jobs have ended; original training/timer evidence remains preserved.
67. P4 implements two confirmed causes after original evidence: restored existing unscale/scaler-update/nonfinite-skip sequence; fake last-stage initial shared weight now loads its corresponding first-stage cache tensor and reloads optimizer main params. Existing replay cache/type and optimizer reload API are reused; missing first-stage capture fails clearly rather than retaining a zero/random head. No loss-scale coefficient or timing rescale added. Updated P3/P4 dependency to a per-cause loop; remaining baseline cases and full acceptance still precede P5b. Verification pending.

68. P4 CPU production-method loop now passes finite unscale and nonfinite skip assertions after restoration; report native preparation changes separately from still-broken fake scaling. Prepared affected high-level53-case image suite plus actual dense two-step/all4-fake audit to check native skips/scaler updates and last-stage replay/main-param equality. Pre-run expectations: native nonfinite steps skip; unscale invoked once per step; fake head initial norm290/main_params equal. Full fake/native gradient equivalence remains unqualified.4 H800, no other task jobs active.

69. Work1112c exp-1112-201710-226224 stopped at new regression suite:50 passed/3 failed/0 skipped,7.65s. Three agent-written tests placed AMP-unscale inputs on CPU, unsupported by image Torch2.1.2; the existing production CUDA path was not exercised by those failures, and native/fake workloads were not reached. Correct only test tensors to CUDA; no package install, fallback, or source behavior change. Rerun same4-H800 case in new output. Preserve exact failure/RCA before rerun.

70. P4 work1112d exp-1112-201951-282928 completed:53/53 tests passed in7.426s; native and all4 fake rank commands returned0. Creator/local NFS/four H800 identities and platform/replica Succeeded,exit0/restart0 verified. Native all-rank unscale/scaler totals1,2 and nonfinite skip now correct. Fake shared head norm0->290 on ranks2/3; complete FP32-main/model equality=True on all4 ranks. These two corrections are verified independently of remaining work qualification.
71. P3/P4 restored unscale exposes the next distinct cause: fake grad_scale_func remains unset, producing about1e-7/1e-8 gradient norms and successful updates while native skips. Native4F/B versus fake1F/B persists. Do not treat correctness of restored AMP preparation as finite/matched reference PASS. Next cause tests must use matching loss normalization/scaling and complete microbatch accumulation/replay.
72. P3 retained backward-thread diagnosis in old_dense_autograd_threads.json:620 rank0 kernels/13.248104ms launch on the autograd CPU thread, while main thread has1175/83.411654ms. Same-thread-only CMD attribution cannot qualify these kernels. Need actual autograd operation provenance before assigning cross-thread launches; host-time coincidence is insufficient. Work1112c selected failure RCA archived with15s audit timeouts and UNKNOWN initiating stop fields.

73. Committed verified AMP/shared initialization and actual-model evidence as246461d; original controls/autograd limits as149ba84. P4 next correction uses existing logical microbatch calculator (already fake_dp-aware): fake 1F1B pipeline warmup/steady/cooldown now executes every microbatch and exactly one optimizer per complete step. Warmup/profile use one step loop; iteration and microbatch replay keys are distinct, and exact per-microbatch resolution never substitutes a legacy cache. Existing DDP no_sync covers all but final backward. No simulator format change or timing coefficient.
74. P3/P4 scalar production-function CPU replay demonstrates hardcoded loss/2 yields2x gradient at4 microbatches and4x at8; all4 original cases FAIL and corrected loss/get_num_microbatches cases PASS across scales1/16. Fake config now uses optimizer.scale_loss as native does. Added call-seam regression and exact replay-key check. CPU result old_scaling_loss_probe.json is arithmetic only, not runtime qualification.
75. Prepared work1112e4-H800 same-image audit and62-case suite. Pre-run predictions: each native/fake round4F/4B; exactly one optimizer/scaler update; last-stage scaling present and nonfinite skip at unchanged default2^32; exact batch fingerprints now align native step/microbatch. First-stage synthetic gradient fallback may still prevent matched gradients/optimizer. Record that failure rather than modifying timings. Full parameter-byte identities are retained only to prevent expensive measured runs on unmatched initial weights. CPU AST/launcher dry-run PASS; no other task GPU job active.

76. Work1112e exact job exp-1112-203202-589310 remains Starting in personal API snapshot; one submission and launcher61629 retained. Prepared independent1-H800 autograd sequence probe (total requested5<=8): official PyTorch v2.1.2 profiler.py documents forward seq/backward stashed-seq linkage and thread-local sequence caveats; HTTP fetch succeeded after web-tool empty responses. CPU exact-gradient oracle PASS; --help/AST PASS. Pre-run prediction: second-thread backward CUDA launches will be enclosed by stashed-seq ranges linked to forward nodes; unresolved/thread-collision cases remain unqualified rather than assigned by time. Three diagnostic samples, not5/10/3 model acceptance.

77. Work1112e exp-1112-203202-589310 completed:62/62 tests,8.382s; native and four fake workloads returned0; creator/local NFS/four H800/Succeeded/exit0/restart0 verified. Each of two steps now has4F/4B and one optimizer; all input fingerprints match exact step/microbatch. Fake last stages match native scaler/skip; first stages still synthetic-gradient updates versus native nonfinite skip. No timing acceptance.
78. Signed-zero RCA confirms actual shared tensor has126 negative zeros; canonicalized full hash equals native and torch.equal=True. Original raw-byte False remains preserved as storage evidence; audit now normalizes zero only for CPU identity and retains raw_sha256. Actual function CPU check passes equality, raw difference and nonzero mutation detection. No model weight edit.
79. Autograd sequence probe exp-1112-203336-451018 Succeeded,1 H800; three measured samples each have5 main-thread+7 backward-thread kernels, exact gradient2. All backward launches have actual node ranges, but Torch2.1.2 uses seq/op_id labels rather than literal stashed-seq. Explicit operator/phase linkage still required; timing/thread-window guesses remain invalid. Both jobs ended; no task GPU job active.
80. Target CPU runtime preparation: Python3.12.13/Torch2.6.0+cu124 and TE2.20.2 core wheels installed; official CUDA12.3.2 nvcc/cudart/cccl manifests verified. TE extension build1 lacked nccl/cusparse headers; build2 lacked cublas_v2.h. Before build3 inspected official source get_cuda_include_dirs and every required NVIDIA wheel header; use supported NVTE_BUILD_USE_NVIDIA_WHEELS=1 plus toolkit CPATH. Hypothesis: all wheel header paths become visible, eliminating missing-header failures; build3 session43124/log /data/ycfeng/tmp/megatron-target-te-torch-build-wheels.log. Target imports/GPU runtime not qualified; PyPI TE is not the target dev pin.

## Next Actions

1. P4: commit verified complete-step schedule/loss/replay-key changes and selected evidence.
2. P3/P4: native activation/gradient replay plus shared/DP gradient and optimizer state; require finite matched full work before timing acceptance.
3. P3: independent autograd/compute/comm provenance, including memcpy/memset; run formal5/10/3 only when qualified.
4. Target runtime build/import qualification can advance on CPU alongside P3/P4. P5b/P6B still require old-model measurement/correction; A resources remain separate.

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和 worktree | PASS | 固定身份和隔离分支已提交。 |
| P2 方案和授权 | PASS | Q1–Q6/B 协议已记录。 |
| P3 旧实现测量和 RCA | TODO | 原始 controls、完整工作量和跨线程证据已有；compute oracle 未合格。 |
| P4 修正偏差 | TODO | AMP/shared 初始化和完整 schedule/loss 已复验；梯度仍不匹配。 |
| P5a 目标映射 | PASS | 固定目标兼容性映射已有报告。 |
| P5b 迁移 | TODO | 等待旧版测量；CPU runtime 正在准备。 |
| P6B 小模型精度/full fake | TODO | 正式测量和迁移未完成。 |
| P6A full 真实精度 | TODO | B 后建立资源。 |
| P7 skills/归档 | TODO | 依赖真实迁移及 B/A 经验。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 246461d/149ba84 至 work1112e 和 autograd probe 验证｜**当前前沿：** P3/P4 匹配训练状态、独立 compute 归属

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | actions73–79 直接验证完整 step/身份/归属；现有 audit 已暴露 synthetic gradient，停止无关扩展。 |
| D2 细节反复重试 | CLEAR | runtime 两次失败定位不同缺失头文件；第三次前读取官方全量 include 选择，检验明确缺失路径假设。 |
| D3 支线问题修补 | CLEAR | signed-zero 修正避免误判已有模型证据；其余工作直接属于 P3/P4/runtime 前提。 |
| D4 可并行任务停滞 | CLEAR | 四卡工作和一卡 provenance 同时运行，总5≤8；CPU runtime 独立推进。 |
| D5 超范围镀金 | CLEAR | 未扩展 simulator 格式、模型或阈值。 |
| D6 分析空转 | CLEAR | 完整步骤和 loss correction 已有62项/实际模型结果，产生可提交交付物。 |
| D7 路线违背 | CLEAR | 保留原始证据后逐原因修正；B 先 A 后、固定 target 不变。 |

**文档检查：** S1–S6 均未发现明显缺陷。最新记录保留未合格梯度和 compute 归属，未把执行 PASS 当精度 PASS。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/plan 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P4：提交完整 schedule/loss/replay keys → 完成标志：代码和已验证证据进入同一可审阅 commit。
2. P3/P4：native replay、DP/shared gradients 和 optimizer → 完成标志：有限、逐 rank 匹配的完整工作量。
3. 并行：P3 provenance ‖ CPU runtime qualification → 完成标志：独立完整 compute 归属；目标 imports 可用。
4. P3/P4 -> P5b -> P6B → 完成标志：逐 rank/phase≤5%、step≤10% 和 full fake 功能验证。

## 4. 最值得关注的 3 点

1. 62项和实际四 rank 复验支持完整步骤修复；首级 synthetic gradient 仍阻断训练状态资格。
2. shared hash 差异只是 signed zero，不应修改模型初始化。
3. 跨线程节点证据已取得；正式 compute 归属、固定目标 runtime/migration 和 A 均未完成。
