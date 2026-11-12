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

## Next Actions

1. P3: preserve original fake on/off/NVTX timing and independent complete-kernel evidence, explicitly labelled one-F/B sampling and unmatched native work.
2. P3/P4: test loss-scale/unscale, shared-weight initialization, replay and complete-step accumulation hypotheses; establish matched finite training state before acceptance.
3. P4 -> P5b -> P6B: verify corrections, migrate fixed target and pass B matrix. A resources and full-model timing remain pending.

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和 worktree | PASS | 已固定身份与分支。 |
| P2 方案和授权 | PASS | Q1–Q6 与 B 执行已记录。 |
| P3 旧实现测量和 RCA | TODO | fit、DDP 和 oracle 通过；实际工作量与梯度不匹配。 |
| P4 修正偏差 | TODO | 尚待保留原始时间和验证因果。 |
| P5a 目标映射 | PASS | API 映射和30项 group 对比完成。 |
| P5b 迁移 | TODO | 前置测量未完成。 |
| P6B 小模型精度/full fake | TODO | 全矩阵待验证。 |
| P6A full真实精度 | TODO | B 后建立资源。 |
| P7 skills/归档 | TODO | 依赖实际迁移经验。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 10eb7f7/fit1112b 至工作量 audit 归档｜**当前前沿：** P3 原始测量与训练语义 RCA

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | audit 已运行并得到 P3 必需的工作量判定，应停止扩展并转入原始测量。 |
| D2 细节反复重试 | CLEAR | PATH 与空 sampler 是不同原因，前置假设均经实测确认，fit 已成功。 |
| D3 支线问题修补 | CLEAR | 梯度状态和工作量匹配直接属于验收前提。 |
| D4 可并行任务停滞 | CLEAR | P5a 已完成；B/A 按用户要求串行，GPU 总量4卡。 |
| D5 超范围镀金 | CLEAR | 仅加入所需测量与实际原因修复。 |
| D6 分析空转 | CLEAR | audit 给出明确 FAIL 和下一项可证伪假设。 |
| D7 路线违背 | CLEAR | 保留 B 先于 A 与数值阈值，没有声称未匹配的精度 PASS。 |

**文档检查：** S1–S6 均未发现明显缺陷；本次已更新 fit 的过时状态。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/plan 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P3：原始 on/off 与独立 oracle → 完成标志：真实观察数值、覆盖和不匹配限制均记录。
2. P3/P4：验证训练语义因果并修正 → 完成标志：完整步骤、有限梯度、初始状态和输入配对合格。
3. P5b -> P6B：固定目标迁移并验证 B → 完成标志：每 rank/phase 和 step 阈值及 full fake 功能通过。

## 4. 最值得关注的 3 点

1. fit 与四 rank audit 已成功执行；这只证明运行和 memory fit。
2. 当前1F/B versus4F/B、NaN更新和最后一级零梯度使真实/模拟精度对照不合格。
3. 必须保存原始时间再修复，优化不能用整体乘系数掩盖不同的 optimizer 次数。
