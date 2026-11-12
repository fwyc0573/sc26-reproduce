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

## Current State

- **completed — P1:** Inspected baseline source, timer paths, reference tools, and existing AE evidence; queried upstream public metadata; created the requested independent worktree.
- **completed — P2:** Q1 accepted: real distributed compute is the reference. Q2 accepted: stable `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during the task. Q3 accepted: GPT and Qwen only. Q4 accepted: B first, then A because of resources. Q5 accepted: at most eight H800 GPUs concurrently across B-stage jobs. Q6 accepted: compute total/phase errors at most 5%, step error at most 10%. The concrete protocol is recorded and the latest “continue” confirms entering implementation; runtime/input qualifications precede timing acceptance.
- **in-progress — P3; pending — P4–P7:** GPU measurements, RCA, any code correction, migration, B-stage validation, subsequent A-stage real accuracy, and experience-based skills. No GPU job has been submitted. CMD control regressions now pass; higher-level CPU collection is blocked by missing TE.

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

## Investigation Command Issues

- `python` was absent from PATH; `/usr/bin/python3` 3.10.6 was available and used successfully. No environment change was required.
- A zsh test-file glob matched no files; subsequent discovery used `rg --files` with filtering. No code failure was involved.
- Broad initial reads exceeded output limits; follow-up reads targeted relevant line ranges and symbols.
- The web tool supplied no usable results; public GitHub API reads supplied the recorded upstream metadata.

## Next Actions

1. P3: fix the reproduced instrumentation-off control with a regression at the actual CMD/decorator seam; preserve trace-on baseline timing semantics.
2. P3 and P5a: qualify baseline runtime/source mounts and run paired old measurements while independently mapping the fixed target.
3. P4/P5b/P6B: fix measured causes, migrate, and pass the recorded B accuracy/overlap/full-fake matrix; A remains subsequent work.

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 0｜TODO 7

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和 worktree | PASS | 独立分支及 source/image 身份已记录。 |
| P2 决策与具体方案 | PASS | 用户已确认进入 B；Q1–Q6 固定。 |
| P3 旧实现测量和 RCA | TODO | 控制修复27项通过；GPU runtime/耗时未测。 |
| P4 修正已证实偏差 | TODO | 控制修复不代表性能偏差修正完成。 |
| P5a 目标兼容性分析 | TODO | 下一步可与 GPU 等待独立推进。 |
| P5b 迁移实现 | TODO | 依赖已证实修正和兼容性映射。 |
| P6B 小规模精度与 full fake | TODO | 三组矩阵、overlap、full fake 待实测。 |
| P6A full 真实精度 | TODO | B 后建立资源范围。 |
| P7 skills 和归档 | TODO | 待实际迁移和测试经验。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** cae8b40 检查点至控制回归通过｜**当前前沿：** P3、P5a

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 回归只锁定真实控制缺陷，27项通过后停止扩展。 |
| D2 细节反复重试 | CLEAR | 一次基于 ensurepip 错误的环境修复；无参数盲试。 |
| D3 支线问题修补 | CLEAR | 改动均建立 P3 必需的 off/NVTX 对照。 |
| D4 可并行任务停滞 | CLEAR | 首个必要控制步骤刚验证；GPU 等待期间启动 P5a。 |
| D5 超范围镀金 | CLEAR | 复用现有 flags，不新增开关/格式/缩放。 |
| D6 分析空转 | CLEAR | 已产出代码和 red/green 证据。 |
| D7 路线违背 | CLEAR | 保持 B 后 A、8卡上限，未报 CPU 为精度通过。 |

**文档检查：** S1–S6 CLEAR；同步 P3 状态，移除旧 checkpoint 的实施待确认文字。TE 缺失由 P3 runtime 前提拥有。资源/threshold/target 均未改变。
**归因：** 无。

## 3. 纠正建议

**分支：** A：当前 spec/plan 合理，无需新增范围。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P3：提交控制修复，按 runbook 启动1卡 baseline runtime/mount probe，补 higher-level 验证。
2. P3/P5a 独立：GPU 排队/执行期间进行固定 target 源码兼容性映射；probe 通过后执行旧版 paired measurement。
3. P4 -> P5b -> P6B：以测量原因指导修正、迁移及 B 验收；A 保持未完成。

## 4. 最值得关注的 3 点

1. Off 修复已验证控制行为，但实际 GPU overhead 及 compute/step 精度仍未知。
2. CPU TE 缺失阻止4个高层模块收集，必须用已声明 runtime 补验，不绕过依赖。
3. Fake 操作次数/replay/routing 差异仍须工作量核对；不能直接按 microbatch 数乘整轮耗时。
