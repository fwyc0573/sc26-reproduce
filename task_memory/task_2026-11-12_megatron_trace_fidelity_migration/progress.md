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
- **in-progress — P3; pending — P4–P7:** GPU measurements, RCA, any code correction, migration, B-stage validation, subsequent A-stage real accuracy, and experience-based skills. No GPU job has been submitted.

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
| P1 基线和 worktree | PASS | 基线固定，独立分支已建立；上游及镜像身份已归档。 |
| P2 决策与具体方案 | PASS | Q1–Q6 和具体方案已记录；用户在收到 B 阶段方向后回复 continue，进入实施。 |
| P3 旧实现测量和 RCA | TODO | CPU 已复现 trace-off 控制缺陷；没有 GPU 测量或耗时结论。 |
| P4 修正已证实问题 | TODO | 控制缺陷与性能偏差分开；实现仍待共同理解。 |
| P5a 目标兼容性分析 | TODO | 目标固定，源码/runtime 迁移映射待执行。 |
| P5b 迁移实现 | TODO | 尚未开始。 |
| P6B 小规模精度与 full fake | TODO | 具体矩阵已提出；runtime、replay 和同源 slowdown 工件有明确归属。 |
| P6A full 真实精度 | TODO | 保留在范围内；依赖 B 与后续可行资源。 |
| P7 skills 和归档 | TODO | 仓库内交付位置已提出；等待实际经验和 B/A 验证。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** Q5 检查点至 Q6 接受、恢复调查及具体方案形成｜**当前前沿：** P3、P5a

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 一次 CPU 控制复现用于界定必要 off 对照；没有新框架或工具泛化。 |
| D2 细节反复重试 | CLEAR | Registry401 是标准认证挑战，后续 read-token 请求成功；没有反复替换 workaround。文档 heredoc 一次修正不涉及业务行为。 |
| D3 支线问题修补 | CLEAR | 输入、routing、scaler、runtime 均影响 P3/P6B；本轮仅调查，没有无关修复。 |
| D4 可并行任务停滞 | CLEAR | 独立读取已并发；用户最新 continue 已确认进入实施，P3/P5a 可独立推进。B 后 A 为用户资源决定。 |
| D5 超范围镀金 | CLEAR | 三组拓扑覆盖所选 GPT/MoE 机制；skill 交付在仓库内，未新增模型或全球安装。 |
| D6 分析空转 | CLEAR | Q6 已形成决定，新证据改变了 off 对照、操作次数、routing 和环境前提；具体协议已完成，停止继续拆普通实施问题。 |
| D7 路线违背 | CLEAR | 已记录最新 continue 的执行确认；未把 CPU 复现写成 GPU 性能通过。 |

**文档检查：** S1–S6 当前均未发现明显缺陷。此前 checkpoint 的 Q6-pending 和 image-unverified 文字已与最新证据同步；plan 明确拥有 P3/P6B 依赖，不将缺失 scaler 放大为所有调查的阻塞。A 资源仍是后续独立条件。
**归因：** 无。

## 3. 纠正建议

**分支：** A：当前 spec/plan 合理，无需新增范围。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P3：修正已复现的 off 对照，并保持 trace-on 基线 → 完成标志：实际 CMD/decorator 回归通过，无 off 同步/计时/残留。
2. P3 与 P5a：确认后独立推进旧实现测量/必要控制修正与固定目标兼容性映射 → 完成标志：测量、差异及来源证据完整，接口改动有实际依据。
3. P4 -> P5b -> P6B：修正、迁移、执行三组精度/overlap 和 full fake 验收 → 完成标志：按 Q6 分 case/rank 记录通过或失败，A 明确保留未完成。

## 4. 最值得关注的 3 点

1. 已复现 `do_trace=False` 不关闭计时/同步；GPU 开销大小仍无测量，不能报告偏差百分比。
2. Fake 每轮不等于真实完整 step；Qwen 默认真实路径固定 routing。协议已明确工作量/语义核对及新版普通 routing 验证。
3. 镜像 build 声明是旧 runtime，同源 scaler 缺失；这些前提已归属具体步骤，用户已确认继续，先修正控制对照再执行。
