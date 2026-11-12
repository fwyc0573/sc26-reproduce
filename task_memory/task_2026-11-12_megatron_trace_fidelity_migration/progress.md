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

## Current State

- **completed — P1:** Inspected baseline source, timer paths, reference tools, and existing AE evidence; queried upstream public metadata; created the requested independent worktree.
- **in-progress — P2:** Q1 accepted: real distributed compute is the reference. Q2 accepted: stable `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during the task. Q3 accepted: GPT and Qwen only. Q4 accepted: B first, then A because of resources. Q5 accepted: at most eight H800 GPUs concurrently across B-stage jobs. Numerical criteria, exact topology, runtime, and shared understanding remain unresolved.
- **pending — P3–P7:** GPU measurements, RCA, any code correction, migration, B-stage validation, subsequent A-stage real accuracy, and experience-based skills. No GPU job has been submitted.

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

## Investigation Command Issues

- `python` was absent from PATH; `/usr/bin/python3` 3.10.6 was available and used successfully. No environment change was required.
- A zsh test-file glob matched no files; subsequent discovery used `rg --files` with filtering. No code failure was involved.
- Broad initial reads exceeded output limits; follow-up reads targeted relevant line ranges and symbols.
- The web tool supplied no usable results; public GitHub API reads supplied the recorded upstream metadata.

## Next Actions

1. Ask Q6 on numerical compute/step accuracy targets using the prepared options in notes; wait for and record the user's answer.
2. Continue the one-at-a-time interview with topology, accuracy, and resource decisions, using further investigation where facts are missing.
3. After shared understanding, execute the approved measurement and migration plan and commit each verified step.

## 1. 规划完成情况

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 0｜TODO 8

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和 worktree | PASS | 源码、既有报告、上游元数据已记录；新 worktree 已建立。 |
| P2 逐项访谈 | TODO | Q1–Q5 已记录；下一项是 compute 与整步的数值误差目标。 |
| P3 旧实现测量和 RCA | TODO | 实验口径与资源范围待 P2 明确。 |
| P4 修正已证实问题 | TODO | 尚无新测量，不能断言需要修改。 |
| P5a 目标兼容性分析 | TODO | 稳定版目标及 GPT/Qwen 范围已固定；执行配置仍待确定。 |
| P5b 迁移实现 | TODO | 尚未开始。 |
| P6B 小规模精度与大模型 fake 验证 | TODO | 已确定优先顺序；尚无 GPU 测量。 |
| P6A 大模型真实精度验证 | TODO | 保留在最终范围内；依赖 B 和可行的后续资源。 |
| P7 skills 和完成归档 | TODO | 等待实际迁移经验和验证结果。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** Q4 检查点至 Q5 记录和 Q6 验收调查｜**当前前沿：** P2

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用已有比较函数验证两个验收反例；没有扩展框架或实现新分析器。 |
| D2 细节反复重试 | CLEAR | 合成检查一次通过；没有反复更换阈值或运行参数。 |
| D3 支线问题修补 | CLEAR | 调查限于完整 compute 与整步验收；未修复发现的历史工具行为。 |
| D4 可并行任务停滞 | CLEAR | 独立源码读取已并发；B 后 A 为用户明确的资源约束。 |
| D5 超范围镀金 | CLEAR | 仅更新任务记录，没有扩展实现或提交 GPU 作业。 |
| D6 分析空转 | CLEAR | Q5 已接受；发现的现有工具及合成检查直接限定 Q6 的判据，随后提出单个问题。 |
| D7 路线违背 | CLEAR | 保留 A 目标和 8 卡总上限，未把阈值建议或合成数值写成真实结果。 |

**文档检查：** S1–S6 均未发现明显缺陷。Q5 已同步 requirements/plan；P2 仍负责数值目标、计时口径和重复性，不能把历史工具默认值当作已接受的验收标准。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P2：提交 Q5 决策及 Q6 判据证据，提出单个精度目标问题 → 完成标志：数值误差目标获得实际回答并写入 requirements.md。
2. P2：继续逐项决定并行配置、实验矩阵和验收标准 → 完成标志：具体执行计划达成共同理解。

## 4. 最值得关注的 3 点

1. Q1 已明确采用真实多卡计算作为参考，但尚无新测量，不能给出偏差百分比或 RCA 结论。
2. 先 B 后 A 已明确；B 完成后仍不能宣称 GPT-175B 或 Qwen full 的真实精度通过。
3. 现有比较工具可复用，但共享 kernel 筛选及仅看总量会隐藏构造出的差异；真实测量仍未开始。
