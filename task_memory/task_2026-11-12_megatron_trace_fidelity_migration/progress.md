# Progress

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded completed baseline discovery, new worktree, and pending interview. |
| 2026-11-12 | Recorded Q1 acceptance, prepared Q2 from verified upstream evidence, and refreshed the phase checkpoint. |
| 2026-11-12 | Recorded Q2 acceptance and prepared the model-family decision from existing code and manifests. |

## Current State

- **completed — P1:** Inspected baseline source, timer paths, reference tools, and existing AE evidence; queried upstream public metadata; created the requested independent worktree.
- **in-progress — P2:** Q1 accepted: real distributed compute is the reference. Q2 accepted: stable `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during the task. Q3 selects mandatory model families; sizes, topology, resources, and execution scope are not finalized.
- **pending — P3–P6:** GPU measurements, RCA, any code correction, migration, validation, and experience-based skills.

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

## Investigation Command Issues

- `python` was absent from PATH; `/usr/bin/python3` 3.10.6 was available and used successfully. No environment change was required.
- A zsh test-file glob matched no files; subsequent discovery used `rg --files` with filtering. No code failure was involved.
- Broad initial reads exceeded output limits; follow-up reads targeted relevant line ranges and symbols.
- The web tool supplied no usable results; public GitHub API reads supplied the recorded upstream metadata.

## Next Actions

1. Ask Q3 and wait for the user's answer; record which existing model families must pass acceptance.
2. Continue the one-at-a-time interview with model sizes, topology, accuracy, and resource decisions, using further investigation where facts are missing.
3. After shared understanding, execute the approved measurement and migration plan and commit each verified step.

## 1. 规划完成情况

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和 worktree | PASS | 源码、既有报告、上游元数据已记录；新 worktree 已建立。 |
| P2 逐项访谈 | TODO | Q1、Q2 已采纳；Q3 等待用户选择必须验收的模型类型。 |
| P3 旧实现测量和 RCA | TODO | 实验口径与资源范围待 P2 明确。 |
| P4 修正已证实问题 | TODO | 尚无新测量，不能断言需要修改。 |
| P5a 目标兼容性分析 | TODO | 稳定版目标已固定；完整兼容性分析等待模型范围。 |
| P5b 迁移实现 | TODO | 尚未开始。 |
| P6 验证和经验归档 | TODO | 尚未开始。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** Q1 决策检查点至 Q2 记录和 Q3 准备｜**当前前沿：** P2

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅检查既有工具和任务文档，没有扩展测试框架。 |
| D2 细节反复重试 | CLEAR | 已固定上游版本，没有重复联网追逐更新或尝试修补环境。 |
| D3 支线问题修补 | CLEAR | 源码中的疑点只记录为待测假设，没有开展无关修复。 |
| D4 可并行任务停滞 | CLEAR | 独立脚本和源码/清单读取已并发；实验与迁移仍处于用户请求的访谈阶段。 |
| D5 超范围镀金 | CLEAR | 新增内容限于用户要求的 worktree、任务记录和领域词汇。 |
| D6 分析空转 | CLEAR | Q2 已获得回答，本轮新增源码证据用于区分 Q3 的模型范围。 |
| D7 路线违背 | CLEAR | 优化和迁移尚未启动；未把推荐项记录成用户决定。 |

**文档检查：** S1–S6 均未发现明显缺陷。P3–P6 为明确标记的暂定步骤；验收阈值和资源由 P2 负责解决，不能提前当作已批准标准。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P2：提交 Q2 决策及 Q3 证据，提出 Q3 并等待回答 → 完成标志：必须验收的模型类型已获明确回答并写入 requirements.md。
2. P2：继续逐项决定模型规模、并行配置、实验矩阵和验收标准 → 完成标志：具体执行计划达成共同理解。

## 4. 最值得关注的 3 点

1. Q1 已明确采用真实多卡计算作为参考，但尚无新测量，不能给出偏差百分比或 RCA 结论。
2. 迁移目标已固定为 core_v0.20.0；不再把上游版本选择当作待决问题。
3. 分支实际含 DeepSeek 的 MLA/共享专家路径；是否必须验证该路径由 Q3 决定，不能用简化 proxy 代替它的覆盖证据。
