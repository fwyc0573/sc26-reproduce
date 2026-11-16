## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Independently verified completed results and historical terminal evidence; corrected current status. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | 固定源码及隔离分支已记录。 |
| P2 decisions | PASS | B先A后、八卡总上限和5%/10%标准不变。 |
| P3 old measurement/RCA | TODO | rank3三十样本诊断完整；raw timing仍有失败，完整矩阵未结束。 |
| P4 corrections | TODO | default三十步PASS，完整compute/overlap仍未验收。 |
| P5a target mapping | PASS | 固定target映射已完成。 |
| P5b migration | TODO | Dense rank0十五步exact；Qwen CUDA/其他Dense ranks待完成。 |
| P6B | TODO | compute/default/overlap/full fake矩阵未完成。 |
| P6A | TODO | B通过后确定资源。 |
| P7 skill/archive | TODO | draft未完成，最终分支整合未做。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** check_progress_2026-11-15_target_communication.md 至1117c｜**当前前沿：** 消费完整Dense结果，释放reader，启动target Qwen native。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用已完成analyzer，核验canonical结果后停止；SDK更改只解决已观测Pod回收。 |
| D2 细节反复重试 | CLEAR | 初次Pod404后读取可用历史状态，未重提旧作业或重复实测。 |
| D3 支线问题修补 | CLEAR | reader释放和Qwen资源检查处于P5b所需路径；清理由用户要求。 |
| D4 可并行任务停滞 | CLEAR | 此前八卡资源冲突已结束，下一步立即启动已准备Qwen。 |
| D5 超范围镀金 | CLEAR | 无新核心接口、格式、阈值或泛化方案。 |
| D6 分析空转 | CLEAR | target十五步状态和rank3诊断完成、三个reader释放。 |
| D7 路线违背 | CLEAR | 保留粗ops/strict equality/native fusion，未用active替代coarse验收。 |

**文档检查：** S5：两分支plan.md仍写Running、strictfake3/15和rank3 8/12，已与完成证据冲突。S1–S4/S6未发现新增缺陷。
**归因：** 无执行偏离；S5为状态未同步。

## 3. 纠正建议

**分支：** B：spec/tickets存在缺陷，先更新文档再继续。

**文档更新（先执行）：**

1. 两分支plan.md当前前沿/P5b/dependency：同步rank3和Dense rank0完成、历史终态、source释放以及下一步Qwen（可直接执行，已落实）。
2. progress.md记录active诊断PASS与raw失败并存，owner tool exit UNKNOWN（可直接执行，已落实）。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 提交已准备target Qwen8H800原始work/operand采集 → 完成标志：两case、八ranks、十五步native状态和原始TP/EP/DP/pipeline完整，然后CPU输入资格和strictfake。
2. 并行：旧Dense/Qwen现有coarse timing与通信/observer证据分析 → 完成标志：按每case/rank/phase的5%和step10%判定，保留失败，完成所需最小修复。
3. 完成target完整compute/default/overlap/fullfake B矩阵 → B通过后再确定A资源，最后技能/English archive/分支整合。

## 4. 最值得关注的 3 点

1. rank3 active最大误差1.082%，raw仍有73项失败；不是formal compute PASS。
2. target Dense rank0十五步255字段exact；其他ranks和timing仍需完成。
3. 已释放原reader；Qwen资源检查读取RJob状态，避免依赖被回收Pod。
