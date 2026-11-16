## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Checked completed Dense results, first Qwen failure RCA and corrected CPU prerequisite; updated current frontier. |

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
**检测窗口：** 1117c Dense完成checkpoint 至1117l｜**当前前沿：** 修复target Qwen AOT诊断兼容性，完成CPU资格后提交native successor。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | CPU编译图/Gloo检查只补首个native暴露的兼容前提，通过后停止扩展。 |
| D2 细节反复重试 | CLEAR | 首个CUDA失败由CPU精确复现缩小到AOT标志；J空fixture发布错误只改fixture，K通过，未盲目GPU重试。 |
| D3 支线问题修补 | CLEAR | reader释放和Qwen资源检查处于P5b所需路径；清理由用户要求。 |
| D4 可并行任务停滞 | CLEAR | 此前八卡资源冲突已结束，下一步立即启动已准备Qwen。 |
| D5 超范围镀金 | CLEAR | 无新核心接口、格式、阈值或泛化方案。 |
| D6 分析空转 | CLEAR | 首个native失败已完成RCA；CPU编译与Gloo资格通过，进入native successor。 |
| D7 路线违背 | CLEAR | 保留粗ops/strict equality/native fusion，未用active替代coarse验收。 |

**文档检查：** S5：前一frontier仍写Qwen ready/unsubmitted；需同步首个nativeFAIL和最终CPU K资格。S1–S4/S6未发现新增缺陷。
**归因：** 无执行偏离；S5为状态未同步。

## 3. 纠正建议

**分支：** B：spec/tickets存在缺陷，先更新文档再继续。

**文档更新（先执行）：**

1. 两分支plan.md当前前沿/P5b/dependency：同步首个Qwen native失败、八卡释放、AOT cause、CPU K通过与succesor前沿（可直接执行，已落实）。
2. progress.md记录active诊断PASS与raw失败并存，owner tool exit UNKNOWN（可直接执行，已落实）。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 提交已准备target Qwen8H800原始work/operand采集 → 完成标志：两case、八ranks、十五步native状态和原始TP/EP/DP/pipeline完整，然后CPU输入资格和strictfake。
2. 并行：旧Dense/Qwen现有coarse timing与通信/observer证据分析 → 完成标志：按每case/rank/phase的5%和step10%判定，保留失败，完成所需最小修复。
3. 完成target完整compute/default/overlap/fullfake B矩阵 → B通过后再确定A资源，最后技能/English archive/分支整合。

## 4. 最值得关注的 3 点

1. 首个target native因AOT graph条件失败；CPU scope修复通过，CUDA/state仍未通过。
2. target Dense rank0十五步255字段exact，rank3 active诊断通过；raw/compute/timing验收仍需完成。
3. 八卡失败allocation已释放；successor只在最终CPU/SDK与源资格通过后提交，保留原错误。
