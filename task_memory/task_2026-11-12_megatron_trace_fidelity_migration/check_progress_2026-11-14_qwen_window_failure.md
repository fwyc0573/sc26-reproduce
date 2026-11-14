## 1. 规划完成情况

**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-15 | Updated one-buffer cycle evidence and independent15-step expert result. |
| 2026-11-14 | Checked continuation after full-window reduction rejection and independent source release. |

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 | PASS | baseline/source identities 已保留。 |
| P2 | PASS | fixed target、5/10/3、5%/10%、B≤8H800 已确认。 |
| P3 | TODO | scalar clock RCA 完成；forward7.121256%与default15.589188%失败仍保留。 |
| P4 | TODO | 历史TP2八rank两step/state exact；新15step窗口旧ring拒绝；pipeline960/expert5760通过，固定新cycle资格在运行。 |
| P5a | PASS | pinned target runtime资格证据保留。 |
| P5b | TODO | P3/P4完成后迁移；尚未实施target port。 |
| P6B | TODO | full fake/formal/default/overlap尚未全部验收。 |
| P6A | TODO | B之后full-model real/fake；资源尚未最终确定。 |
| P7 | TODO | draft skill有验证经验；final/archive/branch整合尚未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 9a64bfa至1115a/b独立释放及1115c提交｜**当前前沿：** P3/P4。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 诊断脚本只覆盖当前真实失败；独立expert检查复用现有脚本。 |
| D2 细节反复重试 | CLEAR | 未重跑通过的pipeline/native；保留原失败，先比较固定算术与原始operands。 |
| D3 支线问题修补 | CLEAR | reduction/state资格属于P4既定验收。 |
| D4 可并行任务停滞 | CLEAR | CPU诊断/expert已消费；CPU21287验证固定cycle，GPU92247继续TP2，8GPU资源已满。 |
| D5 超范围镀金 | CLEAR | 未增加模型/schema/阈值；只为一处拒绝点添加诊断。 |
| D6 分析空转 | CLEAR | 独立终态/RCA完成并commit；实际独立CPU已提交。 |
| D7 路线违背 | CLEAR | coarse ops、strict equality、fixed target、B-before-A不变。 |

**文档检查：** S5 plan尾部前沿仍停留旧CPU placement，与完整capture及新Qwen失败矛盾；S1–S4/S6未发现明显缺陷。
**归因：** 无执行偏离；更新最新实际前沿，原历史记录保留。

## 3. 纠正建议

**分支：** B：记录前沿过时，先更新文档再继续。

**文档更新（先执行）：**
1. plan.md当前前沿：记录pipelinePASS、fixedringFAIL、CPU独立核验释放、GPU已完成窗口及独立expert/diagnosis作业（可直接执行，已更新）。

**需停止的偏离行为：无**

**接下去的路线：**
1. P4：消费CPU21287，验证两个DPgroup固定cycle与480payloads → 完成标志：steps1–14 held-out全部严格相等才发布ready；保留原ring失败。
2. 并行P3/P4：监控GPU92247，逐完整窗口做必要CPU资格；用已有Dense证据诊断残余 → 完成标志：全部样本保留，严格work/state与5%/10%逐case/rank报告。
3. P3/P4必要验收 → P5b/P6B → P6A → P7，沿现有依赖继续。

## 4. 最值得关注的 3 点

1. 历史ring被完整buffer否定；新cycle全channels交集唯一，但全15steps仍须验证。
2. pipeline960/expert5760已通过并复用；22CPUsourcehashes独立释放。
3. Dense residual/default、full formal、target migration、B/A和final skill仍未完成。
