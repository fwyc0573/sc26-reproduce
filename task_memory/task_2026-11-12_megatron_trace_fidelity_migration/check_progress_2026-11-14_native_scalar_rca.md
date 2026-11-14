## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Checked scalar causal result, live Qwen resource use and the retained Dense failures after resumption. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | baseline与隔离branch保留，HEAD ddf2b08。 |
| P2 decisions | PASS | fixed target、B先A后、总8H800、5/10/3、5%/10%已确定。 |
| P3 baseline/RCA | TODO | scalar queued-compute原因已证实，Dense spike和Qwen完整窗口仍待验证。 |
| P4 corrections | FAILED | conservation已通过；forward7.121256%与default step15.589188%仍失败。 |
| P5a compatibility | PASS | pinned source/runtime已验证并保留。 |
| P5b migration | TODO | P3/P4完成后迁移。 |
| P6B smaller accuracy/full fake | TODO | Qwen/default/overlap及迁移矩阵未完成。 |
| P6A full-model accuracy | TODO | B之后执行，资源单独确定。 |
| P7 skills/archive/consolidation | TODO | verified经验draft已保留，最终交付未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** ddf2b08至scalar RCA1114fc与本次恢复核验｜**当前前沿：** Qwen完整input windows/CPU qualification；Dense forward/default残差。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 独立event analyzer仅用于验证本次实际时钟假设，120steps已完成即停止扩展。 |
| D2 细节反复重试 | CLEAR | queued-compute假设得到240scalars活动证据，无反复参数调整或重采已通过capture。 |
| D3 支线问题修补 | CLEAR | scalar RCA属于P3；磁盘核对由用户明确要求。 |
| D4 可并行任务停滞 | CLEAR | Qwen8H800在运行；Dense活动CPU分析已完成。新的GPU诊断受已批准8卡总上限限制。 |
| D5 超范围镀金 | CLEAR | 无production timer/coarse op/schema/threshold扩展。 |
| D6 分析空转 | CLEAR | RCA明确拒绝整段scalar扣除，提交实际观测与验证结果；下一步转向剩余前沿。 |
| D7 路线违背 | CLEAR | 保留全部失败样本；未停止另一个尚待授权CPU作业。 |

**文档检查：** S5 plan.md旧frontier仍写“尚未分配GPU/下一步eventCPU”，与1114ey正在运行8GPU及1114fc分析完成冲突。S1–S4、S6未发现明显缺陷。
**归因：** 无执行偏离；S5为恢复时需同步的实际状态。

## 3. 纠正建议

**分支：** B：plan当前状态过时，先更新文档再继续。

**文档更新（先执行）：**
1. plan.md当前frontier及progress.md：记录scalar因果证据、14hash release、Qwen8GPU active与Dense残差（可直接执行，已应用）。

**需停止的偏离行为：无**

**接下去的路线：**
1. P3/P4 Qwen：消费首个完整native window，立即用已有CPU pipeline/expert/parallel/optimizer qualification → 完成标志：每window实际输入及全rank完整工作资格记录，不将deterministic input capture称为default timing pass。
2. 并行P3 Dense：先使用已有活动证据定位forward/default残差；新GPU诊断等Qwen8GPU结束 → 完成标志：记录可证伪假设、对应活动原因和实际影响，保留历史失败。
3. P3/P4：完成剩余formal/default/overlap → P5b/P6B → 资源确定后P6A → P7。

**暂缓事项：** malformedCPU控制仍无具体stop批准 → 保留issues.md和原443hash freeze；不阻塞独立主线。

## 4. 最值得关注的 3 点

1. 整段scalar扣除会误删约22ms compute，现已由120steps/240scalars证实并排除。
2. Dense forward与default step仍超阈值；不能用通过的optimizer或measured backend抵消。
3. Qwen正在占满本任务8GPU上限；本机/data95%，只保留必要本地输入和证据，大产物留个人云卷。
