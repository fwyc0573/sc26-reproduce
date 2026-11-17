## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Reconstructed worktree ownership and actual qualification failures from current local outputs and personal API. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6（P5b 内TP原输入资格已通过，expert仍未通过）。

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线/worktree | PASS | 基线及隔离工作树已建立 |
| P2 决策 | PASS | 固定版本、B先A后、8H800、5%/10%已确认 |
| P3 旧实现测量 | TODO | Dense诊断完成，正式compute仍未过 |
| P4 修正 | TODO | 多项修正和状态验证完成，完整验收未过 |
| P5a 兼容性映射 | PASS | 固定目标兼容性已映射 |
| P5b 迁移 | TODO | Dense rank0通过；Qwen native及TP完整CPU/routing通过；首个strict fake失败，已修复遗漏gather待GPU重验 |
| P6B B阶段 | TODO | 性能/overlap/全尺寸fake矩阵未完成 |
| P6A A阶段 | TODO | 等待B完成及资源范围确定 |
| P7 最终交付 | TODO | skill草稿、最终归档和分支汇总未完成 |

## 2. 偏离检测

**结论：** 当前窗口未发现执行偏离；发现S5过期交接。
**检测窗口：** 完整TP输入PASS至routing修复/完整输入验证；**当前前沿：** P5b TP strict fake与expert NCCL RCA；P3/P4正式计时。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 新增诊断直接定位P5b实际失败；标量修复已通过36回归 |
| D2 细节反复重试 | CLEAR | TP首次GPU失败已有唯一缺失group证据与5760原始输入检查；expert新布局已复现实际probe，停止盲目参数重试 |
| D3 支线问题修补 | CLEAR | 查询均用于确认现有阻塞 |
| D4 可并行任务停滞 | CLEAR | TP完整CPU与4GPU expert探针已并行完成；TP strict fake和expert CPU日志分析继续并行 |
| D5 超范围镀金 | CLEAR | 未新增功能 |
| D6 分析空转 | CLEAR | 恢复产生新事实和明确下一步 |
| D7 路线违背 | CLEAR | 保留原版本、阈值、B/A次序 |

**文档检查：** S5：plan/progress的当前CPU Running已被实际失败取代；已直接同步。S1/S2/S3/S4/S6本窗口未见新的可证实缺陷；RCA归属P5b。
**归因：** 无D类HIT；S5来自交接之后产物更新未写回当前入口。

## 3. 纠正建议

**分支：** B：先修正过期入口。

**文档更新（先执行）：**
1. plan.md当前入口和P5b：同步native完成及两项CPU失败（已执行，不改范围）。
2. progress.md：记录本轮原始请求、当前结果和下一步；链接本检查与测试报告（已执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P5b：TP完整CPU与canonical均通过，遗漏routing gather的5760原始输入及16本地检查通过，进入修正后strict fake；expert基于已验证布局核对原始ring拓扑。完成标志：expert完整CPU输入资格通过，不能逐步挑选算术或复制native结果。
2. P5b：复用已准备strictfake，先各case rank0，再其余rank；完成标志：15步完整状态及MoE梯度身份匹配。
3. 独立推进P3/P4 Dense正式coarse计时问题；完成标志：约定各case/rank total和F/B/optimizer误差<=5%，step<=10%，完整重复及观察扰动证据。
4. P6B：目标版本完整矩阵、overlap/slowdown和全尺寸fake回归；之后才P6A资源决策、全尺寸实测和P7最终技能/归档/分支汇总。

## 4. 最值得关注的 3 点

1. 当前修复入口是trace-fidelity-target-reductions；core020保存原生输入对应源码，保持不变。
2. TP完整CPU及routing均PASS，但首个GPU strict fake失败；5760输入支持的修复待实际GPU验证。expert新CPU布局逐值复现probe，仍不匹配原始native。
3. 有大量功能/状态证据，但整体B阶段和正式compute仍未验收，A尚未开始。
