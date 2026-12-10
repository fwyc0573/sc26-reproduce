## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | Verified the second six-window native reference and its production consumers. |
| 2026-12-10 | Match native overlap buckets to the enclosing backward command. |
| 2026-12-10 | Recorded the three new trace-off windows. |
| 2026-12-10 | Recorded placement of the second native reference and its eight worker GPUs. |
| 2026-12-10 | Authorized one new six-window Expert reference; stopped downstream repricing. |
| 2026-12-10 | Reviewed the two operational layout samples, verified the committed native source, and kept all GPU admissions closed. |
| 2026-12-10 | Diagnosed the failed six-window reference and corrected the check of host launch order. |
| 2026-12-10 | Recorded the original Expert overlap native reference allocation and worker devices. |
| 2026-12-10 | Verified both grouped FC2 calls and priced one consumable six-window native reference. |
| 2026-12-10 | 更新八个 rank 的状态终验、双层设备原件和下一步。 |
| 2026-12-10 | 首批四项原件通过，复核剩余三份预算和物理观测路线。 |
| 2026-12-10 | 按两类 bucket 的实物差异，复核四个先行单卡和三个待决单卡。 |
| 2026-12-10 | 复核 overlap 单卡启动、五项物理观测输入、两个 FC2 值依赖及其余七个 rank 的 CPU 准备。 |
| 2026-12-10 | 完成两案 Stage 1 数值评审和 Expert 流水线时间区间核查；删除已结束的 launcher 跟踪步骤。 |
| 2026-12-10 | 核对 TP rank 6 strict 的 15 步和独立 rep0 登记。 |
| 2026-12-10 | 复核两台单卡的实际落位、rep0 费用与 Dense 停止。 |

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 短 CP1 | SKIPPED | 剩余长序列工作交由 06。 |
| 02 CP2 结构 | PASS | 已验收。 |
| 03 历史 CP2 | PASS | 原范围已验收。 |
| 04 CP4 | BLOCKED | 等 08。 |
| 05 旧索引 | SKIPPED | 已按 05a/b/c 拆分。 |
| 05a readiness | BLOCKED | 正式闭合等 MG。 |
| 05b transport | BLOCKED | 等 12、05a、05c。 |
| 05c admission | BLOCKED | 正式执行等 MG。 |
| 06 长 CP1 | BLOCKED | 等 MG 和正式输入。 |
| 07 长 CP2 | BLOCKED | 等 MG 和正式输入。 |
| 08 长 CP2 预测 | BLOCKED | 等 05b、06、07。 |
| 09 non-overlap | TODO | Stage 1 两案的 16 项 GPU 中位数在 5% 内；Expert rank 1 backward 仍失败，没有正式整步预测。 |
| 10 overlap | TODO | 新六窗及两个生产入口已验收；正式 0/24。 Dense 10/15；8/8 strict。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从旧参考失败、两布局评审至当前新作业里程碑。**当前前沿：** 10 采集；09 已到两轮停止条件。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用已有提交、监控及正式读取入口。 |
| D2 细节反复重试 | CLEAR | 采集端旧失败已修复；另一次 CPU 读取器拒绝已由原 profile 定位为 autograd 子区间计入父命令。一次修正后 70/70 匹配，停止此项。 |
| D3 支线问题修补 | CLEAR | rank 1/5 费用和通信表已封存，本授权后不再复核。 |
| D4 可并行任务停滞 | CLEAR | 09 与 Dense 均有独立停止条件；两布局诊断依赖本参考。 |
| D5 超范围镀金 | CLEAR | 新授权只有一次 8 卡六窗口，不扩展正式矩阵。 |
| D6 分析空转 | CLEAR | 前一阶段的定价已有明确结论；当前生成并实际验证新作业计划，停止重复定价。 |
| D7 路线违背 | CLEAR | 用户明确给予一次额外授权，旧失败回执未变。 |

**文档检查：** S5：旧路线仍将授权列为待定，已按用户当次决定更新。其余 S1–S4、S6 未发现新问题。**归因：** 无。

## 3. 纠正建议

**分支：** B：已同步 requirements、plan 和 Ticket 10 的一次例外，无需重新确认。

**需停止的偏离行为：** 无；若继续分析 rank 1/5 预算，将推迟六窗口的实测，已暂缓。

**接下去的路线：**

1. 10：已取得真实参考；后续只处理 rank 1/5 各一份已定价的诊断，分别审查实际值后再考虑正式计时。
2. 10：成功后才能使用真实参考推进诊断；如失败，保留原件、不再提交同类作业。
3. 09 保持两轮停止，12/MG 和 Phase C 等 09、10 达标。

## 4. 最值得关注的 3 点

1. 参考的业务通过条件是 48 份报告、3 份 profile 和两个入口可读，提交或终态本身均不足够。
2. 新作业不复用上次首窗，旧失败回执不得放行。
3. 正式计时矩阵 0/24；没有整步误差结论。
