## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | Dense 原作业只完成 10/15；已停止且不可替代。Expert 八卡采集已释放，120 个 rank-step、8 份审计、各 rank 的桶数已由原件核实；原零 GPU qualification 已终验，rank 0 单卡须单独登记并核实结果。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** TP rank 6 原件终验至双案评审、Expert 原生流水线核查及 CPU qualification｜**当前前沿：** 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 按评审问题对照 7 个既有原生步，未扩建工具。 |
| D2 细节反复重试 | CLEAR | Dense 有一次停止，没有补投。 |
| D3 支线问题修补 | CLEAR | 两组工作均对应 09/10。 |
| D4 可并行任务停滞 | CLEAR | 09 在 CPU 核对流水线区间时，10 的资格作业独立完成。 |
| D5 超范围镀金 | CLEAR | 没有改 D1 生产代码。 |
| D6 分析空转 | CLEAR | 正式读取器已明确拒绝；126 个流水线 kernel 排除了该通信组与显式计算直接重叠。 |
| D7 路线违背 | CLEAR | 未将 CPU 预测当作 GPU 结果。 |

**文档检查：** S5：旧检查点仍要求跟踪两个已结束的 launcher；修正此项，S1–S4、S6 未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：本检查点的后续步骤已过期，要求、工单范围与验收标准保持不变。

**文档更新（已执行）：** 本文件第 3 节按两个 rep0 的终态和正式输入检查更新，可直接执行。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 09：保留 rank 1 FAIL、两轮止步与矩阵拒绝；如有完整正式矩阵及已登记的耗时上限，再用既有预测与比较流程检验 10%。
2. 并行 10：沿用已通过的 CPU 原件及独立定价，核对唯一 rank 0 strict 的预算、落位、15 步与终态；不把 strict 当成 overlap 时间测量。

## 4. 最值得关注的 3 点

1. Dense 的存储监控超时触发停止；终态存储低于预算。原作业不补投。
2. Expert rank 1 的失败步和低重叠对照均有实测；126 个流水线 kernel 与本地显式计算交集为零，其他等待及间接调度未归因。
3. 两轮 D1 已用完；09/10、MG 和 Phase C 的数值验收仍未完成。
