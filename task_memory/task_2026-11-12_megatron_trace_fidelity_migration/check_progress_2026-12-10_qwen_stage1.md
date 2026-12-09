## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 09 non-overlap | TODO | 两份 rep0 均已按 rank 对照；TP rank 6 的 8 项 GPU 中位数中有 8 项在 5% 内。正式整步未验收。 |
| 10 overlap | TODO | Dense 原作业只完成 10/15；已停止且不可替代。Expert 八卡采集已释放，120 个 rank-step、8 份审计、各 rank 的桶数已由原件核实；零 GPU qualification 已提交，rank 0 单卡仍待其终验及锁内登记。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 最近一次终验至 tensor_parallel rank 6 实测对照｜**当前前沿：** 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 费用与落位检查对应原作业。 |
| D2 细节反复重试 | CLEAR | Dense 有一次停止，没有补投。 |
| D3 支线问题修补 | CLEAR | 两组工作均对应 09/10。 |
| D4 可并行任务停滞 | CLEAR | 09 的两案分别推进；10 的八卡采集已在独立的 0566 节点启动。 |
| D5 超范围镀金 | CLEAR | 没有改 D1 生产代码。 |
| D6 分析空转 | CLEAR | TP strict 六份终态文件已逐字节核对，同 rank 单次 rep0 已登记。 |
| D7 路线违背 | CLEAR | 未将 CPU 预测当作 GPU 结果。 |

**文档检查：** 已同步 09 的 strict 终态；S1–S6 未见新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：当前要求和工单无需调整。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 09：沿用两个既有 launcher；按各自原件核对四个模式、全部十步和同 rank native 实测。
2. 并行 10：原件已通过；跟踪既有 CPU qualification，核对固定 ring、快照内容及本轮原件的状态和通信输入输出。

## 4. 最值得关注的 3 点

1. Dense 的存储监控超时触发停止；终态存储低于预算。原作业不补投。
2. Expert rank 5 两个模式的 20 步均匹配预测；平均值或中位数不能替代逐步检查。
3. 两轮 D1 已用完；09/10、MG 和 Phase C 的数值验收仍未完成。
