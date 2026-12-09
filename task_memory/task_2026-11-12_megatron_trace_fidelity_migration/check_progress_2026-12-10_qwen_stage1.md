## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 09 non-overlap | TODO | Expert rank 5 已通过全部 15 步；TP rank 6 仍由原 launcher 监控。rep0 尚无设备结果。 |
| 10 overlap | TODO | Dense 原作业只完成 10/15；已停止且不可替代。Expert 八卡候选仍在 CPU 审核。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 6d76e9c 至 Expert strict 归档｜**当前前沿：** 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 费用与落位检查对应原作业。 |
| D2 细节反复重试 | CLEAR | Dense 有一次停止，没有补投。 |
| D3 支线问题修补 | CLEAR | 两组工作均对应 09/10。 |
| D4 可并行任务停滞 | CLEAR | 两台单卡并行，期间检查了独立八卡方案。 |
| D5 超范围镀金 | CLEAR | 没有改 D1 生产代码。 |
| D6 分析空转 | CLEAR | Expert strict 六份终态文件完成字节核对；CPU 准备同时推进。 |
| D7 路线违背 | CLEAR | 未将 CPU 预测当作 GPU 结果。 |

**文档检查：** 已同步 09 的 strict 终态；S1–S6 未见新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：当前要求和工单无需调整。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 09：按现有审议决定 Expert rank 5 的 rep0；TP rank 6 仅在自身 15 步通过后单独登记。
2. 并行 10：用 CPU 验证 Expert overlap 下游能消费同一组源码和固定 ring，再决定八卡提交。

## 4. 最值得关注的 3 点

1. Dense 的存储监控超时触发停止；终态存储低于预算。原作业不补投。
2. 两张单卡落在 0271、0406；预测的 25 个 kernel 和 9 个 copy 尚无本轮设备证据。
3. 两轮 D1 已用完；09/10、MG 和 Phase C 的数值验收仍未完成。
