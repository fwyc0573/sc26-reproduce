## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | Expert：8/8 状态通过；仅 rank 0 两层 FC2 各 13 个 kernel 共用一个 DDP 输入事件。六窗口已绑定原八卡 UID；正式时间单元 0/24。Dense 停在 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 自 009805b 全 rank 状态终验至当前设备读取和原生基准阶段。当前前沿：09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 负控验证本次实际使用的跨流证据；正式入口完成读取后停止扩增 fixture。 |
| D2 细节反复重试 | CLEAR | 同一 trace 在内存中逐项移除证据；GPU 不重跑。 |
| D3 支线问题修补 | CLEAR | 只处理 10 的设备顺序与正式参考输入。 |
| D4 可并行任务停滞 | CLEAR | 设备读回、正式 reader、估价与准入同期推进；09 遵守两轮停止决定。 |
| D5 超范围镀金 | CLEAR | 限定两层和一个输入事件，无逐槽归因。 |
| D6 分析空转 | CLEAR | 原件五个范围/事件拒绝和额外设备清零负控都有实际结果。 |
| D7 路线违背 | CLEAR | 旧 worker 和旧结论不动；逐项目预算与正式矩阵分别准入。 |

**文档检查：** S5：旧路线要求重新查两层事件和六窗口的可读性，已用实际 reader 验证并更新。S1–S4、S6 无新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：已按证据更新 Ticket 10、progress、本 checkpoint 和测试报告；原门槛不变。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 10：跟踪已绑定原 UID；终态后用原生 reader 验证六窗口，整步误差独立验收。
2. 并行 10：以实际证据准备 residual 和单元价格。
3. 09：保持 Expert rank 1 backward 失败和 D1 两轮止步；MG 与 Phase C 不放行。

## 4. 最值得关注的 3 点

1. 8/8 状态比较和 rank 0 两层设备事件是两类独立证据。
2. 六窗口 off/NVTX 不记录 CUDA compute launch offset；host completion 不等于远端完成。
3. 24 个正式单元、残差策略和整步误差仍待验收。
