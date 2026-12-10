## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | Expert 8/8 strict 已通过；两类布局的 CPU 计划已验证。六窗口参考失败，正式 0/24；Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从上次六窗口作业诊断及最近的 strict 里程碑，到两种布局的采样和费用决策。**当前前沿：** 09、10。09 已到两轮修复上限；10 缺可消费的同案原生参考。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 使用现有规划器、锁、读数器和真实回执；未增加生产工具。 |
| D2 细节反复重试 | CLEAR | 原作业和预算均未重试。CPU 从提交原件确认工作目录中的三个额外改动不必进入新方案。 |
| D3 支线问题修补 | CLEAR | 只核对采样覆盖、费用、源身份及已知通信表边界。 |
| D4 可并行任务停滞 | CLEAR | 六窗口作业和评审期间完成两种布局的准备；09 与 Dense 各有独立停止条件。 |
| D5 超范围镀金 | CLEAR | 仅封存两份诊断计划，未扩展到其余六个 rank。 |
| D6 分析空转 | CLEAR | 用三份逐命令日志和 54 个文件核定历史费用依据，撤回 15 分钟 / 320 MiB 草案。 |
| D7 路线违背 | CLEAR | 两个正式读取入口均拒绝原 UID，无补投、无落单、无数值豁免。 |

**文档检查：** S1–S6 均未发现新的流程或验收缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：现有验收条件保持不变；更新执行证据。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 10：旧参考的预算已经消耗。若允许额外的一次六窗口参考，必须单独明确改变原「不补投」限制，再绑定干净源码、独立预算和新输出目录；不复用首窗。完成标志：六窗、48 份报告、3 份 profile 和两个生产入口均通过。
2. 10：在该前提满足后，核对同案时钟、费用和源版本，再分别考虑 rank 1/5 诊断单元。只有真实终验的当期材料可进入后续逐项定价；两份诊断不计入正式矩阵。
3. 并行前沿 09 继续执行已记录的两轮停止；无独立的新数值证据。12/MG 和 Phase C 等 09、10 达标。

## 4. 最值得关注的 3 点

1. 两份计划分别覆盖五桶和两桶布局；不同 expert 通信组仍不能互相代表。
2. 干净提交只改变了 native 校验器并读通首窗 420 条记录；失败回执不变。
3. 旧预算拒绝两个 attempt，正式 0/24，整步误差未测。无任何新预算登记。
