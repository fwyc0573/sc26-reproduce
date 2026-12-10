## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 八个四模式原始计时作业全部签出；核实 GPU 采集结束、CPU 整步评分启动。 |
| 2026-12-10 | 核实八份正式状态证书、120 个训练步和本地磁盘清理，转入首轮完整计时。 |
| 2026-12-10 | 首个正式 strict 签出；剩余七张卡按实际节点安排。 |
| 2026-12-10 | 独立八卡十步验收；回到首个正式 strict 单元。 |
| 2026-12-10 | 核实 400 步源码归属与 32 项时长，停止在源码变动中反复制计划。 |
| 2026-12-10 | 独立整步作业已提交；核查原生 rank 5 三轮与新作业的实物边界。 |
| 2026-12-10 | 核实两个反向误差并确定八卡配对实验；停止对旧计时作微调。 |
| 2026-12-10 | 补齐原生 240/240 步；更新里程碑评审后的正式瓶颈。 |
| 2026-12-10 | 停止六次 rank 4 探针，改用两个原 rank 的未插桩复测及整步重放。 |
| 2026-12-10 | 首轮八个真实 rank 的整步与两项修复已复测；完成 PP 依赖修复及其原样复测。 |
| 2026-12-10 | 通过首批两个 rank 的原件验收，进入剩余四个 rank 的采集。 |
| 2026-12-10 | 复核完整 E2E 和正式准入，以目标第一轮整步为当前任务。 |
| 2026-12-10 | Check the actual eight-rank simulation and released-matrix input boundary. |
| 2026-12-10 | Record measured native profile coverage across repetitions. |
| 2026-12-10 | Measure recorded command duration before judging overlap simulation. |
| 2026-12-10 | Verify replay launch order, trigger ranges and the identities of unassigned GPU activities. |
| 2026-12-10 | Verified both single-card Expert overlap diagnostic quartets. |
| 2026-12-10 | Bound the two sampling layouts to their native trigger and observed rank coverage. |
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
| 10 overlap | TODO | 同机独立十步全在 10% 内（+1.93%）；历史两组保留。八份状态与八份计时证书全部齐备，正式计时 8/24；rep0 数值正在计算，Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。**检测窗口：** 第一份正式 strict 证书至全八个 rep0 原件签出。**当前前沿：** 10 的首轮完整 E2E；09 保留原止损。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 云目录稳定性检查用于取得本轮原件；齐备后停止。 |
| D2 细节反复重试 | CLEAR | 严格状态 rank 1、3 和计时 rank 0、4 等待同一 UID 的目录稳定再验；最后三个计时首读提前校验字节，全部一次通过，没有重复提交 GPU。 |
| D3 支线问题修补 | CLEAR | 本地清理为用户并行要求；回收 12.38 GiB 后停止。 |
| D4 可并行任务停滞 | CLEAR | GPU 运行、签发、独立读回及清理并行；后续计时已由真实依赖触发。 |
| D5 超范围镀金 | CLEAR | 没有修改模拟器、加新用例或更改阈值。 |
| D6 分析空转 | CLEAR | 八个正式计时作业均签出；实际十步 CPU 评分已经启动。 |
| D7 路线违背 | CLEAR | 只用已发布矩阵、对应原生参考和 attempt 0；strict 不算计时通过。 |

**文档检查：** S1–S6 均未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支 A。** 需停止的偏离行为：无。

1. 10：八个 rank 的 rep0 四模式原件与签发已完成；用相同参考计算十步中位数、32 个计算误差及十步 bucket 结构。
2. 并行：核实每个 rank 的原件与输入绑定。完整数值出来后独立复算；如超限，定位实际超限项，后两轮不能冲抵本轮误差。

## 4. 最值得关注的 3 点

1. 大 ticket 02、03、11 已完成；10 的正式状态、首轮八个计时输入完整，正式数值未验收。
2. 此轮原生基准为 667.745131068 ms，同机另一次的 +1.93% 只是诊断值。
3. 八个原始作业只提交一次。正式结论需要三轮分别通过 5% 计算与 10% 整步要求，并满足各轮结构检查。
