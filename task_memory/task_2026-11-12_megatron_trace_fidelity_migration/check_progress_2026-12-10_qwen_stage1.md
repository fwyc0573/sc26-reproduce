## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 正式首轮完成独立核算；记录四项超限、后两轮停跑和 MG 阻塞。 |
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
| 10 overlap | TODO | 正式首轮整步 +8.04%，十步通信结构通过；计算 28/32 通过。rank 2、6 的总计算和反向均失败。保留 8/24，Dense 仍为 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | rank 6 属于 Stage 1，必须达标；rank 2 尚无同次运行的对端等待归因。09、10 均未通过。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。

**检测窗口：** 从首个正式 strict 证书到首轮计时、原件独立核算和 AGY 里程碑评审。**当前前沿：** 10 的正式首轮已止损；09 保留原止损。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 评分直接使用已签出的十步输入；独立算术复核结束后没有再扩充工具。 |
| D2 细节反复重试 | CLEAR | 计时 rank 0、4 首读时文件未完整，原目录连续两次字节数一致后各复读一次；最后三份先确认大小、首读全过。无 GPU 重提。 |
| D3 支线问题修补 | CLEAR | 磁盘清理是用户指定的并行事项，单独记录，对正式证据无改动。 |
| D4 可并行任务停滞 | CLEAR | 完整数值评审与原件核算并行；rep1/rep2 有真实准入依赖，继续运行不能挽救 rep0。 |
| D5 超范围镀金 | CLEAR | 没有更改模拟器、计时方式、阈值或 D1 范围。 |
| D6 分析空转 | CLEAR | 两个原始模式都保留四项失败，原始设备时间解释了 rank 2 的 3.034 ms 反向差值；到达“有差异但无已证实可改的等待”的边界即停止。 |
| D7 路线违背 | CLEAR | 用同一正式矩阵及其原生参考评分。保留失败、停后两轮，并按既有 D1 记录 Stage 1 阻塞。 |

**文档检查：** S1–S6 均未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：验收标准与票据依赖合理。**需停止的偏离行为：** 无。

1. 10：保留[首轮结果和根因定位](test_report_2026-12-10_formal4_rep0.md)及 8/24 状态。当前矩阵到此停止。只有新证据能指出哪条真实依赖改变了内核开跑时间，才考虑改动；改动后用原工作负载、同一参考和原阈值重新验收。
2. 12：按[既有准入条款](tickets/12-legacy-gate-and-source-freeze.md)保持阻塞，不能冻结源码；09、10 的必需结果满足条款才可开放。没有能改变本次结论的并行 GPU 作业。

## 4. 最值得关注的 3 点

1. 大 ticket 02、03、11 已完成；10 的正式首轮完成了测量，没有通过验收；12 仍被阻塞。
2. 十步整步中位数预测 721.455 ms、实测 667.745 ms。280 个通信桶身份匹配，只证明结构，不证明通信时长准确。
3. rank 2、6 的反向误差为 +10.19%、+8.15%；关掉事件计时仍超限。后两轮的 16 项计时作业无需提交。
