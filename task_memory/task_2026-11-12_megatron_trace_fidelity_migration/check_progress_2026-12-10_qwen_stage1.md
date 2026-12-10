## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-11 | 用逐 rank 十步整图对照检验仅查 rank 6 的局限，转向对整步有影响的证据。 |
| 2026-12-10 | 对照正式十步，定位整步误差的主要输入；计算门槛及放行状态未变化。 |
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
| 10 overlap | TODO | 正式首轮整步 +8.04%；主要偏差随前向计时输入变化。通信结构通过、计算 28/32 通过，保留 8/24；Dense 仍为 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | rank 6 属于 Stage 1，必须达标；rank 2 尚无同次运行的对端等待归因。09、10 均未通过。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。**检测窗口：** 从 Formal4 成分归因到独立物理诊断。**当前前沿：** 10 的八卡整步误差与 rank 2/6 计算门槛；12 等待 09/10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 原采集器不变；复用原八卡模拟器验证十个步，再对同次实测结论设边界。 |
| D2 细节反复重试 | CLEAR | 限一次同卡实验；按 rank 拆开的整图对照提供新证据。 |
| D3 支线问题修补 | CLEAR | 两项已量过的微小复制/反射开销均不能解释异常，未修改。 |
| D4 可并行任务停滞 | CLEAR | 原 profile、设备观测、独立作业及完整八卡模拟同步推进。 |
| D5 超范围镀金 | CLEAR | 正式矩阵仍保留 8/24，验收标准未改。 |
| D6 分析空转 | CLEAR | 只换 rank 6 的前向只影响第 14 步；换其余七个 rank 的前向使十步中位下降 49.560 ms。由此排除了只修这一个尖峰的路线。 |
| D7 路线违背 | CLEAR | 候选对照沿用正式分母；不将另一场采样冒充原次原因。 |

**文档检查：** S1–S6 均未发现明显缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。**需停止的偏离行为：** 无。

1. 10：按[整图和物理观测](test_report_2026-12-11_rank6_forward_rca.md)区分已观测的慢提交、无法归因的原始间隔和探针扰动。两次无探针对照均未复现原尖峰，停止此 rank 6 探针。若仍针对前向，则聚焦 rank 7 的第 6、13 步；不把单卡诊断的输入当新成绩。
2. 09、12：保留各自验收条件；rank 2/6 的 4 项计算偏差与已通过的 E2E 独立。

## 4. 最值得关注的 3 点

1. 02、03、11 已验收；10 尚未通过，12 仍被阻塞。
2. 单独替换 rank 7 的前向计时对十步中位数影响最大（18.410 ms）；rank 6 为 6.045 ms，各 rank 的效果不能相加。
3. 原生产 `event_on` 没有连续的 host/device 对应观测，不能从另一进程同位置的 profile 判定其 GC、CPU 节流或设备依赖。
