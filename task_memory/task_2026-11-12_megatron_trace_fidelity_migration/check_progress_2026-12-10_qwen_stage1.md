## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | 六窗原生参考、8/8 strict、8/8 rep0 四模式原件；新旧完整十步 27.35% / 3.63%；原生 240/240、回放 160/160 已归属，32 项运行估算已就绪，正式 0/24，Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 命中 D1，已纠正。**窗口：** T10-PAIR8 提交后到两种回放及三份原生 profile 的来源核验完成。**当前前沿：** Ticket 10 独立 E2E、正式矩阵，及已定位的反向误差。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | 并行修改源码期间多次重建带全部哈希的临时矩阵，新的分析文件又使预览失效；未占 GPU。已停止，下一份在代码提交后一次生成。 |
| D2 细节反复重试 | CLEAR | 八卡只有原 UID；旧回放只验证新机制及预留模式，未用重试挑数。 |
| D3 支线问题修补 | CLEAR | 两套独立归属和逐单元预算都解除 10 的真实阻塞。 |
| D4 可并行任务停滞 | CLEAR | 配对运行、原生与回放归属、时长预算同时推进。 |
| D5 超范围镀金 | CLEAR | 只启用一个有实物的 case；没有改任何计时公式。 |
| D6 分析空转 | CLEAR | 生产读数由未解释变为原生 240/240、回放 160/160，两项准入均有实测。 |
| D7 路线违背 | CLEAR | 正式进度仍为 0/24，独立诊断未填正式位置。 |

**文档检查：** S1–S6 未发现当前未修复的条目。**归因：** D1 执行偏离。

## 3. 纠正建议

**分支 A。** 停止在源码变动中重复生成正式矩阵；保留旧预览的失效事实。下一份在当前工作代码定版后创建。

1. 10：同一 UID 等待 16 个回放完成并核实逐 rank 配对；取得全部原件后比较十个真实整步，预留未通过的 ordinal。
2. 并行：基于登记的单元运行时长和源码规则准备正式 strict 的原始预算。每个 rank 的定时单元等自己的 strict 成功，不替换，不沿用诊断批准。

## 4. 最值得关注的 3 点

1. 02、03、11 完成。10 的来源阻塞已解除，正式三轮的计时结果仍为 0/24。
2. 当前独立原生实测 647.813 ms。没有完整回放预测前不能报告新误差。
3. 同一回放 profile 十步的各个时长完全不变；三项旧计算误差不会因为把来源讲清楚而通过。
