## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | 六窗原生参考、8/8 strict、8/8 rep0 四模式原件；新旧完整十步 27.35% / 3.63%；原生 240/240 已读、0/240 已归属，正式 0/24，Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 本窗口未偏移。**窗口：** 上次核实 240/240 原生步后至 T10-PAIR8 SDK 预演和首次提交。上个窗口的 D1 已在 `62b3122` 纠正，不再运行旧探针。**当前前沿：** Ticket 10 的完整十步复测及两类反向计算误差。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 对已有 20 步的上界和另一种计时模式直接排除了两个解释。48 件历史原件和 240 个 wall 值通过 CPU 比对后按原计划提交一次。 |
| D2 细节反复重试 | CLEAR | 没有重提旧作业，没有按结果替换 rank 或重试。 |
| D3 支线问题修补 | CLEAR | 两个超过 5% 的反向误差和全八 rank E2E 均在 10 的验收路径。 |
| D4 可并行任务停滞 | CLEAR | 实际原件归属、业务启动与独立整步读数并行推进。 |
| D5 超范围镀金 | CLEAR | 未增加模型参数，未修改正式发布接口。 |
| D6 分析空转 | CLEAR | 24 组设备排队窗口支持保留通信并发差异、不调计时器的决定。 |
| D7 路线违背 | CLEAR | 原生、回放、诊断与正式发布分别记账。 |

**文档检查：** 本窗口 S1–S6 未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支 A。需停止的偏离行为：无。**

1. 10：同一次八卡分配已创建（`exp-1210-183237-642556`）；等待平台调度，在该 UID 内按固定顺序采集，停止扩充启动工具。完成标志为同一 UID 的平台终态、完整原件、每 rank 相同 GPU 与 CPU 绑定及十步逐步误差。
2. 并行：对旧正式 compute 阻塞保留真实源码和有歧义的反例；不得把未解释活动或历史运行耗时改写为已通过。

## 4. 最值得关注的 3 点

1. 02、03、11 完成；10 未完成，正式 0/24。
2. 给原生最有利的时间，两处反向误差仍至少 9.44%、6.86%；24 组有具体的 GPU 工作重叠差异，没有证明等待关系。
3. 现有十步预测 850.350 / 692.005 ms 比同一原生 667.745 ms。独立作业已创建，尚无新计时；原生 rank 5 的 30 步仍各有 13 条无法唯一归属。
