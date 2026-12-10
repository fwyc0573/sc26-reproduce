## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | 六窗原生参考、8/8 strict、8/8 rep0 四模式原件；十步完整重放已测，正式 0/24，Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**窗口：** 从首批两个新增 rank 放行，到全部原件、两项梯度桶修复和流水线依赖的完整复测。前沿是 10；09 和 Dense 各自有明确停止条件。02、03、11 没有重开。

| 模式 | 判定 | 本窗口证据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 采集与核对只覆盖目标 rep0 的缺失 rank、整步及可复现错误。 |
| D2 细节反复重试 | CLEAR | 上一窗口发现的 rep2 profile 超时重试已停止。身份修复的完整时间线无变化；次序修复后中位数仍超标，不继续调次序。 |
| D3 支线问题修补 | CLEAR | 真实流水线出现上游未完成而下游已开算，直接破坏整步时间的解释。 |
| D4 可并行任务停滞 | CLEAR | 原件准备、原生桶匹配、额外计时来源与独立里程碑评审并发。 |
| D5 超范围镀金 | CLEAR | 保留既有模拟器和正式测量门槛；未加新 backend、配置或经验系数。 |
| D6 分析空转 | CLEAR | 8/8 原件完成了首轮十个整步；两个桶问题已用同一套输入分别核实。 |
| D7 路线违背 | CLEAR | 原件是诊断单元；未用复本、相邻配置、另一次 profile 或删样本取得通过。 |

**文档检查：** S1–S6 本窗口未发现新的实质缺陷。早先 D2 已据实纠正。

## 3. 纠正建议

1. 640 次 PP 交接均满足真实先后关系，10 个非 overlap 对照时间线无变化。当前整步误差 27.35%，不重试同一调度或调通信系数。
2. 计算耗时单独看。仅根据有同一次调用证据的区间判断原因，不把 CUDA event elapsed 当成纯 kernel 时间，不把另一次 profile 的设备活动代入预测。
3. 下一项能区分原因的测量：对同一个 forward 的 replay 计时边界和通信 marker 同时记线程 CPU 时间与墙钟，与提交间隙对齐。冻结的原始 `on` 没有这些数据；不以另一次 profile 推算。
4. 正式 32 个分配单元仍缺有依据的用时登记；native/replay 均无已接受的 CMD 外活动归属。保留正式停止条件，不重复相同诊断来估上界。

## 4. 最值得关注的 3 点

1. 02、03、11 完成。10 有真实的第一轮八卡整步；第二、第三轮没有相应 replay，正式矩阵 0/24。09 两轮止损、Dense 10/15、MG 阻塞保持原状。
2. 梯度桶身份从 80/280 到 280/280；倒序 160 到 0。但前两项修复后中位数仍是 798.635 ms，高于实测 667.745 ms；不再为它调通信常数。
3. 修正 PP 后的预测中位数 850.350 ms。保留正确的跨阶段依赖，即便所有通信耗时为零，计算下界中位已达 839.784 ms，仍超过 734.520 ms 的上限。rank 4 同次 profile 证实某段时间主要没有设备活动；未开 profile 的原计时仍需区别 CPU 提交、等待和设备工作。
