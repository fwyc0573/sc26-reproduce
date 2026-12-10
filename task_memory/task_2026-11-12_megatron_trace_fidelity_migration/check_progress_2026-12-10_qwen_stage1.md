## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | 六窗原生参考、8/8 strict、两份 rep0 四模式诊断及逐步对照已验收；正式 0/24，Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2；已停止并回到正式输入核查。**检测窗口：** 从两份单卡逐步对照到独立评审及原生覆盖核查。**当前前沿：** Ticket 10；09 和 Dense 已触及停止条件。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只对已完成的执行核对签名、等待命令和启动偏移；未扩展测试框架。 |
| D2 细节反复重试 | HIT | rep2 同一完整活动读取多次触及 60 秒；继续调整会挤占 Ticket 10 的模拟输入判断。已终止，保留 80 步未验证。 |
| D3 支线问题修补 | CLEAR | 逐步对照限定了 Ticket 10 的计算与调度结论。 |
| D4 可并行任务停滞 | CLEAR | 里程碑评审、真实 event_totals 和原生各轮读取分别推进。 |
| D5 超范围镀金 | CLEAR | 无新增四模式 GPU 单元、策略或模拟器接口。 |
| D6 分析空转 | CLEAR | 已用同一组原件确定两个触发及等待路径；停止重复检查这两组。 |
| D7 路线违背 | CLEAR | 两个诊断未计入正式矩阵；保留 5%/10% 门槛和 GPU 停止条件。 |

**文档检查：** S1–S6 均未发现新的实质缺陷。**归因：** D2 执行偏离。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** D2：停止 rep2 完整活动读取重试；标记覆盖已独立验收，剩余 80 步保留为未验证。

**接下去的路线：**

1. 10：正式计划需要逐单元的实测费用依据和可发布的矩阵；优先核对真实的 `rank0/strict` 登记缺口及上游门槛。
2. 现有两份 rep0 仅供诊断；六个缺失 rank 的轨迹不得复制。后续两轮无 replay 时间。
3. 保持 09 两轮停止、Dense 10/15 及 MG/Phase C 门槛。

## 4. 最值得关注的 3 点

1. 实际模拟入口拒绝两 rank；正式发布入口拒绝两份诊断计划。已有原生参考不等于已取得正式 replay。
2. 启动标记 240/240 个原生 rank 步，GPU 计算 160/240；剩余 80 步不继续消耗主线时间。
3. 24 个位置中，仅 2 个有诊断时间、22 个无对应时间；正式 0/24，整步误差未知。

**E2E 优先检查。** 大项状态未变，02、03、11 已通过。上轮发现的 D2 已止损，本轮未重试 rep2 profile。D1、D3–D7 未发现新增偏离：30 个相邻配置的完整步与正式入口检查并行，均得到能区分原因的新证据。S1–S6 未见新问题。下一步是用目标配置的八份真实回放预测同一轮十个步；不复制 rank、不重开 09 或 Dense。两份真实回放已暴露具体的桶提交顺序错误，修复候选与原版分开；只有完整基线和同输入复测才能说明整步影响。旧 Pod 清理仅影响历史记录的现场重查，已改为核对仍在线的同 UID RJob 和原始终验，不重跑原生任务。

首批两张卡通过，当前已有 4/8 份实测输入，另外四份已进入原定提交流程。D1–D7 本窗口未发现新增偏离；rank 0/4 的 CPU 分析与 GPU 采集并行，未重试 rep2 profile。S1–S6 无新增问题。下一步以八份真实输入评判同一组十个完整步。
