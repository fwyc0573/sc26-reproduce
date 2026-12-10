## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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

**结论：** 命中 D1，已纠正。**窗口：** 原十步全量复测到 T10-R24 和原生 rep2 读数。**当前前沿：** 10；09、Dense 独立停留在已有停止条件。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | 六命令的 rank 4 探针做过 CPU 验证，但未改 rank 的下界已说明只测它不足以解决当前整步误差；首个作业在 Pending 误停。停止探针工作。 |
| D2 细节反复重试 | CLEAR | 用原对象和两个负例查实内存单位问题；未重提六命令探针。 |
| D3 支线问题修补 | CLEAR | 唯一采集针对原整步的两个异常 rank，使用各自原工作负载。 |
| D4 可并行任务停滞 | CLEAR | CPU 重放输入与 GPU 采集并行，并独立查正式 elapsed 机制。 |
| D5 超范围镀金 | CLEAR | 不引入模拟器参数，不扩充生产计时路径。 |
| D6 分析空转 | CLEAR | 24 份原件和 PP 下界改变了实际提交的实验；只检验新输入是否改变十步结果。 |
| D7 路线违背 | CLEAR | 保留慢的原结果并区分诊断结果与正式 0/24。 |

**文档检查：** S5 命中：plan、progress 曾仍指向已取消的六命令采集，已追加决定和证据。S1–S4、S6 本窗口未见新问题。D1 是执行偏离。

## 3. 纠正建议

**分支 B。** 已更新 `requirements.md` 的 T10-R24、`plan.md`、`progress.md` 和 `test_report_2026-12-10_rank4_host.md`。停止单独拆 rank 4 的计时器，停止反复试内存格式或再跑诊断估 spending cap。

1. 10：四个子进程、终态、原件校验和十步全量复测均完成。停止按结果挑 rank 重测；下一关是能代表普通分配的独立整轮，以及正式 elapsed 和 residual 的原件依据。
2. 10：先对已有原生和 replay 的 CMD 外活动分别查源码、线程和具体调用位置；以生产判定器唯一命中且计数准确为准。并行核对同一次八卡分配的原生和 replay 是否能证明每个 rank 的 GPU/CPU 绑定，再决定是否能提交独立对照。已核实旧 watchdog 没覆盖调度后 199 秒；不以运行观察冒充正式耗时上界。

## 4. 最值得关注的 3 点

1. 02、03、11 完成；10 的正式计时单元仍为 0/24。
2. 原生 667.745 ms；仅换 rank 2、4 的同 rank 新原件，预测从 850.350 降为 692.005 ms。第 11 步误差仍为 29.52%，未删除。
3. 不能把换节点的结果说成 CPU 型号因果，更不能选最快原件通过正式门槛。
