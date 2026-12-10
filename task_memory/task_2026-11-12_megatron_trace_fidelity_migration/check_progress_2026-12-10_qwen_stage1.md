## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 10 overlap | TODO | Expert 8/8 strict 已通过。六窗口参考 FAILED，只有首个 off 子进程完成，正式 0/24；Dense 10/15。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `ca92b94` 原八卡入场至首窗原件 CPU 复验。当前前沿：09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只修正实际原件暴露的顺序比较，保留原始数据和记录顺序。 |
| D2 细节反复重试 | CLEAR | 用同一批 420 条事件核实原因，未重投。 |
| D3 支线问题修补 | CLEAR | 两项旧非 overlap 测试用相同基线复现，未改无关的档案测试。 |
| D4 可并行任务停滞 | CLEAR | 六窗口运行时已在 CPU 准备 rank 1/5。09 仍执行 D1 停止决定。 |
| D5 超范围镀金 | CLEAR | 无新的 GPU 或模拟数值结论。 |
| D6 分析空转 | CLEAR | 明确复现 56 处顺序差异，修改读取器后逐 rank 验证。 |
| D7 路线违背 | CLEAR | 原件失败不覆盖；参考未发布前禁止启动依赖它的计时单元。 |

**文档检查：** S5：先前要求跟踪原 UID 的路线已过期，改为保留失败回执及正式阻塞。S1–S4、S6 未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：已更新本报告、Ticket 10、progress 与同日测试报告，既定验收条件不变。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 10：六窗口参考未发布，现预算只能提交一次。保存失败原件；后续若有独立决定，须用已修读取器、全新源绑定和完整的六个窗口，不能拼接原窗口。
2. 并行：检查 rank 1/5 候选和费用。不能在缺少已发布参考时登记。原件没有 NVTX 数据，不能用它制定 native/fake residual。
3. 09 保留 backward FAIL 和两轮上限；MG 及 Phase C 维持阻塞。

## 4. 最值得关注的 3 点

1. 平台 Failed；第一个 off 子进程成功，六窗口参考验收数为零。
2. 420 条主机发起和完成观察全部对齐；没有远端完成或设备计时证据。
3. 两类布局的单卡候选仍未投；正式 0/24，整步误差未知。
