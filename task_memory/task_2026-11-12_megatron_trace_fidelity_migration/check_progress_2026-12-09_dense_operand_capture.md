## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-09 | 核实 Expert 六窗口终态、正式读取器和 Q6，继续 TP 串行准入。 |
| 2026-12-09 | 核实首个 profile 的 80 个样本与 Dense 独立评审超时处置。 |
| 2026-12-09 | 核实 Dense 全部 CPU 资格、真实 fit 计划及 8+1 的拒绝。 |
| 2026-12-09 | 记录 TP 决策评审，按 S5 更新 Ticket 09 和计划的当前前沿。 |
| 2026-12-09 | 核实 TP 原 CPU 成功及 Expert rank 1 单独预算暂缓的依据。 |
| 2026-12-09 | 核实三次无 profiler 重复的 24 份原件，保留六窗口终态门槛。 |
| 2026-12-09 | 核实 Expert 实际 0+8/8、八张 H800、首个窗口及 Dense fit 的独立资格拒绝。 |
| 2026-12-09 | 核实 Dense 原四卡终态、60 步及后续 CPU 资格和回放检查的依赖。 |
| 2026-12-09 | 检查 Expert 全部八个 rank 的真实 strict 准备和历史规则拒绝。 |
| 2026-12-09 | 核对 Qwen Expert 的原始 CPU 资格、两个计划及八卡准入边界。 |
| 2026-12-09 | 检查同一预算目录的两代 fit 发布、历史拒绝和原作业并行状态。 |
| 2026-12-09 | 核实原作业 UID、锁内占用、四张 H800 和两个 Qwen 原作业。 |
| 2026-12-09 | 检查四个 rank 的新参数、独立发布路径、历史资格拒绝及并行任务。 |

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
| 09 non-overlap | TODO | TP 已唯一提交；Expert 三份 profile 的活动计数已通过。 Expert 六窗口与正式 reference 已通过：48 份 rank 原件、720 个 rank-step 和 60 个同一步的八卡最大值；Q6 单独核对无 profiler 的 30 个值；Dense 四卡终态、60 步和本地 readiness 已通过；TP CPU 的八份快照和 120 个 rank-step 已通过；Dense 独立 CPU 资格已通过，四份 fit 计划均已准备。无新 fit 或正式 timing。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** Expert 原件已验证但 CPU 读取失败，至全部 profile 的 240 个样本核验。**当前前沿：** 09 的 Expert 计算阶段耗时、TP 原生计时与 Dense fit；10 缺设备观测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 修复前原件不能读取；40 项检查和真实 Expert 读回后停止修改读取器。 |
| D2 细节反复重试 | CLEAR | 同一 pytest 导入错误先复现，再修复；无 GPU 重跑。 |
| D3 支线问题修补 | CLEAR | 只推进 09，未修与读取器无关的既有 Dense fixture。 |
| D4 可并行任务停滞 | CLEAR | TP 真实提交与 Expert 第三份 profile CPU 分析同时推进；Dense 真实预算须等 TP 释放。 |
| D5 超范围镀金 | CLEAR | 新来源绑定沿用 18 组，不增加选择器，不改默认配置。 |
| D6 分析空转 | CLEAR | 正式 Expert reference 与 Q6 均已发布；三个 profile 共 240 个测量样本已核实。 |
| D7 路线违背 | CLEAR | 原计划 SHA 保持不变；同一八卡申请仅一次，10、MG、Phase C 未放行。 |

**文档检查：** S5：以前的状态仍写 TP 未提交，09 已更新。S1–S4、S6 无新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：更新状态，不变更验收标准。

**文档更新（先执行）：**
1. `plan.md`、Ticket 09 和 `progress.md`：记录三份原 profile 和 TP 提交；可直接执行，已执行。

需停止的偏离行为：无。

**接下去的路线：**
1. 09：跟踪同一 TP UID 至实际设备及六窗口；终态验收包含 48 份 rank 原件、三个 profile、60 个对应步最大值与原预算。
2. 并行：按当代 Expert 候选检查真实计算阶段；Dense 已取得 CPU 资格，仍等 TP reference，然后只先验 rank 0 的七份产物。

## 4. 最值得关注的 3 点

1. Expert 正式读回和 Q6 30/30 已通过；GPU 原件未重跑。
2. 全部三份 profile 在 240 个样本中识别出 13,560 个范围外活动；正式计算和模拟误差尚未验证。
3. TP 锁内 0+8/8 已提交；10 的同一设备时序和 MG 均仍未解决。
