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
| 09 non-overlap | TODO | Expert 六窗口与正式 reference 已通过：48 份 rank 原件、720 个 rank-step 和 60 个同一步的八卡最大值；Q6 单独核对无 profiler 的 30 个值；Dense 四卡终态、60 步和本地 readiness 已通过；TP CPU 的八份快照和 120 个 rank-step 已通过；Dense 独立 CPU 资格已通过，四份 fit 计划均已准备。无新 fit 或正式 timing。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 首份 Expert profile 归因至原八卡六窗口终态及双读取器核验。**当前前沿：** 09 Dense 当前输入及 Qwen 实际资格；10 仍缺设备观测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 读取 24 份原件并保留给最终 Q6 读取器；同一 fit 入口复用真实 readiness 并拒绝缺失的 CPU 资格。 |
| D2 细节反复重试 | CLEAR | 首次远端业务终态未可见；先证实内容 SHA 已与原 owner 相同，再用相同验证器通过。无 GPU 重提。 |
| D3 支线问题修补 | CLEAR | 仅推进 09 的真实 Dense 和 Qwen 输入/启动/首窗口。 |
| D4 可并行任务停滞 | CLEAR | Expert 实际锁内 0+8/8 后已运行；TP 和 Dense CPU 均已释放。Dense 1 卡和 Expert 的 8 卡不能重叠。第二个八卡作业会超限。 |
| D5 超范围镀金 | CLEAR | 沿用既有 registry、发布和预算机制，未改正式判据。 |
| D6 分析空转 | CLEAR | 24 份原件的 SHA 和 30 个同一步最大值已验证；未把无 profiler 窗口当作六窗口终态。 |
| D7 路线违背 | CLEAR | 保留原 Qwen consumer、历史负例和缺失的重复，未宣称正式通过。 |

**文档检查：** S5：计划和 Ticket 09 的当前状态仍在等待已通过的 Dense 资格；本次已更新。S1–S4、S6 未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：状态记录滞后，已修正。

**文档更新（先执行）：**
1. `plan.md`、`tickets/09-legacy-non-overlap-simulation.md`：记录 Dense 内容资格、四份 fit 计划和 TP 后的真实单卡准入；未更改验收标准（可直接执行，已执行）。

需停止的偏离行为：无。

**接下去的路线：**
1. 09：本地回放检查已通过 110 个测试和 7 个探针；Dense 独立 CPU 内容资格和四个 fit 计划均已通过。等 TP 八卡释放后复查容量，先验 rank 0 的七份原件，再准入 peers。
2. 并行 09：Expert 原八卡已成功释放，六窗口、48 份 rank 原件、3 份 profile 和 60 个对应步最大值均通过正式读取。TP 已通过原 CPU verifier/consumer；Expert 六窗口释放后再按独立预算准入 TP 八卡。Expert rank 1 等 TP native 释放。10 保留无设备证据的失败。12 和 Phase C 继续等待。

## 4. 最值得关注的 3 点

1. 三个无 profiler 窗口的十步中位数为 859.969/738.139/729.258 ms；第一份 profile 已核完 80 个测量样本与 4,520 个活动；六窗口终态已验证，后两份归因及 fake/模拟对照仍独立。
2. 当前原采集 2,165 容器秒、520,488,795,628 B，满足本次预算；这不是正式时长上界。
3. TP 的八卡尚未提交，Dense 独立 CPU 资格已完成，四个 fit 尚未执行；不能提交 Dense 八个后续重复。
