## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 09 non-overlap | TODO | Expert 原 CPU 资格、八个 strict 计划和六窗口 native 计划已验证；Dense 四卡和 TP CPU 原作业继续。无新 fit 或正式 timing。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** Expert 资格和 SDK 模板验收至八个 rank 全部 strict 准备与读取反例。**当前前沿：** 09 Dense 当前输入及 Qwen 实际资格；10 仍缺设备观测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用正式 prepare/check 逐项验证此前 rank 1 无法打开的资格；八个 rank 均通过后即停止。 |
| D2 细节反复重试 | CLEAR | 原资格和 consumer 均一次通过；单次来源核对，无重提。 |
| D3 支线问题修补 | CLEAR | 本窗口只核对 Expert 提交所需证据。 |
| D4 可并行任务停滞 | CLEAR | Expert 完成时，TP CPU 和 Dense 四卡独立推进；实测 4+8/8 是唯一容量阻塞。 |
| D5 超范围镀金 | CLEAR | 沿用既有 registry、发布和预算机制，未改正式判据。 |
| D6 分析空转 | CLEAR | 八个 rank 的计划及真实 residual 负例已归档；旧规则没有重新标记。 |
| D7 路线违背 | CLEAR | 保留原 Qwen consumer、历史负例和缺失的重复，未宣称正式通过。 |

**文档检查：** S1–S6 均未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

需停止的偏离行为：无。

**接下去的路线：**
1. 09：已核实原作业锁内 0+4/8、四张 H800 和监控；跟踪该 UID，终态和四个 rank 的原件通过后，再用新来源独立做 CPU 资格并行生成 readiness。
2. 并行 09：Expert 只待 Dense 释放、实时 0+8/8 和单次正式登记；TP 由原 verifier、consumer 独立完成，再串行使用八卡。10 保留无设备证据的失败。12 和 Phase C 继续等待。

## 4. 最值得关注的 3 点

1. Expert 八个快照已验证，native 与 strict 同时消费了同一份 CPU 报告；新 GPU timing 仍无结果。
2. 原存储约 485 GiB，新上限是代价约束，不是正式时长或精度证明。
3. TP、Dense 独立 CPU 资格及 Dense 四 rank fit 尚未全部完成；不能提交 Dense 八个后续重复。
