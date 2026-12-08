## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 09 non-overlap | TODO | 新 Dense 四卡采集运行中，worker 参数摘要一致；两项 Qwen 原资格运行中。无正式 timing 或新采集终态。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 四个 rank 的 rep0 验收至 00:17 HKT 原作业启动。**当前前沿：** 09 Dense 当前输入及 Qwen 实际资格；10 仍缺设备观测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 真实生产者接受旧参数、发布时删除必读摘要；针对这两个交接点验证。 |
| D2 细节反复重试 | CLEAR | 新 registry 改变被记录的源码，才新生成参数；原作业与评审没有重发。 |
| D3 支线问题修补 | CLEAR | 保留基线上同样失败的 12 条旧 Qwen fixture，未扩展本次修复。 |
| D4 可并行任务停滞 | CLEAR | 两项 CPU 原作业并行进行，Dense 在独立源码生成输入；八卡与四卡会超过任务上限。 |
| D5 超范围镀金 | CLEAR | 沿用既有 registry、发布和预算机制，未改正式判据。 |
| D6 分析空转 | CLEAR | 实际计划、四份原件、真实 SDK 模板及消费拒绝均已记录。 |
| D7 路线违背 | CLEAR | 保留原 Qwen consumer、历史负例和缺失的重复，未宣称正式通过。 |

**文档检查：** S1–S6 均未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

需停止的偏离行为：无。

**接下去的路线：**
1. 09：已核实原作业锁内 0+4/8、四张 H800 和监控；跟踪该 UID，终态和四个 rank 的原件通过后，再用新来源独立做 CPU 资格并行生成 readiness。
2. 并行 09：由两个现有 Qwen verifier 逐项核实终态并生成 native/strict 计划；八卡 native 与 Dense 串行。10 保留无设备证据的失败。12 和 Phase C 继续等待。

## 4. 最值得关注的 3 点

1. 缺失的采集摘要实际会阻断昂贵作业的下游；现已用带终态的 fixture 验证交接，真实采集未验收。
2. 原存储约 485 GiB，新上限是代价约束，不是正式时长或精度证明。
3. 独立树轮换 registry 会使旧 Qwen readiness 在该树被拒；保留原执行与消费环境。
