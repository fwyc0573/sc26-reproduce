## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-09 | Located repeated event checks in every measured rank-one command completion. |
| 2026-12-09 | Recorded the original tensor_parallel rank-two strict elapsed-cap stop. |
| 2026-12-09 | Measured native NCCL concurrency separately from within-compute overlap on TP rank two. |
| 2026-12-09 | Bound the original rank-two strict UID and verified the independent rep0 forecast and costs. |
| 2026-12-09 | Registered the first TP rank-two strict attempt after the locked 0+1/8 check. |
| 2026-12-09 | Selected TP rank 2 from all 480 native measured steps and checked the original inputs. |
| 2026-12-09 | Recorded the original tensor_parallel rank-four strict elapsed-cap stop. |
| 2026-12-09 | Recorded the original expert_replicas rank-four strict elapsed-cap stop. |
| 2026-12-09 | Measured actual NCCL kernel coverage during matched native launch-to-start intervals. |
| 2026-12-09 | Matched native and replay launch timing on the actual autograd worker threads. |
| 2026-12-09 | Measured which exact native kernel names account for the overlapping backward work. |
| 2026-12-09 | tensor_parallel rank 4 strict 单次预算锁内通过；仍须核实实际原件。 |
| 2026-12-09 | Resolved the TP rank-one backward time differences into per-operation activity sums and unions. |
| 2026-12-09 | Preserved the rank-four pre-creation refusal and proved the registered attempt was still unused. |
| 2026-12-09 | TP rank 1 rep0 四种模式、14 份原件及两份 profile 已核验。 |
| 2026-12-09 | expert_replicas rank 4 strict 单次预算锁内通过；仍须核实实际原件。 |
| 2026-12-09 | Froze the rank-four repetition-zero profile readers before either timing acquisition. |
| 2026-12-09 | Compared original host API calls with consecutive cross-stream backward kernel starts. |
| 2026-12-09 | TP rank 1 rep0 的独立预算已在锁内登记，尚须验证原作业。 |
| 2026-12-09 | 两种 Qwen rank 4 的原始输入通过 CPU 核验；均无本代 GPU 作业。 |
| 2026-12-09 | TP rank 1 本代 strict 所有 15 步及三份原件验证通过。 |
| 2026-12-09 | 六组反向超差重建到同设备 CUDA 流的实际重叠；未推定开关或驱动原因。 |
| 2026-12-09 | 原三份 profile 将反向超差定位在 backward_step；未从耗时推出设备原因。 |
| 2026-12-09 | 核对平台原 UID、独占预算及下一项 rep0 的 CPU 计划。 |
| 2026-12-09 | 核实 TP rank 1 唯一预算登记及锁内 0+1/8 准入。 |
| 2026-12-09 | 核实 TP rank 1 输入与历史原件及当前原生作业，未将历史回放算作本代执行。 |
| 2026-12-09 | 核对两个原作业的终态、Expert 单 rank 计时和 Dense 监控停止。 |
| 2026-12-09 | 核对单次 Dense 提交的锁内拒绝、作业终态要求与原 Expert 调度事件。 |
| 2026-12-09 | 核实 Dense 主机回执拒绝检查及 Expert 成功后的一次性评审条件。 |
| 2026-12-09 | 核验 Dense 的实时 replica、归档重读和四 rank CPU fixture。 |
| 2026-12-09 | 核实 Dense worker 设备回执的 CPU 验证和原 Expert 未绑定节点导致的准入拒绝。 |
| 2026-12-09 | TP 三次计算归因与中位数已核对；Expert 只跟踪原 UID。 |
| 2026-12-09 | 对照原冻结树核实 Dense 补丁、新计划和旧预算拒绝。 |
| 2026-12-09 | 依据原件修正排队状态，核实 TP、Expert strict 和 Dense fit 三个不同结果。 |
| 2026-12-09 | 复核 48 份历史回放文件、额外一张卡被拒，保留原申请和评审超时。 |
| 2026-12-09 | 核实三份 Expert 原生计算、TP 事前预测和四份 fake 计划的来源隔离。 |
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
| 09 non-overlap | TODO | Expert/TP rank 4 分别 12/15、10/15。TP rank 2 原 strict 在预算上限停止，完成 10/15；该 rank 的 rep0 未登记，不能放行。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从 rank 2 native 交集核对到 rank 1 两种配置 560 个命令的逐一核验；当前前沿为 09 的独立 rank 和 10 的匹配设备证据。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用四个 profile，独立预测每一条收尾查询序列。 |
| D2 细节反复重试 | CLEAR | 两个耗尽的 rank 4 都未补提。 |
| D3 支线问题修补 | CLEAR | 停机依据和数据分层均直接对应 09。 |
| D4 可并行任务停滞 | CLEAR | 跟踪原作业的同时核对独立 rank；10 的原硬件预算已耗。 |
| D5 超范围镀金 | CLEAR | 全部 480 个测量步保留；未增加验收条件。 |
| D6 分析空转 | CLEAR | 560 个命令的结果支持检验同序前缀累加；不再泛查 hook 开销。 |
| D7 路线违背 | CLEAR | 没有以小于 1 ms 证明 peer 无等待，也没有用所选步骤替代十步中位数。 |

**文档检查：** 上一轮 S5 已在 89a03b8 中修正，S1–S6 本轮未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：当前规划和票据合理。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 09：TP rank 2 strict 的预算、SDK 和准入通过；rank 2 原始 strict 未通过；封存已耗 attempt，不能使用对应 rep0。用既有 native 和 rank 1 结果判断 D1 证据，不补提。
并行：在独立源码树检验最后一轮 D1 修复的时间等价性、错误传播和调用数。
2. 10：需要新的、独立合格的设备证据；原预算不可复用。两项 rank 4、Dense 已耗预算保持关闭。

## 4. 最值得关注的 3 点

1. TP rank 1 三次重复的 30 步均没有总计算重叠小于 1 ms 的样本；rank 2 的 rep0 在第 8、9 步有这类样本，两步都不是一个正式中位数单元格。
2. TP 每步 57,048 次额外查询中，53,200 次在重复读取已有时间段。查询分解不是修复后的加速比。
3. 单个 rank 或物理机制的线索均不能放行计算 5%、模拟步时 10%、MG 或 Phase C。
