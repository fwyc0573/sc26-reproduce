## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 检查 Expert 三个 off 窗口和 TP 两段对端区间内的实际计算活动。 |
| 2026-12-09 | TP 终态、全部参考步及通信对端核实；Expert 原作业已登记。 |
| 2026-12-09 | 核对第一份八卡 profile 的 80 个实测样本及 32 个中位数。 |
| 2026-12-09 | 三份 off 原件集、首个 NVTX 窗口和四案有条件预算已核对。 |
| 2026-12-09 | 核对 TP 原 UID、首个八卡窗口、正式目录读取和两个 rank 1 的逐步预测。 |
| 2026-12-09 | 新计划与两份旧 owner、十项来源反例对照通过；等待实际八卡执行。 |
| 2026-12-09 | 核对 D1 最后一轮 CPU 等价性及两份新 native 计划的来源拒绝。 |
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
| 09 non-overlap | TODO | TP 的 240 个 profile 测量步、96 个中位数及 Q6 参考均已核对；Expert 三个 off 窗口及 240 个测量步已核对，rank 1 等待。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从 TP 正式参考和 Expert 准入（516dc1b）至 Expert 三个无 profiler 窗口及 TP 通信与计算的交集测量。当前前沿为 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 用既有生产分析器复现两个 rank 的原始计算活动后才求交集；未增加训练或验收条件。 |
| D2 细节反复重试 | CLEAR | TP 云卷出现预期终态 SHA 后才复验；原 GPU 和 watcher 都没有重跑。 |
| D3 支线问题修补 | CLEAR | 停机依据和数据分层均直接对应 09。 |
| D4 可并行任务停滞 | CLEAR | 跟踪原作业的同时核对独立 rank；10 的原硬件预算已耗。 |
| D5 超范围镀金 | CLEAR | 全部 480 个测量步保留；未增加验收条件。 |
| D6 分析空转 | CLEAR | TP 的 30 个无 profiler 参考步已复现；用实际 NCCL 通信器核对了一个此前无法判断的对端时序。 |
| D7 路线违背 | CLEAR | 没有以小于 1 ms 证明 peer 无等待，也没有用所选步骤替代十步中位数。 |

**文档检查：** 上一轮 S5 已在 89a03b8 中修正，S1–S6 本轮未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：当前规划和票据合理。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 09：跟踪已登记的 Expert 原 UID 至六窗口、48 份报告、终态原件和 Q6 参考。
2. 并行：用 CPU 逐份检查 Expert 剩余三份 NVTX profile、八个 rank 和终态 SHA；两次单卡 strict 等 Expert 参考，每个 rep0 等自己的 strict。10 的原设备预算已耗。

## 4. 最值得关注的 3 点

1. TP 正式参考完整。Expert 三个 off 窗口的步时中位数为 691.682、683.301、704.089 ms；仍待另外三个窗口。
2. TP 第 11 步本卡计算重叠 0.824 ms，同时观察到单个通信 kernel 早于对端主机调用。两端相应接收 kernel 与显式计算均无交集，不能直接解释计算并发。
3. 5%/10%、09、10、MG、Phase C 仍未通过；不补提耗尽的 attempt。
