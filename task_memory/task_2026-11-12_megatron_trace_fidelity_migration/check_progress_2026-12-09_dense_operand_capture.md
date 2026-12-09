## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 核实两份原生参考和四个单卡原件；D1 两轮用完，按实测偏差上报。 |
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
| 09 non-overlap | TODO | 双案 native 与 rank 1 已核实；Expert 反向两项超 5%，无模拟整步，D1 停止修复。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从 017f803 的 Expert 三个 off 窗口至两案 rank 1 比较归档｜**当前前沿：** 09、10；D1 到达上报条件。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只修正 CPU 分析器读取校验来源的位置，集成分支独立复现两份结果后停止。 |
| D2 细节反复重试 | CLEAR | 没有重新登记、提交或启动 watcher；只读取已验证原件。 |
| D3 支线问题修补 | CLEAR | 分解 Expert 反向的活动耗时与重叠，直接解释 09 超差的构成。 |
| D4 可并行任务停滞 | CLEAR | TP 和 Expert 并行读完，10 的原预算已耗尽。 |
| D5 超范围镀金 | CLEAR | 没有第三轮生产修复、拟合参数或其他验收例外。 |
| D6 分析空转 | CLEAR | 两案均有完整逐命令预测、四模式 wall、两种 profile GPU 误差与明确停止决定。 |
| D7 路线违背 | CLEAR | 保留所有十步和负面结果，未以单卡或低重叠步替代正式判定。 |

**文档检查：** S1–S6 本轮未发现明显缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动验收条件。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 09：按 requirements.md 的 D1 两轮上限上报 Expert 反向超差及已知物理边界；完成标志是交付可复算证据，不再修改生产采集。09 的正式全配置验收仍需真实匹配的计算与模拟整步。
2. 10：原八卡 attempt 0 已耗尽，保持未通过。没有新的同批设备证据；不启动替代运行。MG 与 Phase C 等待上游正式验收。

## 4. 最值得关注的 3 点

1. 两份原生参考共 480 个 profile 测量步、192 个重新核对的中位数。四个单卡原作业均为原 UID 成功释放。
2. 560/560 次逐命令查询预测命中，但 TP 的 `on−off` 仍为 314.490 ms，Expert 为 152.164 ms。查询数没有预测这两项步时。
3. Expert 反向十步中位误差为 6.184% / 6.561%；所有超差步的活动耗时总和减少、重叠减少更多。原因未证实，5%/10%、09、10、MG、Phase C 均未通过。见[完整实测](test_report_2026-12-10_d1_native_peer_and_expert.md)。
