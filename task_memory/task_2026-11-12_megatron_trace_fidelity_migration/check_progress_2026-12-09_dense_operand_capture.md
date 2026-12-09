## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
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
| 09 non-overlap | TODO | Expert、TP 的 rank 1 rep0 已核验；TP 总计算和反向中位数分别超出 5%（5.367%、8.548%），两种回放均缺少 native 反向 GPU 活动重叠。两个 rank 4 还缺本代计时；Dense 原作业停止。 expert_replicas rank 4 strict 在 20 分钟上限停止，仅完成 12/15 步，不能放行 rep0。 tensor_parallel rank 4 strict 在 20 分钟上限停止，仅完成 10/15 步，不能放行 rep0。 |
| 10 overlap | TODO | 八卡 attempt 0 已失败，67 秒退出，只有五步。实际 BF16 包装在 CPU 复现同一异常，修复后 55 个成员和 FC2 查找通过；仍无设备证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |


## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从 `66b9931` 单次预算登记，到两项终态归档、Expert 计时到 TP rank 1 strict 验证、两个 rank 4 的输入核验和 rep0 历史成本、预测读取器核验。**当前前沿：** 09 的其余 rank/重复缺本代 fake 数据；10 缺匹配的设备观测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 直接用现有分析器重读原 SQLite，未建立新的队列或监控设施。 |
| D2 细节反复重试 | CLEAR | Expert rank 4 的第一次预检在真实提交前拒绝；已核实旧进程退出、预算零预留、云目录为空，并重新检查 0+1/8。原记录保留，未创建替换作业。 |
| D3 支线问题修补 | CLEAR | 只核实了阻止 Dense 放行的首个监控信号、停机时间和缺失文件。 |
| D4 可并行任务停滞 | CLEAR | 同时核对 Expert 计时和 Dense 原作业；10 的旧预算不允许补提。 |
| D5 超范围镀金 | CLEAR | 计时结果仅保留已有 rank 和重复，未扩展验收标准。 |
| D6 分析空转 | CLEAR | 发布 20 个测量步的原始计数和两组同 rank 时间比较；Dense 作业状态已明确。 |
| D7 路线违背 | CLEAR | 没有将计数吻合、单 rank 中位数或 Dense 子命令通过当作正式放行。 |

**文档检查：** S5：原进度、计划和 Ticket 09 的最后状态还在等待原作业。已补上两个终态，先前时间点仍作为历史保留。S1–S4、S6 未见新问题。**归因：** 无。

## 3. 纠正建议

**分支：** B：更新已过时的作业状态。

**文档更新（先执行）：**
1. `plan.md`、`progress.md`、Ticket 09 和两份 12 月 9 日测试报告：补上 CPU 实测、缺失原件和不补提的约束（可直接执行）。

需停止的偏离行为：无。

**接下去的路线：**
1. 09：余下 fake 输入按 case、rank、重复逐一核实；未执行的 strict 回放不算成功。正式比较需要所有 rank 和三次重复。
2. 并行：TP rank 1 strict 已核验；rep0 的 14 份原件已独立核验；保留逐步误差与其他 rank 的缺口；两个 rank 4 的 strict SDK 均排除了 TP rank 1 的节点。两份 rank 4 rep0 读取器已在观测前验证；每项须有本 case 完整 strict 原件和独立预算；已耗原预算不能补提。10 需要另行具备准入条件的设备侧反向传播证据。Dense 原预算已用，peers 等待的成功条件没有满足。

## 4. 最值得关注的 3 点

1. Expert 单 rank 的两份 profile 均有 10/10 个步匹配 18 组计数；三个反向超差步均观测到 native 五条 stream 有时间重叠，两种回放也用五条 stream，但没有重叠。逐调用核对表明大多数回放跨流相邻 kernel 的后一个启动调用到达时，前一个已结束；少数调用提前返回后仍无重叠，不能据此确定原因。三个步中，5,748 对可以按逻辑命令和签名顺序配对的跨流 kernel 都在 `_GroupedLinearBackward`。native 有 3,257 对重叠，回放为零；三个步均未发现回放平均提交间隔更长。native 同 rank、同设备的 NCCL kernel 覆盖三个步的提交到执行区间并集 88.47%–94.94%；不以这种重合推断 peer wait 或获得数值豁免。
2. Dense `on` 三份原件与摘要一致；`on_nvtx` 只有日志。原监控器按规则发起停止，平台与 replica 均 Stopped。
3. 没有正式的 5% 计算、10% 模拟步时、Ticket 09/10、MG 或 Phase C 通过结论。
