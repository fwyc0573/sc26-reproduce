## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-08 | 更新 EP 321 双端验证及本地和远端输入结论。 |
| 2026-12-08 | 核对首次 Dense strict 实际提交及并行 Qwen CPU backward 观测。 |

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
| 09 non-overlap | TODO | 首个 Dense strict 已按预算运行，UID 和设备已核对；另外三份逐 rank 计划与输入通过检查。16 项正式耗时依据和准确率未闭合。 |
| 10 overlap | TODO | 目标 backward、Autograd 和 DDP hook 在 CPU 上记录了 55 次到达、1 次同步；两个 CPU 进程复现了 EP 321；expert 10 有 217 行远端输入，expert 15 全是本地输入。真实设备顺序尚未验证。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `d222309` 准备完成至 `a7f01ab` 的 Gloo/TE 验证。**当前前沿：** 09 真实逐项耗时；10 单桶的设备依赖。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | TE 两种原生分支和队列仅验证实际 FC2 输入； 直接复用 native executor，独立监控仅补整个专用目录的字节和同 UID 停止。 |
| D2 细节反复重试 | CLEAR | 一个预算，一个 UID，没有补跑 fit 或另开 rank 0。 |
| D3 支线问题修补 | CLEAR | 两项工作分别检验 ticket 09 的 strict 和 ticket 10 的真实 backward hook。 |
| D4 可并行任务停滞 | CLEAR | Dense 已完成 9/15 步，同时核实了 Qwen 远端行； GPU 作业启动期间已完成其他 rank 的准备及独立 CPU 梯度观测。 |
| D5 超范围镀金 | CLEAR | 未改变训练器和正式 trace 格式；CPU 结果限定为 fixture。 |
| D6 分析空转 | CLEAR | 已有 RJob UID、设备、CPU 原始记录及可执行的后续监控。 |
| D7 路线违背 | CLEAR | 新授权已记入 requirements；审批和作业各自绑定计划，无额外 Qwen 作业。 |

**文档检查：** S1–S6 均未发现新的缺陷。历史提案仍标为提案，后续同类授权另有日期记录。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

需停止的偏离行为：无。

1. 09：原件三份、strict 语义、journal 与同 UID 终态一致后才放行独立可比 rank；首次失败留存并直接诊断，不自动重试。
2. 并行 10：对照八个 rank 的历史初始化及五步后状态，把 EP 321、真实 FC2 wgrad 和 bucket 0 归约绑定到同一设备 trace；在这之前不得宣称 GPU 上的 bucket 触发顺序。

## 4. 最值得关注的 3 点

1. GPU 作业数量、worker 成功和正式数值准确率分别核验；当前只有运行中证据。
2. 真实代码执行的 CPU 梯度从 55 个成员达到了预期；这不代表 Qwen 模型实际上按这个顺序到达。
3. 逐 rank 预算已获同类批准，仍须分别检查；105 分钟不是正式时间上界。
