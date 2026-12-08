## 1. 规划完成情况

**Modification History**

| Date | Change |
| --- | --- |
| 2026-12-08 | Checked the isolated Ticket 10 CPU milestone against the Phase M plan. |

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2。其它 ticket 沿用已记录的 12 月 8 日主线状态，本树仅核验 10 的 CPU 子里程碑。

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 | SKIPPED | 短序列已由 06 替代。 |
| 02 | PASS | 短序列 CP2 结构已验。 |
| 03 | PASS | 历史短序列范围已验。 |
| 04 | BLOCKED | 等 08。 |
| 05 | SKIPPED | 已拆分为 05a/b/c。 |
| 05a | BLOCKED | 正式 readiness 等 MG。 |
| 05b | BLOCKED | 等 12、05a、05c。 |
| 05c | BLOCKED | 正式 admission 等 MG。 |
| 06 | BLOCKED | 正式运行等 MG 和本案例前置条件。 |
| 07 | BLOCKED | 等 MG 及独立资格证据。 |
| 08 | BLOCKED | 等 05b、06、07。 |
| 09 | TODO | Dense qualification 由其它工作树负责。 |
| 10 | TODO | CPU 子里程碑完成：186 项回归，三次 AGY；展开 EP 的时序反例及硬件验收仍未关闭。 |
| 11 | PASS | 仅 full-size offline functional smoke。 |
| 12 | BLOCKED | 09/10 尚未正式验收。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `181026c` 的实际输入检查至这次独立 CPU 验证｜**当前前沿：** 09 和 10 分树执行；本树仅 10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 新 fixture 覆盖两种父命令、两种时钟和真实 scheduler，直接检验所需能力。 |
| D2 重复尝试 | CLEAR | 旧错误匹配、CPU fixture 缺 stream 和 PROFILE 父区间起点分别有可区分的失败证据。 |
| D3 支线 | CLEAR | Qwen replay 和原 capture owner 分别验证 transport 和来源边界。 |
| D4 可并行停滞 | CLEAR | 用户将 09 和 10 明确分工，独立运行本树 probes、pytest 和 AGY。 |
| D5 超范围 | CLEAR | 未改 registry、历史样本、模拟定价、阈值或预算。 |
| D6 分析空转 | CLEAR | 两种触发顺序均有可执行实现与 CPU 回归。 |
| D7 偏离路线 | CLEAR | 无平台操作、push 或跨树改动；完整 10 未标 done。 |

**文档检查：** S1–S4、S6 无缺陷；S5：原计划引用待定格式，用户现已批准，在 `plan.md` 与 ticket 中记录新决定。
**归因：** 无执行偏离。

## 3. 纠正建议

**分支：** B：原计划状态需要更新。

**文档更新（先执行）：**

1. `plan.md`、`tickets/10-legacy-overlap-simulation.md`：登记已批准格式、CPU 范围及下一步硬件前置（可直接执行，已更新）。

需停止的偏离行为：无。

**接下去的路线：**

1. 10：三次 AGY 已完成；实际复现并修复 PROFILE 的 host 混用、跨流串行化和 finalize 子通信重复计时。将通过 CPU 验证的本地 commit 交主负责人独立核验。
2. 09 在独立树并行；10 的后续硬件采样等具体预算，完成标志是新源上每个 timed bucket 有可消费的真实前缀，之后才进入全量协议。

## 4. 最值得关注的 3 点

1. 原四 rank、1,320 个 bucket 没有该前缀，不能从 host 时间补值。
2. 四 rank 合成反例：需要先完成的 EP exchange 在 43.96 ms 结束，但 bucket 在 42.30 ms 发射。Ticket 10 的展开调度条件仍开放；CPU 验证不能代替 CUDA/NCCL 误差测量。
3. 原 capture owner 不承认当前源码；新快照必须独立绑定。正式 Phase M 通过数仍为零。
