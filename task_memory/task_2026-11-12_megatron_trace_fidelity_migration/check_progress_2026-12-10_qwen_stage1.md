## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 复核 Qwen 第二流水线阶段的准备结果、选样与独立 overlap 进度。 |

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
| 09 non-overlap | TODO | 两案 CPU 检查可复现，已按原生数据选定 Expert 5 和 TP 6；没有对应 strict 结果。 |
| 10 overlap | TODO | 四个 rank 的 CPU 准备通过。新采集绑定与 D1 一致的实际 profiler；新作业已在四张 H800 上启动；尚无终态、时钟或数值证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 902754b 至两案准备与选样复核｜**当前前沿：** 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 旧源码拒绝后只更换既有登记和摘要，复用原有探针。 |
| D2 细节反复重试 | CLEAR | 查明旧回执不匹配的实际文件；只在新源码下重做必要检查。 |
| D3 支线问题修补 | CLEAR | 选样依据为同案原生步骤、对端身份、同 rank 已发生的费用。 |
| D4 可并行任务停滞 | CLEAR | 09 的 CPU 工作与 10 的四卡采集同时推进；另一个 overlap 用例已实际检查旧资格。 |
| D5 超范围镀金 | CLEAR | 没有新增执行通道、时钟行为或 D1 生产修复。 |
| D6 分析空转 | CLEAR | 3 个可重建的 strict 计划；选样排除了 TP rank 5。 |
| D7 路线违背 | CLEAR | 仅为诊断，没有把历史运行、CPU 回执或 AGY 推荐计作 5%/10% 验收。 |

**文档检查：** S1–S6 均未发现新的明显缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。
**需停止的偏离行为：** 无。

**接下去的路线：**

1. 09：按 Expert 5 和 TP 6 的实测费用及相邻超时记录单独定价；真实 SDK、空输出、节点排除全部通过后才能登记 strict；同 case/rank 的 15 步 strict 成功后再考虑 rep0。
2. 并行 10：保留原 Dense 作业和后继；另一 Expert overlap 用例使用新执行树核对原始资格和当前源码，以八个 rank 的 CPU 准备和实际 bucket 回放为完成标志。

## 4. 最值得关注的 3 点

1. TP rank 6 在 rep0 有五步低于 1 ms；TP rank 5 三轮合计零步。没有任何一步仅凭该数值就能证明对端未等待。
2. 当前案例需要各自的实测耗时。历史 20 分钟上限已导致两个邻近 rank 4 在验证前停止。
3. Dense 采集没有打开计时。Qwen 的 D1 已停止修复，未测得模拟整步，MG 和 Phase C 尚不能开始。
