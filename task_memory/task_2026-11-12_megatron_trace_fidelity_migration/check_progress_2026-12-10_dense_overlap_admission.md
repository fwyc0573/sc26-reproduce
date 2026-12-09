## 1. 规划完成情况

| Date | Modification History |
| --- | --- |
| 2026-12-10 | 核对 D1 停止后的路线、共享源码、四 rank 输入和阶段准入。 |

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
| 10 overlap | TODO | 四个 rank 的 CPU 准备通过。新采集绑定与 D1 一致的实际 profiler；新作业已在四张 H800 上启动；尚无终态、时钟或数值证据。 |
| 11 离线模拟器 | PASS | 已验收离线功能。 |
| 12 MG | BLOCKED | 等 09、10 及已通过的 11。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 集成提交 49243a8 至 Dense overlap 原始四卡作业 Running、worker 设备确认及后继 CPU 验证排定。当前前沿为 09、10。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 准入改动直接落实用户决策，原预算和节点排除均保留。 |
| D2 细节反复重试 | CLEAR | 第一次输入检查发现三项旧源码；第二次 CPU 准备明确验证已实测的 D1 CMD 合流，无 GPU 重试。 |
| D3 支线问题修补 | CLEAR | 操作数采集与实际首个阻塞点对应。 |
| D4 可并行任务停滞 | CLEAR | 在 10 准备期间，两份 09 原始回执均重读；两案正式计划仍缺逐单元耗时；各自 rank 5 strict 实测准备也拒绝旧共享 CPU 回执。 |
| D5 超范围镀金 | CLEAR | 只复用已测源码与读写器，没有第三次 D1 行为修复。 |
| D6 分析空转 | CLEAR | 四 rank CPU 原件和实际 SDK 序列化产物可检查。 |
| D7 路线违背 | CLEAR | 第一候选未提交，先合入已测共享源码再采集。 |

**文档检查：** S5：原 plan 和 Ticket 10 保留了八卡上限，与 12 月 10 日用户决定冲突。S1–S4、S6 未发现新缺陷。**归因：** 无。

## 3. 纠正建议

**分支：** B：更新过期决定后继续。

**文档更新（先执行）：**
1. requirements、plan 和 Ticket 10 已记录当前阶段取消总额限制、各份预算仍然有效、AGY 与 CC 的 1800 秒规则；原 CC 禁令仍然有效。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 10：唯一原生采集 → 终态成功、四份审计及 60 rank-step；已排定的零 GPU 作业将在原件核实后做完整 CPU 资格验证。之后才可开始 strict 和带设备时钟的独立样本。
2. 并行 09：保留两份原生参考，先在独立执行树完成当前源码的共享 CPU 验证；只有有根据的 native/fake residual 与对应 rank/unit 的耗时完成后才准入正式矩阵；D1 不再修生产源码。

## 4. 最值得关注的 3 点

1. 四个 rank 的 CPU 与原始 Qwen 回执均绑定第二轮已测 CMD。第一候选没有占用 GPU。
2. 用户取消的是 Phase M 总额；旧预算、尝试和节点互斥仍可拒绝请求。
3. 原生操作数不是计时验收。两个 Qwen 正式计划及 Dense overlap 的真实准备仍拒绝耗时证据缺项，MG 和 Phase C 仍不能开始。
