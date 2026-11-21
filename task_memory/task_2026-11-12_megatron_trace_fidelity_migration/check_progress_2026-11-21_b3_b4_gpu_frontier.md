**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-21 | Checkpointed post-admission route, live Qwen CPU job states, and independent B.3/B.4 GPU frontiers. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 固定 target、runtime identity、worktree 与基线证据已记录。 |
| P2: Resolve task decisions | PASS | Q1–Q6、八卡 B 阶段上限及 Qwen A1 决策均已记录。 |
| P3: Measure and diagnose old implementation | TODO | 已有 Dense/Qwen 测量与 RCA，但接受矩阵尚未全部完成。 |
| P4: Correct demonstrated capture errors | TODO | Dense Q6 通过；Qwen Q6 仍失败，overlap 与修复验收未完成。 |
| P5a: Map target compatibility | PASS | 固定 target 的 API、runtime、bucket 与通信映射已完成。 |
| P5b: Migrate integration | TODO | B.3 GPU overlap 与 B.4 full-profile 实际训练功能仍未验证。 |
| P6B: Validate the B-stage milestone | TODO | 严格 Qwen Q6 失败，overlap 和 full-model fake 仍缺验收。 |
| P6A: Validate full-model accuracy | TODO | 按决定等待 B 阶段完成及资源核定。 |
| P7: Deliver skills and completion archive | TODO | 依赖后续 B/A 证据及最终分支整合。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D1、D4。
**检测窗口：** `check_progress_2026-11-20_b3_cpu_preflight.md` 至 2026-11-21｜**当前前沿：** B.3 bounded overlap-on GPU verification; B.4 full-profile fake functional execution

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | B.3 CPU gate 已有 `40` regression 与 `16` bucket cases PASS；窗口内再次运行同组检查并验证 CPU fallback，而 overlap GPU 前沿没有推进。 |
| D2 细节反复重试 | CLEAR | 一次 60 秒 rerun 以 `124` 超时结束；没有对同一失败做两轮不同 workaround。 |
| D3 支线问题修补 | CLEAR | 记录的更改与检查仍属于 B.3 CPU/runtime 边界或 B.4 admission。 |
| D4 可并行任务停滞 | HIT | B.3 GPU readiness 与 B.4 admission/功能准备相互独立；窗口内 B.4 CPU admission 前进，B.3 GPU preparation 未前进。 |
| D5 超范围镀金 | CLEAR | 未扩展目标模型、接口、格式、阈值或 B 阶段 GPU 上限。 |
| D6 分析空转 | CLEAR | B.4 得到 40/40 CPU admission artifact，且两个旧 RJob 的 live 状态得到复核。 |
| D7 路线违背 | CLEAR | 固定 target、CPU-first、B-before-A 与八卡限制保持不变。 |

**文档检查：** S1–S6 均未发现明显缺陷。计划已把 full-model fake 功能验证与 CPU admission、GPU overlap 验证分别列出；当前 CPU 报告明确列出其执行限制。
**归因：** D1 执行偏离：已通过的 CPU gate 被重复验证；D4 执行偏离：独立 B.3 GPU 前沿未并行准备。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：**
- D1 工具打磨：停止重复运行已通过的 B.3 CPU suites/bucket probe；改为进入 overlap-on GPU readiness，只有新失败或源码变化才重跑受影响检查。
- D4 可并行任务停滞：停止串行等待 B.4 admission 后才处理 B.3；改为并行准备 B.3 source-bound overlap GPU probe 与 B.4 full-profile GPU functional run。

**接下去的路线：**
1. B.3 bounded overlap-on GPU verification：检查目标源码/运行时/资源回执并准备 native 与 fake overlap-on 工作，记录 bucket layout、launch/completion/wait 顺序、overlap interval、归因与 finalization → 完成标志：真实 GPU 证据完整且结果与模拟器/slowdown 预期逐项对照；不以 CPU fixture 代替。
2. 并行：B.4 full-profile fake functional execution：准备 GPT-175B 与 Qwen3-A30B 配置代表的目标执行入口 → 完成标志：实际构造模型并执行 `pretrain()` 中的训练步骤，记录 forward/backward、optimizer、pipeline 和通信结果；CPU 40/40 admission 不计为功能通过。
3. 两项 readiness 均通过后，在八卡总上限内提交实际 GPU 作业；保留 Qwen strict Q6 `q6_passed=false`，再据证据更新 P5b/P6B。

## 4. 最值得关注的 3 点

1. 两个旧 Qwen CPU RJob 当前均为 `Succeeded`、creator 为 `i-fengyicheng`；TP formal Q6 仍是严格失败，不存在旧记录中的运行中任务。
2. B.4 的 `40/40` 仅是 CPU 参数/config/runtime/入口 admission，不包含模型构造或训练执行。
3. B.3 overlap GPU 验证与 B.4 full-profile fake GPU 功能验证仍可并行推进，Stage-B GPU 合计不得超过八张 H800。
