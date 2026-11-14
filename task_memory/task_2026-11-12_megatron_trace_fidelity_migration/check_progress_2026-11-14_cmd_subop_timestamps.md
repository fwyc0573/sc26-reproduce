## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Reconciled resumed P3/P4, CPU qualification limits and actual CUDA next action. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | 固定来源和隔离分析 worktree。 |
| P2 decisions | PASS | requirements.md 保留 Q1–Q6、B先于A。 |
| P3 baseline/RCA | TODO | 1114cn/cr真实parser10/10optimizer不守恒；原fake仍运行。 |
| P4 correction | TODO | timestamp公司62PASS；6-worker准备/实际计数也已公司CPU验证，actual CUDA待验证。 |
| P5a compatibility | PASS | pinned target调查完成。 |
| P5b migration | TODO | 实际迁移未完成。 |
| P6B | TODO | Dense residual、Qwen formal、overlap、full fake未完成。 |
| P6A | TODO | B后确定资源。 |
| P7 skills/archive | TODO | 需实际迁移和B/A经验。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** a997e65至1114dj｜**当前前沿：** P3/P4 timestamp correction和完整fake消费。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | inspector直接证明compute多算；公司CPU验证仅覆盖12命令分配和真实计数；完成后进入CUDA。 |
| D2 细节反复重试 | CLEAR | replay-delay实验先预测混用时钟后果，2FAIL→62PASS。 |
| D3 支线问题修补 | CLEAR | 修改simulator compute conservation；zeroGPU警告仅记录。 |
| D4 可并行任务停滞 | CLEAR | 原fake343与分析431输入曾冻结；CPU/GPU独立推进；future formal reader排除两个未使用simulation文件。 |
| D5 超范围镀金 | CLEAR | 保留coarse ops/schema/parser，仅统一父子clock。 |
| D6 分析空转 | CLEAR | 真实10FAIL形成最小修正/公司62PASS，下一步CUDA。 |
| D7 路线违背 | CLEAR | strict equality、formal5/10/3、5%/10%、8H800、固定target保留。 |

**文档检查：** S1–S6均未发现明显缺陷；current frontier已同步实际CPU结果和限制。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：无。**

**接下去的路线：**

1. P4提交已验证partition runner并完成现有一卡rank0→完成标志：15步strict work/norms、10 measured optimizer守恒、终态/hash release。
2. 并行：P3消费原fake12commands/120samples ‖ P4准备corrected完整capture；CUDA通过后提交，最多8H800。
3. 完整coarse/simulation保留逐rank/phase/sample失败→全部required compute≤5%、step≤10%；随后fixedtarget迁移/B、A、skills/archive。

## 4. 最值得关注的 3 点

1. 原parser每optimizer多算1.83–3.97ms，原因是已证实的输入时钟问题。
2. 实际rank2有40个loss_func和10个optimizer记录；6-worker检查已按此修正并通过公司CPU。
3. 现有CUDA回归仍未完成；通过并解除冻结后提交6workers，总GPU数为7。迁移和B/A仍待完成。
