## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded actual successor and CPU operand qualification preparation. |

## 1. 规划完成情况

**汇总：** PASS3｜BLOCKED/FAILED/SKIPPED0｜TODO6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | Source与分支已有记录。 |
| P2 decisions | PASS | Q1–Q6及B先A后固定。 |
| P3 old measurements | TODO | Rank2/3诊断完成；formal compute仍未通过。 |
| P4 corrections | TODO | Old Dense30-step simulation通过；其余矩阵待完成。 |
| P5a target mapping | PASS | 已固定target/API/runtime。 |
| P5b migration | TODO | Dense rank0通过；Qwen successor运行，CPU准备通过。 |
| P6B | TODO | Formal/overlap/fullfake未完成。 |
| P6A | TODO | 按既定顺序等待B。 |
| P7 | TODO | Skill仍为draft，最终整合/归档未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** dbff948至1117p｜**当前前沿：** P5b actual native与CPU operands，P3/P4独立分析

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 新target publication需要资格检查；复用原有算法，仅3项admission检查。 |
| D2 细节反复重试 | CLEAR | Native graph故障已记录假设/CPU复现；successor越过失败点。Fixture只修其保存方式。 |
| D3 支线问题修补 | CLEAR | 所有新增检查直接服务P5b原始输入。 |
| D4 可并行任务停滞 | CLEAR | 8GPU资源已满，独立CPU资格准备同时推进。 |
| D5 超范围镀金 | CLEAR | 仅支持两个已选case；未扩大core接口或验收。 |
| D6 分析空转 | CLEAR | 已实际提交successor，准备下一CPU业务。 |
| D7 路线违背 | CLEAR | 未提高配额/容差，也未跳过B。 |

**文档检查：** S5 plan current frontier仍写unsubmitted，实际receipt/platform均Running。其余S1–S4/S6未发现明显缺陷。
**归因：** 无执行偏离。

## 3. 纠正建议

**分支：** B：文档存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan current frontier：同步exp-1117-003755-085426/owner49081/1668freeze及CPU准备；已执行，可直接更新。
2. plan dependencies：graph-scope已commit；合并等待所有相关native/CPU readers释放；已执行。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P5b native：消费两case完整业务、原始状态/operand和平台终态 → 全部rank/step完整，owner与source核验。
2. P5b CPU：执行准备好的原始输入和固定算术检查 → 每项exact；失败保留并RCA。
3. P5b strict fake，然后P3/P4/P6B formal/overlap/fullfake → 按既定5%/10%逐case/rank验收。

## 4. 最值得关注的 3 点

1. 越过首个backward仅证明故障点已越过，完整Qwen状态仍未通过。
2. 新NCCL的固定DP4算术需实际资格检查；旧schedule作为假设，不能直接授予PASS。
3. 已通过的CPU fixture不再扩展；把运行结果推进到实际输入和fake。
