## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Checked callback CPU completion and isolated GPU submission; reconciled the remaining dependency graph with the accepted parallel bootstrap route. |

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | Baseline、worktree 和旧结果已记录。 |
| P2 decisions | PASS | Q1–Q6、固定 target、B先A后及清理授权保持。 |
| P3 old measurement/RCA | TODO | Dense 作业在运行；历史 forward/default 失败仍待解释和修正。 |
| P4 justified corrections | TODO | 已有720 exact fake state-steps；formal timing尚未通过。 |
| P5a target mapping | PASS | 固定源码、API/runtime资格已有记录。 |
| P5b target port | TODO | 1115bm/bo完成原生GPU参数/callback；1115bq完成4rank/16native P2POp metadata，实际训练待完成。 |
| P6B validation | TODO | Migrated compute/default/overlap/fullfake待验证。 |
| P6A full-model accuracy | TODO | B之后另行确定资源。 |
| P7 skills/archive | TODO | 最终经验、archive和branch整合待完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 9411166 至 P2P metadata1115bp/bq｜**当前前沿：** Dense同CMD诊断与target实际调用点迁移。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | Probe只验证native callback和实际消费者；完成GPU检查后停止扩展。 |
| D2 细节反复重试 | CLEAR | 原生config/global args/hardware/bias问题逐一有原因和预测；1115bl复现原bias拒绝并验证实际Qwen flag。 |
| D3 支线问题修补 | CLEAR | Untied embedding membership直接影响目标Qwen迁移。 |
| D4 可并行任务停滞 | CLEAR | Dense继续运行；独立target CPU交付并提交1H800 prerequisite。 |
| D5 超范围镀金 | CLEAR | 保留coarse操作、原生membership、strict equality及阈值。 |
| D6 分析空转 | CLEAR | CPU12ranks/36partitions及5config构造通过；原GPU failure已定位，准备受影响检查。 |
| D7 路线违背 | CLEAR | B≤8、固定target、既有资源和清理授权保持。 |

**文档检查：** S1–S6均未发现新缺陷；此前重复依赖graph已同步。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 已完成target GPU prerequisite和独立source release；停止扩展该probe。已修正configured batched P2P的C10d peer-query缺口；随后实际训练通信/capture。
2. 并行：Dense完整captures与同CMD活动/CPU调度分析 ‖ target通信调用和coarse capture接入；完成标志为匹配操作/remote operands及可执行capture记录。
3. 完成default/overlap及migrated B，随后A资源/精度和最终skills/archive。

## 4. 最值得关注的 3 点

1. 实际training callback使Qwen embedding group只覆盖首个PP stage；已通过12rank/36partitionCPU验证。
2. Dense的7.12% forward和15.59% default step失败仍保留；新作业尚不构成timing PASS。
3. GPU prerequisite已完成，推进实际通信和capture，不扩展bootstrap probe；正式B/A验收仍未完成。
