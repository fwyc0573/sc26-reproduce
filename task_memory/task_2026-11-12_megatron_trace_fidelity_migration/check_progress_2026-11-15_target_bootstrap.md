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
| P5b target port | TODO | 1c5bb3a完成实际callback CPU检查；GPU prerequisite已提交，通信和执行待完成。 |
| P6B validation | TODO | Migrated compute/default/overlap/fullfake待验证。 |
| P6A full-model accuracy | TODO | B之后另行确定资源。 |
| P7 skills/archive | TODO | 最终经验、archive和branch整合待完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** a85d7ac 至 1c5bb3a/GPU submission1115bh｜**当前前沿：** Dense同CMD诊断与target实际调用点迁移。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | Probe只验证native callback和实际消费者；完成GPU检查后停止扩展。 |
| D2 细节反复重试 | CLEAR | 记录先后检验原生config、global args生命周期、GPU hardware需求；各结果缩小原因。 |
| D3 支线问题修补 | CLEAR | Untied embedding membership直接影响目标Qwen迁移。 |
| D4 可并行任务停滞 | CLEAR | Dense继续运行；独立target CPU交付并提交1H800 prerequisite。 |
| D5 超范围镀金 | CLEAR | 保留coarse操作、原生membership、strict equality及阈值。 |
| D6 分析空转 | CLEAR | CPU12ranks/36partitions通过并提交1c5bb3a，GPU执行已进入平台。 |
| D7 路线违背 | CLEAR | B≤8、固定target、既有资源和清理授权保持。 |

**文档检查：** S5 plan.md Dependencies尾部旧graph仍要求P3/P4完成后才能做任何P5b，与已采纳独立bootstrap路线矛盾；现已同步。S1–S4、S6未发现新缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets存在缺陷，先更新文档再继续

**文档更新（先执行）：**
1. plan.md Dependencies：同步graph和说明，bootstrap依赖P5a/runtime，final capture integration仍等待P3/P4及bootstrap资格（可直接执行；已完成）。
2. plan.md worktree role：记录已授权target通信/capture仍由port工作树继续，保持原Dense冻结源（可直接执行；已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 消费target GPU prerequisite、核验实际callback/CPU构造结果和独立终态/source release；完成标志为30rank/90partition通过及平台容器结束。
2. 并行：Dense完整captures与同CMD活动/CPU调度分析 ‖ target通信调用和coarse capture接入；完成标志为匹配操作/remote operands及可执行capture记录。
3. 完成default/overlap及migrated B，随后A资源/精度和最终skills/archive。

## 4. 最值得关注的 3 点

1. 实际training callback使Qwen embedding group只覆盖首个PP stage；已通过12rank/36partitionCPU验证。
2. Dense的7.12% forward和15.59% default step失败仍保留；新作业尚不构成timing PASS。
3. GPU prerequisite完成后推进实际通信和capture，不扩展bootstrap probe；正式B/A验收仍未完成。
