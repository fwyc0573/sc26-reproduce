## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | 对完整 Dense 对照、simulation、CPU 恢复和 native event 排队作阶段检查。 |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线与 worktree | PASS | 固定 source、隔离 worktree 和版本身份已记录。 |
| P2 任务决策 | PASS | requirements.md 的 Q1–Q6 和执行确认完整。 |
| P3 旧版本测量与 RCA | TODO | 完整 Dense120 rank-steps 对照已完成；native event 待调度，Qwen formal 未完成。 |
| P4 插桩修正 | TODO | 已验证360个子操作 conservation；forward 和 default step 仍有失败。 |
| P5a 目标兼容性 | PASS | 固定 core_v0.20.0 映射和 CUDA13 runtime 资格已记录。 |
| P5b 迁移集成 | TODO | 依赖 P3/P4，尚未实现。 |
| P6B B阶段验证 | TODO | measured backend30 step 通过不能替代 compute/default/overlap/full fake。 |
| P6A 全模型精度 | TODO | 保留 B先A后和单独确定资源的依赖。 |
| P7 skills 与归档 | TODO | 依赖迁移和完整 B/A 经验。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** complete-capture checkpoint1114eo 至当前1114eu｜**当前前沿：** P3/P4 完整 Dense residual RCA、native event 和 Qwen formal 准备。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用既有对照与simulator；修复0GPU配置只重跑受影响的60 simulations。 |
| D2 细节反复重试 | CLEAR | Exec format 首次失败有明确 CPU硬件配置原因；随后唯一受影响重跑完成。 |
| D3 支线问题修补 | CLEAR | CPU配置、Events 和清理均服务已记录前沿或用户明确请求。 |
| D4 可并行任务停滞 | CLEAR | event测量占用4GPU额度并冻结当前core；Qwen8GPU实测受同一8GPU总额度限制，CPU准备可继续。 |
| D5 超范围镀金 | CLEAR | 未增加模型、计时格式、任意scale或simulator接口。 |
| D6 分析空转 | CLEAR | 120rank-steps和60 simulations新增完整数值结论，明确定位sample5的51.56ms forward。 |
| D7 路线违背 | CLEAR | 固定target、coarse ops、strict equality、5%/10%、B先A后均保留。 |

**文档检查：** S1–S6 均未发现明显缺陷；plan.md/progress.md 已同步实际提交状态和完整失败，旧的 prepared-only状态不再作为当前前沿。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. P3 native event：保留现有exp-1114-230013-718212和owner91983，待调度后消费六条commands、360exact norms、实际Nsight活动和终态 → 完成标志：能检验scalar wall-span是否含此前排队的compute，且354hashes独立核验后释放。
2. P3/P4 residual：保留全部样本，针对rank2/repetition1/sample5的单个51.56msforward检验launch gap、GPU执行与replay边界 → 完成标志：证据支持原因及最小修正或明确测量限制；compute5%和step10%分别判断。
3. 并行：Qwen formal CPU准备 ‖ 用户授权的本地大文件清理。复用已通过的全部八rank两步state；不可重跑该完成门槛。完成标志：实际native/fake正式输入、argv和环境ready，清理保留cloud原件hash和必要证据。
4. P3/P4正式门槛完成后迁移固定target，再完成B的overlap/full fake、A和经验skills。

**暂缓事项：** 原始0GPU诊断exp-1114-192446-136320的stop/replacement仅依赖其单独授权 → 已记录在plan.md；不能借它阻塞独立corrected分析或native event。

## 4. 最值得关注的 3 点

1. Default唯一15.589188%失败与rank2单个forward51.56ms相对应；不能让各repetition中位数掩盖它。
2. Measuredallreduce30个step全<=10%，但forward组5.748975%和compute活动语义仍不允许宣布B完成。
3. Nativeevent当前是GPU资源排队；不重复提交、不修改354冻结输入，继续独立CPU准备和及时清理。
