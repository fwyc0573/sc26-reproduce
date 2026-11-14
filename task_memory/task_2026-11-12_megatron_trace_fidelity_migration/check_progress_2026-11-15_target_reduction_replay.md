## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | 在未冻结port worktree完成target replay的22个保留Gloo边界和49项回归；继续完整native/input/fake主线。 |

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | 已有隔离worktree及原始baseline保留。 |
| P2 decisions | PASS | 固定target、B先A后、8H800、5%/10%不变。 |
| P3 measurement/RCA | TODO | Rank2同CMD诊断完成；rank3及observer/default sim残差未完成。 |
| P4 corrections | TODO | 旧Qwen720 exact state-steps完成；formal/default/overlap未完成。 |
| P5a mapping | PASS | 已记录固定target原生API/runtime。 |
| P5b migration | TODO | 构造/observer/初始化前置完成；本轮replay22 actual Gloo/49回归通过；完整target GPU operands/fake/state仍待验证。 |
| P6B | TODO | 完整migrated compute/default/overlap/fullfake未完成。 |
| P6A | TODO | B之后确定资源并测full-model accuracy。 |
| P7 | TODO | 窄范围skill经验已提交979490c；完整skills/archive/分支整合待完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 上次target_native_entry检查至1115hp｜**当前前沿：** Dense rank3 ‖ target完整native publication/input qualification ‖ 未冻结port的target replay准备。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 消费保留Gloo原始输入验证同一replay；不重跑native Gloo、旧Qwen state或已完成rank2。 |
| D2 细节反复重试 | CLEAR | 14个实测拒绝及4项回归失败与预先记录的group ordinal/MIN/int32假设一致；一次修正到22/49 PASS。 |
| D3 支线问题修补 | CLEAR | Replay是完整target fake的必需能力；skill窄更新为用户要求交付。 |
| D4 可并行任务停滞 | CLEAR | 两GPU作业继续；在未冻结现有port进行修正，避免等待旧Dense；总5≤8H800。 |
| D5 超范围镀金 | CLEAR | 只支持观察到的target调用；未增加浮点tree、schema或tol。 |
| D6 分析空转 | CLEAR | 真实send拒绝已转为完整rank exact消费和已验证code。 |
| D7 路线违背 | CLEAR | 原2185冻结hash不变；完整native/CPU readiness仍是实际GPU submission前置。 |

**文档检查：** S1–S6均未发现明显缺陷；plan记录port来源和实际修正范围，不改验收。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/plan合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Target Dense完整native publication → 独立检查60rank-steps、业务、owner/container终态、source；运行已经准备的0GPU CPU input qualifier。
2. 输入资格通过后在未冻结port运行完整target strictfake → 完成标志：原始local sends、pipeline、初始化及每step optimizer/model/scheduler/RNG exact；GPU状态独立核实。
3. 并行消费旧rank3controls；完成Qwen原生audit集成；随后P6B formal/default/overlap/fullfake → P6A → P7。

## 4. 最值得关注的 3 点

1. 本轮22个保留Gloo边界/49回归通过仅关闭CPU replay前置，不等于完整target CUDA/state/timing。
2. Native最新14/15；完整publication发布后才运行已准备CPU qualifier，不重复GPU提交。
3. 旧Dense持续读取原始replay；所有2185hash保持，port code/task records最后整合；大inputs/traces保留云端。
