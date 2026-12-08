| Date | Change |
| --- | --- |
| 2026-12-08 | 复核最终 readiness、CPU 正式计划、实际资源和重跑结果。 |
| 2026-12-08 | 核对 Dense 消费路径修复、原生源码检查和 overlap 独立 CPU 复验。 |
| 2026-12-08 | 核对确认后的双线推进、Dense 路径与原始输入检查。 |
| 2026-12-08 | Checked reviewed integration, current CPU probes and the distinct remaining release decisions. |
| 2026-12-08 | 对照正式消费入口、原 CPU readiness 和真实旧计划，保留两个独立拒绝。 |
| 2026-12-08 | Checked actual-input failures and completed historical strict recovery against the Phase M frontier. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 | SKIPPED | 已由06正式长序列范围替代。 |
| 02 CP2 structure | PASS | 短序列结构验收已完成。 |
| 03 short CP2 history | PASS | 12月7日按已收窄历史范围关闭，长序列转06–08。 |
| 04 CP4 | BLOCKED | 等08及自身前提。 |
| 05 historical index | SKIPPED | 已拆分05a/05b/05c。 |
| 05a readiness | BLOCKED | 正式closure等MG，CPU草稿可并行。 |
| 05b transport | BLOCKED | 等12、05a、05c。 |
| 05c admission | BLOCKED | 正式admission等MG。 |
| 06 CP1 control | BLOCKED | 等MG及case/readiness/budget前提。 |
| 07 CP2 qualification | BLOCKED | 同上，独立于05b。 |
| 08 CP2 prediction | BLOCKED | 等05b、06、07。 |
| 09 non-overlap | TODO | 1,726 个 readiness 文件以及真实 SDK 计划已核验。唯一的独立 CPU 作业已核实 Running；尚无新结果、全 rank 或正式比较。 |
| 10 overlap | TODO | 时钟实现和 186 项 CPU 验证已发布于 87029a9；旧 1,320 条没有补值。实测 EP 321 的输入关联不等于整桶的设备等待集合。 |
| 11 full-size offline smoke | PASS | 仅offlinefunctional范围，formal_timing_fidelity=false。 |
| 12 MG | BLOCKED | 等09/10/11完整验收。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从 Dense readiness 来源缺失反例到正式 SDK 预检｜**当前前沿：** 09、10；05a/05c仅低优先级CPU草稿

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 补齐真实消费入口会使用的源码和 report pin。最终 16 项诊断、6 项准备回归通过；修补仅限阻塞验收的检查。 |
| D2 细节反复重试 | CLEAR | 并行编辑导致一个测试计划的源变化而按预期拒绝；单一来源差异已确认，冻结后 6 项准备回归通过。没有重交实际作业。 |
| D3 支线问题修补 | CLEAR | 工作分别属于 09 的独立输出和 10 的新时钟字段。 |
| D4 可并行任务停滞 | CLEAR | 两线已在不同工作树同时进行，Dense source 身份保持独立。 |
| D5 超范围镀金 | CLEAR | 正式协议、容差和源身份未变。 |
| D6 分析空转 | CLEAR | 真实 1,902 项计划及三份执行源码清单已通过；AGY 发现已有补丁和反例验证。 |
| D7 路线违背 | CLEAR | CPU 授权与未来 GPU 预算分开，旧 release 没有补写。 |

**文档检查：** S1–S6 均未发现新缺陷。09 的旧 Running 状态已标作历史；10 记录 CPU 里程碑，实测硬件仍待验证。
**归因：** 无。

## 3. 纠正建议

**分支：** A，上一检查的授权文字已更正；未发现新的 spec/ticket 缺陷。

需停止的偏离行为：无。

1. 09：正式 plan 95b75d1b 与真实 SDK 预检已完成。跟踪 `exp-1208-135407-369017` 的 CPU worker，核对三方哈希与逐 rank 实际内容，再从两个消费入口验证。
2. 10（并行）：保存特定 EP 调用的双端证据，区分数据依赖和设备时间；新硬件观测方案只作提议。
3. 09/10：下一阶段必须绑定具体 plan、时间和存储。将未授权 GPU 和失败旧 owner 延至 progress.md 对应项目；不提交正式矩阵。

## 4. 最值得关注的 3 点

1. 原 native 和参数凭据不变；新 host release 尚未产生。绝对路径不同的归档须与原生产者的 receipt 和报告逐字节相同。
2. overlap 主审独立复跑：16 个 bucket probe 场景和 4 个展开父操作的模拟用例全部通过；不能推出硬件误差。
3. 正式 Phase M 通过单元仍为 0；Dense 原 CPU 完成，旧 host 缺输出哈希；当前 13 个 readiness 文件收集出 110 个测试，110 项和 7 个功能 probe 实测通过，已发布正式 readiness 06196038，未产生本次 qualification release；09/10优先，MG和正式CP继续blocked。
