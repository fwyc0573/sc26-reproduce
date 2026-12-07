| Date | Change |
| --- | --- |
| 2026-12-07 | Corrected MG/Phase M order; the later vertical-ticket checkpoint supersedes this snapshot. |

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 7｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Wave 0 文档和依赖图收口 | PASS | 12 个 active task/ticket 文档已更新；依赖、预算和 Modification History 检查通过。 |
| Ticket01 short control | SKIPPED | 已 superseded；只保留 `seq=256` historical/regression evidence。 |
| Ticket02/03 short structural history | PASS | Ticket02 structural evidence 已完成；Ticket03 已收窄为 short history，long criteria 转移到 06–08。 |
| Ticket04 CP4 | BLOCKED | 依赖 long CP2 prediction Ticket08。 |
| Wave 1A H800 empirical contract | TODO | CPU contract 71 tests passed；CP analyzer full suite 和 malformed H800 probe 尚未完成。 |
| Wave 1B Phase M allocation-v1 | TODO | 五个 Phase M case 的 source-bound bounds 尚未注册。 |
| Wave 1C B.4 offline simulator | FAILED | 修正已写入，但修正后的真实 simulator smoke 和 focused regression 尚未重跑；最近一次 smoke 因缺少 `ddp_grad_comm` overlay 失败。 |
| MG Phase M legacy gate/source freeze | BLOCKED | 等待 Tickets09/10/11 的 Phase M 完整证据；CP-only Wave1A 不阻塞 MG。 |
| Ticket05a/05c | TODO | CPU fit/readiness 与 staged ledger 仍需按新依赖图收口。 |
| Ticket05b bounded H800 measurement | BLOCKED | 依赖 MG、05a、05c；预算固定为 8 H800、20 min、3 H800-hours、20 GiB。 |
| Ticket06/07 long control and qualification | BLOCKED | 依赖 MG 及各自 readiness/budget prerequisites，不依赖 05b。 |
| Ticket08 long prediction | BLOCKED | 依赖 05b、06、07。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D4。
**检测窗口：** 2026-12-07 Wave 0/Wave 1 执行至今｜**当前前沿：** Wave 1A、Wave 1B、Wave 1C。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | B.4 smoke 和 focused checks 直接服务于 Wave 1C 验证。 |
| D2 细节反复重试 | CLEAR | B.4 只有一次已定位的 smoke 失败，修正后尚未重复盲试。 |
| D3 支线问题修补 | CLEAR | 当前改动都对应 Wave 0/Wave 1 前沿。 |
| D4 可并行任务停滞 | HIT | Wave 1B 只完成接口读取，未推进 allocation-v1 实现；Wave 1A/1C 已推进。 |
| D5 超范围镀金 | CLEAR | 未新增超出已批准路线的功能或实验。 |
| D6 分析空转 | CLEAR | review 结果已转为文档和代码路线；当前缺口是实现和验证。 |
| D7 路线违背 | CLEAR | 未在 MG 前启动 Phase C formal capture，也未超过 8 GPU ceiling。 |

**文档检查：** S1 曾发现 Ticket02/03 的 stale Ticket01 blocker，已在本 checkpoint 前修正；S2–S6 未发现明显缺陷。
**归因：** D4 为执行停滞；S1 为已修正文档缺陷。

## 3. 纠正建议

**分支：** B：spec/tickets 存在已修正的 stale dependency edge，现已恢复到一致方案。

**文档更新（先执行）：**
1. Ticket02/03：删除 superseded Ticket01 的 active blocker，改为 MG/历史范围说明（可直接执行，已完成）。

**需停止的偏离行为：**
- D4 可并行任务停滞：停止只读停留；直接实现 Wave 1B allocation-v1，并同时重跑 Wave 1C 的真实 smoke。

**接下去的路线：**
1. Wave 1B：注册五个 Phase M case 的 source-bound allocation-v1 bounds，加入 focused CPU checks；完成标志是五 case 可解析、non-CP 不进入 CP evidence、未知 case fail closed、overlap 无证据时拒绝。
2. 并行：Wave 1A 完成 CP analyzer suite 和 malformed H800 probe ‖ Wave 1C 重跑 replicated-stage simulator smoke 与 focused regression。
3. 先完成 Tickets09/10/11 的 Phase M formal validation，再由 Ticket12 独立验收并冻结 MG source closure，随后进入 Phase C。

**暂缓事项：** full-size distributed Stage A/P6A、small-size slowdown injection 和最终 P7 skill closure → 记入 `future.md`。

## 4. 最值得关注的 3 点

1. 当前最直接的实现缺口是 Wave 1B allocation-v1；它已确认尚未写入生产代码，必须由主线立即接手。
2. B.4 代码修正尚未被真实 simulator smoke 验证，不能把 `py_compile` 或旧的 22 passed 当作完成证据。
3. Wave 0 依赖图现在与五项共识一致：Ticket01 不再阻塞，05b 只阻塞 Ticket08，06/07 等待 MG 和自身 prerequisites。
