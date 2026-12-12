# Check progress — Phase M review reconciliation — 2026-12-07

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 7｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Ticket01 short control | SKIPPED | Superseded by long-shape Ticket06; retained as historical CPU/readiness evidence. |
| Ticket02 CP2 structural exchange | PASS | Structural capture and simulator entry criteria are complete; no numerical claim. |
| Ticket03 short CP2 pilot | SKIPPED | Historical short-context scope; formal obligations moved to Tickets06–08. |
| Ticket09 legacy non-overlap | TODO | Shared candidate and selected content evidence exist; release/readback, fresh Dense closure, bounds, full matrix and numerical verdict remain open. |
| Ticket10 legacy overlap | TODO | Native acquisition and CPU readiness exist; strict replay, bounds, scheduling and numerical verdict remain open. |
| Ticket11 full-size offline smoke | PASS | Four fresh single-GPU captures were consumed by the offline simulator; `formal_timing_fidelity=false`. |
| Ticket12 MG/source freeze | BLOCKED | Waits for Tickets09–11 and reachable source-closure implementation. |
| Ticket05a/05b/05c | BLOCKED | Await MG and their own readiness/admission; 05b still lacks accepted H800 empirical evidence. |
| Ticket06/07/08 | BLOCKED | Await MG, case-specific readiness/admission, and the long CP evidence chain. |
| Ticket04 CP4 | BLOCKED | Await 08 plus CP4-specific readiness, operand and staged admission. |

## 2. 偏离检测

**结论：** 已偏离：命中 D1、D2、D6、D7；当前已恢复到可执行主线。
**检测窗口：** 2026-12-05 至 2026-12-07｜**当前前沿：** Ticket09、Ticket10

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | 多次 scratch 清理、plan-only 审计和外围 harness 工作一度替代正式 Phase M frontier。 |
| D2 细节反复重试 | HIT | Host release 失败后连续尝试多个 0-GPU verifier/plan 变体，未先修复 host/worker readback 根因。 |
| D3 支线问题修补 | CLEAR | 当前修复均直接服务 Ticket09/10 release/source gate。 |
| D4 可并行任务停滞 | CLEAR | Ticket09 与 Ticket10 保持并行；共享修复有明确 disjoint write scope。 |
| D5 超范围镀金 | CLEAR | 没有放宽阈值、协议或把 pilot/smoke 提升为 formal。 |
| D6 分析空转 | HIT | 重复 source audit 和历史文档检查未改变 formal bounds 或 Phase M numerical state。 |
| D7 路线违背 | HIT | Host release 直接读取 worker-only cloud path，且 mutable approval registry 与 source freeze contract 耦合。 |

**文档检查：** S1 CP4 原 `Blocked by: 08` 未表达自有 readiness/admission；S2 host/worker release blocker 原先只存在于 review evidence，未在 Ticket09 acceptance 中明确归属；S3 05a/06/07/08 的 evidence 层级存在混写；S4 其余 criteria 可由现有 protocol/threshold 分离完成；S5 summary/checkpoint 曾滞后于 Ticket11 done 与 strict worker evidence；S6 Phase M tickets 09/10/11 是可独立验证的 vertical slices，未发现重叠。
**归因：** D1、D2、D6 是执行偏离；D7 由 S1、S2、S3、S5 的文档/契约缺口共同导致。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续

**文档更新（先执行）：**
1. Ticket04：增加 CP4 自有 readiness/source/operand/05c admission；08 只阻塞 comparative conclusion（可直接执行）。
2. Ticket09：明确 worker-side validation summary、host release boundary、approval registry 排除和 release/formal evidence 分层（可直接执行）。
3. Ticket05a/05b/05c/06/07/08/10/12：分别记录软件、CPU、native、strict、timing、numerical、gate evidence；保留历史失败和现有阈值（可直接执行）。
4. `summary.md` 与本 reconciliation：同步 Ticket11 done、Ticket09/10 in-progress、Ticket12 blocked、CC skipped/incomplete（可直接执行）。

**需停止的偏离行为：**
- D1：停止扩展外围清理、harness 和重复 plan-only 审计；改为验证当前 Ticket09/10 frontier。
- D2：停止无根因的 verifier/retry 变体；改为修复 readback contract 并消费已有成功 worker evidence。
- D6：停止重复复述历史证据；仅在它改变 ticket 状态或验收条件时记录。
- D7：停止让 host 读取 worker-only cloud paths，停止把 mutable approval registry 当作 execution source。

**接下去的路线：**
1. 并行：Ticket09 release/source-bound repair ‖ Ticket10 strict/replay preparation → 完成标志：各自 acceptance evidence 增加且原始失败仍保留。
2. Ticket09：完成 fresh Dense native/qualification closure、all-rank strict/repetition and allocation bounds → 完成标志：所有 formal Phase M cells have retained predicted/actual/error records。
3. Ticket10：完成 Dense/expert overlap strict replay、residual policy and scheduling evidence → 完成标志：两类 overlap cases satisfy the same 5/10/3 matrix requirements or remain explicit failures。
4. Ticket12：仅在 09/10/11 完成后进行 MG gate/source freeze → 完成标志：reachable manifest and Phase C fail-closed seam pass.

**暂缓事项：** CP-only `context_readiness.py` change → retain in current worktree and record for Ticket05a/05b after MG.

## 4. 最值得关注的 3 点

1. 已成功的 strict GPU worker 不等于 formal release PASS；当前首要任务是修复 host/worker readback boundary，并保留原始 `freeze_released=false` 证据。
2. Approval registry 是 admission data；它必须从 frozen execution source digest 排除，同时保持实际执行模块变化的 fail-closed 行为。
3. Ticket09 与 Ticket10 是当前唯一正式 frontier；Ticket12、CP4 和 Phase C 必须继续等待各自真实依赖。
