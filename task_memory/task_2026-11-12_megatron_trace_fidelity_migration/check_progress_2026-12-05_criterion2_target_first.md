## 1. 规划完成情况

| Date | Change |
| --- | --- |
| 2026-12-05 | Corrected the Criterion2 checkout-first diagnosis with target-first native harness evidence and recorded the route correction. |

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 3｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Ticket05 Criterion1 | PASS | Long-case registration and structural CP exchange requirements are recorded and verified. |
| Ticket05 Criterion2 | FAILED | The focused target-first native I/O/replay path passes 31 tests, but the complete harness remains at 553 passed / 11 failed / 17 errors because required source-bound fixtures and contracts are unresolved. |
| Ticket05 Criterion3 | PASS | The empirical CPU software contract and PP4 scheduler were revalidated with independent inputs. |
| Ticket05 Criterion4 | PASS | Deterministic H800 qualification released both long cases as fit with exact strict replay. |
| Ticket05 Criterion5 | PASS | Allocation-v1 admits 16 CP1 and 56 CP2 units below the 105-minute cap. |
| Ticket05 Criterion6 | FAILED | The reviewed H800 32 MiB transport acquisition remains negative; the table value is still extrapolated. |
| Ticket05 Criterion7 | FAILED | The reviewed calibration does not establish the required physical clock bound; no replacement certificate was accepted. |
| Ticket05 Criterion8 | PASS | The short operand pilot and measured allocation bounds are recorded as non-formal evidence. |
| Ticket05 Criterion9 | TODO | No spending decision or production approval has been published; approval registries remain empty. |

## 2. 偏离检测

**结论：** 已偏离：命中 D7。
**检测窗口：** 2026-12-04 Slice4 checkpoint 至 2026-12-05｜**当前前沿：** Ticket05 Criterion2

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | The target-first full harness was the direct verification path for Criterion2 and stopped after the required comparison. |
| D2 细节反复重试 | CLEAR | The import-order correction is one hypothesis test with a narrowed result, not a repeated parameter loop. |
| D3 支线问题修补 | CLEAR | Work stayed on Criterion2 diagnosis and its required task records. |
| D4 可并行任务停滞 | CLEAR | Criterion2 is the active frontier; remaining hardware criteria retain their recorded approval and input boundaries. |
| D5 超范围镀金 | CLEAR | No new interface, threshold, compatibility fallback or GPU work was added. |
| D6 分析空转 | CLEAR | The target-first rerun changed the diagnosis and identified concrete remaining fixture/contract owners. |
| D7 路线违背 | HIT | The initial native comparison imported the checkout before the pinned target and produced the invalid `18 failed` inference; target-first ordering is now restored. |

**文档检查：** S5 `test_report_2026-12-05_criterion2_import_or_harness.md`、`progress.md`、`tickets/05-long-cp-fit-and-pilot.md` and `summary.md` retained the superseded diagnosis until this correction; S1–S4 and S6 have no newly evidenced defect.
**归因：** D7 执行偏离；S5 由该偏离留下的过时记录导致。

## 3. 纠正建议

**分支：** B：spec/tickets 存在过时记录，先更新文档再继续

**文档更新（先执行）：**
1. `test_report_2026-12-05_criterion2_import_or_harness.md`：保留 checkout-first 历史结果，增加 target-first 31-test 与完整 harness 对照，并撤回 native import/API blocker 推断（可直接执行）。
2. `progress.md`：追加 target-first correction、失败分类、Criterion2 状态和后续路线（可直接执行）。
3. `tickets/05-long-cp-fit-and-pilot.md`：修正当前路径描述，保持 Criterion2 未关闭（可直接执行）。
4. `summary.md`：归档 target-first 结论和验证边界，不改变 Ticket05 5/9 状态（可直接执行）。
5. 新建本 self-check，记录 D7/S5 和路线修正（可直接执行）。

**需停止的偏离行为：**
- D7 checkout-first 导入：停止用 worktree-first 的失败结果判断 native API；统一使用 fixed target first、scratch CWD、safe-path/plugin isolation 和 importlib/no-conftest 配置。

**接下去的路线：**
1. Criterion2 source-bound inputs：重新生成或重新绑定当前 source manifest、CPU readiness receipts 和可消费的 long-case inputs → 完成标志：所有选定 long deterministic harness paths 在 target-first 环境下通过或产生明确、与当前 contract 一致的拒绝。
2. 并行：清理 stale test contracts（native audit message、foreign-price validation order、historical schema protocol/resource resolver）‖ 保持 Criterion6/7/9 的负面证据、空 approval registries 和无 GPU 状态不变。

**暂缓事项：** H800 transport recapture、physical clock certificate and spending approval → 记入 `tickets/05-long-cp-fit-and-pilot.md` and existing negative reports; they require their recorded approvals and inputs.

## 4. 最值得关注的 3 点

1. The initial `18 failed` diagnosis was caused by checkout-first import order; target-first native I/O/replay is **31 passed**, so the earlier native API blocker must not be reused.
2. The complete target-first comparison is **553 passed / 11 failed / 17 errors** versus baseline **548 passed / 15 failed / 17 errors / 1 skipped**; current failures reproduce in baseline and Criterion2 remains open on stale source-bound fixtures/contracts.
3. Ticket05 is still **5/9 verified**; Criteria2/6/7/9 remain open, approval registries are empty, and no GPU/RJob or formal acceptance claim follows this correction.
