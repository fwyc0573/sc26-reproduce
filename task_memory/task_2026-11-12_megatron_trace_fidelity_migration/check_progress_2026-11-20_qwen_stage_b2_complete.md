# Progress Check: Stage B.2 Qwen formal Q6 complete

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Reconciled the task records with the completed TP rank-3 rerun, dual Qwen formal Q6 analyses, and the B.3 overlap-grad-reduce frontier. |

## 1. 规划完成情况

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 0｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | The pinned target, runtime identity, isolated branch, and baseline evidence are recorded. |
| P2: Resolve task decisions | PASS | Q1–Q6, the eight-H800 B-stage ceiling, and the Qwen Q6 A1 decision are recorded in `requirements.md`. |
| P3: Measure and diagnose old implementation | PASS | Dense and Qwen native/fake controls have complete attribution and retained RCA evidence. |
| P4: Correct demonstrated capture errors | PASS | Dense Q6 passes; Qwen formal3 capture, attribution, replay and residual-policy corrections are committed and source-verified. |
| P5a: Map target compatibility | PASS | `core_v0.20.0` at `685fb8b` and its required API/runtime seams are mapped. |
| P5b: Migrate integration | TODO | B.2 formal Q6 is complete and all 16 Qwen fake rank receipts are released; B.3 overlap and B.4 functional regression remain. |
| P6B: Validate the B-stage milestone | TODO | Qwen strict Q6 remains failed by measured peer-wait and host-dispatch boundaries; overlap and full-model functional gates remain. |
| P6A: Validate full-model accuracy | TODO | It remains ordered after B-stage completion and feasible resource planning. |
| P7: Deliver skills and completion archive | TODO | It depends on the remaining B/A evidence and final branch consolidation. |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `check_progress_2026-11-20_qwen_stage_b2_checkpoint.md` 至 `2026-11-20 23:00 HKT`｜**当前前沿：** B.3 matched overlap-grad-reduce CPU/runtime preflight; B.4 full-model fake functional entry qualification can proceed when its independent preflight is ready.

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | The rank rerun and formal analyses consumed existing launchers and policies; no unrelated harness expansion was performed. |
| D2 细节反复重试 | CLEAR | The original rank-3 scheduling failure was archived once and rerouted once under the explicit authorization; the result changed to `Succeeded` without repeated blind retries. |
| D3 支线问题修补 | CLEAR | All work in the window closed the B.2 rank, admission, formal-Q6, and RCA dependencies. |
| D4 可并行任务停滞 | CLEAR | B.3 preflight and B.4 configuration discovery are the remaining independent routes; neither was blocked by an active GPU allocation after B.2 release. |
| D5 超范围镀金 | CLEAR | The accepted `5%`/`10%` thresholds and `5/10/3` untrimmed protocol remain unchanged; Qwen failure evidence is preserved. |
| D6 分析空转 | CLEAR | The Q6 RCA converted the failed verdicts into specific peer-wait, host-dispatch and collective-count findings and moved the frontier to overlap qualification. |
| D7 路线违背 | CLEAR | The rerun used the authorized receipt archive, prescribed RJob release flow, source identity checks, and the existing B.2 → B.3 → B.4 order. |

**文档检查：** S1–S6 均未发现明显缺陷；`plan.md` 的 stale B.2 status was refreshed before this checkpoint.
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. B.3 overlap-grad-reduce CPU/runtime preflight：reuse `probe_target_gradient_buckets.py`, DDP overlap unit tests, and target argument validation; add only the smallest matched native/fake evidence needed to record bucket layout, launch/completion/wait order, overlap intervals, attribution and simulator limits → 完成标志：CPU/runtime admission passes and a matched overlap-on workload is ready for bounded execution.
2. 并行：B.4 full-model fake configuration/entry qualification ‖ B.3 preflight → 完成标志：each full-model entry either completes the authorized functional regression or records a reproducible reachable blocker before any GPU allocation.
3. After B.3/B.4: run the required bounded GPU/CPU functional evidence, then update P6B and proceed to Stage A planning.

**暂缓事项：** Stage A full-model real/fake timing accuracy → 记入 `plan.md` and keep it after B-stage completion.

## 4. 最值得关注的 3 点

1. B.2 is complete operationally but the strict Qwen formal Q6 result is failed: `1,440/1,440` samples are attributed, yet primary compute is `173/192 PASS` and step timing is `2/6 PASS`.
2. The Q6 failure has a measured physical explanation: native multi-rank Stage-0 peer-wait overlap is absent from one-GPU fake, while Qwen wall time is dominated by host dispatch; thresholds and data were not altered.
3. The active route is B.3 overlap-grad-reduce, with B.4 full-model fake functional qualification as the independent companion path; no GPU task is currently running.
