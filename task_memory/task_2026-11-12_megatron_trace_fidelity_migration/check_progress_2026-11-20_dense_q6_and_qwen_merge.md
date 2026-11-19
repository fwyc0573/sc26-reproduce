# Progress Check: Dense Q6 Attribution Fix and Qwen Formal Merge

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Checked milestone completion after `formal2` release (`48/48 PASS`), `20261119formalq6` RCA, `trace-fidelity-qwen-formal` merge (`eb2470e`), coalesced `dp_allreduce` attribution fix, Dense fake residual policy creation, and `453 passed` + 6 dry-run checks. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 基线源码身份与工作树证据完整保留。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B 阶段矩阵、8-H800 上限与宿主 A1 RJob 路由已全部明确记录于 `requirements.md`。 |
| P3: Measure and diagnose old implementation | TODO | Dense `ac`/`dw`/`nativeq6`/`dx` 已合格；`dp_allreduce` coalesced 区间归因已在 `analyze_nsys_launches.py` 修复，待 `20261120nativeq6` 与 Qwen native timing 验证。 |
| P4: Correct demonstrated capture errors | TODO | Dense `formal2` 已完成 `48/48 PASS` 并释放全部 1,678 个源码绑定，fake 9 组源码策略已固化；待 `20261120formalq6`、Qwen formal 与 overlap 验证。 |
| P5a: Map target compatibility | PASS | 目标版本固定为 `core_v0.20.0` (`685fb8b`)，兼容性映射已完成。 |
| P5b: Migrate integration | TODO | `trace-fidelity-qwen-formal` (`b3bbdb6`) 已合并入 MAIN (`eb2470e`) 并生成两份 96 命令矩阵与通过 6 项干跑预检；Qwen 8-rank timing/admission、overlap 与 full-size GPU 仍待执行。 |
| P6B: Validate the B-stage milestone | TODO | 阻塞已解除：Step 1–3 完成且 453 项单测与 6 项干跑全部 PASS；正在推进 Dense `20261120nativeq6`/`20261120formalq6` 及 Qwen Wave 1–4。 |
| P6A: Validate full-model accuracy | TODO | 按 Q4 依赖排在 Stage B 完成后执行，资源方案另行确认。 |
| P7: Deliver skills and completion archive | TODO | 依赖 Stage B/A 验证完成与大产物清理后再收口经验技能与英文归档。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `2026-11-19 23:25 HKT` 检查点至今｜**当前前沿：** 验证 Dense Q6 归因资格（`20261120nativeq6` -> `20261120formalq6` 及报告）并按 8-H800 上限并行推进 Qwen formal Wave 1–4。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅按 RCA 在 `analyze_nsys_launches.py` 增加 `dp_allreduce` 内 `c10d::*coalesced_`/`nccl:*` launch-thread 识别并补 2 个针对性回归单测，未扩展无关工具。 |
| D2 细节反复重试 | CLEAR | 从 `20261119formalq6` 的 ~42 ms backward 偏差一次定位至 `_coalescing_manager.__exit__()` 发射行为并完成修复，未盲目重跑或微调参数。 |
| D3 支线问题修补 | CLEAR | 新增 fake 残余策略与 Qwen 矩阵准备均直接服务 P4/P5b/P6B 主线验收。 |
| D4 可并行任务停滞 | CLEAR | 已完成分支合并与干跑预检，计划在 `20261120formalq6` (0-GPU CPU) 期间并发启动 Qwen Wave 1 (8 H800)。 |
| D5 超范围镀金 | CLEAR | 未改 `core020_capture.py`、模拟器阈值、采样样本或接口 schema；残余仍单独计量不计入 phase/total。 |
| D6 分析空转 | CLEAR | RCA 结论已转化为 `analyze_nsys_launches.py` 修复、`target_dense_fake_residual_policy_20261120.json` 与可执行提交序列。 |
| D7 路线违背 | CLEAR | 先释放 `formal2` 后再合并 Qwen 分支（`eb2470e`），全程保持个人 `i-fengyicheng` `RJobBackend`、0-GPU 干跑先行、无内核名分类器。 |

**文档检查：** S1–S6 均未发现明显缺陷（本次已同步刷新 `plan.md` 的 `Current Integration` 与 `Modification History`）。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 在提交并冻结当前代码后，立即运行 0-GPU CPU 校验 `submit_target_dense_q6_analysis.py --kind native --marker 20261120nativeq6` → 完成标志：`native_compute_qualified=True`，`backward` GPU-active 中位值由 `95.31–103.02 ms` 降至约 `53.5–54.6 ms` 且 120/120 样本零未解释活动。
2. 并行：`submit_target_dense_q6_analysis.py --kind formal --fake-residual-policy ... --marker 20261120formalq6` (0 GPU) ‖ Qwen Wave 1 (`submit_target_native_timing.py --case expert_replicas --marker 20261120qwennative`, 8 H800) → 完成标志：Dense 48/48 compute `PASS` (≤5%) 与 3/3 `event_on` step `PASS` (≤10%) 并落盘 `test_report_2026-11-19_target_dense_formal_q6.md`（含双口径 backward 分解），以及 Wave 1 `6/6` native 窗口完成并释放。
3. 依次推进 Qwen Wave 2 (`tensor_parallel` native 8 H800 ‖ `expert_replicas` 0-GPU native 归因)、Wave 3 (`expert_replicas` 8×1 H800 异节点波 + early `admission` ‖ `tensor_parallel` 0-GPU native 归因)、Wave 4 (`tensor_parallel` 8×1 H800 异节点波 + early `admission` ‖ `expert_replicas` 0-GPU raw formal 分析)，并在完成后汇总反馈 Qwen 残余 provenance 与数值。

## 4. 最值得关注的 3 点

1. **Coalesced `dp_allreduce` 修复已就位但依赖 `20261120nativeq6` 实证闭环**：必须确认复用既有 `dw` SQLite 后 120/120 native 样本全数 qualified 且 48/48 compute cell 与 3/3 formal step 全部 PASS，方可落盘 Dense 正式报告。
2. **代码冻结纪律**：接下来即将提交多轮 0-GPU 与 8-H800 RJob，所有 `.py` 脚本、已生成 Qwen plan JSON 与 `target_dense_fake_residual_policy_20261120.json` 在提交后严禁在任务未释放前修改。
3. **8-H800 节点隔离与 early admission**：Wave 3/4 共 16 个单卡任务必须按 rank 串行提交并等待上一 rank 绑定 `nodeName` 后再通过 `NotIn` 排除节点，同时在命令 0（`repetition0_rank<N>_on`）全部 PASS 后立即触发 0-GPU early admission 检查 8-rank MoE 模拟路径是否畅通。
