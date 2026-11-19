# Progress Check: Qwen3 MoE 原始 Q6 与归因诊断完成（接续检查点）

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | 上下文压缩后针对 Qwen `20261120qwenformal2` 全量释放、`20261120qwennativeq6_tp_det`、`20261120qwenadmission_tp` 与 `20261120qwenformalq6_expert_raw` 诊断结果执行自检。 |

## 1. 规划完成情况

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 0｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 基线源码身份与工作树证据完整保留。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B 阶段矩阵、8-H800 上限与宿主 A1 RJob 路由已全部明确记录于 `requirements.md`。 |
| P3: Measure and diagnose old implementation | PASS | Dense `ac`/`dw`/`dx`/`20261120nativeq6` 全部 PASS，`dp_allreduce` coalesced 归因修复已实证生效。 |
| P4: Correct demonstrated capture errors | PASS | Dense `formal2` `48/48 PASS` 且 `20261120formalq6_v2` 全项通过，已发表 `test_report_2026-11-19_target_dense_formal_q6.md`。 |
| P5a: Map target compatibility | PASS | 目标版本固定为 `core_v0.20.0` (`685fb8b`)，兼容性映射完成。 |
| P5b: Migrate integration | TODO | `20261120qwennativedet` 与 `20261120qwenformal2` (`192/192` 捕获) 完成并释放；诊断定位 4 项根因（`reducescatter` 拼写、缺 `torch.distributed.reduce_scatter`、`ParallelCollectiveReplay` 步内 `.cpu()` 同步+JuiceFS IO、14 组 Qwen 残余），待落盘修复并验证 `20261120qwenformal3`。 |
| P6B: Validate the B-stage milestone | TODO | Dense GPT Stage B 已通过；待 Qwen3 MoE `20261120qwenformal3` Q6 验收、`--overlap-grad-reduce` 验证及 GPT-175B/Qwen-full 功能回归。 |
| P6A: Validate full-model accuracy | TODO | 依 Q4 依赖排在 Stage B 完成后执行。 |
| P7: Deliver skills and completion archive | TODO | 依赖 Stage B/A 完成与大产物清理后再产出双技能与英文总结。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `368b169` 检查点至今｜**当前前沿：** 修复 Qwen Q6 四项已证实根因，完成 native/fake Qwen 残余策略与 `20261120qwenformal3` 全项 Q6 验收。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 窗口内仅完成规划中的 `20261120qwenformal2` 采集、`tp_det` 与 `expert_raw` 0-GPU 分析及只读根因定位，无多余工具修改。 |
| D2 细节反复重试 | CLEAR | `admission_tp` 与 `expert_raw` 首次失败后立即基于源码、`.launches.json` 与 `simulation.json` 完成根因定位，未盲目重提交。 |
| D3 支线问题修补 | CLEAR | 所有诊断均直接指向 P5b/P6B Qwen3 MoE 正式 Q6 通过条件。 |
| D4 可并行任务停滞 | CLEAR | `expert_replicas` 4–7 与 `tp_det` 并发完成，`tensor_parallel` 0–7 在 8-H800 配额内接续跑完并释放；下一步先并发 `0`-GPU `expert_det_v2`/`tp_det_v2` 与 2-GPU pilot。 |
| D5 超范围镀金 | CLEAR | 冻结的 `core020_capture.py`/`cmd.py`/`qwen_parallel_replay.py`/`parallel_collective_replay.py` 保持未改，不修改阈值或修剪样本。 |
| D6 分析空转 | CLEAR | 只读根因排查已转化为明确的 5 步执行方案，即刻进入实施与固化提交。 |
| D7 路线违背 | CLEAR | 全程使用个人 `i-fengyicheng` `RJobBackend`，0 活跃 GPU 且所有已有冻结已释放。 |

**文档检查：** S1–S6 均未发现明显缺陷（`plan.md` 与 `progress.md` 状态将在本步同步提交并继续推进 `20261120qwenformal3`）。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 提交已完成但未入库的 `20261120` 收据与 RCA 记录，确保 `*_q6_analysis_*.json` 不入库。
2. 实施经批准的四项外科修复与 14 组 Qwen native 残余策略，本地全量单元测试与 Gloo2 回放验证通过后生成 `20261120qwenformal3` 计划并提交。
3. 并发运行 `0`-GPU `expert_det_v2` / `tp_det_v2` 与 `2`-GPU 异节点 pilot 验证，通过后完成 `20261120qwenformal3` 全量采集与正式 Q6 报告。

## 4. 最值得关注的 3 点

1. **冻结签名约束边界**：`core020_capture.py`、`cmd.py`、`qwen_parallel_replay.py`、`parallel_collective_replay.py` 被已完成收据以 SHA256 绑定，必须保持零改动，所有修复落在 `target_qwen_parallel_replay.py`、`target_qwen_fake_work.py`、`analyze_nsys_launches.py`、`target_dense_residuals.py`、`target_timing_cases.py` 与 `nccl_comm.py`。
2. **`expert_replicas` 负向同步效应检查**：Pilot Rank 1 验证后需核对 `20261120qwennativedet` 中 `rep=0 rank=1` 归因到的 `29.78 ms` `backward` 是否因当时 JuiceFS `nsys` 输出拖慢导致，若仍超 5% 阈值须按 Re-plan 条件交回规划模型评审。
3. **禁止大 JSON 入库**：仅暂存计划、提交、business 与报告/文档，严禁将 `*_q6_analysis_*.json` 加入 Git。
