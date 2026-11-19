# Progress Check: Qwen Formal Q6 Preparation and Dense Formal2 Handoff

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Completed Qwen formal Q6 review/correction/commit (`b3bbdb6` in `trace-fidelity-qwen-formal`), inspected `formal2` local status (`10/12 PASS` across ranks 0-3, 4 launcher PIDs alive, 1,678 frozen source hashes unchanged), and recorded Antigravity `/ds4-exec` authorization blocker. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 基线源码与运行环境证据完整保留。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B 矩阵与 5+10×3 协议已固定。 |
| P3: Measure and diagnose old implementation | TODO | native Dense 计算参考已在 `nativeq6`/`dx` 合格并通过归因；Qwen native timing 待运行。 |
| P4: Correct demonstrated capture errors | TODO | Dense `formal2` 4 个 rank 均已完成 10/12 命令（含全部正式 `on` 采集）；Qwen formal timing 待合并与运行。 |
| P5a: Map target compatibility | PASS | 目标版本固定为 `core_v0.20.0` (`685fb8b`)，兼容性映射已完成。 |
| P5b: Migrate integration | TODO | 20 个逻辑 rank / 300 strict-state step、4 项 metadata 与 TP2 broadcast 测算已通过；Qwen 8-rank timing 准入、overlap 与 full-size GPU 仍待完成。 |
| P6B: Validate the B-stage milestone | BLOCKED | 阻塞于两项前置条件：(1) `formal2` 剩余命令（每 rank 余 2 条）完成与 release；(2) 当前 Antigravity 宿主会话使用 StepMind / `/ds4-exec` 的用户路由授权。 |
| P6A: Validate full-model accuracy | TODO | 排在 Stage B 完成之后，资源方案另行确定。 |
| P7: Deliver skills and completion archive | TODO | 依赖 Stage B/A 验证完成、大产物清理与 `plan.md` Current Integration 刷新。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 2026-11-19 23:10 HKT 交接至当前｜**当前前沿：** 审校并提交 Qwen formal Q6 准备；本地跟踪 `formal2` 进度并申请 Antigravity 宿主下的 RJob/云卷执行路由授权。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅修正审校发现的 Qwen native 8-H800 worker CPU/线程配置缺陷（`cpu: 16 -> 64`，每进程线程 `16 -> 8`）并补充对应断言，无额外工具扩写。 |
| D2 细节反复重试 | CLEAR | 一次审校定位 `submit_target_native_timing.py` 资源过订缺陷后即修复，447 项单测与真实 receipt 准备校验一次通过。 |
| D3 支线问题修补 | CLEAR | 所有修改均落在 `trace-fidelity-qwen-formal` 的 Qwen Q6 交付范围内；未改任何被 `formal2` 冻结的 MAIN 源码。 |
| D4 可并行任务停滞 | CLEAR | 在等待 `formal2` 收尾期间并行完成 Codex Qwen deliverable 审校、修正、验证与分支提交（`b3bbdb6`）。 |
| D5 超范围镀金 | CLEAR | 保持既有 `target_timing_cases.py` 注册表与未改动的模拟器，无新增 schema、缩放或阈值变更。 |
| D6 分析空转 | CLEAR | 审校结论直接落为代码修复、验证证据与明确的用户路由决策请求，未空转重复调查。 |
| D7 路线违背 | CLEAR | 严格遵守不提前合并 Qwen 分支、不修改 1,678 个冻结文件、不伪造 `SESSION_KEYS` 绕过 `ds4-exec`、不越权直调 RJob/云卷。 |

**文档检查：** S1–S6 均未发现明显缺陷（注：`plan.md` 的 Current Integration 节将按交接第 6 步在 `formal2` 与 Qwen 节点完成后统一刷新）。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 等待用户确认 Antigravity 宿主会话下执行 RJob/云卷操作的授权方式（推荐直接在本机宿主会话使用 StepMind Python `RJobBackend`，或授权扩展 `ds4-exec`）→ 完成标志：收到明确路由授权。
2. 等待 `formal2` 4 个 rank 完成最后 2 条 NVTX/on_nvtx 命令并达到 `12/12`、4 个本地 launcher 正常退出 → 完成标志：逐 rank 执行 `release_target_dense_timing_matrix.py` 并记录 terminal phase、exit code、restart count 与 1,678 哈希未变。
3. 以 0-GPU CPU Job 提交 `submit_target_dense_q6_analysis.py --kind formal`（先 `--dry-run`），检查 fake out-of-CMD 残余归因并生成 `test_report_2026-11-19_target_dense_formal_q6.md`（含双口径 backward 分解）→ 完成标志：48 个 compute cell 与 3 轮 step 判决及残余表完整产出。
4. 将已提交的 `trace-fidelity-qwen-formal` (`b3bbdb6`) 合并至 MAIN，在 MAIN 严格按 8-H800 配额上限推进 Qwen formal Q6 平台 dry-run 与运行，随后推进 overlap、full-size GPU、Stage A 与 P7。

## 4. 最值得关注的 3 点

1. **Antigravity `/ds4-exec` 阻塞点**：当前宿主会话仅设置了 `ANTIGRAVITY_CONVERSATION_ID`，不在 `/data/ycfeng/codex-home/skills/ds4-exec/scripts/host_executor.py` 的 `SESSION_KEYS` 中，且既有 label `dense-formal-matrix-1119fm` 归属上一 Claude 会话；严禁伪造会话变量或越权操作，必须先获用户选择执行路由。
2. **`formal2` 实时健康状态**：截至本次检查，4 个 rank 均已完成 `10/12 PASS`（含全部 `repetition2_rank<N>_on` 正式模拟器输入），无任何 `FAIL`；4 个本地 launcher PID (`4017804` / `4041735` / `4051241` / `4062402`) 全部存活，1,678 个冻结源文件 SHA256 全部未变。
3. **Qwen formal Q6 审校与修正已闭环提交**：Codex `a01c629a-b858-4010-a1cc-9f724379b7cf` 在 `trace-fidelity-qwen-formal` 的交付经核查发现 native 8-H800 worker 仅申请 `cpu=16` 却设置每进程 `OMP/MKL=16`（128 线程超订）；已修正为 `cpu=64`（`8 * case.world`）与每进程 `8` 线程，重跑 447 项测试及 `verify_preparation.py` 全部 PASS，并提交为 `b3bbdb6`（暂不合并至 MAIN，待 `formal2` 释放）。
