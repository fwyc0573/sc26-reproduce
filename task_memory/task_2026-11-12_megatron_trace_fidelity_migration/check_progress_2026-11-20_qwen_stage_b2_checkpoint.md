# Progress Check: Stage B.2 `expert_replicas` Q6 与 `tensor_parallel` 7/8 GPU 采集完成（停滞授权检查点）

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | 完成 `expert_replicas` 正式 Q6 分析、`tensor_parallel` `7/8` GPU 释放与双 Case Fake 残差策略/单测落地后，针对 `tp_r3` 旧回执 `mv` 授权停机节点执行 `check-progress` 自检。 |

## 1. 规划完成情况

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 1｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 基线源码身份、`core_v0.20.0` 目标及隔离工作树证据完整保留。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B 阶段 8-H800 上限、宿主 A1 路由与 `2026-11-20` Stage-B Qwen Q6 决策 `A1` 均已落盘于 `requirements.md`。 |
| P3: Measure and diagnose old implementation | PASS | Dense `ac`/`dw`/`dx`/`20261120nativeq6` 及 Qwen 本地原生对照 Wave 1C/2C（`20261120qwennativedet_local`）均已释放并完成归因。 |
| P4: Correct demonstrated capture errors | PASS | Dense `formal2` / `20261120formalq6_v2` 全通过；Qwen `20261120qwenformal3` 修复落地，1,682 项冻结源码无变更。 |
| P5a: Map target compatibility | PASS | 目标版本固定为 `core_v0.20.0`（`685fb8b`），兼容映射完成。 |
| P5b: Migrate integration | TODO | `expert_replicas` `8/8` GPU 与 `tensor_parallel` `7/8` GPU 已释放；仍缺 `tensor_parallel` `rank 3`（等待用户授权 `mv` 停机回执）、`B.3` `--overlap-grad-reduce` 与 `B.4` 大模型伪分布功能回归。 |
| P6B: Validate the B-stage milestone | BLOCKED | Dense GPT-6.7B Q6 已通过；`expert_replicas` Q6 分析（`expert_v3`，`720/720` 样本归因合格、Stage-1 `48/48 <= 3.217%`、Stage-0 8 处 4 流 peer-wait overlap 超限、`event_on` 步长 `rep 1/2` 通过与 `rep 0 +17.158%` 已实证定位）；唯一阻塞项为用户对 `tp_r3` 旧停机回执 `mv` 归档的明确批准（连带阻塞 `admission_tp_v3`、`formalq6_tp_v3` 与最终 Qwen Q6 报告）。 |
| P6A: Validate full-model accuracy | TODO | 依 Q4 依赖排在 Stage B 完成后申请配额并执行。 |
| P7: Deliver skills and completion archive | TODO | 依赖 Stage B/A 完成、大产物清理与 `plan.md` Current Integration 刷新后交付。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `4f2f084` 检查点至今｜**当前前沿：** 等待用户确认 `tp_r3` 旧回执 `mv` 授权；窗口内已将所有无依赖工作推进至极限并在无 GPU 阻塞条件下完成单测、归因与检查点记录。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 未改动任何冻结矩阵/采集/仿真脚手架，仅按检查与验证要求为两份新 Qwen fake 残差策略补充 `test_target_dense_residuals.py` 参数化回归并全部通过（`41 passed`）。 |
| D2 细节反复重试 | CLEAR | `tp_r3`（`exp-1120-130053-475214`）持续 `>31 min` 无调度后按计划停机核验并直接进入受控改道，未盲目重复排队；`expert_v3` `rep 0 +17.158%` 一次排查即确认主机 CPU 调度波动根因。 |
| D3 支线问题修补 | CLEAR | 所有分析均直接服务 `test_report_2026-11-20_target_qwen_formal_q6.md`（解释 `active_ms` vs `gpu_activity_ms`、`ov` 重叠及 `rep 0` 步长误差来源），未改造源码或仿真器。 |
| D4 可并行任务停滞 | CLEAR | `expert_replicas` 8/8 GPU、双 `0`-GPU 分析（`admission_expert_v3`/`formalq6_expert_v3`）、`tensor_parallel` `ranks 0,1,2,4,5,6,7`、双 fake 残差策略（`40/40`）与残差单测均已并发推完；`admission_tp_v3` 硬依赖 `repetition0_rank3_on`，`B.3`/`B.4` 按 `plan.md:165-170,356` 排在基准 overlap-off Q6 结算及源码解冻之后，无真实并行空闲。 |
| D5 超范围镀金 | CLEAR | 严格维持 `5%/10%` Q6 阈值与 `5/10x3` 无裁剪协议；`29` 个仓库侧绑定文件哈希零变动。 |
| D6 分析空转 | CLEAR | 对 `expert_v3` `rep 0` `+17.158%` 与 `tp` `sum_cmd_duration_median`（`741.45–772.10 ms` vs 原生 `off` `793.20–844.25 ms`）的排查仅作只读数据取证，直接服务正式 Q6 报告。 |
| D7 路线违背 | CLEAR | 全程使用个人 `i-fengyicheng` `RJobBackend`，仅通过 `rjob_stop.sh` 停机僵死 `tp_r3`；严格遵守 `mv` 需用户明确批准的全局规则，目前 `0` 活跃任务 GPU、`0` 后台进程。 |

**文档检查：** S1–S6 均未发现明显缺陷
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 等待 `boss YC` 批准方案 1（`mv` 归档 `target_qwen_tensor_parallel_timing_submission_20261120qwenformal3_rank3.json` 为 `..._rank3_stopped_exp1120130053.json`），立即完成 `tp_r3`（`12/12 PASS` + 释放） → 完成标志：`20261120qwenformal3` `16/16` Qwen ranks 全部 `Succeeded` 且 `freeze_released=True`。
2. 并发提交 `0`-GPU `20261120qwenadmission_tp_v3` 与 `20261120qwenformalq6_tp_v3` → 完成标志：`tp_v3` 全部样本归因合格、`0` 未解释活动、双案例正式 Q6 报告 [test_report_2026-11-20_target_qwen_formal_q6.md](test_report_2026-11-20_target_qwen_formal_q6.md) 完成评审。
3. 进入 `B.3`（`--overlap-grad-reduce`）与 `B.4`（`GPT-175B` / `Qwen-full` 1-H800 功能回归）→ Stage A → `P7`。

## 4. 最值得关注的 3 点

1. **唯一硬阻塞为 `tp_r3` 旧回执 `mv` 授权**：`target_qwen_tensor_parallel_timing_submission_20261120qwenformal3_rank3.json` 已安全停机保留证据；获得授权归档并补跑该单卡任务后即可直接启动 `admission_tp_v3` 与 `formalq6_tp_v3`。
2. **`expert_replicas` `rep 0` 步长 `+17.158%` 实证根因**：Qwen3 MoE（`mbs=1, seq=256`、`64` 专家）单步有约 `~92%` 时间由主机 Python 调度支配（纯 GPU 活跃仅 `~61 ms`、步长约 `~730 ms`）；`20261120qwennativedet_local` 原生 `off` 在三次重复间波动 `113.88 ms`（`665.73 / 779.61 / 731.54 ms`），而三次独立 `fake on` 仿真预测稳定在 `765.09–779.95 ms`（波动 `14.87 ms`，3-rep 中位聚合 `+5.820%`）。
3. **资源与冻结状态干净**：`account_gpus(requested=0)` 确认 `known_active_task_gpu=0`、`blockers=[]`，`1,682` 项 `formal3` 冻结哈希零修改，可随时在获批后无冲突续跑。
