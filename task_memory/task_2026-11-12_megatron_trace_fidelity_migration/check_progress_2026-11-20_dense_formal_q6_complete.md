# Progress Check: Dense Formal Q6 Qualification and Verification Complete

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Self-check after `20261120formalq6_v2` PASS (`48/48` compute cells `<= 5%`, `3/3` `event_on` steps `<= 10%`, `360/360` attribution samples qualified), `test_report_2026-11-19_target_dense_formal_q6.md` publication, Qwen Wave 1 (`exp-1120-010436-136139`) completion, and Wave 2 (`exp-1120-014202-578917`) + `20261120qwennativeq6_expert` (`exp-1120-014152-645518`) submission. |

## 1. 规划完成情况

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 0｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 基线源码身份与工作树证据完整保留。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B 阶段矩阵、8-H800 上限与宿主 A1 RJob 路由已全部明确记录于 `requirements.md`。 |
| P3: Measure and diagnose old implementation | PASS | Dense `ac`/`dw`/`dx`/`20261120nativeq6` 全部 PASS 且 120/120 样本零未解释；`dp_allreduce` coalesced 归因修复已实证消除全部 backward/total 假性偏差。 |
| P4: Correct demonstrated capture errors | PASS | Dense `formal2` `48/48 PASS` 且释放全部 1,678 个源码绑定；`20261120formalq6_v2` 完成 48/48 compute cells PASS（最高 `1.499494%`）、3/3 `event_on` steps PASS（`4.80%–9.36%`）与 240/240 fake 样本零未解释，完整双口径报告 `test_report_2026-11-19_target_dense_formal_q6.md` 已落盘（Stage B `--overlap-grad-reduce` 为 P6B 后续增量校验）。 |
| P5a: Map target compatibility | PASS | 目标版本固定为 `core_v0.20.0` (`685fb8b`)，兼容性映射已完成。 |
| P5b: Migrate integration | TODO | `trace-fidelity-qwen-formal` (`b3bbdb6`) 已合并入 MAIN (`eb2470e`)；Qwen Wave 1 (`expert_replicas` 8-H800 native timing `exp-1120-010436-136139`) 已完成释放 (`6/6 PASS`)，Wave 2 (`tensor_parallel` 8-H800 native `exp-1120-014202-578917`) 与 `20261120qwennativeq6_expert` (`exp-1120-014152-645518`) 正在运行，尚待 Wave 3–4 与 Qwen 残余策略确认。 |
| P6B: Validate the B-stage milestone | TODO | Dense GPT Stage B 正式验收已完成；Qwen3 MoE Wave 1 完成、Wave 2 进行中，后续尚待 Wave 3–4、Qwen Q6 正式验收、`--overlap-grad-reduce` 及 GPT-175B/Qwen-full 功能回归。 |
| P6A: Validate full-model accuracy | TODO | 按 Q4 依赖排在 Stage B 完成后执行，资源方案另行确认。 |
| P7: Deliver skills and completion archive | TODO | 依赖 Stage B/A 验证完成与大产物清理后再收口经验技能与英文归档。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `2026-11-20 00:50 HKT` 检查点至今｜**当前前沿：** 固化并提交 Dense Q6 正式验收报告，同时并发推进 Qwen `expert_replicas` native 归因与 Wave 2 (`tensor_parallel` native 8-H800) 并筹备 Wave 3–4。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅修复 `submit_target_dense_q6_analysis.py` 相对路径解析缺口并补齐对应单测，未扩展无关工具。 |
| D2 细节反复重试 | CLEAR | `20261120formalq6` 失败立即 RCA 定位 `FileNotFoundError`，单次修复后 `20261120formalq6_v2` 一次性 PASS。 |
| D3 支线问题修补 | CLEAR | 所有提交、报告与并发作业均直接服务 Dense Q6 结项与 Qwen formal Wave 1–4 推进；诊断性 `active_on_nvtx NOT_RUN` 仅如实记录为限制而未擅自改写已冻结捕获器。 |
| D4 可并行任务停滞 | CLEAR | Wave 1 完成并校验后已第一时间并发拉起 0-GPU `20261120qwennativeq6_expert` 与 8-H800 Wave 2，同时利用等待窗口编写并提交 Dense Q6 报告。 |
| D5 超范围镀金 | CLEAR | 未放宽阈值、未删减样本、未改写模拟器或捕获协议；两口径 backward 严格保留原接受映射并单独拆出集体核函数核对。 |
| D6 分析空转 | CLEAR | `20261120formalq6_v2` 全量 48+16+30 行数值已固化为正式报告 `test_report_2026-11-19_target_dense_formal_q6.md`。 |
| D7 路线违背 | CLEAR | 全程使用个人 `i-fengyicheng` `RJobBackend`，先干跑确认零阻塞、零越限再提交，严格隔离并发提交文件与在运行冻结源码。 |

**文档检查：** S1–S6 均未发现明显缺陷（报告已明确区分直接观测与推断，完整列出 48 项计算核对、30 步样本、360 样本归因及残余单独计量，同步刷新 `progress.md`）。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 更新并提交 Dense Q6 交付物与 Wave 1 证据（`T/target_dense_q6_{plan,submission}_20261120formalq6_v2.json`、`T/test_report_2026-11-19_target_dense_formal_q6.md`、`T/check_progress_2026-11-20_dense_formal_q6_complete.md`、`T/progress.md`、`T/target_qwen_expert_replicas_native_timing_*_20261120qwennative.json`，保持大型 `*_q6_analysis_*.json` 不入库）。
2. 跟踪 Wave 2 (`exp-1120-014202-578917`, 25 分钟未绑定节点则按预案止损重规划) 与 `20261120qwennativeq6_expert` (`exp-1120-014152-645518`) 完成；Wave 2 通过后并行提交 0-GPU `20261120qwennativeq6_tp` 与 Wave 3 (`expert_replicas` 8×1 H800 串行异节点提交 + early admission)。
3. 完成 Wave 3 与 Wave 4 (`tensor_parallel` 8×1 H800 + early admission) 并产出 `20261120qwenrawq6_{expert,tp}` 后交回规划模型评审 Qwen 残余策略及后续 `--overlap-grad-reduce`/full-size GPU 验证。

## 4. 最值得关注的 3 点

1. **Dense GPT Stage B 全项验收闭环**：`48/48` compute cells 误差全在 `<= 1.50%`（限值 `5%`），`3/3` formal `event_on` 步模拟 `4.80%–9.36%`（限值 `10%`），`360/360` 样本零未解释活动；剩余唯一诊断限制是 `active_on_nvtx` 因 `core020_capture.py` `observed()` 未写文本记录被安全拒绝，不影响正式结论。
2. **Wave 2 (`8 H800`) 节点绑定状态**：`exp-1120-014202-578917` 当前处于 `Starting` 排队状态（`node=None`），已设置 25 分钟绑定看门狗；提交 Wave 3/4 前必须确保全 8 张卡完全释放且每个 rank 按 `nodeName` 逐个序列化排除已有节点。
3. **文件权限与入库粒度**：部分 `root` 容器或前序过程生成的 JSON 已确认为 `0644` 可读，提交前仅暂存当前步骤明确清单内的收据与文档，严禁将 ~17 MB `target_dense_q6_analysis_*.json` 提交进 Git。
