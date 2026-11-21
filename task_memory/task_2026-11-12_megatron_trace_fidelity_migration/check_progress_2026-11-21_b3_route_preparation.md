# B.3 Route Preparation Checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | Corrected the stale-worktree finding and route recommendation after reconciling the active continuation checkout. |
| 2026-11-21 | Checked B.3 overlap-on route readiness, reconciled B.4 GPT pilot failure, and applied D1/D4 self-check for the read-only continuation. |

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 2｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | 固定 target、工作分支和基线证据已记录。 |
| P2: Resolve task decisions | PASS | Q1–Q6、B-stage 八张 H800 上限和 Qwen A1 决策已记录。 |
| P3: Measure and diagnose old implementation | TODO | 既有 Qwen Q6 严格结果仍失败，完整接受矩阵未完成。 |
| P4: Correct demonstrated capture errors | TODO | CPU bucket completion attribution 已通过；B.3 GPU overlap 与 simulator accuracy 未验收。 |
| P5a: Map target compatibility | PASS | 固定 target 的 runtime、配置和 bucket capture 映射已有证据。 |
| P5b: Migrate integration | TODO | B.3 GPU overlap 与 B.4 全模型 fake 功能仍未通过。 |
| P6B: Validate the B-stage milestone | TODO | Qwen Q6 仍为 `q6_passed=false`，B.3/B.4 GPU 验收未完成。 |
| P6A: Validate full-model accuracy | TODO | 依赖 B 阶段完成和后续资源核定。 |
| P7: Deliver skills and completion archive | TODO | 依赖 B/A 证据与最终分支整合。 |
| B.3 read-only route preparation | PASS | 已确定 DP2 workload、capture mode、证据字段、资源顺序和具体 runner 缺口。 |
| B.3 executable source-bound pair | BLOCKED | 当前 native/fake matrices 都没有 overlap flag；配置与 audit 入口仍固定 overlap-off。 |
| B.4 GPT-175B rank-0 pilot | FAILED | `exp-1121-035916-441410` terminal `Failed`，owner/container exit `1`；业务结果未通过。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `check_progress_2026-11-21_b3_b4_queue_readiness.md` 至 2026-11-21｜**当前前沿：** B.3 overlap-on profile/plan preparation; B.4 GPT pilot root-cause diagnosis

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只做了计划文件、capture seam 和现有审计约束的静态检查；本地内存验证直接回答 B.3 配对是否存在。 |
| D2 细节反复重试 | CLEAR | 没有重复改参、重跑或在同一失败点尝试替代方案。 |
| D3 支线问题修补 | CLEAR | 所有检查都服务于 B.3 配对准备或 B.4 已失败 pilot 的状态核对。 |
| D4 可并行任务停滞 | CLEAR | 本轮用户范围明确为只读 B.3 准备；B.4 pilot 已终止，深层 RCA 留待之后，按要求没有并行开展其他工作。 |
| D5 超范围镀金 | CLEAR | 未扩展拓扑、接口、数据格式、阈值或资源上限。 |
| D6 分析空转 | CLEAR | 检查得出可操作结论：选 `expert_replicas`、要求 overlap-on 专用配置/计划、现有生成器不能直接产出配对。 |
| D7 路线违背 | CLEAR | 未查询平台、未 dry-run、未提交 GPU 作业，遵守本轮只读范围和八卡上限。 |

**文档检查：**

- S1 CLEAR：未发现错误依赖边。
- S2 CLEAR：B.3 runner 准备与 B.4 pilot RCA 都归属现有 P5b/P3 工作。
- S3 CLEAR：固定的 B 阶段目标仍可按记录的资源上限验证。
- S4 CLEAR：现有完成条件可区分通过与未通过。
- S5 HIT：`requirements.md` 的原工作目录与本次实际续作 checkout 冲突；已保留原始决定，并追加当前 checkout、分支和 HEAD。
- S6 CLEAR：本任务没有 ticket 切分问题。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续

**文档更新（先执行）：**

1. `requirements.md` 的 “Explicit Decisions and Current Authority”：保留原工作目录决定，并记录活跃续作 checkout `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`、分支 `trace-fidelity-target-reductions`、HEAD `9eacf22e037f506b983fbef24e80f2757151f74d`。（可直接执行，已完成）
2. `test_report_2026-11-21_b3_b4_pending_queue_readiness.md`：将早期队列检查标题标为历史快照。（可直接执行，已完成）

**需停止的偏离行为：** 无

**接下去的路线：**
1. 并行推进 B.3 overlap-on CPU profile/plan preparation 与 B.4 GPT pilot RCA。B.3 完成标志：`expert_replicas` DP2 overlap-on configuration admission 通过，native/fake plans 参数与来源匹配，native timing domain 为 actual、fake domain 为 metadata-only。
2. B.3 GPU 验收：刷新 live admission 后先运行 8-H800 native，终态且释放 source freeze 后再运行 1-H800 fake rank matrix；完成标志是 bucket/finalization 和 slowdown attribution 通过，并按已接受的 compute `<=5%`、step `<=10%` 逐 rank 对比。
3. B.4 GPT pilot RCA：从保留的业务结果和 worker log 定位 `Pinned pretrain entry returned nonzero`；完成标志是有证据的根因及后续处置结论。不得将该 pilot 记为功能通过。

**暂缓事项：** 无已确认的支线问题。

## 4. 最值得关注的 3 点

1. B.4 GPT rank-0 pilot 已失败并释放 source freeze；业务记录有 forward `8`、backward `1`、optimizer `0`、bucket events `0`，更深原因尚未从 worker log 核实。
2. B.3 只能选 `expert_replicas` 验证 DDP overlap：其 DP 为 2；TP case 的 DP 为 1。现存两侧 plan 均 overlap-off，故 GPU 配对尚未可执行。
3. 本轮没有刷新实时 GPU accounting，也没有 dry-run 或提交；当前可用容量和节点排除状态未知，任何后续 GPU 工作都要先走新一轮 admission。
