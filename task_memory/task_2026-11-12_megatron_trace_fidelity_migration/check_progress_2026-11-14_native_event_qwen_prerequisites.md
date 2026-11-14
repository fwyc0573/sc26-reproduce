## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 baseline/worktree | PASS | 已固定原实现与工作区。 |
| P2 task decisions | PASS | Q1–Q6已记录。 |
| P3 old measurement/RCA | TODO | Native event观察完整；activity和Qwen formal待完成。 |
| P4 corrections | TODO | Dense360subops守恒；compute/default残差未达标。 |
| P5a compatibility | PASS | 固定target映射已完成。 |
| P5b migration | TODO | 等P3/P4完成。 |
| P6B milestone | TODO | 小模型accuracy/overlap及fullfake未完成。 |
| P6A full model | TODO | B后资源单独确定。 |
| P7 skills/archive | TODO | 经验草稿未构成最终交付。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** commit840336d至今｜**当前前沿：** P3/P4 native event activity和Qwen input windows

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 新wrapper只准备实际两case×三rep，不扩大用途。 |
| D2 细节反复重试 | CLEAR | 已完成reference复用；未重复GPU验证。 |
| D3 支线问题修补 | CLEAR | 清理是用户明确要求；其他工作归属P3/P4。 |
| D4 可并行任务停滞 | CLEAR | Dense4GPU结束后Qwen8GPU可启动；event分析0GPU独立。 |
| D5 超范围镀金 | CLEAR | 未改coarseops/阈值/数据格式。 |
| D6 分析空转 | CLEAR | 六eventcommands和CPUprerequisite从pending变为verified。 |
| D7 路线违背 | CLEAR | B先A后，B总量≤8H800，input observation不冒称formal。 |

**文档检查：** S5 plan currentfrontier仍写native Starting，并仅写早期Qwenoff失败；实际两个新结果及Qwen成功successor已完整。S1–S4、S6未发现新缺陷。32heads疑点被实际plan否定：32是experts；补充16heads属于事实完整性。
**归因：** 无执行偏离。

## 3. 纠正建议

**分支：** B：spec/tickets存在缺陷，先更新文档再继续

**文档更新（先执行）：**
1. plan currentfrontier与reference状态：更新两个实际成功结果、706hashrelease和成功Qwenreferences（可直接执行）。
2. Qwen矩阵：明确16attentionheads/32experts，保持原workload（可直接执行）。

**需停止的偏离行为：** 无

**接下去的路线：**
1. P3/P4 Qwen native inputwindows：freshhash/resourcegate后运行两case×3×5/10，全部8ranks/input/state证据和终态完整。
2. 并行：Denseevent Nsight CPU export/同captureanalysis，核验240scalarobservations、120ranksteps及queuedcompute假设。
3. P3/P4 residual/default/overlap→fixedtargetmigration→Bfullfake；已通过的state/capture不重复跑。

**暂缓事项：** 原malformedCPU精确stop待其单独授权，保留443freeze→issues.md。不阻塞独立native/event路线。

## 4. 最值得关注的 3 点

1. Scalar event新结果支持globalwall纳入queuedcompute，但同captureactivity还需验证。
2. 已有Qwen off/NVTX reference均完整，应先匹配再复用。
3. Dense forward5.748975%和default15.589188%仍失败，不能宣布B通过。
