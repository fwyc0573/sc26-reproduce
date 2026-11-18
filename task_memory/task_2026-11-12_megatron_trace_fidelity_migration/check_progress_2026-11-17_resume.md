## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Confirmed that completed TP capture unlocks parallel CPU qualification and Dense rank replays. |
| 2026-11-18 | Checked the route after Expert input PASS and TP rank failure isolation. |
| 2026-11-18 | Complete TP CPU PASS advances to strict GPU; expert fixed0123 candidate advances to all-step CPU qualification. |
| 2026-11-17 | Expert subset qualification passes; complete native capture and complete CPU qualification replace incomplete coverage. |
| 2026-11-17 | Reconstructed worktree ownership and corrected worker launcher/Git detour. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6。P5b 的 Expert 旧顺序子检查失败，整体迁移仍为 TODO。

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线/worktree | PASS | 原始基线和隔离工作树已建立 |
| P2 决策 | PASS | 固定版本、B先A后、最多8H800、5%/10%阈值已确认 |
| P3 旧实现测量 | TODO | Dense诊断完成，正式coarse compute验收仍未通过 |
| P4 修正 | TODO | 已验证多项修正；正式完整矩阵未通过 |
| P5a 兼容性映射 | PASS | 固定目标兼容性已映射 |
| P5b 迁移 | TODO | Dense rank0严格状态通过；完整Qwen native240ranksteps通过；TP完整CPU输入通过，strict rank0 GPU运行中；Expert固定0123候选正在全15步CPU核对 |
| P6B B阶段 | TODO | 正式性能、overlap、全尺寸fake矩阵未完成 |
| P6A A阶段 | TODO | 等待B完成及另行确定资源范围 |
| P7 最终交付 | TODO | skill草稿已有验证经验，最终归档和分支汇总未完成 |

## 2. 偏离检测

**结论：** 当前窗口未偏移，正常推进。此前D1重复worker launcher/Git调试已停止。
**检测窗口：** 66b75a4及上一CPU资格里程碑至2026-11-18 00:28 HKT｜**当前前沿：** P5b TP严格状态和Expert完整输入资格；P3/P4正式计时。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | ring诊断只增加直接读取完整原始输入的模式，产生唯一固定候选后立即进入全步资格；未扩展无关harness |
| D2 细节反复重试 | CLEAR | 旧0132在新完整输入失败后，预先声明保持几何不变并测试6个固定cycle；两组均唯一匹配0123，随后声明全15步可证伪检查；见progress当日两节及ring_cycles_20261118c |
| D3 支线问题修补 | CLEAR | 当前查询、RCA及hash检查均解决P5b资格或reader释放要求 |
| D4 可并行任务停滞 | CLEAR | TP strict GPU与Expert CPU资格并行；公共源码由1680个GPU输入身份冻结，限制P3/P4公共runtime修改 |
| D5 超范围镀金 | CLEAR | 未改版本、容差、模型族、数据格式或增加额外交付 |
| D6 分析空转 | CLEAR | 完整TP PASS已推进实际GPU；Expert失败已推进新固定候选的全步检查 |
| D7 路线违背 | CLEAR | CPU准备先于GPU、B先A后和任务总8H800上限保持 |

**文档检查：** S1/S2/S3/S4/S6均未发现新增可证实缺陷。S5：旧入口仍称两个CPU reader运行，与当前终态冲突；plan/progress入口已同步为TP GPU与Expert全步CPU运行。历史快照保留日期，不能用作当前状态。
**归因：** 当前无执行偏离。S5属于状态记录过期，不改变范围或验收要求。

## 3. 纠正建议

**分支：** B：先更新过期状态，之后继续现有验收路线。

**文档更新（先执行）：**
1. plan.md当前入口与P5b：完整TP CPU PASS；Expert旧顺序失败、0123 step0唯一匹配；两个实际在运行的后继作业（可直接执行，已执行）。
2. progress.md当前状态和Next Actions：以当前owner、报告、冻结源和剩余门槛为准（可直接执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P5b TP：消费exp-1118-001440-780586结果；完成标志为15步严格work/state和MoE输入全部精确、canonical/终态/owner/hash独立核实；之后推进其余7个rank。
2. 并行：P5b Expert exp-1118-002525-198631；完成标志为固定0123在所有原始15步输入上逐字节通过，终态/owner/hash释放后才进入严格GPU。
3. P3/P4：严格状态之后恢复匹配计时，要求每case/rank coarse total/F/B/optimizer<=5%、step<=10%；active compute不能代替。
4. P6B完整矩阵通过后再确定P6A资源；最后P7合并工作树交付并归档。

## 4. 最值得关注的 3 点

1. 当前执行树是trace-fidelity-target-reductions，HEAD66b75a4；完整native和已通过CPU输入继续复用，无需重做捕获。
2. Expert新候选仅在两份step0原始buffer上通过；全15步结果和TP严格状态仍待实际输出，不能提前宣称迁移完成。
3. 正式compute/overlap/全尺寸fake、A阶段、最终分支汇总和交付仍未完成；当前只占用1H800，未扩大资源范围。

## 2026-11-18 第二次检查

P1、P2、P5a 已通过。P5b Expert 的 15 步原始输入核验通过，TP strict fake 只通过 rank 0 和 2。P3、P4 和 P5b 仍在进行，P6B、P6A 和 P7 仍待完成。

| 项目 | 结论 | 证据或纠正 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 三次有限的云端读取分别提取失败日志、首批输入和完整 MoE/状态证据，最后一份已足以定位下一步 |
| D2 反复重试 | CLEAR | 两个候选问题按 CPU 数据入口和 Gloo 缓存别名分别验证 |
| D3 支线工作 | CLEAR | Expert 和 TP 的当前工作分别解决 P5b 的输入或实际执行问题 |
| D4 并行工作 | CLEAR | Expert 原始输入核验与 TP 失败诊断并行，后续 8-GPU TP 捕获和 Expert 共用同一额度 |
| D5 超范围 | CLEAR | 修复范围限定在固定诊断配置，训练、计时与资源验收仍沿用原要求 |
| D6 分析空转 | CLEAR | Expert 已到 strict fake；Gloo 明确缺失的通信边界后停止重复日志读取 |
| D7 路线偏离 | CLEAR | CPU 验证先于 GPU，B 先于 A |
| S1/S2/S3/S4/S6 | CLEAR | 原始数据复用和两条验证依赖已写入 plan；原门槛仍可验证 |
| S5 文档过期 | HIT / corrected | 已用 Expert CPU PASS、TP 2/8 和核验结果替换顶部的运行中快照 |

先用现有报告验证 Expert，随后单独补采 TP 缺失的通信边界。若 CPU 数据比较失败，使用具体 rank、batch 和字段差异定位，不提交尚未准备好的 GPU 作业。

验收前沿更新（19:50 HKT）。CPU 数据入口 1,920 批逐项通过，Expert 8 个 rank 已开始 GPU 验证，TP 缓存别名修正的 40 个 CPU 边界通过。D1–D7 没有新增偏离。正在等待 Expert 的真机结果，TP 补采已具备 CPU 依据，依赖同一 8 卡额度以及原始 capture 源文件释放。

验收前沿更新（19:56 HKT）。Expert strict fake 8/8 通过，独立核验共 120 个 rank-step，全部 GPU 已释放。TP 只补采一个 case，已完成对应源码和 CPU/SDK 检查。D1–D7 无新增偏离。P5b 整体仍待 TP 真机验证，正式计时和全尺寸验证维持待办。

验收前沿更新（20:15 HKT）。TP 原生补采在 8 张 H800 上运行，P5b 仍为 TODO。P6B 两套完整规格通过 CPU 参数校验，实际全规格运行仍为 TODO。P1、P2、P5a 维持 PASS。D4 检查确认 TP 的 CPU 核验和 Dense rank 1–3 的 GPU 重放没有数据依赖。先等当前 8 张 GPU 释放，随后并行执行。Dense 使用既有的四 rank 原始输入，三个 launcher 的 SDK dry-run 各为 1 张 H800，CPU 核验沿用现有 TP 入口。D1–D3、D5–D7 无新增偏离。

验收前沿更新（20:25 HKT）。TP 原生补采成功，8 张 GPU 已释放，120 个 rank-step 的 107,640 次并行通信已记录。D4 的两个后继已按原定顺序启动。TP 在 CPU 核验原始输入，Dense 用 3 张 H800 核验剩余 rank。D1 的历史 Pod 详情读取失败发生于提交前，现用可查询的 RJob 顶层状态维持资源检查。其余偏离检查无新增问题。主线完成条件为先通过 TP 原始输入和 Dense 全 rank 状态，再完成 TP 全 rank 重放。P3、P4、P5b 仍为 TODO。
