## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Updated after all20 smaller target state ranks, native off/on controls and observer consolidation; historical checkpoints remain in Git/progress. |
| 2026-11-18 | Updated after Dense state and TP input verification. |
| 2026-11-17 | Reconstructed worktree ownership and stopped the launcher/Git detour. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线和工作树 | PASS | 固定身份与独立分支已有记录。 |
| P2 范围与验收 | PASS | 固定版本、B先A后、8H800与5%/10%未改变。 |
| P3 旧实现测量 | TODO | 原始诊断保留；完整正式矩阵尚未通过。 |
| P4 修正偏差 | TODO | 具体修正已验证；目标归因仍有未知活动。 |
| P5a 目标兼容性 | PASS | 固定目标映射已完成。 |
| P5b 迁移 | TODO | Dense4/Expert8/TP8共300状态步通过；observer GPU归因未通过。 |
| P6B 小模型和全规格fake | TODO | 正式计时、overlap、全规格GPU功能待完成。 |
| P6A 全规格精度 | TODO | B后确定资源。 |
| P7 交付 | TODO | skill草稿已有；最终汇总归档未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 2026-11-18 23:35至2026-11-19 01:02 HKT｜**当前前沿：** P3/P4/P5b完整计算归因与正式匹配计时。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | reader只核验当前验收所需的canonical原始结果与source release。 |
| D2 细节反复重试 | CLEAR | kernel-name候选被既有回归否证后撤回；engine缺失先CPU复现再8场景通过，未盲目重采GPU。 |
| D3 支线问题修补 | CLEAR | observer范围缺口直接阻止完整计算验收，由P4/P5b负责。 |
| D4 可并行任务停滞 | CLEAR | TP GPU与Dense CPU并行；随后native-on与隔离port修正并行，公共源等待真实hash依赖。 |
| D5 超范围镀金 | CLEAR | 未增加模型族、版本、数据格式、资源或验收目标。 |
| D6 分析空转 | CLEAR | TP120新状态步通过，native-on完成且canonical独立通过，两个observer修正已合入。 |
| D7 路线违背 | CLEAR | 准备先于GPU、8H800总上限、B先A后均保持。 |

**文档检查：** S5：原plan/progress/checkpoint仍称TP和native-on运行中，已按canonical与live终态更正。S1/S2/S3/S4/S6未发现新缺陷。
**归因：** 无执行偏离；恢复入口中过期状态已纠正。

## 3. 纠正建议

**分支：** B：状态文档存在缺陷，已先更新再继续。

**文档更新（先执行）：**
1. plan/progress当前入口：20逻辑rank/300状态步通过、native-on 1.177950%扰动、全部reader释放及70a582c合入（可直接执行，已执行）。
2. TP/native报告：记录完整job、命令、canonical值、首重复变慢和CPU/GPU验证边界（可直接执行，已执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. P4/P5b observer：实际zeroing/通信/loss调用范围CPU验证后重采；完成标志为所有measured CUDA工作归属有实际证据，不能只靠kernel名。
2. P3/P4/P6B：复用20rank状态结果和已准备输入，完成匹配fake/native总计算与F/B/optimizer<=5%、simulator整步<=10%、overlap和全规格fake。
3. B通过后推进A资源与全规格精度，最后P7完成skill/English archive/最终分支汇总。

## 4. 最值得关注的 3 点

1. 20个小规格逻辑rank的300严格状态步全部通过；后续不重复收集已验收的状态数据。
2. Native-on/off整步中位数372.185424/367.852308ms，扰动1.177950%；首个on重复变慢原因未验证，Nsight另有29.113896%扰动。
3. 原profile仍有22,080未知活动；engine仅CPU证明，实际调用范围/GPU归因尚未完成，没有正式timing PASS。
