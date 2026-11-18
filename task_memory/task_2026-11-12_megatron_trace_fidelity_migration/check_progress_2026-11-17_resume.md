## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Checked completed timing fit/release and retained actual attribution/communication admission failures before formal repetition. |
| 2026-11-19 | Checked observer/timing CPU milestones and two GPU reservations; corrected stale no-GPU snapshot. |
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
**检测窗口：** 2026-11-19 01:30至02:25 HKT｜**当前前沿：** P3/P4/P5b完整计算归因与正式匹配计时。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | ed7582e计时入口与CPU证明只服务下一项GPU匹配计时，未扩展为通用框架。 |
| D2 细节反复重试 | CLEAR | 5274c63先CPU复现缺失调用范围，8场景/23既有回归通过后仅提交一次修正采集。 |
| D3 支线问题修补 | CLEAR | observer范围缺口直接阻止完整计算验收，由P4/P5b负责。 |
| D4 可并行任务停滞 | CLEAR | 四卡native排队时单卡fit已验证并释放；同卡off/on独立对照已运行，通信CPU接入可在现有port推进。两项预约5/8卡。 |
| D5 超范围镀金 | CLEAR | 未增加模型族、版本、数据格式、资源或验收目标。 |
| D6 分析空转 | CLEAR | 新交付5274c63/ed7582e均有可复验CPU结果，两个实际GPU验证已提交；单卡fit已完成15步、canonical及release；370个未知活动和100CMD/0subop为实际缺口。48条正式命令停在完整归因和通信准入门槛。 |
| D7 路线违背 | CLEAR | 准备先于GPU、8H800总上限、B先A后均保持。 |

**文档检查：** S5：plan/progress/report仍称fit在运行且GPU未验证，已按完整canonical/release与新off/on实况更正。S1：准备矩阵未显式要求P5b实际通信元数据/CPU simulator准入，已补齐；S2/S3/S4/S6未发现新缺陷。
**归因：** 无执行偏离；恢复入口中过期状态已纠正。

## 3. 纠正建议

**分支：** B：状态文档存在缺陷，已先更新再继续。

**文档更新（先执行）：**
1. plan/progress当前入口：保留20rank状态与native-on测量；更新四卡native/单卡off/on控制、owner和5/8总预约（可直接执行，已执行）。
2. timing/call-scope报告及矩阵：记录CPU/GPU边界，补齐实际通信元数据与simulator准入前置条件（可直接执行，已执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 并行P4/P5b：单卡fit已消费15步/100CMD/60接收/106strict collectives且released；继续消费同卡无Nsight off/on30步/CPU canonical。保持四卡native owner，完成后CPU分析未知活动。各自核验终态/source release。
2. P5b/P3/P4/P6B：复用20rank状态和准备输入；先通过实际PP/DP通信记录及CPU simulator准入，再推进正式5%/10%、overlap和全规格fake。
3. B通过后推进A资源与全规格精度，最后P7完成skill/English archive/最终分支汇总。

## 4. 最值得关注的 3 点

1. 20个小规格逻辑rank的300严格状态步全部通过；后续不重复收集已验收的状态数据。
2. Native-on/off整步中位数372.185424/367.852308ms，扰动1.177950%；首个on重复变慢原因未验证，Nsight另有29.113896%扰动。
3. 历史native profile有22,080未知活动；新fake profile有370未知活动及明显event/activity差异。off/on对照运行中，P5b通信元数据/CPU simulator仍缺。总预约5/8卡，正式timing未通过。


2026-11-19 02:25 HKT 自检更新：P1/P2/P5a PASS，P3/P4/P5b/P6B/P6A/P7 TODO。Mainline=P5b actual DP/MP metadata→完整simulator admission→刷新48-command矩阵；并行P3/P4 native profile。Window=7a2e76e至本次off/on canonical/release及port7d52b78。D1–D7均CLEAR：PP fixture完成256消息后停止；两次阶段边界失败有运行前假设并由下一次结果收敛；off空文件CPU断言失败用原GPU产物解决；没有新增GPU重复或schema改动。S5旧Running/PP缺失段已由plan/progress当前段和本次报告更正；S1/S2/S3/S4/S6无新缺陷。BranchB纠正已执行；下一步实际DP/MP metadata，保持native1826源码冻结。正式compute/step及完整B阶段仍未通过。
