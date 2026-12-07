## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Verified isolated Dense input code/CPU/SDK milestone; original TP and overlap CPU owners continue. |
| 2026-12-07 | Checkpoint after actual Qwen overlap native acquisition/release; native-dependent CPU qualification and isolated Dense recovery continue in parallel. |
| 2026-12-07 | Rechecked after published0cf614b fixes and Ticket11 closure; kept current owners, original wrapper failure and fresh-input recovery explicit. Earlier checkpoint remains in Git history. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 history | SKIPPED | 由06替代，不恢复短序列正式控制。 |
| 02 short CP2 structure | PASS | ticket已done，仅结构证据。 |
| 03 short CP2 scoped history | PASS | 历史范围关闭，正式长序列验收归06/07/08。 |
| 04 CP4 | BLOCKED | 等待08。 |
| 05 historical index | SKIPPED | 由05a/05b/05c承接。 |
| 05a CP readiness | BLOCKED | 正式source closure等待12/MG。 |
| 05b transport measurement | BLOCKED | 等待MG和本阶段readiness/admission。 |
| 05c CP admission | BLOCKED | 正式准入等待MG。 |
| 06 long CP1 | BLOCKED | 等待MG及本case readiness/budget。 |
| 07 long CP2 qualification | BLOCKED | 等待MG及本case readiness/budget。 |
| 08 long CP2 prediction | BLOCKED | 等待05b/06/07。 |
| 09 legacy DP/EP/PP/TP | TODO | Dense fresh code/4-rankCPU/SDK已验证，实际native待运行；expert内容通过但wrapper失败；TP仍Running，bounds0/128。 |
| 10 legacy overlap | TODO | CMD guard和SDK mount修复已发布；新Qwen native120rank-steps及实际release完成；CPU qualification启动，正式矩阵未完成。 |
| 11 full-size offline smoke | PASS | 独立接受四个fresh代表的实际world2sim消费；formal_timing_fidelity=false。 |
| 12 MG/source freeze | BLOCKED | 等待09/10；11已done。 |

## 2. 偏离检测

**结论：** 未偏移，按修正路线推进；过去CPU broad-source drift的失败保留。
**检测窗口：** Ticket11 closure checkpoint至隔离Dense fresh code/CPU/SDK验证完成｜**当前前沿：** 09fresh输入和实测；10native acquisition及正式overlap。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | flags和mount修复直接解决已发生的09失败和10提交阻塞；通过后停止扩展测试，回到真实producer。 |
| D2 细节反复重试 | CLEAR | 没有重试旧Dense输入、CC或AGY超时；相同历史policy失败保留，既有launcher不重复提交。 |
| D3 支线问题修补 | CLEAR | 修复及Dense fresh-input草稿归09/10；清理是用户明确请求。 |
| D4 可并行任务停滞 | CLEAR | TP和overlap CPUqualification保留原工作区；Dense在新隔离worktree执行候选集成，真实source写冲突已隔离。 |
| D5 超范围镀金 | CLEAR | 未改变5/10/3、5%/10%、8H800、D1两轮或B.4范围。 |
| D6 分析空转 | CLEAR | 独立审查形成三项已发布修复和exact native计划；不再扩展历史bounds调查。 |
| D7 路线违背 | CLEAR | 原CPU宽清单drift及wrapperFAIL保留；真实qualifier闭包15/15未变。native1848pins和新CPU1858pins保持原身份；新Denseworktree不改原源码。Phase C正式执行继续等待MG。 |

**文档检查：** S1–S6无新缺陷。tickets09/10已在0cf614b更新实际阻塞；旧测量、wrapperFAIL和CCskipped不被提升。
**归因：** 当前窗口无新HIT；之前D7已在原checkpoint和0cf614b证据中记录并按独立call-path恢复结论处理。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改变验收条件。

**需停止的偏离行为：** 无。保持不改写原失败、不重做已通过测试、不重复提交同一owner。

**接下去的路线：**

1. 10：native acquisition/release已完成；保持新CPU launcher73767及原1858pins，取得完整真实qualification、原owner终态和source release，之后推进strict/正式矩阵。
2. 并行09：核实TP最终内容/原wrapper终态；在隔离trace-fidelity-dense-inputs worktree的最小fresh-native与consumer绑定已通过独立review和CPU/SDK检查；通过原executor实际采集并保留原工作区供CPU owners读取。完成标志是实际flags、完整资格和同一输入绑定，CPU prepare-only不代替它们。
3. 09/10：完成所有rank的strict replay和完整5/10/3误差矩阵；bounds缺失保持关闭。09/10完成后独立12/MG，再推进Phase C。

## 4. 最值得关注的 3 点

1. Ticket11已done，仅功能/offline smoke；没有full-size分布式精度结论。
2. Dense的原GPU失败不是无法解决的错误；必须真正重新采集flags并qualification，不能修改旧报告补字段。
3. expert内容通过与wrapper失败同时成立；TP和overlap CPU资格仍未齐；overlap native acquisition已完成，正式bounds仍0/128，MG尚未达到。
