| Date | Change |
| --- | --- |
| 2026-12-07 | Reopened after the first actual fresh B.4 capture and policy-selector refusal; unchanged whole-ticket states and D7 remediation. |
| 2026-12-07 | Updated after543combined passes; recorded active CPU inventory drift and corrective execution route. |
| 2026-12-07 | Checkpoint after actual Ticket10 historical CPU extraction; preserved whole-ticket gates, closed two independently reproduced measurement-admission defects, and prioritized actual artifacts over further inventory. |

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 10｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 history | SKIPPED | 已由06替代，不恢复短序列正式控制。 |
| 02 short CP2 structure | PASS | 已记录done，仅结构证据。 |
| 03 short CP2 scoped history | PASS | 历史范围关闭，长序列验收归06/07/08。 |
| 04 CP4 | BLOCKED | 等待08。 |
| 05 historical index | SKIPPED | 已由05a/05b/05c承接。 |
| 05a CP readiness | BLOCKED | 正式source closure等待12/MG。 |
| 05b transport measurement | BLOCKED | 等待MG及本阶段readiness/admission。 |
| 05c CP admission | BLOCKED | 正式准入等待MG，旧CPU工作不是正式完成。 |
| 06 long CP1 | BLOCKED | 等待MG、本case readiness和budget。 |
| 07 long CP2 qualification | BLOCKED | 等待MG、本case readiness和budget。 |
| 08 long CP2 prediction | BLOCKED | 等待05b/06/07。 |
| 09 legacy DP/EP/PP/TP | TODO | sharedCODEcandidate及adapter已独立验证并发布；Qwen完整CPU报告和128bounds仍缺。 |
| 10 legacy overlap | TODO | 历史180rank-step提取及2,100measuredactivity来源检查完成；missingos的必需producer、四policy、fresh输入和正式矩阵仍未齐。 |
| 11 full-size offline smoke | TODO | 代码milestone已验证；三项fresh实际消费完成，第四项Qwenlast已提交；独立审核确认GPT两项，整票仍未齐。 |
| 12 MG/source freeze | BLOCKED | 等待09/10/11完整验收。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D7，运行中CPU任务的一项source pin被后续预算登记改变。
**检测窗口：** 前一CPU checkpoint至三项freshB.4实际完成、第四项提交与Dense实际SDK拒绝｜**当前前沿：** 09当前输入和operational实测；10真实residual证据；11fresh capture。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 最小adapter只补bounds实际采集入口；两项review修复对应真实producer/schema和不可变target身份。 |
| D2 细节反复重试 | CLEAR | F1/F2各有变异复现与回归，独立11项通过；未反复搜索旧bounds或重试CC。 |
| D3 支线问题修补 | CLEAR | 每项推进09/10/11；清理属用户明确要求。 |
| D4 可并行任务停滞 | CLEAR | 09两个CPUqualification、10来源验证、11freshGPU推进；原owner绑定后才按原admission接续，无重复owner。 |
| D5 超范围镀金 | CLEAR | 协议5/10/3、5%/10%、8H800、D1两轮和B.4 scope均未变。 |
| D6 分析空转 | CLEAR | formal5三profile从既有云端原件直接CPU导出，取得180rank-steps和真实unknown记录；不再扩历史inventory。 |
| D7 路线违背 | HIT | 13:30提交的两个CPU计划冻结了登记表；13:37的d723a83改变该pin。其余1723/1722匹配；不能声称wrapper source PASS。 |

**文档检查：** S1–S6未发现本窗口需调整的spec/ticket缺陷。历史报告的权限/状态按其检查时点理解，当前授权与状态由requirements的2026-12-07共识和最新progress给出。
**归因：** D7 执行偏离：并行写入前未排除活跃CPU计划已pin住的登记表；不是新的验收或依赖变更。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** D7：停止改写活跃pin文件，停止把内容qualification与外围wrapper结果合并成一个PASS；保留原pins和终态，核对实际依赖后给出明确的证据适用范围。

**接下去的路线：**

1. 09：已发布543项adapter及sharedCODEcandidate；核对Qwen最终内容报告和wrapper终态，保留driftFAIL；条件满足后封存expert rank0strict/rep0实测计划与预算。Dense首次实际SDK检查在job创建前拒绝错误mount字段，先完成最小修复与计划重绑，再推进四rank准备。实测不自动登记为128bounds。
2. 并行10：policy-only唯一匹配/身份负向已拒绝，停止该候选路径；只检查能否复用现有ordered explain_native。activeCPUfreeze结束后修复missingos、最小CLI验证并重绑计划，准备Qwen自己的native输入。
3. 11：前三个代表正常完成并release；独立审核已确认GPT两项，继续Qwen。保留Qwenlast/session99795，实际业务/终态/来源完整并经独立验收后关闭11；累计GPU<=8。
4. 09/10/11证据完备后执行12/MG，再推进CP正式任务。

## 4. 最值得关注的 3 点

1. Ticket11 fresh3/4实际消费通过；独立审核确认GPT两项。Infinity/NaN假梯度、omitteddomains及formal_timing_fidelity=false均保留，不能声称数值正确。
2. Ticket10现有JSONselector无法证明11scalar的逐一ownership；不合并owner强行通过。真实missingos仍待activeCPUfreeze释放后做一行修复；二者均非不可解故障。
3. 09bounds仍0/128。两CPUjob仍Running；必须先验收完整内容，再处理已记录的单一登记表drift，不能把wrapperFAIL改成PASS。四Dense计划的真实SDKmount检查首次失败，无job/花费；已定位字段错误，准备最小候选，不改活跃pin。
