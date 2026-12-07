## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Checked the resumed Phase M frontier against live platform state, Dense independent review and actual allocation-bound evidence; assigned the confirmed artifact defect and measurement prerequisite. |

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 10｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 history | SKIPPED | 已被06替代，不恢复已删除的短序列输入。 |
| 02 short CP2 structure | PASS | ticket明确done，仅结构证据。 |
| 03 short CP2 scoped history | PASS | 收窄的历史范围已关闭；正式长序列验收转交06/07/08。 |
| 04 CP4 | BLOCKED | 等待08。 |
| 05 historical index | SKIPPED | 由05a/05b/05c承接。 |
| 05a CP readiness | BLOCKED | formal source closure等待12/MG。 |
| 05b transport measurement | BLOCKED | 等待MG、05a、05c。 |
| 05c CP admission | BLOCKED | formal admission等待MG；未将旧CPU工作充作formal完成。 |
| 06 long CP1 | BLOCKED | 等待MG及本case readiness/budget。 |
| 07 long CP2 qualification | BLOCKED | 等待MG及本case readiness/budget。 |
| 08 long CP2 prediction | BLOCKED | 等待05b、06、07。 |
| 09 legacy DP/EP/PP/TP | TODO | allocation路由/D1软件已交付；Dense F1已修复；实际准备、当前Qwen qualification和128 bounds未完成。 |
| 10 legacy overlap | TODO | scheduling软件已验证；native/residual与formal矩阵未完成。 |
| 11 full-size offline smoke | TODO | 317b56a代码milestone通过；首个fresh capture排队，四个代表trace未全部验收。 |
| 12 MG/source freeze | BLOCKED | 等待09/10/11正式证据。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 317b56a软件milestone至本次续接｜**当前前沿：** 09 current Dense/Qwen输入、allocation实测前置；10 native/residual证据；11 fresh capture。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | Dense新入口替换已证实不适用的旧fit；F1修复是实际artifact一致性缺口。新measurement入口只补已有bounds的采集缺口。 |
| D2 细节反复重试 | CLEAR | 历史180个child不足后明确0/128，不重hash/加系数/重复搜索；转向实际qualification与测量。 |
| D3 支线问题修补 | CLEAR | 当前工作分别对应09/10/11；没有提前推进CP-only feature。 |
| D4 可并行任务停滞 | CLEAR | 09修复、10证据、实测入口并行；GPU提交受已记录unbound owner isolation约束。 |
| D5 超范围镀金 | CLEAR | 没有改变5%/10%、5/10/3、8H800、D1两轮或B4 scope。 |
| D6 分析空转 | CLEAR | bounds调查产生明确拒绝和具体下一步；后续停止扩展历史inventory并实现最小入口。 |
| D7 路线违背 | CLEAR | MG仍在Phase M后，CP formal未启动；CC safeguard仍为skipped/incomplete。 |

**文档检查：** S1–S6均未发现需要改变当前spec/tickets的缺陷。Dense review的F1已关闭并追加17-pass和4/4预算重封存证据；旧检查时点保留为历史观察。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** 无。bounds历史调查至此结束，不再搜索同一批已判定不足的原件。

**接下去的路线：**

1. 09：F1与mutation拒绝已由17-test验证，四份尚未执行的Dense计划/预算已重封存并通过4/4准入和22-test回归；立即commit/push，随后获取实际GPU准备证据。
2. 并行：10交付case-specific residual/native最短路线；09在CPU重新qualification原始Qwen输入并交付最小operational测量入口；不能编造bounds。
3. 11：保持launcher69769，按同一个job观察排队至实际GPU/业务/终态；原admission允许后执行其余代表capture与Dense准备，累计不超过8H800。
4. 09/10/11全部criteria有证据后执行12/MG，再推进Phase C。

## 4. 最值得关注的 3 点

1. 截至2026-12-07 13:25:01 HKT，exp-1207-131135-374901为Starting/Unschedulable且无node，不构成worker执行或smoke PASS。
2. Dense独立review确证的P2已关闭：17 focused checks、4/4重封存预算和22项回归通过，仍无GPU/fidelity结论。
3. 128正式bounds仍为0/128；历史45个rep跨度不是当前cold allocation上界，正式矩阵不能因此放行。
