## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Updated after Dense actual failure and stable CPU fixes; corrected stale route, preserved source drift, and prepared exact overlap native acquisition. |
| 2026-12-07 | Checked four-of-four Ticket11 closure and the remaining09/10 frontier. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 history | SKIPPED | 被06替代，保留原证据。 |
| 02 short CP2 structure | PASS | ticket明确done，仅结构证据。 |
| 03 short CP2 scoped history | PASS | 历史范围已关闭，正式长序列转交06/07/08。 |
| 04 CP4 | BLOCKED | 等待08。 |
| 05 historical index | SKIPPED | 由05a/05b/05c承接。 |
| 05a CP readiness | BLOCKED | formal closure等待12/MG。 |
| 05b transport measurement | BLOCKED | 等待MG、05a、05c。 |
| 05c CP admission | BLOCKED | formal admission等待MG。 |
| 06 long CP1 | BLOCKED | 等待MG及本case readiness/budget。 |
| 07 long CP2 qualification | BLOCKED | 等待MG及本case readiness/budget。 |
| 08 long CP2 prediction | BLOCKED | 等待05b、06、07。 |
| 09 legacy DP/EP/PP/TP | TODO | Dense实际准备FAIL；CPU flags gate24/24通过，fresh inputs和正式矩阵未完成。 |
| 10 legacy overlap | TODO | residual guard已验证；新Qwen native plan/预算已准备，正式原件和数值验收未完成。 |
| 11 full-size offline smoke | PASS | 四个fresh capture及实际simulator消费独立验收4/4，ticket done。 |
| 12 MG/source freeze | BLOCKED | 仍等待09/10。 |

## 2. 偏离检测

**结论：** 已偏离：命中D7。
**检测窗口：** 上一轮Ticket11 closure检查至Dense RCA和稳定CPU验证｜**当前前沿：** 09 fresh operands/完整资格；10 overlap native证据。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | flags gate、SDK真实迭代和CMD guard均清除09/10实际阻塞；所需测试通过后停止扩展。独立review的额外防写探针已要求停止扩展，优先交付。 |
| D2 细节反复重试 | CLEAR | 未重提失败Dense输入；原残差候选FAIL保留，CMD-only假设经实际120行验证后才采用。 |
| D3 支线问题修补 | CLEAR | 当前工作归09/10；scratch清理为用户明确要求。 |
| D4 可并行任务停滞 | CLEAR | CPU资格、Dense参数准备、overlap native准备及必要review并行；共享源码冻结是实际资源冲突。 |
| D5 超范围镀金 | CLEAR | 无新feature、容错旁路、成本因子或阈值调整。 |
| D6 分析空转 | CLEAR | 本窗口交付三项最小修复及真实测试结果；不再扩大历史bounds检索或重复外部review。 |
| D7 路线违背 | HIT | 原CPU清单冻结后修改registry导致wrapper不能通过；Dense CPU admission又漏掉当前consumer必需flags，实际浪费一次GPU准备。见progress14:02记录及Dense RCA。 |

**文档检查：** S5：Ticket09末尾仍称missing-os未修复，旧checkpoint仍要求继续提交其余Dense ranks，与aedc45f和5e32ba8实际结果矛盾；本次已更正状态与路线。S1–S4/S6未发现新的明显缺陷。
**归因：** D7执行偏离。S5是实际结果之后未及时同步的状态缺陷；未改变已同意的scope或验收条件。

## 3. 纠正建议

**分支：** B：存在过时状态，先同步文档再继续。

**文档更新（先执行）：**

1. Ticket09末尾：将过时missing-os阻塞改为已修复，并记录实际Dense flags失败及fresh-input恢复条件（可直接执行；已执行）。
2. 当前checkpoint：删除继续提交旧Dense ranks的路线；改为先fresh capture/qualification/consumer绑定（可直接执行；已执行）。
3. progress与测试报告：分别记录原wrapper FAIL、实际child内容结果与终态，保持原maps/receipt和fresh-release=false（可直接执行；内容审查进行中）。

**需停止的偏离行为：**

- D7：停止修改执行中的实际source closure；不改写原manifest，不把wrapper失败解释为PASS。后续native提交先核对真实child字段、SDK最终配置、完整输入及exact预算。
- D7：停止重复提交旧Dense输入；先真实采集flags、完成qualification，再绑定planner与child同一套新原件。

**接下去的路线：**

1. 发布三项已验证修复、review、实际限制及新exact预算；完成标志为remote development ref与本地commit一致。
2. 10：新Qwen overlap native plan通过真实SDK配置、current1资格、exact预算、cloud slot/storage和live admission后提交8H800；完成标志为全8rank/15step、原始bucket layout及完整terminal/source release。
3. 并行09：完成Dense四rank CPU参数准备；在共享source可编辑时实现最小fresh publication与consumer绑定，真实native采集后CPU资格通过才重提strict准备。接收expert/TP CPU完整内容，保留wrapper与实际closure的各自结论。
4. 09/10正式矩阵及5%/10%验收完成后执行12/MG，再Phase C；累计8H800上限和5/10/3协议不变。

## 4. 最值得关注的 3 点

1. Ticket11已关闭，仅功能smoke；09/10和MG仍未完成，正式bounds仍0/128。
2. Dense第一次实际GPU准备失败可修复，但必须新录制真实flags；24/24 CPU通过只证明提前拒绝旧输入。
3. expert CPU内容37/37审查通过，但原wrapper已exit1；TP仍运行。实际qualifier15路径未变，6项广泛清单drift保留，不能宣称fresh release。
