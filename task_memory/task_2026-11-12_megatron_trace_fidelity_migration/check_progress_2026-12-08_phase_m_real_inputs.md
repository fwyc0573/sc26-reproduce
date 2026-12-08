| Date | Change |
| --- | --- |
| 2026-12-08 | Checked reviewed integration, current CPU probes and the distinct remaining release decisions. |
| 2026-12-08 | 对照正式消费入口、原 CPU readiness 和真实旧计划，保留两个独立拒绝。 |
| 2026-12-08 | Checked actual-input failures and completed historical strict recovery against the Phase M frontier. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 10｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 | SKIPPED | 已由06正式长序列范围替代。 |
| 02 CP2 structure | PASS | 短序列结构验收已完成。 |
| 03 short CP2 history | PASS | 12月7日按已收窄历史范围关闭，长序列转06–08。 |
| 04 CP4 | BLOCKED | 等08及自身前提。 |
| 05 historical index | SKIPPED | 已拆分05a/05b/05c。 |
| 05a readiness | BLOCKED | 正式closure等MG，CPU草稿可并行。 |
| 05b transport | BLOCKED | 等12、05a、05c。 |
| 05c admission | BLOCKED | 正式admission等MG。 |
| 06 CP1 control | BLOCKED | 等MG及case/readiness/budget前提。 |
| 07 CP2 qualification | BLOCKED | 同上，独立于05b。 |
| 08 CP2 prediction | BLOCKED | 等05b、06、07。 |
| 09 non-overlap | TODO | rank0历史raw恢复完成；实际Expert/TP下一rankprepare被拒绝；Dense 原 CPU 资格通过；新旧计划均被正式 host 哈希要求拒绝，旧 readiness 还有 22 个变动源文件。 |
| 10 overlap | TODO | 实际四rankcapture通过，1320项无同一CUDA时钟发起位置，ordinal5schedulingFAIL；all-rank/formal未完成。 |
| 11 full-size offline smoke | PASS | 仅offlinefunctional范围，formal_timing_fidelity=false。 |
| 12 MG | BLOCKED | 等09/10/11完整验收。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 从已发布的实际输入检查到 AGY 集成修复、7 项本地 probe 和新 CPU 计划核验｜**当前前沿：** 09、10；05a/05c仅低优先级CPU草稿

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 停止62项已通过契约的扩展，改用真实trace；新增recovery仅补回已记录host读取阻塞，9项检查后停止。 |
| D2 细节反复重试 | CLEAR | 原始真实trace首次复现后停止其余scheduler样本；0GPUrecovery基于原成功runtime只提交一次。历史三次环境失败没有再次重复。 |
| D3 支线问题修补 | CLEAR | producer/consumer及clock问题直接阻塞09/10。CP草稿仍暂存。 |
| D4 可并行任务停滞 | CLEAR | Densequalification、真实scheduler、sharedsource契约和historicalrecovery并行。 |
| D5 超范围镀金 | CLEAR | 未调整目标、协议、阈值或范围；恢复明确不升级formal/release。 |
| D6 分析空转 | CLEAR | 交付真实FAIL/REFUSED、9/9raw哈希与3/3strict结果，已决定sharedsource归属修复，旧 readiness 重试改为检查其输入契约。 |
| D7 路线违背 | CLEAR | 未越过MG启动正式CP，未重复GPU成功child或改旧receipt。 |

**文档检查：** S1实际依赖不变；S2两个新阻塞分别归09/10；S3未发现资源与标准矛盾；S4标准有界；S5旧checkpoint把03历史范围列SKIPPED且未包含新真实输入失败，已由本表及currentplan/summary/tickets纠正；S6无需改ticket切分。
**归因：** 无执行HIT；S5为证据状态滞后。

## 3. 纠正建议

**分支：** B：spec/tickets存在状态记录缺陷，先更新文档再继续

**文档更新（先执行）：**
1. plan.md/summary.md及09/10当前checkpoint：记录实际输入schema拒绝、真实schedulerFAIL和0GPU恢复的历史范围（可直接执行，已应用）。
2. test_report_2026-12-08_phase_m_real_inputs.md：记录原plan/hashes、实际负offset及尚未完成的修复；不改变验收标准（可直接执行，已应用）。

**需停止的偏离行为：** 无

**接下去的路线：**
1. 10：确认producer实际时间语义，修复新capture与scheduler需要的同一时间基准；复现回归与真实场景通过后才继续完整sample和新capture，旧trace不得补造字段。
2. 并行09：qualificationreportprovenance与executionownerclosure共享核验；formalrelease保持严格；Dense 原资格已发布；独立新输出的 1,901 个输入摘要已核对，未提交。新 qualification 和 readiness 的选择须在执行前定稿，避免改动已绑定的 registry。正式绑定和当前源码 readiness 分别准备，勿重复原作业或将旧 readiness 文件集宣布为当前版本。
3. 09/10：发布已核验历史rawrecovery及新实际失败证据；继续全部rank、3repetition和predicted/actual/error验收后才进入12/MG。

**暂缓事项：** failedqualificationowner的diagnostic消费适配及CP/H800draft → progress.md；避免再复制一套verifier。

## 4. 最值得关注的 3 点

1. 真实输入已证明仍有source归属与时间基准阻塞，CPUfixturePASS不能替代它们。
2. 3个历史rank0strict已通过真实raw核验，原release仍false，无需为host读取问题重复GPU。
3. 正式 Phase M 通过单元仍为 0；Dense 原 CPU 完成，旧 host 缺输出哈希；当前 13 个 readiness 文件收集出 110 个测试，110 项和 7 个功能 probe 实测通过，但没有正式 readiness receipt；09/10优先，MG和正式CP继续blocked。
