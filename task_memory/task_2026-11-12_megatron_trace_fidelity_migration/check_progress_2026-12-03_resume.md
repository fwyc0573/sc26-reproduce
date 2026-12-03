## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | C Criterion 5 已验收，更新为 5/9；B closure 已发布、唯一校准 launcher 已启动。前窗口 reviewer 重复 broad suite 的 D1 偏离已停止。 |

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 4｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 短序列 TE 对照 | TODO | 不在长序列关键路径；仍有未完成矩阵。 |
| 02 CP2 结构 | PASS | ticket 02 明确 done，已有 H800 和 simulator 结构证据。 |
| 03 短序列数值记录 | TODO | 已缩减范围，前三项完成，Criterion 4 明确仍开放；不能把整张票写为 PASS。 |
| 05 长序列准入 | TODO | 5/9；C5 已验收，A 负结果已发布，B CPU/source closure 已发布；校准与 2/6/7/9 尚未完成。 |
| 06 长序列 CP1 | BLOCKED | 依赖 05 spending decision。 |
| 07 长序列 CP2 qualification | BLOCKED | 依赖 05 spending decision。 |
| 08 长序列预测 | BLOCKED | 依赖 06、07 和 05 price admission。 |
| 04 CP4 | BLOCKED | 依赖 08。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进；前窗口 D1 HIT 的重复 broad suite 已停止，本窗口只完成最终验收、正常发布及已准备好的校准提交。
**检测窗口：** 16:26 HKT CPU handoff checkpoint 至 B/C 验收和校准 launcher 启动｜**当前前沿：** B 实测校准、A I004；其后 F031、Criteria 2/7/9。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 前窗口的 101-test 重复已停止；同一 reviewer 仅核对 handoff、真实消费者及输入身份，没有新增 broad suite。 |
| D2 细节反复重试 | CLEAR | A 的失败原样保留为 I004，没有降阈值、选波重试或无条件再采集。 |
| D3 支线问题修补 | CLEAR | 本次工作仅涉及用户要求的恢复、真实采集分析、现有校验及发布。 |
| D4 可并行任务停滞 | CLEAR | A 已发布、B/C 最终审阅完成；C5 记录/发布与 B 校准操作并行，没有把 A 测量失败误设为 C5/B 校准依赖。 |
| D5 超范围镀金 | CLEAR | 不增加新特性，不扩展保护性 fixture。 |
| D6 分析空转 | CLEAR | 已结束恢复调查并启动实际分析与完整验证。 |
| D7 路线违背 | CLEAR | 不开正式 operand store；不改空 approval sets；不分配 GPU 等 CPU 准备。 |

**文档检查：** S1–S6 均未发现新的 spec/ticket 缺陷；C5 验收后已同步 plan、ticket 05、progress 的 5/9 状态，不改其余判据。旧 xhigh 委托记录与本地 high 审阅已明确区分。
**归因：** 本窗口无 HIT；前窗口 D1 属执行偏离，纠正已落实。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。保持此前 D1 纠正，不重复已完成的 broad suite 或历史 mutation review。

**接下去的路线：**
1. C Criterion 5 已验收，追加正常 closure commit/发布；并行监控 B 已启动的唯一校准 launcher，核验实际 job 身份、业务产物和终态。A `face20a9` / B `25f5388` 已确认远端；C 原有 206 candidate 文件不改。
2. 唯一 8-H800 `20261202cal01` 必须获得实际业务/终态及独立实测审阅，才可版本化 clock bound 和继续 Criterion 7；不重复 A 采集。
3. 统一 A/B/C 与 F031，补齐 Criteria 2、7，再以完整经审查实测证据评估 Criterion 9。完成各开发分支提交后非强制推送并核验远端 heads。

**暂缓事项：** 假设性边缘反例留在 `issues.md`；01/03 短序列余项保持非关键路径。

## 4. 最值得关注的 3 点

1. `h800_1128f` 身份真实但 Criterion 6 失败：两个 warmup 不完整、同时提交 8/9、probe 7/48、skew 14/15；不能以较低诊断中位数替代合格价格。
2. train32 的四个文件已由 native CPU 流程生成并独占发布；注册路径的 32/4/4 样本及完整索引已验证，未把输入准备转移到 GPU。
3. C5 的 CP2 最大预测 allocation 为 101.033 分钟，仅余约 3.97 分钟，不是正式 runtime 测量。校准作业 `exp-1203-163835-999870` 已创建，但截至 08:54Z 仍因 CPU quota 35<64 排队；launcher 保持存活，不能声称 GPU 执行或 Criterion 7 完成。
