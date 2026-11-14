## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Checked the completed native CMD/Nsight capture and isolated profile-consumption path. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 | PASS | baseline、source identity 和 worktrees 已保留。 |
| P2 | PASS | target、B≤8H800、5/10/3 和5%/10%固定。 |
| P3 | TODO | native/CPU完整120samples与240scalar边界已核验；全fake与parser时长守恒待验证。 |
| P4 | TODO | Qwen全部TP2ranks两step state exact；default/formal仍待完成。 |
| P5a | PASS | pinned target兼容性与runtime证据保留。 |
| P5b | TODO | 旧版必要验证后实际迁移。 |
| P6B | TODO | formal/overlap/full fake未完成。 |
| P6A | TODO | B后full-model real/fake，资源尚待确定。 |
| P7 | TODO | final skill/archive/consolidation未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 046afd8至1114ck/cm消费｜**当前前沿：** P3/P4。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | on_nvtx selector阻塞这次实际profile，最小修正直接服务P3。 |
| D2 细节反复重试 | CLEAR | 真实selector回归复现遗漏；没有重复GPUcapture或调节阈值。 |
| D3 支线问题修补 | CLEAR | 当前profile用于Densebackward/MP等待RCA。 |
| D4 可并行任务停滞 | CLEAR | fake1GPU与native4GPU隔离节点运行；导出修正在独立worktree保留freeze。 |
| D5 超范围镀金 | CLEAR | 支持runner已采用的mode，不扩展model/schema或验收。 |
| D6 分析空转 | CLEAR | 240scalar观察确认约22ms prequeued compute；98hashes释放，下一步转向实际parser。 |
| D7 路线违背 | CLEAR | coarse ops、strict equality、全样本、fixedtarget、B-before-A保留。 |

**文档检查：** S1–S6均未发现明显缺陷；当前frontier已按实际作业状态更新。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/plan合理，无需改动。
**需停止的偏离行为：无**

**接下去的路线：**
1. P3：用完成rank0执行实际parser → 完成标志：child compute之和保持parent duration，scalar placement遵循实测compute顺序；若失败，复现后修原因。
2. 并行P3/P4：消费原fake12commands → 完成标志：120measuredsamples/strict work/MPmetadata及owner/source释放完整；随后coarse/activity与step比较。
3. 旧版必要default/formal/overlap → fixedtarget迁移/B → A → finalskill/archive/consolidation。

## 4. 最值得关注的 3 点

1. scalar wall span约24ms包含约22ms prequeued compute；直接整段扣除会误减optimizer compute。
2. Fake原测量仍健康运行；不能重复提交或修改其343recorded sources。
3. 完整state和CPU PASS尚不代表compute、step、迁移或B/A通过。
