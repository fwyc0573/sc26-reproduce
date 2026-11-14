## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Checked the completed MP scalar CPU milestone and the next formal measurement route. |
| 2026-11-14 | Checked38backendadapterPASS, retained optional-asset limits and active native resource/source ownership. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 | PASS | baseline 和隔离 worktrees 已保留。 |
| P2 | PASS | 固定 target、B/A、5/10/3、阈值与资源已记录。 |
| P3 | TODO | native/fake coarse 对照已完成但失败；native完整120steps/240scalars已核实，fake1GPU1114bn计时未完成。 |
| P4 | TODO | Qwen 全8rank deterministic state exact；MP 修复公司CPU89PASS，实际计时待测。 |
| P5a | PASS | pinned target 兼容性/runtime 资格保留。 |
| P5b | TODO | 必要旧版验证后实际迁移。 |
| P6B | TODO | formal/default/overlap/full fake 待完成。 |
| P6A | TODO | B 后 full-model real/fake，资源待确定。 |
| P7 | TODO | final skill、English archive 和分支合并待完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 26e6549 至1114by observationCPU结果/reader释放｜**当前前沿：** P3/P4。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | production scalar caller和parser-to-scheduler回归直接捕获当前遗漏；89PASS后完成native实际GPU；matched-observer58CPU支持下一次launch/stream证据，不扩展无关tooling。 |
| D2 细节反复重试 | CLEAR | caller缺失和零backend调用分别有失败证据；修复后公司CPU通过。 |
| D3 支线问题修补 | CLEAR | MP scalar缺失阻碍P3 compute归属和P4通信依赖，属于既定范围。 |
| D4 可并行任务停滞 | CLEAR | CPU验证期间源码freeze，GPU native/fake计时避免同节点争用；其余backend可独立调查。 |
| D5 超范围镀金 | CLEAR | 复用CMD、mp_groups、既有collective dispatch；未改schema、timer或阈值。 |
| D6 分析空转 | CLEAR | 11个原始失败和实际scheduler失败均形成最小修复；准备实际测量。 |
| D7 路线违背 | CLEAR | coarse ops、strict equality、全样本、fixed target、B≤8H800保留。 |

**文档检查：** S5 progress缺少1114bk及未提交修复；本次补写。S1–S4/S6未发现明显缺陷。
**归因：** 无执行偏离；更新真实资格和reader状态。

## 3. 纠正建议

**分支：** B：进度记录过时，先更新文档再继续。

**文档更新（先执行）：**
1. plan/progress：记录89公司CPU回归、actual import/strict replay、375hash release；保留其他backend与formal未完成（可直接执行）。

**需停止的偏离行为：无**

**接下去的路线：**
1. P3/P4：native完整证据已核实，消费唯一fake1114bn → 完成标志：完整120fake样本与MP strict replay核实，逐样本重算；原生CMD-on/Nsight命令58公司CPU已通过，在不同node执行观察。
2. P3/P4：MP profiling/global placement38项已通过，保留5项assets不可用限制 → 完成标志：后续实际simulator资格不借用mock timing。
3. 剩余Dense backward/default/Qwen/formal/overlap → pinned-target迁移/P6B → A → final skill/archive/分支合并。

## 4. 最值得关注的 3 点

1. MP scalar记录和arrival waits通过CPU，尚未证明Dense backward误差因果。
2. 375-file CPU reader已释放；native345-file reader已释放，fake343-file core/capture reader现保持冻结。native/fake计时依次执行，资源上限保留。
3. migration、formal、overlap与B/A仍未完成，CPU/state结果不能替代。
