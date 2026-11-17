## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Expert all15step retained-input qualification passes; complete native capture running after CPU readiness. |
| 2026-11-17 | Corrected missing complete-group prerequisite after expertTP failure;64 CPU mappings pass. |
| 2026-11-17 | Reconstructed worktree ownership and actual qualification failures from current local outputs and personal API. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6（P5b旧捕获子集通过，完整group覆盖仍未通过）。

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1 基线/worktree | PASS | 基线及隔离工作树已建立 |
| P2 决策 | PASS | 固定版本、B先A后、8H800、5%/10%已确认 |
| P3 旧实现测量 | TODO | Dense诊断完成，正式compute仍未过 |
| P4 修正 | TODO | 多项修正和状态验证完成，完整验收未过 |
| P5a 兼容性映射 | PASS | 固定目标兼容性已映射 |
| P5b 迁移 | TODO | Dense rank0通过；旧Qwen捕获子集通过；两次strict fake失败暴露遗漏group；64 CPU映射和28 Gloo边界通过；新完整native240ranksteps通过；完整CPU资格并行执行 |
| P6B B阶段 | TODO | 性能/overlap/全尺寸fake矩阵未完成 |
| P6A A阶段 | TODO | 等待B完成及资源范围确定 |
| P7 最终交付 | TODO | skill草稿、最终归档和分支汇总未完成 |

## 2. 偏离检测

**结论：** 前段发现S1/S5；后段命中D1：把已通过的host launcher测试重复放到worker，转入无关Git权限调试。
**检测窗口：** b660fb8至d02c66a、全部expert输入CPU通过及新完整native提交；**当前前沿：** P5b完整group/API输入覆盖与expert全部调用资格；P3/P4正式计时。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | host launcher测试已在实际本机环境通过，却在worker重复执行并修复Git权限；这阻塞了P5b必要Gloo验证 |
| D2 细节反复重试 | CLEAR | 两次GPU检验已记录原因，第二次越过split而定位expertTP；现在停止逐边界GPU重试，先完整capture |
| D3 支线问题修补 | CLEAR | 查询均用于确认现有阻塞 |
| D4 可并行任务停滞 | CLEAR | 新完整TP/expert CPU资格并行；公共runtime源码冻结期间补充已验证skill经验，完成后停止 |
| D5 超范围镀金 | CLEAR | 未新增功能 |
| D6 分析空转 | CLEAR | 恢复产生新事实和明确下一步 |
| D7 路线违背 | CLEAR | 保留原版本、阈值、B/A次序 |

**文档检查：** S1：原plan把已捕获子集通过当作strict fake充分前提，遗漏group导致新失败；已加入完整四group/API覆盖。S5：旧入口仍写routing待重验，m实际已失败；已同步。S2/S3/S4/S6无新增可证实缺陷，阻塞由P5b拥有。
**归因：** D1执行偏离：多余worker launcher测试及其Git调试。停止后复用host PASS和company62PASS，只补尚未执行的native Gloo probe。S1/S5已修正。

## 3. 纠正建议

**分支：** B：先修正过期入口。

**文档更新（先执行）：**
1. plan.md当前入口：完整group/API CPU验证 -> 新native完整capture -> 完整输入资格 -> strict状态（已执行）。
2. progress.md：记录m失败、q释放、o固定cycle及t CPU映射证据；明确旧c/k只覆盖保留子集（已执行）。

**需停止的偏离行为：** D1：停止worker内host launcher测试及Git配置修复；host证据适用于实际launcher环境，company worker仅执行必要通信验证。

**接下去的路线：**
1. P5b：当前CPU Gloo/capture/replay及原始expert全15步资格已PASS；新完整native20261117x已完成并验证240ranksteps，owner0和1669hash释放。新完整CPU资格TP/ExpertAI并行执行，源码保持冻结。完成标志：每case所有输入精确重建、报告/终态/owner和hash核实后释放。
2. P5b：复用模型/数据/runtime，仅为缺失原始输入重新完整capture；CPU资格后strict rank0及其余rank。
3. P3/P4：约定coarse total/F/B/optimizer误差<=5%、step<=10%；active指标不能替代。
4. P6B之后才P6A和P7，最终汇总所有工作树的代码和文档。

## 4. 最值得关注的 3 点

1. 当前工作树trace-fidelity-target-reductions；原始core020源码和输入保持不变；nativeX已释放；AI两个CPU reader仍持有公共源码冻结。
2. 64实际CPU映射及28实际Gloo边界通过，但旧native缺失expertTP输入；严格状态未通过。expert全部15步1776次reduction/34560个保留通信边界已通过；1680源码已释放。
3. B整体、正式compute、A及最终交付仍未验收。
