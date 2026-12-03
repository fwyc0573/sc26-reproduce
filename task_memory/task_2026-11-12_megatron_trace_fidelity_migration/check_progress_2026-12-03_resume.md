## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | 校准真实失败后完成 RCA/source release，I005 CPU 修复进入定向审阅；纠正 F031 必须等待校准成功的错误依赖。 |
| 2026-12-03 | C5 已验收为 5/9，A/B/C closure 已发布；此前 reviewer 重复 broad suite 的 D1 偏离已停止。 |

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 4｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 短序列 TE 对照 | TODO | 非长序列关键路径；仍有未完成矩阵。 |
| 02 CP2 结构 | PASS | ticket 02 明确 done，已有 H800 和 simulator 结构证据。 |
| 03 短序列数值记录 | TODO | 缩减范围后的 Criterion 4 仍开放。 |
| 05 长序列准入 | TODO | 5/9；C5 不变，校准失败/I005 已定位，2/6/7/9 未完成。 |
| 06 长序列 CP1 | BLOCKED | 依赖 05 spending decision。 |
| 07 长序列 CP2 qualification | BLOCKED | 依赖 05 spending decision。 |
| 08 长序列预测 | BLOCKED | 依赖 06、07 和 05 price admission。 |
| 04 CP4 | BLOCKED | 依赖 08。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进；发现并纠正了文档中的过强依赖，尚未因此开始重复等待。
**检测窗口：** `cecb5e6` 队列交接至本次失败取证、CPU 修复及 F031 定向调查｜**当前前沿：** I005 修复审阅/新校准准备，F031 CPU consolidation；A I004 仍开放。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只验证真实故障的三个回归与实际动态库符号；没有重跑 r20/r12 broad suite。 |
| D2 细节反复重试 | CLEAR | CPU 复现按已记录的多 runtime 假设区分原因；尚未重提 GPU，没有用 timeout 或阈值调整掩盖错误。 |
| D3 支线问题修补 | CLEAR | I005 直接阻止 Criterion7 校准；F031 是原始续作要求。 |
| D4 可并行任务停滞 | CLEAR | source release 后，I005 修复与 F031 定向调查已并行；最终合并只等待稳定 B 修复提交，不等待测量成功。 |
| D5 超范围镀金 | CLEAR | 生产修复仅替换库解析机制；不安装依赖、不扩充协议/registry。 |
| D6 分析空转 | CLEAR | 已取得真实双 runtime 警告、CPU red/green 和最小代码修复；F031 调查已输出明确文件/契约清单后停止。 |
| D7 路线违背 | CLEAR | 保留失败产物、5/9 状态和空 approval sets；不启动 formal store，不改变主分支。 |

**文档检查：** S1：plan 的“after calibration”若解释为等待成功，会错误串行化 F031；`5c48027a` 通过实际 caller/reader/source walker 证明 CPU integration 只需 source release 和稳定提交。S5：旧 Pending/launcher-active 状态已被真实 Failed/exit1/source-released 取代。其余 S2/S3/S4/S6 未发现新缺陷；I005 已明确归属 Ticket05/TrackB。
**归因：** 本窗口无执行 HIT；S1/S5 已在下一轮等待前纠正。此前 D1 执行偏离保持已纠正，不重启历史审阅。

## 3. 纠正建议

**分支：** B：spec/tickets 存在局部文档缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. `plan.md` 当前前沿：将 F031 的前置条件限定为 source release/稳定 B 提交，允许与隔离的 B 校准并行；不改测量准入条件（可直接执行，已应用）。
2. `issues.md`、`progress.md`、ticket05、`summary.md`：更新真实失败/释放与 I005；原始失败和旧审批历史不改写（可直接执行，已应用）。

**需停止的偏离行为：** 无；禁止将新真实故障扩展为第二轮完整 r20/r12 复验。

**接下去的路线：**
1. 完成 I005 两文件修复的定向审阅、保留旧失败并正常提交 → CPU/CODE READY 后才准备不同 marker 的同规格 8-H800 校准。
2. 并行：按 A 再 B 顺序在 C consolidation ‖ 隔离 B worktree 的新校准；先确认 integration 将改变的文件不在新 plan pins 中；已知唯一 C pin 是不可改动的历史 structural receipt。合并保留两类用途、原 C5 contract、双方因果/owner 检查，以实际 caller 和定向 tests 验收。
3. 校准实际完成及实测审阅后再注册 clock-v2/推进 Criterion7；只有所有必需实测与联合 contract 完成后才能评估 spending。

**暂缓事项：** 假设性 SQLite 边例留在 `issues.md`；01/03 非关键余项不插入本轮。

## 4. 最值得关注的 3 点

1. `20261202cal01` 没有任何 calibration block；两种 CUDA runtime 的合法共存触发了错误的全进程唯一性要求。CPU 修复不等于真实 GPU 校准通过。
2. 18/18 失败诊断文件和 1,845/1,845 原 source hashes 已验证，launcher/replica 均终止。不能把随后 `Job Stop` 当作失败发起原因。
3. F031 不是补五个 import 就结束：A/B 的 wait/use 时间语义、instance history 和 B/C 的两个用途及 source walker 都要保留；无需为这项 CPU 工作等待校准成功。
