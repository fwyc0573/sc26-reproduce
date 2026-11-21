**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-21 | Checked the B.3 bucket completion correction and current B.3/B.4 GPU preparation route. |

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 6

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| P1: Establish baseline and worktree | PASS | Fixed target, runtime identity, branch, and retained baseline evidence are recorded. |
| P2: Resolve task decisions | PASS | Q1–Q6, B-stage eight-H800 ceiling, and Qwen A1 decision are recorded. |
| P3: Measure and diagnose old implementation | TODO | Existing Dense/Qwen measurements and RCA do not complete the remaining acceptance matrix. |
| P4: Correct demonstrated capture errors | TODO | Per-bucket CPU completion attribution is corrected and verified; matched GPU overlap acceptance remains open. |
| P5a: Map target compatibility | PASS | Pinned target API, runtime, bucket, and communication mappings are recorded. |
| P5b: Migrate integration | TODO | B.3 GPU overlap and B.4 full-profile training execution are not qualified. |
| P6B: Validate the B-stage milestone | TODO | Qwen Q6 remains a strict failure; overlap and full-profile fake functionality remain open. |
| P6A: Validate full-model accuracy | TODO | This follows B and needs a separately established resource scope. |
| P7: Deliver skills and completion archive | TODO | Final experience-based skill and archive depend on the remaining validation and branch consolidation. |

## 2. 偏离检测

**结论：** 已偏离：命中 D4。
**检测窗口：** `check_progress_2026-11-21_b3_b4_gpu_frontier.md` 至 2026-11-21｜**当前前沿：** B.3 source-bound overlap GPU readiness; B.4 full-profile fake GPU runner readiness

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | Changed capture behavior was checked with a targeted reverse-completion fixture and affected overlap tests. |
| D2 细节反复重试 | CLEAR | The first post-fix probe failure identified an unpinned fixture clock; pinning it made the same check deterministic and green. |
| D3 支线问题修补 | CLEAR | The capture change fixes a planned B.3 bucket completion attribution requirement. |
| D4 可并行任务停滞 | HIT | B.3 bucket attribution advanced, while independent B.4 GPU-runner readiness remains unimplemented. |
| D5 超范围镀金 | CLEAR | No model scope, interface, format, tolerance, or resource ceiling was expanded. |
| D6 分析空转 | CLEAR | A red-capable probe exposed the shared timestamp defect and passed after direct Work-to-bucket binding. |
| D7 路线违背 | CLEAR | Fixed target, B-before-A, eight-H800 ceiling, and strict Q6 result remain unchanged. |

**文档检查：** S1–S6 均未发现明显缺陷。The plan names B.3 GPU overlap and B.4 full-profile fake execution as independent frontiers and retains CPU/GPU evidence boundaries.
**归因：** D4 执行偏离：B.3 correction work occupied the window without implementing the independent B.4 runner readiness.

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：**
- D4 可并行任务停滞：停止继续只读盘点 B.4 入口；并行实现 source-bound B.4 GPU runner readiness，同时推进 B.3 submission/readiness.

**接下去的路线：**
1. B.3 overlap GPU readiness：绑定已修复的 capture 源码，准备 overlap-on native/fake 配对并满足真实分布式资源几何；完成标志为 dry-run 无 blockers、资源总量不超过 8 H800、worker 启动前身份检查明确。
2. 并行：B.4 full-profile fake GPU runner：从已通过 CPU admission 的 40 个配置中生成受控功能执行入口；完成标志为 dry-run 与启动前检查通过，训练函数、模型构造、forward/backward、optimizer 和通信结果可核验。
3. 两项 readiness 通过后，先按资源约束提交，不将 CPU fixture/admission 当作 GPU 验收。

## 4. 最值得关注的 3 点

1. 旧实现将同一 coalesced handle 的完成时间统一赋给所有 bucket；每个 collective 返回的 Future 现在直接更新对应 bucket。
2. 逆序完成 fixture 从修复前 AssertionError 变为 16-case PASS；相关 20 个单元测试通过。此为 CPU 时序关联证据，不代表 NCCL GPU 时序通过。
3. B.3 与 B.4 的真实 GPU 工作都仍待准备；Stage-B 总并发上限是 8 张 H800，Qwen strict Q6 仍保持 `q6_passed=false`。
