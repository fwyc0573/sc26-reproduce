## 1. 规划完成情况

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded reviewed vertical tickets and the correction from planning to parallel execution. |

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 10｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 short CP1 | SKIPPED | 已 superseded，不重建已删除短序列 store。 |
| 02 short CP2 structure | PASS | 既有 structural scope 完成，不替代 long numerical evidence。 |
| 03 short CP2 history | PASS | 已按历史范围关闭，long criteria 转移到06–08。 |
| 04 CP4 | BLOCKED | 等待08。 |
| 05 historical index | SKIPPED | 活跃 criteria 由05a/05b/05c单独拥有。 |
| 05a readiness | BLOCKED | formal closure 等待12；历史 CPU/hardware 证据分开保留。 |
| 05b transport | BLOCKED | 等待12、05a自身readiness、05c对应预算；旧实测失败保留。 |
| 05c admission | BLOCKED | formal source-bound admission 等待12，允许低优先级CPU草案。 |
| 06 long CP1 | BLOCKED | 等待12、自身05a readiness和05c stage admission；不等待05b。 |
| 07 long CP2 | BLOCKED | 等待12、自身05a readiness和05c stage admission；不等待05b。 |
| 08 prediction | BLOCKED | 等待05b、06、07。 |
| 09 non-overlap | TODO | 当前共享路由、D1和fresh Dense reference缺口已有owner；未完成formal数值验证。 |
| 10 overlap | TODO | 现有CPU scheduling53通过，仍缺完整formal matrix及数值结果。 |
| 11 B.4 offline smoke | TODO | 代码已有未验证改动，尚缺真实simulator闭环。 |
| 12 MG | BLOCKED | 等待09/10/11；源码门禁尚未实现和验证。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D4、D6，当前已落实纠正路线。
**检测窗口：** ba0d1c3两阶段计划至本次票据发布｜**当前前沿：** 09、10、11。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 本轮审查与票据发布由用户明确请求；53项测试直接核验10调度能力。 |
| D2 细节反复重试 | CLEAR | 本轮主AGY单次完成；CC阻断后未重试。未进行业务重跑。 |
| D3 支线问题修补 | CLEAR | 已将CP专属exporter/trial维度问题后移05a/05b。 |
| D4 可并行任务停滞 | HIT | 旧checkpoint已记录allocation路由停留只读，B.4同时存在未验证改动。 |
| D5 超范围镀金 | CLEAR | 保持五case、5%/10%、D1限制和8H800上限；不扩大功能。 |
| D6 分析空转 | HIT | 两阶段方案已有但Phase M无票，历史review后progress仍停12月6日；票据补齐后停止重复规划。 |
| D7 路线违背 | CLEAR | 未在MG前进行新的Phase C formal capture。 |

**文档检查：** S1旧MG顺序倒置与06/07准入里程碑不清已修正；S2旧D1/Phase M缺少票据已由09–12接管；S3未发现；S4未发现；S5旧CC一致声明和CP-only blocker已纠正；S6旧horizontal M1–M4已替换为纵向交付。
**归因：** D4部分由S1/S2导致，另有执行停滞；D6由S2/S6导致。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，已按用户本轮明确授权修正。

**文档更新（先执行）：**
1. plan/requirements/tickets09–12：补齐纵向交付和真实源码里程碑（可直接执行，已落盘）。
2. tickets05a/05b/05c及06/07：分离readiness、预算和实测，保留阶段准入（可直接执行，已落盘）。
3. summary/issues/旧checkpoint：更正MG顺序、CC skipped和CP-only归属（可直接执行，已落盘）。

**需停止的偏离行为：**
- D4：停止让无真实依赖的CPU任务等待；发布后按disjoint文件归属并行实施。
- D6：停止再次讨论已选票据粒度；把审查发现转为代码和验证。

**接下去的路线：**
1. 提交并普通push本轮票据，核验远端commit。
2. 并行：09 allocation/fresh-reference共享接口 ‖ 09 D1捕获修复 ‖ 11 B.4 simulator真实smoke；lead推进10 overlap证据和后续GPU preflight。
3. 集成共享source candidate后按8H800上限完成09/10正式矩阵；12独立验收后再开始Phase C。

**暂缓事项：** CP-only context_readiness未提交改动及H800 exporter/trial维度缺口 → issues.md的05a/05b归属。

## 4. 最值得关注的 3 点

1. 票据发布与CPU通过不代表迁移验收完成；五个Phase M case仍须当前源版本的正式结果。
2. Qwen历史FAIL及最多两轮D1修复规则保留；MG仅允许既有特例，不增加阈值豁免。
3. 09/10/11可并行准备；MG在它们之后，06/07不依赖05b价格但必须满足自身readiness和预算。
