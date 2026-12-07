# Ticket09 phase M measurement preparation — local preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Prepared expert rank0 strict/rep0 drafts and proposed budgets; checked real refusal/schema/pins and approval-table compatibility. No source/registry change, platform action or Git mutation. |

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 2｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 读取 requirements、authoritative plan、Ticket09、adapter author/review reports | PASS | 保留 CP-off、原 target、15-step、diagnostic/formal 区别与 lead 分工。 |
| actual qualifier closure / broad wrapper mismatch 调查 | PASS | expert 1724 pins 中仅 approval table 变化，1723 匹配；TP 1723 中仅同一项变化，1722 匹配。实际 import probe 未加载 admission/approval。 |
| 两个独立 allocation 的命令、路径草案与兼容方案 | PASS | strict1 child；rep0 四 children，实际顺序 on/off/nvtx/on_nvtx；8 个 executor final paths 独立且不存在。 |
| 拟议 budget 与本地 schema/拒绝检查 | PASS | 两份 exact field-set proposals；actual validator shape/arithmetic 2/2；未批准 proposals 与 registry admission 均按预期拒绝。 |
| 绑定实际 fresh report、生成完整 exact plan 与实际 plan/source/contract hashes | BLOCKED | 2026-12-07 14:07:08 HKT 本地 fresh report 和 refresh business 均不存在；没有占位 report 或伪造 digest。 |
| Ticket09 整体 numerical/bounds 验收 | TODO | 本次准备不关闭 Ticket09、128-unit bounds、MG 或 Phase C。 |
| commit、platform/API、GPU/cloud 操作 | SKIPPED | 明确交给 lead；本次没有执行。 |

每个 proposal：`operand_diagnostic`，1 H800 /8 CPU /128 GB，105 minutes，840 CPU-minutes，16 GiB，attempt0，replacement=false。两个 allocation 串行，合计210 GPU-minutes、1680 CPU-minutes、32 GiB；pair concurrency<=1，task aggregate<=8。时间来自既有 allocation-v1 120−15 分钟行政窗口；storage 沿用已检查的同资源 operand_diagnostic 16-GiB cap。它们不是 expert 当前 elapsed/storage 实测上界，也不保证能完成。

**观察与推断分开：** source mismatch 已本地确认；wrapper 最终 FAIL 仍是基于其源码的预期，尚无本次终态观察。完整 qualifier 可在 wrapper 后置 source gate 失败前独立发布；是否接受其内容，须以实际完整报告、cloud/local digest、returncode0、其四 outer pins、nested parallel/ring pins、其余 wrapper pins 和 lead 终态来源证据判断。原 wrapper FAIL 必须保留；adapter 的 `fresh_qualification_release_asserted=false` 不变。无需因此重做 native payload 全量扫描。

| 本地检查 | 期望 | 实际 / 判定 |
| --- | --- | --- |
| Reviewed source identities | 三个最终 review hashes 一致 | 3/3 PASS；prepare `1a5f042b…`，worker `62dddb11…`，tests `1a974754…`。完整 digests 见 preflight JSON。 |
| 原 prerequisite records | 原目录、released native/历史 qualification owners、native config/current target 一致 | PASS；1652/1652 原 native target pins 匹配，readiness parallel40/40；历史 owner 不代表 fresh release。 |
| 实际 qualifier import closure | 固定 target 下不读 approval/admission | PASS；带 reject-import finder 的真实 import +state_identities probe，10 个 local modules，无 approval/admission。不是 full qualifier 执行。 |
| 实际 prepare CLI strict /rep0 | 缺失时明确拒绝，无 executor outputs | 2/2 exit2，`submitted=false, admissible=false`，唯一错误为指定 fresh report 缺失；PASS（拒绝行为）。 |
| 现有 budget schema | 完整字段集、资源、attempt和总量一致 | 2/2 PASS，actual `_validate_budget_document` 仅用明确 synthetic in-memory timestamp/binding检查 shape/arithmetic；不表示 real plan/input admission。 |
| 未批准 budget | 不得可执行或自我注册 | 2/2 拒绝 `Staged budget approval time must be ISO-8601`；2/2 actual `require_staged_budget` 拒绝 `No unique registered staged budget…`；PASS。 |
| 路径 /socket /写集 | 两次分离；socket<=107；不碰 pinned/shared files | final paths 8/8 absent/distinct；socket80/78 bytes；protected10/10与B.4 frozen48/48 unchanged；5 JSON parse、7 whitespace checks及两段尚未执行的future Python命令语法检查通过；PASS。 |
| Full real `prepare_plan` /`check_plan`、exact budget binding | 只能用实际完整 qualifier | BLOCKED，未把 synthetic shape probe 升格为成功；相应 draft `plan=null`。 |

环境为该 worktree 的本地 CPU，`CUDA_VISIBLE_DEVICES=''`，`PYTHONDONTWRITEBYTECODE=1`，`SIMULATOR_HARDWARE_TYPE=H800_SXM`；固定 `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`，Python3.12.13；只读 shell inspections 用 `/usr/bin/python3` 3.10.6。没有激活/更改 conda environment、运行 GPU child、native tensor scan 或新 pytest suite。无 simulation predicted/actual 对或绝对/相对误差可报告。

已运行的主要命令如下。scratch 脚本是本地文档生成/验证用，没有修改产品源码；两条真实 prepare CLI 的完整 argv、env和stdout在每份 draft，另在 commands.md逐字列出。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/phase-m-measurement-preflight-20261207m1expert0/prepare_drafts.py

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/phase-m-measurement-preflight-20261207m1expert0/validate_drafts.py
```

首次 shell 用 `python` 返回127，改用 python3/固定 interpreter。首次 import probe 未复现 qualifier main 的 target-source insertion，触发本仓库旧 Megatron circular import；按实际路径插入固定 target 后通过，无源码修改。文档生成第一次读历史 observation 时误用 `repetition` key，实际 schema 为 `unit`，修正 scratch reader 后通过。最终validator一次误把ticket的fifteen-step写成数字15检查，按原文本修正后通过；既有 artifacts 未改变。

本次仅新增以下7个文件，均在当前 task 目录：

- `target_phase_m_measurement_20261207m1expert0_rank0_strict_plan_draft.json`
- `target_phase_m_measurement_20261207m1expert0_rank0_rep0_plan_draft.json`
- `resource_budget_phase_m_measurement_20261207m1expert0_rank0_strict_proposed.json`
- `resource_budget_phase_m_measurement_20261207m1expert0_rank0_rep0_proposed.json`
- `target_phase_m_measurement_20261207m1expert0_commands.md`
- `target_phase_m_measurement_20261207m1expert0_preflight.json`
- `test_report_2026-12-07_phase_m_measurement_preflight.md`

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次 bounded prep 请求至本地 drafts/拒绝验证｜**当前前沿：** 文档完成；等待同一次 expert 完整 qualifier publication/provenance disposition。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅当前 drafts 的实际schema/negative checks；不加测试框架或功能。 |
| D2 细节反复重试 | CLEAR | import probe 的 target 路径与历史记录 unit key 各有明确原因，一次修正；没有重跑全量 qualification。 |
| D3 支线问题修补 | CLEAR | registry drift 调查由 lead 追加指定，未编辑 shared source。 |
| D4 可并行任务停滞 | CLEAR | 本切片仅两个 draft；active workers 与其他 tickets 归 lead。 |
| D5 超范围镀金 | CLEAR | 仅授权7文档；没有新 registry、平台入口、formal bounds 或 approval。 |
| D6 分析空转 | CLEAR | 使用当前adapter、准确原root和已有rank0 evidence；停止历史扩查，产出具体命令与proposals。 |
| D7 路线违背 | CLEAR | 保留 wrapper FAIL、fresh release=false、缺失输入拒绝和真实预算边界。 |

**文档检查：** S1–S6 在本次范围未发现需更改 agreed spec/ticket 的缺陷；最新 lead steering已写入 commands.md，未将 broader Ticket09阶段状态误判为完成。
**归因：** 无。

## 3. 纠正建议

**分支：** A：本切片 spec/tickets合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 等待同一次 expert 完整 qualifier 发布和 lead 终态来源处置；完成标志：实际报告完整、原pins保留、wrapper FAIL与report digest分别核实，无未完成writer。
2. Lead 使用 commands.md中尚未执行的本地命令，经 unchanged `prepare_plan` /`check_plan` 绑定 exact drafts与proposed budget digests；完成标志：真实source/contract闭包验证，`approved_at`仍保持null，executor final paths仍不存在。
3. 后续 budget决策/registration、真实allocation、release和commit归 lead；本切片无任何批准声明。

## 4. 最值得关注的 3 点

1. 唯一具体依赖是同一次 expert full qualifier publication +lead terminal/provenance disposition；本次离线命令、资源提案和条件处理已准备完成。
2. Approval table不在实际 qualifier执行路径；完整report可能直接可用，但不得把 wrapper FAIL改为成功或宣称 fresh release。
3. 两个105-minute/16-GiB cap只是拟议支出限制；完整exact plan未生成，formal bounds与numerical结果均未新增。
