# Ticket09 Dense fresh-input integration independent review

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Archived the independent eight-file integration review and registry-budget checks. |

Date: 2026-12-07. Reviewer: Codex, local independent review.
Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-dense-inputs`.
Review base: `8cc093457cb028c3e425d7f885b989cf2fb546c1`; scope: the eight production files below, relative to that base.

**Verdict: P1 = 0; P2 = 0; findings: none. 集成限定可提交。最小修正：无。**

这是此前已完成的 8-file review 归档，不只是 approval 补充结论。本次仅确认 8/8 文件 SHA256 与已审版本一致，并记录既有证据；未重做审查或重跑测试。

**简短证据**

1. 三个 producer 的 default Dense 路径衔接成立。`prepare_target_overlap_cpu.py:17,30` 复用已发布 Dense argv、显式 loss scale 128 和既有 prepare-only；实际 CPU aggregate 的 manifest 校验及 4/4 已有 rank 准备结果均通过当前 consumer 检查。`run_target_overlap_operands.py:17` 对 configuration=None 不传 `--case`，其 `--audit-work` 后训练参数与实际 CPU aggregate argv 一致；`submit_target_overlap_operands.py:102,229` 将同一输入绑定到 fresh native plan/store，复用原 admission/executor。
2. Writer/reader schema 对齐。Native business 在 `run_target_overlap_operands.py:171,178,211,229` 写 `case`, 顶层 `command`/`returncode`, `ranks` 和 `total_rank_steps`；`:121` 为 default Dense 的每步 summary 增加 `step`。这些字段满足 `target_timing_cases.py:435` 的旧 Dense reader。`qualify_target_dense_operands.py:146` 无条件写 report `case`，满足既有 qualification worker 的 case 检查及 qualification release 的 case 检查。内存中的新 writer 字段结构通过真实 `training_arguments()` 检查；这不是实际 native 执行结果。
3. Flags 来自实际 recorder 的代码路径。既有 `capture_target_native.py:257` 在 native audit 且 num_experts=None 时安装 recorder；新 producer 调用 `native_record()` 和跨 rank 的 `qualify_dataloader_flags()`，qualifier 发布实际 `dataloader_flags_sent`，fake replay 继续使用严格 reader。Source closure 检查确认 `target_dataloader_flags.py` 被 pin。Missing-flags 拒绝保留；未补造历史 flags。
4. Release 与 source binding 保留。Native release 继续调用既有 `verify_release()`，核对 terminal/exit、source/matrix freeze 和完整 rank-steps，并发布 business hash 与 release evidence。Qualification owner 冻结 native owner/business/verifier；下游 `check_frozen_native_inputs()` 仍可达。旧 P1 已关闭：`target_dense_timing_matrix.py:618` 从 `qualification_receipt["source_sha256"]` 读取 target pins，保留非空及全部匹配要求。
5. Fresh 路径一致。Cloud native 为 `target_dense_operands_20261207flags1`，qualification 为 `target_dense_qualification_20261207flags1`；本地 evidence 保持 singular `target_dense_operand_*`。Planner、child 与 `source_aliases` 使用同一组输入。`pipeline_tensor()` 在 `target_dense_timing_matrix.py:1016` 已从当前 `operand_evidence()` 读取 business，不再读取 ORIGINAL Dense business。配置 case、CP/pilot 的既有约束未在本 diff 中放宽；本轮未扩展其历史 fixture 检查。

**已有验证与限制**

此前只读验证通过：实际 CPU aggregate/rank manifest 契约、4/4 已有 rank 准备结果、command/schema 内存检查、flags source closure、8 文件 AST parse、限定 diff 的 `git diff --check`。已有实际 CPU 准备证据位于 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/validation_final.json`；未重跑。

本结论是代码集成 review，不宣称实际 fresh native capture、flags broadcast、operand qualification 或 terminal release 已完成，也不代表 Ticket09 数值验收。未提交 jobs、未调用平台、未等待 GPU。4 H800 的执行时 actual admission、跨 worktree 占用和 source/resource/SDK 检查仍由原 executor 执行；approval 路径重绑定的补充 review 不替代这些检查。

**Registry test commit 与日志**

`8cc093457cb028c3e425d7f885b989cf2fb546c1` 仅改 `tests/unit_tests/profiler/test_target_timing_cases.py`；原选定 5 节点结果为 `5 passed in 0.34s`，Python 3.12.13 / pytest 8.4.1。该 test 文件已停止写入。

对应会话验证记录导出到 `/data/ycfeng/tmp/ticket09-dense-inputs-integration-20261207/registry-tests-8cc0934.log`。该文件明确标记为既有结果导出，非新执行、非原始完整 stdout；原运行未保留独立 stdout log，不能提供其原始路径。

**已审生产文件 SHA256**

| File under `tests/integration/megatron_fidelity/` | SHA256 |
| --- | --- |
| `prepare_target_dense_timing.py` | `318b17b5f1ffe53709a5b98c698191270f8c49209ad86f65c338624f283ed6ec` |
| `prepare_target_overlap_cpu.py` | `311da35672a125be71f192300bdfa5cfa4deef958e52453d38ba737cb5f36677` |
| `qualify_target_dense_operands.py` | `bdc42c118e3d19a63e9274c0ed6bf9d3baeb1551ee0525a728eda969e4a6285a` |
| `run_target_overlap_operands.py` | `90a32326f657b2ab037743b58d4184313a655249d2ac69c1e7893a30730cabd0` |
| `submit_target_dense_overlap_qualification.py` | `2d28221f09d11029531c08e074e551cc3fe50ee173445afe7bc3ff41a21f3dbd` |
| `submit_target_overlap_operands.py` | `ceed948cb549b6592e179927e7539f5ecc1ee02a95a8704d72aba2e1ba95d138` |
| `target_dense_timing_matrix.py` | `2691287f595ecb7173b1ebdc95a83c64f40e61690d116a57033bb4190819315b` |
| `target_timing_cases.py` | `7391556a0597965a2ca9a685eb3304e8aa152e9bccc8229f0badf35d9a8300ea` |

本次只写本报告和上述验证记录导出；未修改生产、registry 或测试文件。

## Exact budget supplement

Reviewer Gauss independently checked5/5 same-byte local budget copies and the existing `_registered_budgets()` mechanism. The real `require_staged_budget()` accepted the new Dense exact4H800/105minute/2TiB/attempt0 plan with1848 source pins. Reservations continue to be keyed by approval SHA across worktrees; path rebinding does not reset consumed attempts. No P1/P2 finding. This read-only review did not create a reservation or submit a job.
