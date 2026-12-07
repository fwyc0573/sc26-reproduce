# Vertical ticket review and disposition

| Date | Change |
| --- | --- |
| 2026-12-07 | Added independent Ticket11 scheduler/native-record integration review;160 CPU checks and four retained refusals confirmed. |
| 2026-12-07 | Recorded reviewed vertical tickets and the correction from planning to parallel execution. |

## Scope and outcome

Scope: proposal.md on branch trace-fidelity-cp2-consolidation at ba0d1c3, current task
requirements/plan/tickets and the cited capture, replay, Q6, admission and simulator code.
The lead inspected the four material AGY findings against actual code before publication.

- Local independent reviewer: Tesla, agent01a24cd0-70f5-7c03-833d-48538c1230a0,
  APPROVE on the initial proposal; subsequently agreed to all four corrective deltas.
- AGY: /home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print,
  exit0, REQUEST_CHANGES. The architecture is accepted conditionally on B1-B4; all four
  conditions are adopted below. No remaining proposal dispute is recorded. This is not a claim
  that the code conditions have been implemented or that AGY issued an unconditional APPROVE.
- CC: oauth-vps, requested opus/high, observed claude-opus-5-5, safeguard_stop,
  category frontier_llm. The provider said its automated systems flagged possible ToS restrictions
  on competing model products. Skipped/incomplete under the user's explicit fallback. No blocked
  request was repeated or rerouted, and no successful CC concurrence is claimed.

## Accepted corrections and concrete ownership

| Finding | Lead verification | Adopted ticket requirement |
| --- | --- | --- |
| B1 shared simulator/Q6 source candidate | Full-profile worker passes microbatches=1; formal Q6 binds the simulator entry and lacks a native residual file option. | 11 solely edits B.4/simulator entry, passes actual admitted microbatches, and supplies a verified code milestone to09.09 owns shared residual-policy file binding;10 owns policy JSON. Formal measurement waits for the integrated source candidate, not11 full completion. |
| B2 stale Dense reference | Dense Q6 and prerequisites select old native markers and report current-capture mismatch without requiring true. | 09 supports explicit fresh native marker/current-source prerequisites and enforces current admission capture. |
| B3 missing executable MG enforcement | Existing target_source_drift can report changed local harness sources without blocking; path-loaded simulator/profiler dependencies need explicit closure. | 12 builds the actual reachable shared manifest and validates it at Phase C submission seams. Include dynamically imported cp_primitives; omit unused CP-only modules and approval-table membership, retaining validator code. |
| B4 readiness/admission milestones | Resource admission matches per-stage plan/source identities. | 06/07 formal GPU submission requires its own05a case readiness and matching05c stage admission. No dependency on05b or completion of unrelated readiness/budget stages. |

The lead rejected blanket freezing of every profiler/simulator file merely by directory. The
accepted requirement is actual reachable dependencies, as the proposal states. This preserves the
review's drift protection without making unused Phase C code a Phase M blocker. The independent
reviewer explicitly agreed to this clarification and the per-case/per-stage milestone treatment.

## Verification limits

Reviewers performed static read-only review. The lead ran existing overlap scheduling tests:
53 passed in6.88s on CPU. That does not close current-source capture, formal H800 replay,
numerical thresholds or MG. All implementation conditions remain open in their owner tickets.

## Original AGY report

The following feedback is retained separately from the lead's disposition above. Original bytes
SHA256: cc6fc10a057bfa37b3a80a2528fc3d8f80bdadcd42fd7c203192adc1e711cb44.

独立只读核验结论：**REQUEST_CHANGES**（[proposal.md](file:///data/ycfeng/tmp/trace-fidelity-tickets-20261207/proposal.md#L1-L16) 整体架构正确，按下列 4 项最小代码级修正直接落票即可采纳执行，无需再做偏好讨论）。

**五项独立判断：**
1. **`Phase M -> MG -> Phase C`：** 方向正确，覆盖 CP 关闭下的 DP/EP/PP/TP 与 overlap，修正了 [check_progress_2026-12-07_wave0_wave1_resume.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/check_progress_2026-12-07_wave0_wave1_resume.md#L51) 的顺序倒置；未提交的 [context_readiness.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/context_readiness.py) 仅在 `context_operands=True` 时被 [analyze_target_dense_q6.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/analyze_target_dense_q6.py#L541) 加载，暂存 Phase C 安全。
2. **拟新增票 `09/10/11` 并行与独立验证：** 当前存在 B1/B2 共享文件写冲突与旧输入硬编码，修正后可安全并行准备。
3. **拟新增票 `12 (MG)` 门禁有效性：** 当前存在 B3 源码漂移静默放行缺口，补上代码级校验后才是真硬门禁。
4. **[05-long-cp-fit-and-pilot.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/05-long-cp-fit-and-pilot.md#L51-L68) 拆分为拟新增子票 `05a/05b/05c`：** 已消除 [06-long-te-control.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/06-long-te-control.md) 与 [07-long-cp2-qualification.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/07-long-cp2-qualification.md) 对 `05b` 传输价格的假循环，但需按 B4 补齐正式 GPU 准入边。
5. **真实 source closure 与 `5%/10%` 阈值：** `5%` compute / `10%` step（[requirements.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/requirements.md#L56-L66)、[target_dense_timing_matrix.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_timing_matrix.py#L793)）及 `11` 的 `formal_timing_fidelity=false` 未被放宽；source closure 需按 B3 补漏。

**Blocking 问题与最小修正：**
1. **B1：`09/10/11` 共享文件碰撞及 `11` smoke 微批配置冲突**
   - **路径行号：** [proposal.md](file:///data/ycfeng/tmp/trace-fidelity-tickets-20261207/proposal.md#L8-L9)；[simulate_trace_step.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/simulate_trace_step.py#L140-L186)；[analyze_target_dense_q6.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/analyze_target_dense_q6.py#L599-L629) 与 [#L1166](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/analyze_target_dense_q6.py#L1166)；[submit_target_dense_q6_analysis.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py#L72)；[run_target_full_profile_fake.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/run_target_full_profile_fake.py#L142-L179)；[target_timing_cases.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_cases.py#L286-L311)；[target_dense_residuals.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_residuals.py#L316-L324)。
   - **触发条件：** `11` 与 `09/10` 并发改动仿真入口，或 `10` 为 overlap 用例接入 native residual 策略。
   - **证据：** `09/10` 正式 Q6 调用并哈希绑定 `simulate_trace_step.py`；`run_target_full_profile_fake.py:143` 仍写死 `microbatches=1`（与第 179 行多微批断言矛盾）；`analyze_target_dense_q6.py` 缺 `--native-residual-policy`，迫使 `09/10` 同改 `target_timing_cases.py`。
   - **最小修正：** 将 `simulate_trace_step.py` 修复与 `--native-residual-policy` 文件参数并入 `09` 的 shared source candidate 里程碑；`10` 仅写独立策略 JSON；`11` 在 `run_target_full_profile_fake.py` 传入真实 `expected["microbatches"]` 与 overlap 参数。
2. **B2：`09` 修 D1 后 `dense` 仍硬编码历史旧采集**
   - **路径行号：** [target_dense_timing_matrix.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_timing_matrix.py#L558-L603)；[analyze_target_dense_q6.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/analyze_target_dense_q6.py#L1254-L1265)。
   - **触发条件：** `09` 修改 [core020_capture.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron/profiler/core020_capture.py#L674-L699) 修复 D1 后重验 `dense`。
   - **证据：** `case=="dense"` 忽略 `--native-marker` 强制读取含 D1 缺陷的旧 `20261118ac`/`20261119dw`，且第 602 行 `admission_capture_is_current` 不校验 `True`。
   - **最小修正：** `09` 允许 `dense` 显式绑定新 `native_marker`/当前源码前置输入，并强制校验 `admission_capture_is_current is True`。
3. **B3：`12 (MG)` 缺代码级阻断且现有闭包漏扫**
   - **路径行号：** [target_dense_timing_matrix.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_timing_matrix.py#L180) 与 [#L240-L245](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_timing_matrix.py#L240-L245)、[#L335-L351](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_timing_matrix.py#L335-L351)；[submit_target_dense_q6_analysis.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py#L99)；[submit_target_full_profile_fake.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_target_full_profile_fake.py#L47-L64)；[core020_capture.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron/profiler/core020_capture.py#L29-L47)。
   - **触发条件：** 采集后或 Phase C 期间修改本仓 profiler/harness/simulator。
   - **证据：** `_EXTERNAL_IMPORTS` 跳过 `'megatron'`/`'src'`（漏扫 `megatron-sim-engine/src/core/*` 等，`submit_target_full_profile_fake.py` 漏绑仿真器与顶层加载的 [cp_primitives.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron/profiler/cp_primitives.py)）；`target_source_drift()` 仅拦截 `TARGET` 漂移，把本仓改动记为非阻断 `harness_source_drift`。
   - **最小修正：** `12` 补齐 `megatron/profiler/*`、`megatron-sim-engine/src/**` 与共享 harness 闭包（排除 [target_timing_resource_approvals.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_resource_approvals.py#L1-L3)），并在 Phase C 入口对 MG 清单做 fail-closed 强校验。
4. **B4：`05a/05c` 到 `06/07` 正式 GPU 阶段的准入边未写明**
   - **路径行号：** [proposal.md](file:///data/ycfeng/tmp/trace-fidelity-tickets-20261207/proposal.md#L11-L12)；[target_timing_admission.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_admission.py#L101-L105) 与 [#L180-L198](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_admission.py#L180-L198)。
   - **触发条件：** 未完成 `05a` MG 源码刷新或 `05c` 对应 `plan_sha256` 登记即提交 `06/07` GPU 阶段。
   - **证据：** `require_staged_budget()` 强制匹配每阶段 `plan_sha256` 与 `source_sha256`。
   - **最小修正：** 明确 `12 -> {05a, 05c, 06, 07}` 适用于 CPU 准备；正式 GPU 提交遵循 `12 -> 05a -> {06, 07, 05b}` 且各阶段经 `05c` 按 `plan_sha256` 逐阶段放行后汇入 [08-long-cp2-prediction.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/08-long-cp2-prediction.md)。

**验证边界：** 本次仅静态只读核查本地提案、任务文档（参见 [plan.md](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/plan.md#L1-L120)）与源码，未执行任何编辑、commit/push、GPU/RJob、云端读写或额外委派；Claude Code 因 `frontier_llm` 阻断已按指示跳过，不声明 CC 同意。


## Ticket11 scheduler and native original-record integration follow-up

Reviewer: independent read-only agent Confucius, diff fromf22ffc7. Inspected the engine no-pipelining dispatch, actual offline consumer, new scheduler regressions, affected overlap/full-profile tests, native timing original-record input binding and frozen layout release. The concurrent Dense preparation implementation was excluded. No actionable P0/P1/P2 correctness finding was reported.

Independent verification: consumer/native101 passed in6.39s; engine59 passed in0.60s. Actual original-record preparation succeeded in memory for expert_replicas, tensor_parallel and dense_overlap with original input paths and new output paths. Dense overlap froze65/65/1/1 buckets byrank. Independent replay of all four retained full-size inputs reproduced the reported refusals; original hashes were unchanged, and no missing metadata was silently accepted as zero-byte communication.

Evidence during review: `/data/ycfeng/tmp/yc-ticket11-readonly-review-20261207-a/pytest.log`, `pytest-engine.log`, and `retained_trace_results.json`. This is CPU/source correctness evidence only; native timing and formal5%/10% qualification remain open. Prior AGY corrective conditions remain adopted; CC remains skipped/incomplete after its provider safeguard_stop, with no retry or successful CC approval claimed.

- `pytest.log` SHA-256: `5c6d8572ef320bb0e40df5fa14821cda22c1c2fe4c54e9896f98ff9a45d564ee`.

- `pytest-engine.log` SHA-256: `713711cc8b6fb07e67bd581ced8a1cd58764383d1dd4c89003cde1c1d6c8b941`.

- `retained_trace_results.json` SHA-256: `84556867bae7ca6986961ce0819d864b597b8dd22120053681a949b818b6146f`.
