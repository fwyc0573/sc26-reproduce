# Phase M shared SOURCE CANDIDATE independent review — 2026-12-07

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Confirmed the missing os import blocks the required Ticket10 operand producer; narrowed readiness to the verified shared code milestone and recorded the deferred repair without changing active pins. |
| 2026-12-07 | Independently verified the necessary shared code milestones, current source identities and retained integration evidence; recorded candidate readiness and outstanding numerical/input/budget limits. |

**结论：Ticket09 criterion 5 的必要共享 CODE milestone VERIFIED；Ticket10 actual input producer readiness BLOCKED。** 审查对象为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`，commit **`c8738a4296be5d992ffdc2c4637fa18fb03157aa`**。19 个变更共享组件及 supporting capture/simulator pins 可作为最小 SOURCE CANDIDATE 代码记录；该 subset 未发现阻断项。新确认的 overlap operand producer 缺少 `import os`，使真实必需 CLI 路线失败，因此撤回对整个 Phase M source readiness 的无条件 READY 表述。此缺陷不否定已经验证的 shared code milestone，但不能通过排除未变更文件来忽略。09/10/11 仍为 in-progress，MG 未成立。

审查依据为当前 `requirements.md` D1–D3、`plan.md` authoritative dependency/ownership、`tickets/09-legacy-non-overlap-simulation.md` criterion 5 和 Ticket11 code milestone。依照已接受的 requirements/plan 和本次 lead 审查边界：完整 numerical matrix、整个 B.4 smoke、可选 CP-only 工作和 Ticket12 actual-reachable MG manifest 均不是本 milestone 的前置条件。

## 必要行为与当前源码

| Component | 已核对的必要行为 | 支持证据及当前身份 |
| --- | --- | --- |
| Shared allocation routing / operand identity | 五个 Phase M cases 均注册为 operational evidence；未知 versioned route 拒绝；只有相关 recording cases 需要 operand-pilot receipts。Dense 读取真实 business/qualification schema。缺 overlap residual policy 继续 unqualified。 | `test_report_2026-12-07_ticket09_allocation.md`；647-test integration 和当前 543-test suite；`target_timing_cases.py` 自 f22ffc7 未变，matrix 的后续 preparation 改动由 d723a83 和当前集成覆盖。路由不产生 elapsed bounds。 |
| D1 optimizer identity / downstream grouping | 两个 reset 使用现有 timed/operation 生命周期；每 measured step 保留 reset/reset/update 三条独立 CMD、完整 UID；逻辑 update 仍为 1。matrix count=3，Q6 按该实际宽度分 step；两个 scalar consumers 选择实际 update 并核对 UID。 | D1 report 的 55 capture tests、16 pinned-target CPU cases、80 downstream checks、479 affected checks，以及 native-reference report 的 647 integration；capture、Q6 grouping、两个 scalar consumers 与 f22ffc7 字节相同。修复轮数仍为 1/2，CPU hook 测量不证明 GPU 性能改善。 |
| Explicit native policy / fresh marker / current capture | `--native-residual-policy` 经 plan 进入 analyzer；policy 文件及 source digests 被冻结。fresh Dense/legacy-overlap native marker 沿 producer、release、analysis 传递；当前 capture/CMD pins 必需，已有 CP pin 也核对并进入 worker manifest。Dense preparation 逐次核对 capture/simulator 实际 bytes，消费方要求当前 capture identity。 | `test_report_2026-12-07_ticket09_native_reference.md` 的 647 integration、后续 228 input/reference checks；Dense independent F1 修复的 17 checks；当前 543 覆盖 identity/matrix 路径。analysis/policy sources 自 f22ffc7 未变；native producer 自 317b56a 未变；Dense preparation producer/matrix 自 d723a83 未变。当前 read_preparation 与 manifest mutation refusal 已静态核对。 |
| Ticket11 ENGINE CODE | 实际 no-pipelining 路由复用 queue scheduler；保留 microbatch/trigger UID、三 optimizer CMD；finalize self-launch 与 async wait 完成；检查 logical ranks 及 pending queues。缺历史 collective metadata/wait semantics 继续拒绝。 | `test_report_2026-12-07_ticket11_offline_smoke.md` 的 202 affected checks；lead 215 checks见 `progress.md` 的 Ticket11 engine integration verified，independent 160 checks见 `review_2026-12-07_vertical_tickets.md`；engine/entry 自 317b56a 未变。独立重算该报告 48/48 supporting pins（含 29 simulator pins）全部匹配。ENGINE CODE milestone 已满足；fresh full-size acceptance 仍开放。 |

没有将上述历史 test counts 相加，也没有把 543 当作覆盖全部 D1/engine 行为的单一 suite。647 的 **20 deselections** 明确来自在 baseline 5b9b3bb 也复现的旧 fake-policy source refusals；这些不是 PASS。当前 543 suite 没有 deselections。

## F1 — Ticket10 required native operand producer is blocked

`tests/integration/megatron_fidelity/submit_target_overlap_operands.py` 顶部只有 argparse/datetime/json/Path 等 imports，没有任何 `os` binding；`main()` 的 release 分支 **line361**、submission/dry-run 分支 **line374** 都访问 `os.environ`。`--plan-only` 在 lines356–359 提前返回，所以1848-pin planning成功不能证明真实CLI可运行。真实submission先过lines372–373的staged budget，然后必然在374发生 `NameError: name 'os' is not defined`；`--dry-run`跳过budget仍失败；release分支在361同样失败。这是程序错误，既非 numerical FAIL，也非单纯缺input/budget。

Ticket10要求各case自己的native buckets/operands/source identity；其当前Qwen `expert_replicas_overlap` 路线在 `test_report_2026-12-07_ticket10_residual_preparation.md` section10明确依赖该producer、current1 CPU record及后续qualification。故**实际必需producer route BLOCKED**，不是可选CP-only问题。它未出现在19 changed files中且与baseline5b9b3bb字节相同，不能据此声称整条路线ready。当前SHA-256为 `871bbeaceb67c58128507726b3744aa316ff9d0e07d86bc390d8ffdecbf291b8`；informational100-file proposal已包含它，digest匹配只能证明身份，不能证明行为。

独立核对方法为 `nl -ba .../submit_target_overlap_operands.py`、`rg -n '\bos\b' .../submit_target_overlap_operands.py`、Python3.10.6 AST检查顶层bindings，并单独compile/eval `main()` 的两个原始 `os.environ` AST expressions；两处均得到上述NameError。仅隔离表达式复现，没有调用真实submission、platform imports、budget或完整CLI；真实CLI后续行为依据明确控制流和Ticket10已发布finding判定。

**必要修复与时序：** lead已明确该source被active broad CPU manifests固定，因此本轮保持原字节。等相关freeze release后由owner添加一行 `import os`；以现有planner/admission条件做最小CLI seam验证，确认plan-only、dry-run/submission及release不再因未绑定os失败，且验证不触发未经准备的平台写入。无需新full suite或generic tooling。保留原run/source maps及wrapper verdict；修复后为受影响producer/plan重新绑定source identity，不能仍把c8738a4旧hash标为修复后的来源。该producer repair是使用实际Ticket10路线前的必需动作，不能仅等待更多数值或绕行隐藏CLI；共享19组件candidate记录可先独立发布并显式携带此BLOCKED项。

## 直接重开的本地证据

本次进行源码、Git history、已发布报告、指定 snapshot、本地日志的只读核对及上述两个无副作用表达式复现；未运行pytest suite、平台/外部 reviewer CLI、GPU、SSH或cloud scan。使用 `python3 -B`（Python 3.10.6）的标准库 hashlib/json/XML 读取；既有集成环境为固定 Python 3.12.13。

- 精确源码选择：`git diff --name-only 5b9b3bb..c8738a4 -- megatron/profiler megatron-sim-engine/src/core/simu_engine.py tests/integration/megatron_fidelity`，仅取 `.py` 并排除 `target_timing_resource_approvals.py`，得到下表 19 files；逐文件 SHA-256 和 `git show c8738a4:<path>` 对比 **19/19 MATCH**。逐文件与 f22ffc7、317b56a、d723a83 比较，支持上表的源码延续关系。
- 当前 543 原件：`/data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/pytest.log`，SHA-256 `a6b4437e28686b20c110440c7535e4396b61a6b0456495fc0e8881a26b3d7176`；`final/junit.xml`，SHA-256 `0cc2b93ff48e17e94f42289b4a437f5981d8cc09b17ba03b24fe02e3d113c584`。与已发布 measurement report 摘要一致；实际 **543 passed / 19 warnings / 133.65s**，JUnit **tests=543, failures=0, errors=0, skipped=0**。精确执行命令沿用 `test_report_2026-12-07_phase_m_allocation_measurement.md` 的 Lead integration result，不再重跑。
- Measurement adapter 的 producer/worker/test 三个最终 SHA 与 `review_2026-12-07_phase_m_allocation_measurement.md` 全部匹配，F1/F2 维持关闭；Dense producer SHA 与 independent F1 修复报告匹配。
- Ticket11 已发布 48-pin table 全部可读且 SHA 匹配，包含 `core020_capture.py`、`cmd.py`、`core020_process_groups.py`、实际 supporting `cp_primitives.py` 和 simulator dependencies。另读现存 `target_full_profile_fake_submission_20261207m3_gpt175b_rank0.json`：**48/48 MATCH，freeze_released=false**。这只是本地 source readback，不推断 job/platform 状态。

## 最小 candidate 记录

建议记录 **commit c8738a4 + 以下 19 个 changed shared component hashes + 已有 Ticket11/capture supporting pins 的报告引用 + F1 required producer BLOCKED 的明确限制**。这些组件覆盖 capture/probe、allocation/matrix/preparation、native/reference/policy、scalar/Q6 consumers 和 simulator/B.4 entry/worker。Supporting pins 保留 `cmd.py`、`core020_process_groups.py`、实际引用的 `cp_primitives.py` 及既有 29 simulator pins；无需在本报告重复 48 行。

Lead 的 `/data/ycfeng/tmp/phase-m-source-candidate-20261207/proposal.json` 100 repo + 3 upstream pins 在本次读取时均匹配，但它只是保守信息快照。它没有列出下表中部分 worker/scalar/probe 文件，因此使用 commit 与下表即可明确本次组件身份；这不是要求扩建该 proposal、引入 manifest schema 或运行新的 closure 工具。可选 CP-only budget/late-peer imports 的有无或完成状态不构成 candidate 条件。Ticket12 仍拥有完整 actual-reachable MG manifest。

| Changed shared source, relative to worktree | SHA-256 |
| --- | --- |
| `megatron-sim-engine/src/core/simu_engine.py` | `3aa4cb3e7014b1ab83caa625d54c48fdbab4ef2ba4febe218b0f25afe84a7ea7` |
| `megatron/profiler/core020_capture.py` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` |
| `tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py` | `72449f528ac7f77f4ac7202d91c8f0354562bf185ad8675cab1f52a311a875c4` |
| `tests/integration/megatron_fidelity/analyze_target_dense_q6.py` | `c9c9ced4a66bcbf7353d369848902c8df24aef8219e7ca0b8ec8247d9cba7852` |
| `tests/integration/megatron_fidelity/compare_native_cmd_activity.py` | `b8ecfce29072c5b6fae9f732966489dc7aac8229634d9b01aff0142a0f1be520` |
| `tests/integration/megatron_fidelity/compare_native_event_activity.py` | `b597b99898bcf9c1497912f415744306854a1fd367fad9982f191a0ddb5736dd` |
| `tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py` | `1a5f042bb792729d3a975e8b93fe2bc2f8ee2cd0e96b28daa15cc94da7b30561` |
| `tests/integration/megatron_fidelity/prepare_target_dense_timing.py` | `72d7607536fc1bfcdf5b23a230ab6be724a72c4b1888018d8534b920117d74ba` |
| `tests/integration/megatron_fidelity/probe_target_capture.py` | `fc2b53916e7a39ad9c7db0f84df68b49d02a2ba1523feb98dbb1f03d7bcaf912` |
| `tests/integration/megatron_fidelity/run_phase_m_allocation_measurement.py` | `62dddb11841f451f8e81c4ada06662a35cf08c291a20921520028e1cf2081883` |
| `tests/integration/megatron_fidelity/run_target_dense_preparation.py` | `e32e9efae75e46fe04e09ef9a6eab6bace401372d611fb5252cb07c5bee187f3` |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py` | `351022423b696801625e60dd172efa6a7166514ee6b6009d8f53433d37cd8c0a` |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | `1fec58af246d9c5903db46ba5d3b7a1677b44372cd3e932c7378351c899272cd` |
| `tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py` | `b102b7b59904a6b6a90a6491d1ff70145e2e6fb0dad04c765579ecf325624678` |
| `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py` | `556a0978eb5510b724675915809f0fc3b212bbb2b76619ab8d08af0e5ed2f660` |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | `ca4f76d149551b0f76693bf43b15cc18057d3213c7d863333f4f7d7005112beb` |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | `96a7113cd107501c4edc91c12dc228eab72369e6d9f0e4e2d84681cd708e6b43` |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9` |
| `tests/integration/megatron_fidelity/target_timing_release.py` | `7598e9cedf6ca4b1652232fe56989621876b38ae0fb0cd79c67598431398d54a` |

预先存在的未提交 `context_readiness.py` 改动不属于此候选组件集合，也没有被本 reviewer 编辑或视为本次验证通过。并行修改的 task records 保留原状。审批表不在上述 19 个组件 hash 中；实际运行仍须核对自己的 exact plan、source pins 和 staged budget，不能因此忽略审批表的真实变化。

## 尚未完成的 numerical / input / budget 工作

1. **Numerical：** 历史 Qwen Q6 保留 FAIL，历史 active_on_nvtx **240/240 NOT_RUN**；既有 TP step error **+12.565%..+19.094%** 未被本审查修正。当前源码还需各 case/all ranks 的完整 **5 warmup / 10 measured / 3 repetitions**，compute total/F/B/optimizer <=5%、step <=10%；只有原先明示的 D1 stage0 peer-wait admission 例外可按同 run attribution 保留。Numerical FAIL 不能称为 PASS，也不否定已验证的 candidate code milestone。本次无新增 predicted/actual pair，绝对/相对误差不可报告；actual=0 时 relative error undefined。
2. **Inputs：** 首先受F1 missing-import producer缺陷限制；仅补预算不会修复该CLI。Dense 的真实 current-source 四 rank preparation/admission 与 fresh native/fake evidence、Qwen qualification/replay 的实际完成/来源、overlap case-bound residual evidence 均须各自成立。两个既有 Qwen CPU plan 已记录 `target_timing_resource_approvals.py` 在提交后变化；不能改原 manifests 或把 wrapper source verdict 标为 PASS，必须分开核对真实 qualifier dependencies/content 和 terminal report。此问题限制输入证据使用，不是当前必要共享源码缺陷。
3. **Budget：** 发布记录仍为 Phase M production bounds **0/128**，按 case 为 **16/32/32/16/32** 个 strict/repetition units。Diagnostic adapter 不产生 operational upper bounds；已注册 Dense diagnostic 的 105 min / 16 GiB caps 也不是 formal measured bounds。任何测量仍须 exact prepared inputs、实际 staged admission 和既有 aggregate <=8 H800 限制，candidate 不替代这些条件。
4. **Ticket11 / MG：** 四个 retained full-size inputs 仍因 metadata/semantics 不足被拒绝；fresh compatible GPT175B/Qwen3-A30B stage0/last-stage capture/replay、whole Ticket11 completion 和 09/10 数值矩阵均开放。之后才是 Ticket12 independent Phase M gate/source freeze；本报告不授予 MG 或 Phase C formal acceptance。

自检（check-progress，本次bounded review window）：必要shared subset核对PASS，Ticket10 required producer BLOCKED，本报告交付PASS；D1–D7 CLEAR，S1–S6未发现需要改验收或依赖边的缺陷，F1由既有Ticket10 native-capture criterion拥有。停止新suite、generic closure tooling及optional CP调查。下一步：1）lead发布带F1限制的最小shared CODE candidate记录；2）等待受影响active manifest release，owner修复producer import并做最小CLI验证、重新绑定受影响计划；3）按各自inputs/budgets继续09/10与11fresh smoke，不以whole numerical/B4 completion阻塞code milestone。本报告是reviewer唯一写入文件，未修改active pins、审批、源码或ticket状态，未commit/push。


## Lead adoption

Lead adopts the verified19-component CODE candidate atc8738a4with the hashes and supporting references above. This publishes Ticket09criterion5's shared source candidate milestone only. The required Ticket10producer F1 remains a real open blocker and must be repaired/verified before that producer runs; candidate publication grants no exception. The original D1 performance/numerical/input/budget conditions and Ticket12MG remain open. Later changes to these shared component bytes require affected verification and a new candidate identity.
