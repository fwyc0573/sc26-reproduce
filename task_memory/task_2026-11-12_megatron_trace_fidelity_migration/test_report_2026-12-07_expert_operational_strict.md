# Expert rank0 strict operational diagnostic preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Preserve expert1 pre-spawn failure; record authorized two-mount prepare fix, actual SDK checks, focused regressions and corrected expert2 execution. |

[Original Request] Execute the adopted content-only operational route using the existing prepare/execute, with consolidation production source read-only and all1858 active pins preserved: full15 steps,1H800/codesign,105minutes/16GiB output,attempt0,no replacement,aggregate GPUs<=8 alongside separately owned Dense4. Stop on schema/budget blockers without production repairs.

**Result: BLOCKED before platform or GPU submission.** Existing preparation and check_plan passed. The exact approved budget passes the unchanged budget-document validator, but actual require_staged_budget rejects it with `No unique registered staged budget approves this prepared allocation`. The registry currently contains five other budgets and no matching plan digest.

| Check | Actual result |
| --- | --- |
| Full strict protocol | PASS:1 child,rank0,15 recorded steps,5 warmup/10 measured; no pilot or truncation |
| Content-only input | PASS:fresh qualified report bound directly; original successful owner retained;fresh_qualification_release_asserted=false |
| Prepared plan/source check | PASS:1730 pins;check_plan matched;all diagnostic sources unchanged |
| Duplicate owner/output check | PASS:no existing Phase M expert rank0 strict owner;new plan/receipt/business/journal paths absent |
| Active source freeze | PASS:1858/1858 unchanged before and after;no registry/source edits |
| Budget document | PASS:1H800/8CPU/128GB;105GPU-min/840CPU-min;16GiB;attempts[0];replacement_authorized=false |
| Actual registered budget gate | BLOCKED:no exact registered entry |
| Platform/admission/submission | NOT_RUN:gate fails first;no job/UID/worker or launcher created;no attempt consumed |

The existing registry is `tests/integration/megatron_fidelity/target_timing_resource_approvals.py:3`. `_budget_registry()` at `target_timing_admission.py:55` imports only that table; `_registered_budgets()` accepts only its registered digest/path pairs. `require_staged_budget()` requires one exact canonical-plan match at lines191–196. `submit_target_native_timing.execute()` calls it at lines160–161, before GPU accounting, reservation, publication or spawn. Registering this new budget requires modifying that production registry, which is outside this execution's explicit read-only-source scope. No substitute registry or in-memory approval override was introduced.

Prepared actual plan: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_prepared.json`

Approved exact budget, not registered: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/resource_budget_phase_m_measurement_20261207m1expert1_rank0_strict.json`

Machine-readable preflight and required registry entry: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_preflight.json`

Raw CPU log: `/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/preflight.log`

The execute-owned final plan and receipt remain absent. After the registry-scope blocker is resolved, use the unchanged exact staged approval and `prepare_phase_m_allocation_measurement.execute`; it must perform live aggregate GPU admission before submission. This preflight does not claim Dense4 concurrency admission or reserve GPU capacity. The current storage allowance needs live per-allocation output monitoring, and the existing elapsed watchdog is measured from first-observed Running with queue time excluded.

CPU command: `env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -`;Python3.12.13. The inline check used the existing prepare_plan,check_plan,_validate_budget_document and actual require_staged_budget. No qualification/tensor replay,cloud or platform API was run. Original wrapperFAIL and content-only disposition remain unchanged;formal_eligible=false. No commit/push or background process.

Check-progress self-check: the authorized preparation is complete;execution is blocked by the sole registered-budget gate. Stop here without changing production or adding another submission mechanism.

## Approval-entry concurrency precondition

The follow-up permits adding only the exact budget entry after confirming the approval module is absent from both original CPU source maps. Direct local reads falsify that condition; no registry edit or submission was made.

| Original plan | Source count | Approval module pin | On-disk owner receipt |
| --- | --- | --- | --- |
| `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tensor_parallel_qualification_20261207m1qualification1_refresh_plan.json` |1723|`f71e5278efd03fa81109d91c32d560fbed19c7fdda1e6692598c90ba4e9a5bde`|`exp-1207-133011-221429`;Failed,freeze_released=true,source_hashes_unchanged=false |
| `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_qualification_plan_20261121b3inputsb.json` |1858|`8a01462c772ffbf9a880ba3b0cedd029a553e74943ad74445956e841b77bd77b`|`exp-1207-153626-203347`;freeze_released=false,no terminal recorded |

Both maps contain `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_resource_approvals.py`. Current module SHA256 is `8a01462c772ffbf9a880ba3b0cedd029a553e74943ad74445956e841b77bd77b`, exactly matching the unreleased overlap map. Adding an entry would change that pinned byte identity. The diagnostic adapter's own explicit discard at `prepare_phase_m_allocation_measurement.py:147` does not alter either original CPU map. Original TP drift is pre-existing and is not repaired or resealed here. These are local receipt observations, not a new live platform-status query.

Exact evidence: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_approval_freeze_check.json`; SHA256`1c2e7bdd5d02af91c0acaef09f577c33d343b4c471e2ac68a9231a27f22d3301`. Raw log: `/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/approval_freeze_check.log`. Existing expert prepared plan/budget remain unchanged and unregistered. No progress/checkpoint, production source, original map or receipt was edited. No submission attempt was consumed; no process remains. Resume only after Lead resolves the original owner/source-freeze condition, then use the existing exact registry/admission path. Expert1+Dense4 would request5GPUs; actual live aggregate admission remains mandatory and was not run.

## Exact registration and original executor launch

At2026-12-07 16:00HKT Lead confirmed the original overlap CPU owner had completed and explicitly authorized sequencing the new exact entry. Original overlap receipt now records Succeeded,owner_exit_code0,source_hashes_unchanged=true,freeze_released=true. TP failed wrapper remains unchanged. After reading the current module immediately before writing, added only expert budget entry `ec7bb94a00df40da3e7a3dfc659a7c316b16081d5aa1167f489e6117ee401127`;all five earlier entries were preserved. Registry SHA changed from `8a01462c772ffbf9a880ba3b0cedd029a553e74943ad74445956e841b77bd77b` to `a8a5c6bc663ab89adde8f133fc3645fdac92931b1b762e0a0f8ff1d836d9ef33`. Lead was notified immediately after insertion;this agent will make no further registry edits.

Actual `check_plan` and `require_staged_budget` passed. Registration proof:`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_registration.json`. This diagnostic plan has1730pins and explicitly excludes the approval module;the original1858-pin historical map is preserved as released evidence. Other original job sources remain frozen throughout this new strict owner.

Started the unchanged `prepare_phase_m_allocation_measurement.execute -> submit_target_native_timing.execute` locally in live session63773/PID3806769 at16:00:54HKT using personal RJobBackend,Python3.10.6. Worker remains the original mounted Python3.12.13 environment selected by the frozen recipe. Raw log:`/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/launcher.log`. Exact staged budget readback passed;the existing executor is performing live GPU admission. No new submission controller or CPU qualification was created. Mutable execution summary:`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_execution_status.json`. No lead progress/checkpoint was edited.

## Actual pre-submit SDK gate failure

**FAIL before spawn; no GPU job or consumed submission attempt.** Launcher63773/PID3806769 returned1. Its last SDK log is16:01:33HKT;the traceback ends at `submit_target_native_timing.execute:182 -> verify_staged_config:274` with `RJob configuration differs from staged budget`. All four execute-owned plan/receipt/business/journal paths remain absent;there is no job/UID/worker/terminal state. No duplicate submission was attempted. Raw launcher log:`/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/launcher.log`;SHA256`e9240485ac14299e0143e76bbb09eeda49bcf1b18f305d60adda9db1d2464412`.

One CPU-only reproduction used the actual `ResourceConfig.__iter__`, `RJob` serialization, `verify_staged_config` and `verify_staged_serialized_resources`,without calling execute/accounting/client/spawn. Base config passes. The iterator adds `juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant` before yielding;the prepared plan/budget declare only `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`. **Only mounts differ**;CPU8/GPU1/replica1/memory128GB/image/tags match. Expanded config fails with the same error,and final serialization fails `Serialized cloud mount differs from staged allocation`. The serialized JuiceFS annotation contains both exact mounts. Evidence:`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_sdk_mount_mismatch.json`;SHA256`f5d583c2ad36b07123729aa37752aa526f75c87cd9bf0fdfd5b4dafbd1f788ed`. Raw reproduction:`/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/sdk_mount_reproduction.log`.

The reproduction command used `env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=/data/ycfeng/steptron SIMULATOR_HARDWARE_TYPE=H800_SXM STEPMIND_BACKEND=rjob timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -B -` with an inline script constructing the exact executor resource configuration and serializing it locally. Python3.10.6. This was not a second submit or qualification replay.

Post-failure source check:1730/1730 original diagnostic pins match;prepared plan and budget remain unchanged. The approved registry entry remains registered and unconsumed. No prepare/worker/validator repair,budget mutation,plan-only extra mount,fallback or retry was made. Because `check_plan` reconstructs the current only-codesign plan,any future fix must address the actual prepare mechanism and then reseal/review the exact new plan/budget;silently appending a mount cannot satisfy that contract. Lead was notified of the exact SDK issue for the separately prepared overlap strict route. No lead progress/checkpoint was edited.

Final execution summary:`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_measurement_expert_replicas_20261207m1expert1_rank0_strict_execution_status.json`. There is no surviving launcher or owner created by this attempt. Check-progress self-check:preparation/registration and one real executor attempt are recorded;the next action is the explicitly identified SDK-plan contract correction under Lead ownership,no additional investigation or submission. Original CPU wrapperFAIL and diagnostic-only scope remain unchanged.

## Authorized corrected preparation and expert2 execution

The user authorized the minimal production fix in `prepare_phase_m_allocation_measurement.py` and its existing focused tests after confirming the original consolidation CPU readers had released. The prepare module now declares both the existing codesign mount and the SDK-required tenant mount before plan/budget sealing. `check_plan` reconstructs that same list. The SDK keeps the declaration unchanged; no validator, qualifier, case registry, count, protocol or submission mechanism was changed. SDK has no exported complete-mount constant: its required tenant literal is local to `ResourceConfig.__iter__`. The new declaration follows the inspected exact SDK value. Cloud reads/writes remain confined to the personal codesign subtree.

Production scope: `tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py`; focused regression scope: `tests/unit_tests/profiler/test_phase_m_allocation_measurement.py`. Lead exclusively owns the two new budget entries and preserved all older entries. This agent made no new registry write. No progress/checkpoint, target_timing_cases, qualifier, original plan/budget/failure or isolated Dense source was edited; no commit/push.

| CPU check | Observed result |
| --- | --- |
| Old implementation, new two-mount assertions | 10 failed as expected,46 deselected,10.26s; five cases x strict/rep0 |
| First complete run with60s outer limit | exit124 after30 progress marks; no final verdict; retained as incomplete |
| Complete focused module | PASS:56 passed in103.33s,exit0 |
| Real ResourceConfig base and iterator-yield checks | PASS:exact two mounts,CPU8/GPU1/replica1/memory128GB/image/H800 |
| Real RJob serialization and staged resource validation | PASS:the exact two JuiceFS mounts are serialized; missing tenant negative control rejects |
| Actual fresh plan reconstruction and sources | PASS:check_plan and1730/1730 current hashes; only prepare source differs from old diagnostic map |
| Preserved bytes | PASS:old prepared plan,budget,execution failure,SDK reproduction,raw old logs and qualifier/case sources match pre-edit hashes |
| New output ownership | PASS:exact new personal-cloud directory absent before launch |

Production prepare SHA256:`039daa20c0d3f502569db9d5abbd3e4d68571718a65c5b01e8835ee95aa3e911`. Source is frozen after the56-pass result. Fresh marker:`20261207m1expert2`. Prepared-file SHA256:`ea8236bc1bd339fd5e9aec21076303d584280df20b8508ff1041e6a855324373`;canonical plan SHA256:`5dd02f91c914d6f05124f96ccbfe23e79d757c5b290ac2068e95379a7c6602f3`;new budget SHA256:`f64160cee257fb74383224084a3bdda86f688479d2022bd52aa5db046013c21f`. The new budget preserves1H800/codesign,8CPU,128GB,105-minute first-observed-Running cap,16GiB output,attempt0 and no replacement. Its fresh authorization does not consume or overwrite the unused old pre-spawn budget. Aggregate live admission remains the existing executor's gate; reported Dense4+Expert1+Overlap1 is a planned6GPU combination,not yet an observation of actual placement.

Exact corrected artifacts,under this report's directory:

- `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_prepared.json`
- `resource_budget_phase_m_measurement_20261207m1expert2_rank0_strict.json`
- `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_sdk_preflight.json`
- `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_execution_status.json`

Raw scripts/logs live at `/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/`: `prepare_mount_corrected.py`, `sdk_mount_corrected_preflight.log`, `test_mount_red.log`, `test_mount_green.log` (incomplete), `test_mount_full.log`, `mount_fix_preserved_hashes.json`, `corrected_output_stat.log`, `execute_expert2.py`, `launcher_expert2.log`. The execution script calls the unchanged existing prepare.execute/native.execute only;it introduces no controller or alternate admission.

Exact CPU commands:

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp timeout 240s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest tests/unit_tests/profiler/test_phase_m_allocation_measurement.py -q --basetemp=/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/pytest-mount-full
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=/data/ycfeng/steptron SIMULATOR_HARDWARE_TYPE=H800_SXM STEPMIND_BACKEND=rjob TMPDIR=/data/ycfeng/tmp timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/prepare_mount_corrected.py
```

Regression interpreter:Python3.12.13. Actual SDK/launcher interpreter:Python3.10.6. The SDK CPU check explicitly prohibited requests network access and made no client/spawn calls. Actual launch uses personal auth from the existing `rjob_env.sh`, `STEPMIND_BACKEND=rjob` and the existing executor. Lead confirmed new registration before launch. Launcher session18833 is retained;its exact owner/terminal outcome will be appended after the receipt appears. No duplicate attempt is authorized. Diagnostic scope remains `formal_eligible=false`,`formal_accuracy_passed=false`,`fresh_qualification_release_asserted=false`;original wrapperFAIL is preserved.

## Actual corrected owner

Created once at16:13:29HKT:`exp-1207-161329-941694`,UID`c7f46228-7f64-4a38-924d-64807ba94230`,creator`i-fengyicheng`. Personal API16:14:16HKT confirmsRunning/restart0 on `gpu-h800-0157.host.platform.shaipower.com`;replica`exp-1207-161329-941694-cfcd2084`. Current-machine NFS is `100.96.128.195:/data/ycfeng:/data/ycfeng`,both exact JuiceFS mounts and the pinned image are present. Submission admission recorded activeDense4+requestedExpert1=5/8,no blockers,with the Dense node excluded. Lead owns any later overlap admission. The new receipt is `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_submission.json`. Small platform evidence is `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_platform_latest.json`;original executor accounting evidence remains in its original receipt.

Actual worker placement uses the existing nvidia-smi probe:H800,UUID`GPU-45c5e9c0-96a9-746b-5d7d-f54aefd8da17`,driver570.124.06,PCI0x232410DE,81559MiB;Python3.12.13/Torch2.11.0/TE2.20.2/Triton3.6.0. At16:14:58HKT the strict cloud log records iteration2/15 with no skipped/NaN iterations;the final business/audit are not published yet. Exact new output had9,830,705logical bytes versus17,179,869,184byte cap. No success is inferred before final validation/release. Launcher18833/PID3820849 remains alive.

Exact durable output:`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict/`;strict log `capture/strict.log`,child business `capture/samples/business.json`,strict audit `capture/samples/audit/rank0.json`. Bounded SSH reads use the identical personal path through `/mnt/ws-jfs/ycfeng/`,with a16KiB tail and exact-directory `du -sb`;no historical or unrelated outputs are scanned.

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 0｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 完整mounts最小prepare修正 | PASS | 仅prepare及focused test；case/qualifier未改 |
| CPU regression和真实SDK验证 | PASS | 56passed；iterator/serialization/stagedvalidators通过 |
| 新预算登记与实际准入 | PASS | Lead登记；真实5/8GPU准入无blocker |
| 唯一corrected owner启动 | PASS | exp-1207-161329-941694 Running/restart0；launcher保留 |
| strict内容、资源和终态release | TODO | 已到iteration2/15；待完整结果 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** expert1 pre-spawn失败至corrected owner Running｜**当前前沿：** 唯一expert2完整strict及release

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | CPU检查仅覆盖已知mounts缺陷；通过后停止扩测 |
| D2 细节反复重试 | CLEAR | 旧失败保留；有因果修正与真实SDK反证后才提交fresh owner |
| D3 支线问题修补 | CLEAR | prepare缺陷是用户明确授权的当前GPU阻断 |
| D4 可并行任务停滞 | CLEAR | expert运行；Dense和overlap由Lead独立推进 |
| D5 超范围镀金 | CLEAR | 无schema/validator/controller扩展 |
| D6 分析空转 | CLEAR | 已交付修正、CPU结果并实际创建owner |
| D7 路线违背 | CLEAR | 沿用prepare/execute/registry；保留旧失败和诊断身份 |

**文档检查：** 已复读requirements的D1–D5、plan与最新progress；S1–S6均未发现本有界任务的明显缺陷；后续明确授权覆盖旧read-only边界。
**归因：** 无

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 保持1730sources与launcher，监测唯一expert2 → 完成标志：全部15steps、原strict验证、终态/source release与16GiB/105min记录齐全。
2. 并行：Lead Dense/overlap；不编辑其源码或记录。

## 4. 最值得关注的 3 点

1. 真实SDK资源契约已通过；旧expert1失败及unused budget保持原bytes。
2. expert2已运行，尚无最终strict或formal结果；不以创建成功替代业务验收。
3. 不追加其他attempt；生产源码冻结，registry写入归Lead。
