# Native submission mount consistency

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Reproduced the actual iterator/serialization discrepancy, applied the detached-list safety fix, then implemented the explicitly authorized multi-mount admission extension; finalized all CPU results, source freeze and completed-fixture cleanup. |

## Result and scope

The native executor now gives `ResourceConfig` its own mounts list and serializes the actual task inside `ResourceConfig.__iter__()`, where task overrides and mandatory system mounts are active. It verifies that resolved configuration before budget reservation, final plan/receipt publication, or spawn. The existing serialized resource checks remain mandatory.

The authorized completion extension lets `verify_staged_serialized_resources` accept multiple **explicitly approved** `juicefs+s3://` mounts through the existing schema. It requires exactly the sole `mount.brainpp.cn/juicefs` mount-annotation key, splits the official SDK's semicolon encoding, and compares both the complete URI set and its cardinality. Approved duplicates, semicolon-containing approved entries, unsupported approved types, missing/extra/duplicate/foreign serialized entries, non-string values and additional mount annotation types are rejected. Non-mount annotations retain their existing treatment. CPU/GPU/image/memory/replica/tag checks are unchanged.

A single-mount plan still rejects StepTron's automatically appended tenant mount before reservation/spawn. A **new** plan and budget can declare both codesign and the mandatory tenant system mount before identity sealing. No production plan, existing approval, registry, `target_timing_cases.py`, `CLOUD_MOUNTS`, external StepTron source or active qualifier manifest was changed by this slice. Mount declaration grants no workload access outside `/mnt/codesign-exp/ycfeng`.

The lead's concurrent Dense input refusal work and `5e32ba8` were preserved. This slice did not modify `prepare_target_dense_timing.py` or `test_target_dense_preparation.py`. No commit, push, platform read, job submission/stop, GPU allocation or cloud read/write was performed.

## Actual mechanism and root cause

Inspected primary local sources:

- `/data/ycfeng/steptron/steptron/exp/base_exp.py:4383`: `ResourceConfig.__iter__` always appends `juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant` if absent. Both normal leaf tasks and node-task/MPI branches do this. There is no existing supported option to disable it; `pull_code=False` does not disable mount insertion.
- `/data/ycfeng/steptron/steptron/utils/stepmind.py:697`: actual `RJob.submit_rjob` iterates the resource config before calling `RJob.add`.
- `RJob.add` passes `list(set(cfg.mounts))` to BrainPP. Thus mount order in the serialized annotation is not stable across processes.
- `/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/brainpp/rjob/struct.py:865`: BrainPP removes `juicefs+` from each entry and joins the resulting JuiceFS URIs with `;` in pod-template metadata, not container mounts.
- The original executor passed `plan['mounts']` by reference and called direct serialization without iteration. Therefore its preflight saw only codesign, while actual spawn appended tenant and also mutated the shared plan/authorization mounts list.

A CPU probe explicitly declaring both mounts observed this actual annotation:

```text
mount.brainpp.cn/juicefs = s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant;s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp
```

The iterator retained exactly two mounts and did not append a duplicate tenant. `ResourceConfig` and the existing staged-budget schema both support the list already. Before the completion extension, the current verifier rejected this valid prospective declaration with `Unsupported staged cloud mount`; the new real-SDK regression reproduced that exact refusal before the fix. The extension implements the explicitly requested inventory comparison rather than adding an implicit tenant exception.

The probe JSON is `/data/ycfeng/tmp/native-submission-mount-consistency-20261207/multi-mount-sdk.json`. It is pre-extension evidence: its recorded old-validator rejection remains historical and is not rewritten as a pass.

## Changed files

| Path relative to repository | Change |
| --- | --- |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | Detach mounts; serialize and validate actual iterator-resolved task. |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | Exact approved multi-JuiceFS inventory comparison using actual SDK encoding. |
| `tests/unit_tests/profiler/test_target_native_submission_mounts.py` | Five actual-SDK CPU regressions; network/client/submission boundary mocked; old single-mount refusal retained. |
| `tests/unit_tests/profiler/test_target_timing_budget.py` | Fourteen focused cases: two approved orders plus twelve refusals. Uses real staged budget registration in a fixture-local registry. |
| `tests/unit_tests/profiler/test_target_timing_cases.py` | Existing fake config fixture now implements the default-task iterator interface. |
| `tests/unit_tests/profiler/test_target_overlap_operands.py` | Same focused iterator-interface fixture update. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_native_submission_mount_consistency.md` | This report: exact mechanism, commands, results, preserved failures, source freeze and cleanup. |

## Exact environments and commands

Working directory for every command: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.

The actual-SDK tests use `/data/ycfeng/tmp/stepmind-env/bin/python`, Python 3.10.6, BrainPP 2.8.6, Torch 2.1.0+cu121, and the existing StepTron checkout. No package installation or conda activation was required. CUDA is hidden. HTTP requests and `get_rjob_client` are forbidden in the tests. Actual `ResourceConfig`, its iterator, `spawn_tasks`, `RJob.submit_rjob`, `RJob.add` and BrainPP serialization execute locally; only the platform boundary and wait/backend handoff are replaced.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/data/ycfeng/steptron SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES= \
/data/ycfeng/tmp/stepmind-env/bin/python -B -m unittest discover \
  -s tests/unit_tests/profiler -p test_target_native_submission_mounts.py -v
```

The same command was run against each code state; its stdout/stderr was retained under `/data/ycfeng/tmp/native-submission-mount-consistency-20261207/`:

| Code state / log | Expected signal | Actual | Verdict |
| --- | --- | --- | --- |
| Original executor: `red-runtime.log` | Catch plan mutation after actual mockspawn and unsafe reservation before checking resolved mounts | 2 PASS, 2 FAIL; 4.021s. One failure shows tenant in the original plan bytes, the other shows reservation reached. | Expected RED reproduced |
| Safety fix only: `green.log` | Original four actual-SDK regressions all pass | 4 PASS, 3.946s | PASS |
| Safety fix plus new declared-two regression, old verifier: `extension-red.log` | Reproduce remaining declared-two limitation | Original 4 PASS; new test ERROR with `Unsupported staged cloud mount`; 3.751s | Expected RED reproduced |
| Completed extension: `extension-green.log` | Exact single declaration passes direct serialization; old single declaration rejects actual tenant; declared two passes full actual iterator/serialization and mockspawn; inputs unchanged | 5 PASS, 3.672s | PASS |

Both mockspawn checks assert unchanged in-memory plan bytes, canonical plan SHA256, saved prepared-plan bytes and authorization, with no final plan/receipt publication. The old-budget executor test asserts zero reservation and spawn calls. Declared-two approval exists only in a new synthetic test fixture; no production approval is changed.

Two initial fixture setup iterations were invalid as bug evidence: Python 3.10 lacks `TestCase.enterContext`, and a temporary fixture directory lacked world traversal. These were corrected in the test fixture before the genuine red loop. Their logs `red.log` and `red-reproduction.log` remain separate from the reproduced production failures.

Existing focused pytest uses `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130, no conda activation. Exact environment and final selectors:

```bash
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest \
  --noconftest --import-mode=importlib -p no:cacheprovider \
  tests/unit_tests/profiler/test_target_timing_cases.py::test_native_mock_dry_run_resources_hashes_mounts_and_admission \
  tests/unit_tests/profiler/test_target_timing_cases.py::test_native_changed_source_is_rejected_before_platform \
  tests/unit_tests/profiler/test_target_timing_budget.py \
  tests/unit_tests/profiler/test_target_dense_preparation.py::test_existing_executor_dry_run_uses_preparation_worker_and_one_gpu \
  -q --basetemp=/data/ycfeng/tmp/native-submission-mount-consistency-20261207/extension-fixtures \
  --junitxml=/data/ycfeng/tmp/native-submission-mount-consistency-20261207/extension-junit.xml \
  > /data/ycfeng/tmp/native-submission-mount-consistency-20261207/extension-focused.log 2>&1
```

Expected: both approved serialization orders pass; all twelve mount mutations and previous budget/accounting/resource checks retain their refusals; existing native dry-run/hash gates work. Actual: **32 passed in 10.18s**, exit 0, PASS.

Before the extension, a broader focused run used the same environment and native selectors, existing budget file, plus `tests/unit_tests/profiler/test_target_overlap_operands.py::test_plan_and_mocked_serialization_use_cpu_case_and_shared_accounting`, with `focused-fixtures`, `focused-junit.xml` and `focused.log` under the same scratch root. It reported **17 PASS, 2 FAIL in 8.51s**. Both failures occur before executor entry because the historical `target_dense_te_cp1_native_inputs_submission_20261205cp1inputs.json` is absent. The original `/data/ycfeng/tmp/phase-m-minimal-fixes-20261207/pytest.log` has the same exact failure. This slice neither fabricates that receipt nor counts those two nodes as verified passes. Final 32-node selection is not a claim that the broader overlap suite passes.

The lead reported an initial Dense suite result of 23 PASS / 1 FAIL in 143.78s caused by concurrent changes to the executor during source-pinned admission. That initial result is retained. The affected node was rerun after the safety fix with the same pytest environment:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest \
  --noconftest --import-mode=importlib -p no:cacheprovider \
  tests/unit_tests/profiler/test_target_dense_preparation.py::test_actual_all_rank_admission_is_consumed_with_current_capture_gate \
  -q --basetemp=/data/ycfeng/tmp/native-submission-mount-consistency-20261207/admission-fixtures \
  --junitxml=/data/ycfeng/tmp/native-submission-mount-consistency-20261207/admission-junit.xml \
  > /data/ycfeng/tmp/native-submission-mount-consistency-20261207/admission.log 2>&1
```

Observed: **1 passed in 65.82s**, exit 0, PASS. After the authorized admission extension, the identical node was rerun once more using `final-admission-fixtures`, `final-admission-junit.xml` and `final-admission.log`. Final result: **1 passed in 65.51s**, exit 0, PASS (`final-admission.log` and `final-admission-junit.xml`). No lead test was modified. The lead will run the stable full Dense24 file after this handoff; this slice does not claim that full-suite result.

No measured or predicted GPU timing was produced by this slice; absolute/relative timing errors are not applicable. These are controller/functional CPU checks, not numerical fidelity, fresh qualification release, MG or new GPU readiness evidence. New production inputs and exact source-bound budgets remain the lead's responsibility.

## Frozen source identities and final checks

| File | SHA256 |
| --- | --- |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | `0a5bf705b514de1cf234dc29876b6869a370472d0b1c1969d3dcb9d123b284a1` |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | `875db72ace241e84064c258a31d37726557c4c77082e0497c0d87bda0bb3f03e` |
| `/data/ycfeng/steptron/steptron/exp/base_exp.py` (unchanged) | `0fc88ea9fd70ad08f69d76637f4e05c65309f80ce81b4ff933c3b0d0320d4d37` |
| `/data/ycfeng/steptron/steptron/utils/stepmind.py` (unchanged) | `bb691868e93b85748af02e5255204f3706ec56382457beb9612e66189574f647` |
| BrainPP 2.8.6 `brainpp/rjob/struct.py` (unchanged) | `4c4047357e36b671c3f754e7c0c6080f784ccd0aff72ce5259935a856a91912b` |

`git diff --check` passes. The executor was last edited at **2026-12-07 14:59:53.290147279 HKT (UTC+08:00)**; admission was last edited at **2026-12-07 15:04:56.490382252 HKT**. Production source has therefore been frozen since **15:04:56 HKT**. Final admission verification finished at **15:06:30.910441552 HKT** with both production hashes unchanged; the handoff recheck also matches. All six code/test files are frozen, with no pending code or test edits. Only this report was finalized afterwards. No existing plan or receipt is resealed by this slice; original failed/consumed attempts retain their identities.

The four completed fixture trees (`focused-fixtures`, `admission-fixtures`, `extension-fixtures`, `final-admission-fixtures`) were removed from this slice's exact scratch root after ownership/path checks and scoped open-file checks. Recorded allocated bytes removed: **16,183,296 bytes** (allocation count, not a measured filesystem free-space delta). Fixture symlinks themselves were removed without following their targets. All red/green logs, JUnit reports and the multi-mount SDK JSON remain; production inputs and running jobs were untouched. Evidence: `/data/ycfeng/tmp/native-submission-mount-consistency-20261207/cleanup.json`. `lsof` returned 1 with no open-file output for each fixture tree; warnings about inaccessible unrelated virtiofs/nsfs mounts limit that observation.

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 0｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 定位真实 iterator 与直接序列化差异 | PASS | 实际 SDK 原始回归复现两个问题，`red-runtime.log`。 |
| 最小 safety fix 与输入隔离 | PASS | 原四项真实 SDK 回归全部保留并通过。 |
| 显式批准多项 mounts 的严格 admission | PASS | 实际 SDK 新正例及两种顺序、十二负例通过；不隐式批准 tenant。 |
| 最终冻结后的 admission 重验与报告交付 | PASS | `final-admission.log` 为 1 PASS / 65.51s / exit 0；生产 hashes 稳定，报告已完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次 bounded implementation 授权至今｜**当前前沿：** Ticket09/10 共用的 native submission 前置一致性。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 测试仅覆盖真实 SDK 问题、授权扩展和受源码变化影响的 admission。 |
| D2 细节反复重试 | CLEAR | 原始失败与扩展失败均有明确反证条件；没有平台重提。 |
| D3 支线问题修补 | CLEAR | 仅修改用户指定文件；历史 overlap 缺失 receipt 保留为限制。 |
| D4 可并行任务停滞 | CLEAR | 独立 focused tests 和 admission 重验并行；其他任务由 lead 继续。 |
| D5 超范围镀金 | CLEAR | 多项 mount 是用户明确批准的 completion extension；没有新 schema 或旁路。 |
| D6 分析空转 | CLEAR | SDK 调查产出可复现失败、最小补丁和实际通过证据。 |
| D7 路线违背 | CLEAR | 新计划才可显式声明系统 mount；不改旧批准、registry 或 active manifests。 |

**文档检查：** 本次 bounded scope 与 requirements/plan 的 source-bound admission 一致；S1–S6 均未发现明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 本切片已交付且源码冻结；lead 可运行稳定源码上的 Dense24 全文件验证。
2. Lead 在 CPU closure/source freeze 处理完毕后，准备独立的新输入、新双 mount plan 和匹配预算；保持原失败 attempt 不变。
3. 并行：继续 Ticket09/10 独立 CPU 工作；Ticket11 已完成，Ticket12/MG 仍等待正式 Phase M 验收。

## 4. 最值得关注的 3 点

1. 真实提交配置现在在 reservation/spawn 之前验收；plan/authorization 不再被 SDK 修改。
2. 双 mount 仅在新计划明确声明并获对应预算批准时允许；原单 mount 批准仍拒绝自动 tenant。
3. Controller CPU 通过不等于 GPU 业务、timing fidelity 或 MG；历史失败和 source identity 必须保留。


2026-12-07 15:14 HKT — Read-only actual fresh Qwen plan verification: **PASS, 16/16 checks, 4.441s, exit 0**. The exact `/data/ycfeng/tmp/ticket10-overlap-native-live-20261207/native_plan_prepared.json` (canonical SHA256 `255faba5a7b83ee3c07d570a1858e28ec827d465c3a179183519d2bffef4eb09`) and `resource_budget_expert_replicas_overlap_operands_20261207.json` (file SHA256 `afee1459fa2ec8960d3129787c7b955e9faaffcdd0d395c290c161a2fa2dced6`) pass direct `_validate_budget_document`, actual SDK `ResourceConfig` iteration, `verify_staged_config` before/after iteration, real serialization and `verify_staged_serialized_resources`: exactly the two declared JuiceFS mounts, 8 H800 / 64 CPU / 256000Mi, 105 minutes / 2 TiB / attempt 0 only / no replacement. Plan pins 1848/1848 and original current1 pins 1661/1661 match; all eight prepared ranks, registered arguments, generated capture command and the exact Qwen child `configuration["cases"]` argument lookup pass. Plan/budget/current1 bytes, in-memory plan/authorization, protected production sources and registry are unchanged. Evidence: `/data/ycfeng/tmp/ticket10-native-mount-readonly-20261207/actual_plan_sdk_validation.json`; exact driver: `validate_actual_plan.py` and log: `validation.log` in that same fresh scratch directory. Command: `timeout 60s systemd-run --user --scope -p MemoryMax=30G env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/steptron SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES= /data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/ticket10-native-mount-readonly-20261207/validate_actual_plan.py`. Existing SDK environment above applies. No client, spawn, platform/cloud access, registry lookup/registration, reservation, production edit or full suite occurred; budget registration and live admission remain lead work, and future GPU execution/native outputs/strict replay are unverified. Check-progress: this bounded verification is complete without route expansion; the original production freeze remains in force.

Handoff observation at 2026-12-07T07:15:32.830266+00:00: the registry changed concurrently after the completed validation (snapshot SHA256 `600f2737c282de32c7ce66687e04d922b4eefaa5feff75968b05c9e95cf92f1c`, later SHA256 `8a01462c772ffbf9a880ba3b0cedd029a553e74943ad74445956e841b77bd77b`); its text now contains the exact budget digest and filename. All other protected production hashes, including both frozen mount modules, still match. This slice did not write the registry or repeat registered admission; the original validation JSON remains the unchanged time-scoped observation. Details: `/data/ycfeng/tmp/ticket10-native-mount-readonly-20261207/handoff_registry_observation.json`.
