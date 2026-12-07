# Ticket09 expert rank0 diagnostic preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Prepared strict/rep0 commands, separate unexecuted drafts, proposed diagnostic caps, and conditional qualification compatibility handling. No approval or platform action. |

[Original Request] Prepare only `expert_replicas` rank0 `strict` and `rep0` with the reviewed adapter unchanged, explicitly selecting `target_qwen_expert_replicas_qualification_20261207m1qualification1.json` and the original prerequisite records. Lead owns commits and platform operations. Own only this prefix, the matching resource-budget prefix, and the requested preflight report.

[Original Request — lead readback at 14:02 HKT] Investigate the single approval-table mismatch in both active CPU manifests. Preserve manifests, registry and wrapper FAIL; evaluate the actual qualifier output without another full payload scan. No source edits.

1. 当前状态和唯一依赖

本地检查时 fresh expert report 和 `refresh_business.json` 均不存在。两个 active wrapper 的 broad inventory 各有一个 mismatch：`target_timing_resource_approvals.py`；其余分别 1723、1722 pins 匹配。原 native owner 和历史 qualification owner 均已成功释放，但历史 owner 不释放 fresh report。`target_phase_m_measurement_20261207m1expert0_preflight.json` 保存检查时点、实际 digests、原始路径和每项验证结果。

唯一依赖是 **本次 expert 完整 qualifier 的发布，以及 lead 对同一 wrapper 终态和输出来源的处置**。当前不得使用部分 report、日志进度、旧 qualifier 或手写替代物生成 exact plan。固定原 records 根的真实目录名是 `trace-fidelity-target-reductions`，由当前 CPU plan 的 native/ring 原始路径确认；没有创建或重定位 records。

2. 两个 allocation 和拟议预算

| Unit | Children | GPU / CPU / memory | Elapsed spending cap | CPU/GPU minutes | Retained-output cap |
| --- | --- | --- | --- | --- | --- |
| rank0/strict | One strict 15-step replay | 1 H800 / 8 / 128 GB | 105 minutes | 840 / 105 | 16 GiB = 17,179,869,184 bytes |
| rank0/rep0 | Four 15-step children, actual adapter order `on`, `off`, `nvtx`, `on_nvtx` | 1 H800 / 8 / 128 GB | 105 minutes | 840 / 105 | 16 GiB = 17,179,869,184 bytes |

Plan strict then rep0 as **two independent allocations**, attempt0 only, no replacement. Pair totals: 2 submissions, 210 GPU-minutes (3.5 H800-hours), 1,680 CPU-minutes, 32 GiB retained outputs; pair concurrency <=1, aggregate task concurrency <=8. Each child retains 5 warmup +10 measured steps; strict checks all 15 states. The pair is not the formal three-repetition/all-rank matrix.

Resource shape comes directly from unchanged adapter/runtime policy. The 105-minute diagnostic cap is the existing `allocation-v1` administrative window: `preemptible_minutes=120 - margin_minutes=15`. The 16-GiB spending ceiling reuses the existing `operand_diagnostic` Dense rank0 budget at the **same resource shape**. It is a retention allocation, not a measurement or guarantee for expert output size. No new store or model export is planned; original native inputs are read in place.

The existing bounded evidence file records rank0 rep0 historical span 10.177545133333332 minutes and profiles 65,000,044 +68,608,294 =133,608,338 bytes. It also explicitly records missing cold-start/check/publication/rate-floor coverage and no current strict bound. These observations explain what is unknown; they are not scaled into a current bound. Both proposed caps are administrative spending limits only; success within them is unproven. No `upper_elapsed_minutes`, operational bound registration or formal numerical PASS is supplied.

The existing watchdog polls after the first observed `Running`, excludes queue delay and requests `rjob_stop.sh` at the elapsed cap. It is not a full-lifecycle measured bound. The existing admission schema accounts for expected storage but **does not enforce a live byte threshold**. The proposed stop condition therefore assigns output-byte monitoring and any stop to lead using the existing script. This preparation performs no monitoring or control.

Both proposed budget JSONs have the existing schema's exact field set. `approved_at`, `plan_sha256`, `contract_sha256`, and `source_sha256` remain `null` pending real output and lead approval. `approval_reference` explicitly says PROPOSED ONLY. These are intentionally non-admissible proposals; no timestamp or digest is invented to make them executable. Shape/arithmetic were checked through the actual validator with a separately labelled synthetic in-memory binding; that probe is not a real input or plan admission.

3. 对 approval-table drift 的兼容处理

Read-only inspection of `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/worker.py` establishes two independent verdicts. The qualifier publishes its actual cloud/local report inside its own `finally`. After its subprocess returns, the wrapper checks its entire original source map. If the qualifier returns0 while the approval-table mismatch remains, wrapper `source_hashes_unchanged=false`, `passed=false`, `execution_completed=false`, exit1. Do not change those values. While the worker is active and final reports are absent, this is an **expected FAIL**, not an observed terminal result.

`qualify_target_qwen_operands.py` publishes four outer pins: itself, `qualify_target_dense_operands.py`, `dense_reduction_replay.py`, `parallel_collective_replay.py`. The nested `parallel` report additionally binds `parallel_collective_replay.py` and `qwen_parallel_replay.py`; the ring report binds the original ring hypothesis. The full wrapper manifest covers the remaining imported runtime/target files. Qualification verifies original all-rank initialization, pipeline, MoE inputs/gradients, parallel assemblies and reductions before setting full `passed=true` and `execution_completed=true`.

Actual import probe used pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`, imported the qualifier and `target_work_audit.state_identities`, and rejected any import of admission/approval modules. It passed with ten local harness modules loaded and neither approval nor admission loaded. Source inspection of the qualifier's executed functions finds no approval-table read. A conservative AST walk of all function branches does reach the table through inactive generic replay/submit paths; that broad source inventory is not the actual qualifier call path. The probe is not instrumentation of the running worker or a second payload scan.

Recommended conditional disposition: retain original wrapper FAIL/terminal evidence, retain original manifests and approval registry, then bind the **unchanged actual full qualifier file directly** through the reviewed adapter. Require all of the following from actual artifacts first:

- Full expert report `passed=true`, `execution_completed=true`, case `expert_replicas`, ranks8, steps15, total_rank_steps120; complete initialization and published input inventories, current outer/nested pins and original ring binding.
- Wrapper business `returncode=0` and cloud/local qualification SHA values equal the actual local report; source gate alone failed. Original wrapper result remains false and its terminal Failed state is retained. Lead confirms no writer remains; no new success/release certificate is manufactured.
- Exactly the approval-table path differs from the wrapper's original source map. All other wrapper source/target pins remain unchanged. Compare the small source files and original immutable native business/configuration/owner records; do not rescan native tensor payloads.
- Regenerate with unchanged `prepare_plan`, then `check_plan`. The adapter keeps `fresh_qualification_release_asserted=false`, records the old qualification owner only as original provenance and hashes the selected fresh report itself. The child retains its original native-audit, initialization and strict/capture validation.

If these conditions fail, preserve the actual reason. Do not restore/rewrite a registry, rewrite pins, fabricate wrapper success, truncate inputs or launch another qualification automatically. This compatibility recommendation is documentation, not approval of a production source change.

4. Exact read-only preparation commands

The following two commands were executed locally while the selected report was absent. Both returned exit2 with `submitted=false`, `admissible=false`, naming exactly the missing fresh report. They wrote no final plan/receipt/report/journal and called no platform/API. After the dependency is resolved, lead can rerun them locally; output remains a proposal printed to stdout.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py \
  --case expert_replicas --marker 20261207m1expert0 --rank 0 --unit strict \
  --qualification-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_qualification_20261207m1qualification1.json \
  --prerequisite-records /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration \
  --task /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py \
  --case expert_replicas --marker 20261207m1expert0 --rank 0 --unit rep0 \
  --qualification-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_qualification_20261207m1qualification1.json \
  --prerequisite-records /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration \
  --task /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
```

5. 尚未执行：完整发布后的本地 exact-plan/digest binding

This command performs only local checks and updates the two draft/proposed documents already owned here. It requires actual terminal provenance and invokes the unchanged preparation/validation functions. It never writes executor final paths, changes an approval registry, loads a platform client or submits/stops a job. Run only after lead has checked the terminal container/writer evidence referenced by the original receipt.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
PYTHONPATH=tests/integration/megatron_fidelity \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B - <<'PY'
from copy import deepcopy
import json
from pathlib import Path
import prepare_phase_m_allocation_measurement as m
import target_timing_admission as a

base = Path.cwd()
task = base / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
records = base.parent / "trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
marker = "20261207m1expert0"
qualification = task / "target_qwen_expert_replicas_qualification_20261207m1qualification1.json"
prefix = task / "target_qwen_expert_replicas_qualification_20261207m1qualification1"
refresh = json.loads(Path(str(prefix) + "_refresh_plan.json").read_text())
owner = json.loads(Path(str(prefix) + "_refresh_submission.json").read_text())
wrapper = json.loads(Path(str(prefix) + "_refresh_business.json").read_text())
qualified = json.loads(qualification.read_text())
case = m.get_case("expert_replicas")
assert owner["terminal"]["phase"] == "Failed" and owner["freeze_released"] is True
assert owner["source_hashes_unchanged"] is False
assert wrapper["returncode"] == 0 and wrapper["source_hashes_unchanged"] is False
assert wrapper["passed"] is False and wrapper["execution_completed"] is False
assert wrapper["qualification_sha256"] == wrapper["local_qualification_sha256"] == m.timing.sha256(qualification)
assert owner["plan_sha256"] == m.timing.sha256(str(prefix) + "_refresh_plan.json")
assert owner["source_sha256"] == refresh["source_sha256"] == wrapper["source_sha256"]
changed = [path for path, digest in refresh["source_sha256"].items() if m.timing.sha256(path) != digest]
assert changed == [str(base / "tests/integration/megatron_fidelity/target_timing_resource_approvals.py")]
assert qualified["passed"] is True and qualified["execution_completed"] is True
assert (qualified["case"], qualified["ranks"], qualified["steps"], qualified["total_rank_steps"]) == (case.name, 8, 15, 120)
assert qualified["native_business_sha256"] == refresh["native_business"]["sha256"]
assert qualified["native_directory"] == str(case.native_directory())
assert sorted(row["rank"] for row in qualified["initial_states"]) == list(range(8))
assert len(qualified["pipeline"]) == qualified["pipeline_operands"] == 8 * 15 * case.microbatches
assert len(qualified["moe"]) == 8 * 15
assert qualified["scalar_schedule"]["passed"] is True and qualified["scalar_schedule"]["execution_completed"] is True
assert len(qualified["reductions"]) == qualified["input_only_reductions"]
assert all(row["original_inputs_exact"] is True and row["completed_outputs_exact"] is True for row in qualified["reductions"])
expected_names = {"qualify_target_qwen_operands.py", "qualify_target_dense_operands.py", "dense_reduction_replay.py", "parallel_collective_replay.py"}
assert {Path(path).name for path in qualified["source_sha256"]} == expected_names
assert all(m.timing.verify_hashes(qualified["source_sha256"]).values())
parallel = qualified["parallel"]
assert parallel["passed"] is True and parallel["execution_completed"] is True
assert parallel["ranks"] == list(range(8)) and parallel["steps"] == 15
assert set(parallel["source_sha256"]) == {"parallel_collective_replay.py", "qwen_parallel_replay.py"}
for name, digest in parallel["source_sha256"].items():
    assert m.timing.sha256(base / "tests/integration/megatron_fidelity" / name) == digest
assert m.timing.sha256(qualified["ring_hypothesis"]["path"]) == qualified["ring_hypothesis"]["sha256"]
assert qualified["ring_hypothesis"]["path"] == refresh["qualification_command"][refresh["qualification_command"].index("--ring-schedule") + 1]

prepared = []
for unit in ("strict", "rep0"):
    draft_path = task / f"target_phase_m_measurement_{marker}_rank0_{unit}_plan_draft.json"
    budget_path = task / f"resource_budget_phase_m_measurement_{marker}_rank0_{unit}_proposed.json"
    draft = json.loads(draft_path.read_text())
    assert all(m.timing.verify_hashes(draft["current_reviewed_source_sha256"]).values())
    plan = m.prepare_plan(case.name, marker, 0, unit, qualification_report=qualification, prerequisite_records=records, task=task)
    m.check_plan(plan)
    assert plan["configuration_matching"]["fresh_qualification_release_asserted"] is False
    assert not plan["formal_eligible"] and not plan["formal_accuracy_passed"]
    assert all(not Path(plan[key]).exists() for key in ("plan_path", "receipt_path", "local_report", "observation_path"))
    budget = json.loads(budget_path.read_text())
    assert budget["approved_at"] is None and budget["approval_reference"].startswith("PROPOSED ONLY")
    budget.update(plan_sha256=a.canonical_sha256(plan), contract_sha256=a.plan_contract_sha256(plan), source_sha256=plan["source_sha256"])
    assert budget["resources"] == a.plan_resource_identity(plan, "operand_diagnostic")
    schema_probe = deepcopy(budget)
    schema_probe["approved_at"] = "2000-01-01T00:00:00+00:00"
    a._validate_budget_document(schema_probe, a.canonical_sha256(schema_probe), plan, "operand_diagnostic", f"rank0/{unit}", 0, budget_path)
    draft.update(status="UNEXECUTED_EXACT_PLAN_DRAFT_NOT_APPROVED", admissible=True, plan=plan,
        pending_exact_bindings=[], actual_qualification_ref=m.ref(qualification),
        actual_wrapper_business_ref=m.ref(str(prefix) + "_refresh_business.json"),
        wrapper_verdict="FAIL retained; qualifier content bound directly; fresh release not asserted",
        plan_canonical_sha256=budget["plan_sha256"])
    prepared.append((draft_path, draft, budget_path, budget))

# Update owned proposals only after both units pass the local real preparation checks.
for draft_path, draft, budget_path, budget in prepared:
    draft_path.write_text(json.dumps(draft, indent=2, allow_nan=False) + "\n")
    budget_path.write_text(json.dumps(budget, indent=2, allow_nan=False) + "\n")
print(json.dumps({"submitted": False, "budget_approved": False, "exact_drafts_prepared": [unit for unit in ("strict", "rep0")]}, indent=2))
PY
```

The synthetic timestamp in `schema_probe` exists only in memory to exercise syntax and arithmetic. Saved budget `approved_at` stays null, saved approval reference stays proposed, and no registry is modified. Lead must use the actual decision and exact current plan digests for any later approval/registration. A materialized draft's `admissible=true` denotes local input preparation only, never staged resource or platform admission. Keep the recorded original refusal/provenance snapshot as dated history.

6. 尚未执行：lead 的 executor seam

After lead accepts provenance and separately completes the real exact-plan staged decision/registration, regenerate the same plan in memory, call `check_plan`, and use only `prepare_phase_m_allocation_measurement.execute` with `dry_run=False`, `resource_stage=operand_diagnostic`, `resource_allocation_id=rank0/strict` or `rank0/rep0`, attempt0, and the real `require_staged_budget` authorization. The reviewed adapter delegates to unchanged `submit_target_native_timing.execute` and its release callback. There is no separate new submit CLI. Do not publish a draft to `plan_path` beforehand; executor exclusively creates final plan/receipt after real admission. Keep launcher alive. Lead follows the existing personal StepMind runbook for resource accounting, placement, terminal/container evidence and any stop; this document performs none of those operations.

Expected final executor stem for each unit is `phase_m_allocation_measurement_expert_replicas_20261207m1expert0_rank0_<unit>`, whereas every saved proposal here starts with `target_phase_m_measurement_20261207m1expert0` or `resource_budget_phase_m_measurement_20261207m1expert0`. The eight final plan/receipt/report/journal paths were locally absent and pairwise distinct.

The exact lead-only executor invocation below is **unexecuted**. Its positional unit is `strict`; run with `rep0` only after the separate strict allocation has finished and lead has checked its release. It requires the exact materialized draft and lead-registered real budget, and checks staged admission before importing any platform client. The local preparation in this task did not run this block or load these platform modules.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
STEPMIND_BACKEND=rjob PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
PYTHONPATH=tests/integration/megatron_fidelity:/data/ycfeng/steptron \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B - strict <<'PY'
import json
from pathlib import Path
import sys
import prepare_phase_m_allocation_measurement as m
from target_timing_admission import require_staged_budget

unit = sys.argv[1]
assert unit in ("strict", "rep0")
task = Path.cwd() / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
draft = json.loads((task / f"target_phase_m_measurement_20261207m1expert0_rank0_{unit}_plan_draft.json").read_text())
assert draft["status"] == "UNEXECUTED_EXACT_PLAN_DRAFT_NOT_APPROVED"
plan = m.prepare_plan("expert_replicas", "20261207m1expert0", 0, unit,
    qualification_report=task / "target_qwen_expert_replicas_qualification_20261207m1qualification1.json",
    prerequisite_records=Path.cwd().parent / "trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration",
    task=task)
m.check_plan(plan)
assert plan == draft["plan"]
authorization = require_staged_budget(plan, "operand_diagnostic", f"rank0/{unit}", 0, task)

from brainpp.rjob.struct import Task
from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
from steptron.utils.stepmind_control import RJobWorkers

result = m.execute(plan, False, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks,
                   get_rjob_client(), staged_authorization=authorization)
print(json.dumps(result, indent=2))
PY
```
