# Ticket10 expert_replicas_overlap native operand submission preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Completed read-only fresh Dense consumer binding route and exact Qwen native-versus-timing-readiness entries; no additional execution. |
| 2026-12-07 | Appended Dense RCA crosscheck, actual child-schema reachability, exact recapture commands/routing/volume and later two-source native-plan drift; no implementation or platform operations. |
| 2026-12-07 | Recorded one actual existing-CLI prepare/plan-only execution, unchanged current1 qualification, prospective native plan, unregistered proposed budget and exact admission refusal. |

**最新状态（2026-12-07 15:02 HKT）：current1 1661/1661仍匹配；保存的native plan现1846/1848匹配，因两项后续source变更已stale，不能提交；真实预算admission此前REFUSED。** 详见末尾 `Dense RCA crosscheck`。以下原执行结果是14:51–14:54的历史观察。

**结果：CPU preparation PASS；真实 submission admission REFUSED。** 本轮仅调用一次实际 `prepare_plan`，调用来自未经修改的 `submit_target_overlap_operands.py --plan-only`。未重复 all-rank CPU preparation，未生成替代 qualification/readiness，未修改 production/shared 文件。后续用户确认继续同一 CPU slice；Dense rank0 首次 RJob Failed 的 RCA 由主 agent 负责，本轮不调查或操作该 job。

## Scope and authoritative inputs

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`。

已读取并在关闭前重读 requirements 的 authoritative top，读取 plan 的 Phase M active topology、`tickets/10-legacy-overlap-simulation.md`，以及既有 `test_report_2026-12-07_ticket10_residual_preparation.md` section3/4/5。Ticket10 的完整 native/strict replay/5-10-3/all-rank simulator 与 numerical criteria 保持 open；本报告只完成明确要求的 CPU native capture preflight。

准确 qualification 原件：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json`；SHA256 `ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4`。既有 1661/1848 PASS 的准确记录为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket10_residual_preparation.md` section3，另有 progress 中 `Original input routing and current CPU prerequisite complete` 记录。用户提及的 `test_report_2026-12-07_qwen_overlap_current_cpu.md` 在指定 worktree/task 不存在；未据此推断其他位置不存在。已有准确原件和记录足够，本轮不继续寻找备用报告名。

## Actual execution and acceptance

执行时间：2026-12-07T14:51:22.711846+08:00 至 2026-12-07T14:51:26.372334+08:00，Asia/Hong_Kong。原始 command/environment 全部保存在 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/execution.json`。

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Current1 all-rank argument binding | 8 ranks match actual registered arguments | `prepared_rank_matches`: 8/8 true | PASS |
| Original current1 source map | Every original digest matches, no rewriting | 1661/1661 MATCH, 0 changed | PASS |
| Existing actual CLI --plan-only | Valid JSON, exit0, no platform client | exit0; stderr0 bytes; stdout325183 bytes | PASS |
| Native plan closure | Every generated digest matches its actual source | 1848/1848 MATCH, 0 changed | PASS |
| Future local output slots | All four absent | 4/4 absent | PASS |
| Existing staged document validator | Proposed schema, plan, source and resource binding pass | `_validate_budget_document`: PASS | PASS, proposal only |
| Actual registered budget admission | No registration implies refusal | `No unique registered staged budget approves this prepared allocation` | EXPECTED REFUSAL |
| Original files at closure | Explicit preservation set unchanged | 9/9 unchanged; qualification1661/1661 and native1848/1848 still MATCH | PASS |

CLI stdout SHA256: `165e5176f2d1bf29a79b479556073f97760ac4d3f6107fdf29de49c1a6076a2f`. Saved plan file has the same bytes/digest. Canonical plan SHA256, computed by existing `canonical_sha256`: `7d5dee8d58385cdf0c1535fd37e0123cba683d744551922a3205b5befe05f7dd`. Existing `plan_contract_sha256`: `63bd3a49e96ae25335ba45b557328bda4eb1af9570c3c6a02030c096b93a4b7d`. All digests came from actual file bytes/existing functions; no hand-authored source map, readiness or approval result exists.

The one actual prepare command, already executed (shown for reproducibility, not rerun during closure):

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
 TMPDIR=/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 SIMULATOR_HARDWARE_TYPE=H800_SXM \
 PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity \
 timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G \
 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
 tests/integration/megatron_fidelity/submit_target_overlap_operands.py \
 --case expert_replicas_overlap \
 --cpu-qualification /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json \
 --plan-only
```

Driver command: `python3 -B /data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/run_preflight.py` from the stated worktree. Driver Python `/usr/bin/python3`3.10.6; actual CLI and budget validator interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`3.12.13. Current1 records Torch2.11.0+cu130; this local preflight did not load a GPU model or requalify worker runtime. No conda activation. CUDA was hidden and bytecode disabled. The actual CLI ran under `timeout60s`, `systemd-run --user --scope -p MemoryMax=30G`; scratch/cache directory is the new allowed output directory.

Actual budget validation command, already executed:

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
 TMPDIR=/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207 \
 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=tests/integration/megatron_fidelity \
 timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G \
 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
 /data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/validate_proposal.py
```

Two initial read-only `python` commands failed with `zsh: command not found: python`; reads were immediately performed using `python3`. No preparation was attempted by those failed commands. A later `/data/ycfeng/tmp` filename search for the optional alternate report name produced permission errors and was interrupted; it provided no accepted evidence. The check-progress correction stopped broader searches. There was no production fix or prepare retry.

## Concrete prospective native plan

The executable plan is `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/native_operand_plan.json`; it is the actual existing-CLI output, including the existing worker recipe and full torchrun command. The prospective actual stage is **`formal_operands/whole/attempt0`**. `operand_capture` describes this activity and the proposed budget filename; inventing `stage="operand_capture"` would not match the existing schema or producer.

| Field | Actual plan |
| --- | --- |
| Case / native marker | `expert_replicas_overlap` / `20261121b3inputsb` |
| Target | `core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` |
| Geometry | world8, TP1/PP2/EP2/CP1, DP4 |
| Native window | One command, 15 steps, 8 microbatches per step, 120 rank-steps |
| Bucket / determinism | `--overlap-grad-reduce`, bucket40000000, `--deterministic-backward` |
| Resources | 8H800,64CPU,256GiB,1replica; existing spawn charges `codesign` |
| Image | `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4` |
| Cloud mount | `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp` |
| Artifact destination | `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb` |

`--plan-only` returns before platform imports/client construction. `import os` is present in the current producer. SDK mount serialization and the Lead's reported SDKmount fix were not exercised by this CPU-only branch; no former import blocker is claimed from stale evidence.

Registry native marker remains the existing `20261121b3inputsb`; the argument qualification marker `20261207current1` does not create a new native slot. The existing formal CLI has no `--marker` option. No marker override or registry edit was used. The worker uses `cloud.mkdir(parents=True, exist_ok=False)`, so checking only the four local slots cannot establish that the exact cloud directory is available.

These future outputs were checked and left absent; the scratch plan was not copied to any of them:

| Plan key | Exact future path | Local observation |
| --- | --- | --- |
| plan_path | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json` | absent |
| receipt_path | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json` | absent |
| local_report | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_native_inputs_business_20261121b3inputsb.json` | absent |
| verified_path | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_verified.json` | absent |

The existing worker/release path requires actual H800 devices, unchanged source identity, native bucket layouts on all ranks, complete initialization/RNG/PP/reduction/MoE/parallel operands, `execution_completed=true`, `qualified_native_operands=true`, total_rank_steps120, successful terminal/release evidence and a real verified business binding. These are future native acceptance conditions, not claims made by this CPU preflight.

## Proposed budget and actual refusal

Exact proposal: `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/resource_budget_expert_replicas_overlap_operand_capture_proposed.json`.

Uses unchanged schema `target-timing-resource-budget-v1` and exact actual plan source/resource identities. Existing document validator passed directly. **The proposal is unapproved and unregistered.** Its required `approved_at` field is explicitly described in `approval_reference` as proposal preparation time only. No registry was patched even in memory. Actual `require_staged_budget(plan, "formal_operands", "whole", 0, timing.TASK)` was then called against the real current four-entry registry and refused as recorded above.

| Proposed allowance | Value | Basis / limit |
| --- | --- | --- |
| Concurrency | 8H800 | Actual native world8; consumes entire task GPU ceiling |
| Allocation / attempts | `whole`, `[0]`, one submission | Existing stage/allocation schema; no replacement authorized |
| Elapsed allowance | 105 minutes | Existing operational cap in Dense admission; not an observed Qwen native runtime bound |
| GPU allowance | 840 GPU-minutes =14H800-hours | 8×105 |
| CPU allowance | 6720CPU-core-minutes | 64×105 |
| Storage allowance | 2199023255552 bytes =2TiB | Proposed policy allowance only, not measured native output size or verified free space |
| Retention | Native operands, bucket layout and provenance retained through qualification/replay | Exact wording in proposal; no automatic artifact deletion |
| Stop rule | Existing first-observed-Running elapsed watchdog at105minutes, using `rjob_stop.sh` | Queue delay excluded; applies only after future approval/submission |

The2TiB value is a proposal for Lead to decide before any registration; it is not inferred from Dense's16GiB diagnostic outputs. Existing code accounts declared artifact bytes but has no storage watchdog and does not prove a native-storage upper bound. Before launch, Lead must prepare/verify the exact required storage through the existing platform workflow. No native file contents or huge native inputs were opened for this report. This budget does not populate missing128unit timing bounds and provides no numerical fidelity result.

Current exact refusal: **`No unique registered staged budget approves this prepared allocation`**. Registry path `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_timing_resource_approvals.py` stayed at SHA256 `600f2737c282de32c7ce66687e04d922b4eefaa5feff75968b05c9e95cf92f1c` with4entries; proposed digest `d2b1ba41dcaae9f15471d15ebe0637769fb937c0c25d344e327e912b01ab37b8` is absent.

## Remaining blockers and prospective command

1. Lead must decide and register a budget for this exact plan, preserving the current source freeze. An exact budget for another plan or the proposed file alone cannot satisfy actual admission.
2. World8 needs all8taskH800 slots; wait for Dense release and existing aggregate admission. This report makes no live occupancy claim and does not inspect or stop Dense rank0 or its failed first RJob.
3. Under the existing authorized platform workflow, verify the exact cloud slot is absent, required storage is prepared, personal auth and serialized mount/resources are correct, and all sources remain unchanged. Cloud/platform and SDK serialization are unverified in this CPU slice.

After those conditions are fulfilled by Lead, the existing prospective submit command is below. **It was not run.** It will prepare again under the existing CLI and enforce the real budget/admission. The current deliverable is the saved prospective plan; no plan/receipt/business/verified output was published to its future path.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
env STEPMIND_BACKEND=rjob PYTHONDONTWRITEBYTECODE=1 \
 SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp \
 PYTHONPATH=/data/ycfeng/steptron:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity \
 /data/ycfeng/tmp/stepmind-env/bin/python -B \
 tests/integration/megatron_fidelity/submit_target_overlap_operands.py \
 --case expert_replicas_overlap \
 --cpu-qualification /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json
```

At the 14:54 check no CPU qualification refresh was needed: no original qualification source changed. Therefore the conditional unused-source-hash blocker and refresh mechanism were not invoked, no stale report was rewritten and no source-map shortcut was introduced. Native capture must still be followed by its real CPU operand qualification, source-bound readiness/strict replay, native timing/fake evidence and Ticket10 simulator/numerical verification. Existing formal qualification's default old CPU basename remains the separately recorded downstream binding issue in residual_preparation section4; it was not changed or claimed resolved here.

## Exact retained artifacts and boundaries

| Artifact | Exact path | SHA256 |
| --- | --- | --- |
| Native plan from the actual CLI | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/native_operand_plan.json` | `165e5176f2d1bf29a79b479556073f97760ac4d3f6107fdf29de49c1a6076a2f` |
| Proposed staged budget | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/resource_budget_expert_replicas_overlap_operand_capture_proposed.json` | `d2b1ba41dcaae9f15471d15ebe0637769fb937c0c25d344e327e912b01ab37b8` |
| Actual command, environment and stdout identity | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/execution.json` | `b8ae4b8c90cbb65b44e9c575aa1efc1359e44f97e82b69810a992ee5f9cd5eaf` |
| Original qualification source check | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/qualification_source_check.json` | `d9ebe559a711559e63f5591b3b62721e32ab7465c1fa33b6fb3b486b97afd678` |
| Native plan source and output checks | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/native_plan_check.json` | `a8fd30a125210943dc60722aca7a4ffe980b48940eabe1f67fd753912bdea2b5` |
| Budget schema result and real admission refusal | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/proposal_validation.json` | `33c9bbb3d1e45a0db34e33f58692232d8d46f25210d2992ba1e0dcafecfd453c` |
| Preservation and final source check | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/closure_check.json` | `2d5e4484537b916f42e2834c4f9815b0b3d6efa2b826eb9ab0b30d468bbb06bc` |
| Actual CLI stdout | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/plan_only.stdout` | `165e5176f2d1bf29a79b479556073f97760ac4d3f6107fdf29de49c1a6076a2f` |
| Actual CLI stderr, empty | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/plan_only.stderr` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| Single-execution driver | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/run_preflight.py` | `acac95b3b4bfb30d63dacbe583583cfd4651e7e392968506137bed490bb9b64c` |
| Existing-schema validation driver | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/validate_proposal.py` | `a2a73a543009f589f00360a1610439bcd05c328a1e354afffcab0f1d93d999f7` |

Additional scratch documents: `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/check_progress.md` (read-only-skill findings, D6 stopped) and `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/write_report.py` (this report generator). All scratch writes are under `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207`. The only worktree write is this new report `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket10_native_submission_preflight.md`. No requirements/plan/progress/ticket or existing report was edited; no active1724/1723/Dense1752source was edited. Explicit preserved-file evidence is in closure_check.json; all1848native plan pins matched at14:54; see the later drift observation below.

Operation counts: actual prepare1; all-rank CPU preparation0; registry edits0; registrations0; cloud/platform operations0; GPU submissions0; commits0. No simulation predicted/actual timing pair exists here, so absolute/relative timing error is not applicable. This preflight neither qualifies native GPU execution nor closes Ticket10.

## Dense RCA crosscheck

本节为用户追加的 bounded read-only 调查，观察时间 **2026-12-07T15:02:12.735210+08:00**。Dense 首次 GPU exit1 的现场 RCA 采用主 agent/用户提供的结果；本轮没有访问 job、cloud、native 大 tensor 或旧 cloud audit。只读取本地小 JSON、当前源和两个已存在的历史 worker。**Qwen plan/argument/schema preflight 与实际 worker/新输入可用性分开判断。** 以下最新状态优先于上文 14:51–14:54 的历史观察。

### Current Qwen plan drift and child-required schema

- current1 原件仍为 SHA `ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4`，**1661/1661 pins MATCH**；不需要重复 CPU argument preparation。
- 保存的真实 native plan 原字节未变，但当前 **1846/1848 pins MATCH**；两项实际 source drift 如下。未编辑 plan/source map、未修改旧 qualification/report、未重跑 prepare。绑定旧 plan/source map 的预算提案目前也不能作为当前可提交批准。

| Source basename in this worktree | Saved plan digest | Observed current digest |
| --- | --- | --- |
| `prepare_target_dense_timing.py` | `72d7607536fc1bfcdf5b23a230ab6be724a72c4b1888018d8534b920117d74ba` | `5ed49b7a261858b5608da6870e67c0f4b129fe27ec336a54c2b7ab063b5d7221` |
| `submit_target_native_timing.py` | `ca4f76d149551b0f76693bf43b15cc18057d3213c7d863333f4f7d7005112beb` | `0a5bf705b514de1cf234dc29876b6869a370472d0b1c1969d3dcb9d123b284a1` |

`submit_target_overlap_operands.py` 实际从 `submit_target_native_timing` import `MOUNTS, execute`，因此不能把第二项笼统称作 unused source。`prepare_target_dense_timing.py` 由 AST source closure 中 Dense-specific imports 纳入；本次 Qwen capture command 不调用 Dense preparation。但现有 unchanged-source gate 对两项都拒绝，不能按“未运行某分支”改写 pins。真正最便宜的后续恢复步骤是：Lead 完成共享源冻结后，用**上文同一实际 `submit_target_overlap_operands.py --plan-only --cpu-qualification ...current1.json` 命令**生成一个新 scratch plan，并按新 plan 重新验证预算 binding；不用重跑八 rank CPU qualification。本轮遵守 one-prepare 限制，未执行第二次。若将来 current1 自身的 1661 map 真失配，既有最小 producer 是 `prepare_target_overlap_cpu.py --case expert_replicas_overlap --temporary-directory <fresh> --output <fresh>`，它会真实重做所有八 ranks；没有检查到可仅重写 aggregate digests 的合规 shortcut，本轮不需要也未调用。

实际 Qwen 链为 `run_target_overlap_operands.capture_command` → `capture_target_qwen_parallel_inputs.main` → `capture_target_native.main`。保存 command 与当前 `capture_command(...)` **逐项相等**，wrapper 传递 `--audit-work`、`--deterministic-backward` 和实际 training args。`capture_target_native.py:257` 的 recorder 条件是 `options.audit_work and args.num_experts is None`；实际 Qwen arguments 明确 `--num-experts 32`，所以 **Qwen 这次 capture 不会记录 Dense `dataloader_flags`**。继承的 `NativeQwenWorkAudit` 也没有另一条 flags recorder。不能声称 capture wrapper 会自动补齐 Dense schema。

对应 child `target_qwen_fake_work.py` 有自己的 `main`，仅从 Dense import `compare_work`，不调用 Dense `run_replay` 或 `replay_dataloader_flags`。其 `load_local_mock_batches` 在 dataset ownership predicate 与 `get_batch` 中临时把 TP rank 视为0，使隔离 rank 构造和读取原 TP source 的 deterministic mock batches；这不记录或证明 WORLD flags。Qwen qualifier 当前也没有 `dataloader_flags_sent` 要求。因此 Dense flags 缺失不能直接推成同一个 Qwen child schema failure；实际 Qwen strict all-rank run 仍未验证。

已检查一个真实可用的 child prerequisite：worker 将 `configuration_report=plan.cpu_qualification`，child 读取 `configuration["cases"]` 后按 case 取 arguments。直接对 current1 求值该表达式成功：存在 `expert_replicas_overlap`、world8、ranks0..7，arguments 与 actual plan 完全相等，configuration SHA 与 plan 相等。证据 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/qwen_child_configuration_schema_check.json`。这只证明此项已有 CPU configuration schema；没有伪造未来 business/audit/qualification。

新 native 真正完成后仍必须使用实际 Qwen qualifier/child 检查完整 business/source/audit SHA、initial-state bytes/mtime、每 rank15steps、pipeline、native MoE snapshots、parallel collectives/reduction reconstruction、scalar schedule、真实 bucket layouts 与 strict consumption。当前没有新 native audits/qualification，不能仅凭本报告 manifest 或 configuration check 宣称 worker/inputs usable。此前报告已记录标准正式 qualifier 默认旧 CPU basename 的问题；其新 plan 必须显式绑定真实 current1，不覆盖旧 report。

### Dense exact refusal and minimum existing capture route

用户/主 agent 提供的失败事实：original1115fk 的 native audit 没有 `dataloader_flags`，original1115fo 没有 `dataloader_flags_sent`，`target_dense_fake_work.run_replay:376` 在训练前安装 `replay_dataloader_flags` 并 exit1。本轮直接读取本地 original1115fo 确认字段缺失，调用当前未修改的 `prepare_target_dense_timing.require_dataloader_flags()` 得到 **EXPECTED REFUSAL**：

```text
Dense native qualification lacks recorded dataloader flags; capture native operands again and qualify them before GPU submission
```

本轮没有调用完整 Dense `prepare_plan`，也没有再次运行失败 GPU child。`target_dataloader_flags` 的 contract 要求每个 native audit 的 actual `src=0`、rank0 `sent`、所有 ranks `received/effective`；qualifier 从全 rank audit 中核对真实 receive 与 rank0 send，再发布 `dataloader_flags_sent`。不能从 argv 推断三 bits、把手写 sidecar 拼入旧 audit，或给旧 qualification 补字段。

最小已存在的 recorder 入口是**当前 worktree 的 `capture_target_native.py`**，保留原 Dense arguments 和 `--audit-work --timing-mode off`。Dense 没有 `--num-experts`，解析后 `args.num_experts=None`，上面的 recorder 条件可达；context 在 `entry.pretrain` 前安装，拦截 pinned target `build_train_valid_test_data_loaders` 的直接 WORLD flags broadcast，记录 actual send/receive/effective，并在 native audit 关闭前写入 report。

历史 worker `/data/ycfeng/sc26-reproduce/.worktrees` 下的源码引用来自实际存在的 `/data/ycfeng/tmp/megatron-target-dense-operands-worker-1115fk.py`：它固定旧 ROOT、旧 receipt/source digests、旧 cloud1115fk、4GPU、`target_native_cpu_ready_1115bw.json`，然后调用相同 capture entry，完整15steps/4microbatches。**这个旧 worker 不能原样重跑**：它会碰旧 source closure/旧 `exist_ok=False` destination。旧 `/data/ycfeng/tmp/megatron-target-dense-qualification-worker-1115fo.py` 同样固定旧 ROOT/native1115fk/output1115fo。两者均仅只读检查，未复制成新 worker，也未改任何 active qualification closure。

原 Dense geometry 必须保持：**world4、TP1/PP2/EP1/CP1、DP2，32layers、hidden4096、FFN16384、32heads，seq256/maxpos2048，microbatch1/globalbatch8，15steps×4microbatches，FP16/local transformer，vocab51200/mock/cyclic/NullTokenizer，`--initial-loss-scale 128`**。完整 exact argv 从 original ready 加历史 native worker 尾项读取，保存在 prospective command JSON；没有换成 Dense-overlap 或 TE/CP case。

`--prepare-only` 在 recorder 安装之前返回，只能验证 CPU args/runtime services、dataset helper 和 mock contents；不能证明已捕获 actual flags。现有 entry 无 setup 后只写 flags 再退出的 CLI。**最小不改生产逻辑的路径仍是完整15step/4rank native audit，随后完整 CPU qualification。** 若要 flag-only shortcut，必须另提实现与证据契约，不属于本轮。

### Prospective CPU prerequisites and commands — not executed

完整 argv/env/cwd、四条 CPU prerequisites、future raw native command 和 qualification command 均已保存：

`/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_recapture_prospective_commands.json`

使用新 marker `20261207flags1` 只作具体 proposal，未注册、未保留 cloud namespace。CPU 前置条件是现有 Python3.12.13/Torch2.11.0+cu130 与 pinned target685fb8b、已安装 dataset `helpers_cpp`、可读 source/runtime/cache identity；先使 current capture 和 recorder 通过目标源测试，再对**同一原 argv**检查 ranks0..3。CPU 使用 `CUDA_VISIBLE_DEVICES=''` 和 `--device-capability 9 0`，不加载 GPU model；通过既有 `--prepare-cache-directory` 把 dataset cache 写入允许 scratch，argv 中原 `--data-cache-path ...1115bs` 保留，避免 CPU preparation 写旧 cache。

以下命令是明确的**未来 CPU 下一步**，本轮未运行；每个 subprocess 具有60s/30G限制，使用 JSON 中 exact env/cwd/command，不调用 platform。它将新建 scratch 下 `dense-recapture-20261207flags1/rank{0,1,2,3}/prepared/prepared.json` 和 `.../cache`，应由 Lead 在 frozen current source 下决定执行与审核；本轮没有新建这些目录或输出。

```bash
python3 -B - <<'DENSECPU'
import json
import os
import subprocess
from pathlib import Path
spec = json.loads(Path('/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_recapture_prospective_commands.json').read_text())
for row in spec['cpu_prerequisites']:
    subprocess.run(row['command'], cwd=row['cwd'], env=dict(os.environ, **row['environment']), check=True)
DENSECPU
```

raw native command 见 JSON 的 `native_capture.command`，其核心入口为：

```text
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m torch.distributed.run --standalone --nproc-per-node 4 /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/capture_target_native.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1/samples --warmup-steps 5 --timing-mode off --audit-work --num-layers 32 --hidden-size 4096 --ffn-hidden-size 16384 --num-attention-heads 32 --seq-length 256 --max-position-embeddings 2048 --micro-batch-size 1 --global-batch-size 8 --train-iters 15 --lr 0.00015 --min-lr 0.00001 --lr-decay-iters 320000 --lr-decay-style cosine --weight-decay 0.01 --lr-warmup-fraction 0.01 --clip-grad 1.0 --fp16 --mock-data --dataloader-type cyclic --tokenizer-type NullTokenizer --vocab-size 51200 --make-vocab-size-divisible-by 128 --log-interval 1 --eval-iters 1 --eval-interval 100000 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 --transformer-impl local --data-cache-path /data/ycfeng/tmp/megatron-core020-dense-cache-1115bs --initial-loss-scale 128
```

这是未来**4H800 worker 内部**命令，不是 platform submit command；需要现有 qualified image/runtime/loader recipe、personal StepMind owner、codesign、本机source mount、独立新 cloud namespace、正式 source/receipt/business/release binding，并在 task aggregate8H800内调度。没有添加 `--case dense`：当前 named-case capture 要求 frozen configuration，而 default Dense 的 configuration 是None；添加该参数反而会拒绝。原 native argv 不变，GPU worker使用原 prepared cache，不能借 CPU-only cache override 更换 native inputs。

**直接 capture entry 只产生 rank wrapper/audit/operands，不产生 `business.json` 或 owner/release receipt。** 现有历史 worker 展示了 business publishing/验证 schema，但固定旧路径，当前 `submit_target_overlap_operands` 也只接受有 configuration 的 case，不能用 `--case dense` 原样提交。故此处交付的是可执行的 existing inner producer command 与明确 routing/publication prerequisites，**不是已准备好的新 Dense end-to-end submitter**；主 agent 后续需要以新 owner/source binding 发布真实 business，不能复用旧 business。

完成新的 native business 与 release 后，现有 CPU qualifier 的确切下一命令如下（未来 CPU worker 有相同 cloud mount 后执行，本轮未执行）：

```text
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/qualify_target_dense_operands.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1 --case dense --chunk-elements 1048576 --output /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_20261207flags1/qualification.json --local-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_qualification_20261207flags1.json
```

它会读取新的真实 rank audits 并重新验证 full initial-state/pipeline/reduction contents，从实际 recorder 生成 `dataloader_flags_sent`；chunk-elements=1048576 来自旧1115fo receipt。不能只重新 hash 旧1115fo。`--case dense` 在此 qualifier 中合法，且其 default Dense 分支允许新 native_directory；与 capture named-case admission 不同。

### New original-evidence routing requirements

以下仅是 exact new local output proposals，4/4本地 absent；本轮没有创建。旧 original1115fk/fo 原件保留。

| Evidence role | Proposed exact new local path | Observation |
| --- | --- | --- |
| native_submission | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_submission_20261207flags1.json` | absent |
| native_business | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_business_20261207flags1.json` | absent |
| qualification_submission | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_qualification_submission_20261207flags1.json` | absent |
| qualification | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_qualification_20261207flags1.json` | absent |

新 cloud native/business 为 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1/business.json`；新 qualifier 为 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_20261207flags1/qualification.json`。两者均未访问、未确认 available/free space。新 evidence 必须真实包含 complete4ranks×15steps、完整 operands/source/runtime identity，native/qualification owner 成功终态、owner exit0/freeze release、business/audit/qualification digests，以及全部 actual flags record。不能给旧 owner 换一个路径就称新 capture。

当前 downstream Dense routing 仍在 `target_dense_timing_matrix.py` 多处硬编码：`NATIVE`1115fk、`QUALIFICATION`1115fo；`operand_evidence("dense")`强制使用 `ORIGINAL`；`dense_preparation_sources` 显式旧四件；`dense_operand_prerequisites` 显式旧 receipt/business/qualification；`rank_commands` 的 default Dense 分支和 `prepare_plan.source_aliases` 使用旧 cloud constants。`prepare_target_dense_timing.require_dataloader_flags` 也跟随上述 `operand_evidence`。因此仅调 `CASES["dense"].native_marker/operand_marker` 或另放一份新 qualification，不会使实际 child 自动切换。

主 agent 后续最小完整 routing 工作必须让**同一套新** nativeowner/business、qualowner/report、cloud paths、child arguments、CPU guard、preparation source closure/aliases 与后续 source-bound plan/readiness/budget 一致；不覆盖旧 reports、不绕过 actual digest checks。未来从当前 task 选新 original-evidence owner也要处理 `ORIGINAL` 强制选择，不能只传 `task=`。这是当前真实 publication/routing blocker；本轮没有实现、registry editing 或提交。

### Exact historical volume accounting and fresh-capture implications

只对 original native business 和1115fo本地 qualification 的完整列表求和，未读取 cloud或大文件。

| Historical selected payload | File/record count | Serialized bytes |
| --- | --- | --- |
| Initial checkpoints | 4 | 82,464,472,072 |
| Reduction operands, summed over all60rank-steps | 814 | 437,486,695,438 |
| Pipeline operands, summed over all240 records | 240 | 503,694,960 |
| Selected payload total | 1058 | **520,454,862,470 =484.711362GiB** |

572 是 qualifier 的 input-only reduction group count，与814个 serialized reduction file records不同。上表不含 audit/manifests、RNG files、logs、其他 runtime/cache 或 filesystem overhead，不是完整 `du`。4checkpoints合计82,464,472,072bytes；因此 full recapture 并非只增加几个 flags JSON。保留原 store 再写同 geometry 新 store，若产物规模相同，上表选择的 payload 将再增加约484.711GiB；两套该选择合计1,040,909,724,940bytes，仍未包含额外项。**新 capture 实际大小/峰值/free space 尚未测量，也没有测得 upper bound；历史数量不构成新预算。** 后继CPU qualifier读取新 payload，输出qualification JSON，不应再复制一整套 native tensors。

Qwen 先前 **2TiB 只是 unregistered proposed storage allowance**，不是由这里的 Dense geometry 推导出的 Qwen measured bound，也不是已验证存储。105min 也仅复用 operational allowance。**本节不新增任何 Dense budget，不创造 runtime/storage margin，不把 proposal 当 measured。**

### CPU checks, evidence and limits

已有 `tests/unit_tests/profiler/test_dataloader_flags.py` 对 pinned target setup 的 CPU fake-transport测试，正确 invocation如下，已执行：

```bash
cd /data/ycfeng/tmp/megatron-target-685fb8b
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TMPDIR=/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_dataloader_flags.py -q
```

实际 **20 passed,19warnings in5.15s，exit0**；这组包含 actual pinned loader、capture/replay send/receive/effective行为，以及 missing-record/missing-qualified-send/source/group/shape/dtype/device/async/repeat/unconsumed等拒绝，未伪造 production audit。初次同组测试从 consolidation worktree 启动，误加载 checkout 的 training module，`get_run_config`不存在，5failed/15passed；仅修正 cwd为pinned target并使用绝对test路径后通过。未改测试或production。完整 corrected stdout/stderr与两次 exact command/env/cwd 在 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dataloader_flags_cpu_test_execution.json`；初次原始输出留在 tool session40278 transcript，没有手工重造raw log。

直接诊断命令为：以和上文 plan-only 相同的 CUDA-hidden/Python3.12.13/target-first环境执行 `timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_rca_crosscheck.py`，cwd=`/data/ycfeng/tmp/megatron-target-685fb8b`，exit0；JSON/source digests/guards/volume与plan drift在 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_rca_crosscheck.json`，stdout/stderr同名文件。CPU测试不是4GPU native actualflags采集，也没有证明future Qwen native/strict worker成功。

本节交付命令与路由诊断后停止。累计**actual Qwen prepare1、all-rank CPU argument preparation0、Dense recapture0、registry edits0、registrations0、cloud/platform operations0、GPU submissions0、commits0**。只有允许scratch和本份新report发生本agent写入；taskprogress/tickets、所有旧reports、active1724/1723/Dense1752 source和jobs没有被本agent修改或操作。新报告内已把14:54的source-match事实与15:02的后续drift分开，未重写历史原件。

### Lead-provided operational metadata — separate from this local investigation

最新用户/Lead 报告已通过 personal SSH metadata 检查：Qwen overlap exact cloud slot `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb` **ABSENT**；Dense-overlap store 和 native Dense1115fk store存在。task root 的 `statvfs` available 为 **72,788,718,206,976bytes**，这是 shared free space，**没有 reservation**。本agent未运行该 SSH、cloud 或platform检查；此信息来自Lead，不能计为本地扫描、reserved capacity或fresh-capture measured upper bound。上文“cloud slot未检查”描述的是14:51–14:54本agent的原执行范围；Lead此后已补充slot状态。

Lead同时报告 native executor real-iteration/detached-mount修复，以及SDK mandatory tenant可在**新plan和新budget**中显式声明、Halley正在处理strict verifier的exact-approved-multi支持。它们由Lead/owner实施；本agent未验证相应runtime路径或改代码。当前scratch旧plan/budget不会自动获得新tenant/mount/source binding，也不因有sharedfree就获准提交。实际launch前由Lead以冻结后的新plan+budget完成这些真实约束；本轮保持一次prepare与只读Dense机制交付边界。

### Final Lead handoff: minimum fresh Dense producer → qualifier → consumer binding

续接仅按用户要求读取当前源码并完成路线交付；**没有运行 prepare、CPU/GPU probes/tests、consumer 或 platform/cloud**。以下是现有API/CLI的源码可达性结论，不是新runtime PASS；source pin数字仍引用15:02原观察。本节与前面的完整命令JSON共同组成最小交付。

| Order | Exact existing entry | Required real output / binding |
| --- | --- | --- |
| 1 | `capture_target_native.py:main`，原 Dense argv、`--audit-work`，不传 `--case dense` | 新4-rank×15step rank audits、initial-state/pipeline/reduction文件、actual `dataloader_flags`；未来native owner还必须发布新的 `business.json` 和release证据。 |
| 2 | `qualify_target_dense_operands.py:main` → `qualify_capture`，`--case dense --native-directory <fresh>` | 从新business绑定的全部audit和tensor做full CPU qualification，生成新的 `native_directory`、`native_business_sha256`、`initial_states`、`reductions`、`pipeline`、actual `dataloader_flags_sent`；新CPU owner绑定qualification digest/release。 |
| 3 | `target_dense_fake_work.py:main` → `run_replay`，显式 `--case dense --native-directory <same fresh> --qualification-report <same fresh qualification> --rank R` | 每个rank读取同一新store的business/本rank audit；核验business SHA、audit SHA、initial bytes/mtime及flags contract，再从新business的 `command`恢复原训练args，执行全部strict15steps。 |
| 4 | `prepare_target_dense_timing.prepare_plan/check_plan` 与 `target_dense_timing_matrix.rank_commands` | 外层evidence/source aliases、CPU guard、child argv、owner/release/source闭包、新plan和budget都指向上述同一套fresh inputs；正式timing/simulator准入不能继续使用旧1115fk/fo。 |

精确consumer命令数组（ranks0..3）、future paths和绑定要求保存在 **`/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_recapture_consumer_binding_route.json`**。其中native=`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1`，qualification=`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_20261207flags1/qualification.json`，strict输出=`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_flags_consumer_20261207flags1/rank{0,1,2,3}`；全部为未执行proposal，未查询cloud namespace。每条consumer命令属于未来获准的1H800 worker，不是本机CPU可执行的验证，也不是新formal allocation plan。没有 `--timing-mode` 的这些命令使用现有strict-audit路径；不能把它们的未来成功代替formal5/10/3。

**最小consumer机制已存在，当前缺口在新publication与外层路由绑定。** Default Dense的 `case.configuration is None`，`target_dense_fake_work.run_replay`不强制`native == case.native_directory()`；它接受显式fresh目录，并要求qualified/native business/hash一致。它从 `business["command"]` 中 `--audit-work`之后恢复原training args，因此fresh capture business必须保留真实完整command。与此不同，capture入口的named-case分支要求configuration，故capture时不能添加`--case dense`。这两个入口的同名参数规则不同，不能混用。

Consumer前置拒绝依据包括：qualified passed/completed、native qualified/completed、qualified native_directory等于显式fresh目录、qualified native_business_sha256等于实际新business、audit位于fresh目录且SHA匹配；`replay_dataloader_flags`校验实际rank0sent/各rankreceived/effective；initial-state bytes/mtime匹配。新capture/qualification owner与source closure的正式release绑定由外层planner/executor完成；不能仅凭直接child的路径参数替换完整调度准入。

### Final Qwen overlap readiness conclusion and exact entries

1. **Native argument admission入口**：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_target_overlap_operands.py --case expert_replicas_overlap --cpu-qualification /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json --plan-only`。本轮不再执行。`prepare_plan`中额外 `validate_control_readiness` 仅在`elif case.dense_te`分支调用；本case是Qwen，因此native capture**不以完整timing-readiness report为该分支前置条件**。保持current1原件；冻结后若其actual map仍match，Lead只需新plan/newmatchingbudget/tenant/mount身份，不必重做current1。保存plan的两项15:02drift和实际budget refusal保持未解除。
2. **实际native worker入口**：`run_target_overlap_operands.py --plan <new approved plan>` → `capture_command` → `capture_target_qwen_parallel_inputs.py` → `capture_target_native.main`，world8占满task8H800。Qwen32experts不进入Dense flags recorder；Qwen独立child也没有Dense flags contract。已有current1的真实`cases`/arguments/SHA检查通过；未来native audit、all-rank bucket layout、qualification及strict消费仍需实证。
3. **完整CPU timing-readiness入口**：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py`，函数`prepare(case_name,target_source,temporary_directory,native_cpu_output,output)`；CLI需要`--case expert_replicas_overlap --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory <fresh> --native-cpu-output <fresh CPU JSON> --output <fresh readiness JSON>`。它内部首先调用`prepare_target_overlap_cpu.py`，会重做8ranks；**没有复用current1的CLI选项**。它随后检查capture16cells、bucket replay fixture（实际patch安装、async work保持、每次DDP wait完成）、Qwen parallel40boundaries/40metadata、overlap operand/timed两个mode与统一source manifest。此项可以作为后续独立CPU readiness工作，但不能为了本native admission重复执行；本轮没有做也没有宣称readiness PASS。
4. **Native发布后的CPU operand qualification入口**：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_target_dense_overlap_qualification.py:prepare_plan` → `qualify_target_qwen_operands.py`。必须保留既有fixed ring hypothesis，并通过现有`replace(get_case('expert_replicas_overlap'), argument_qualification=current1.name)`在单次planning中选择真实current1；正式15step默认不会自动follow native owner，而是读旧basename。完整未来调用已记录在原residual report section4，未修改registry。必须先有新native submission/business/verified真实原件；不能在缺原件时伪造完整qualification plan。该CPU资格通过后，再进入`target_qwen_fake_work.py`的真实all-rank strict replay和后续timing。

完整timing-readiness的fresh输出不能覆盖current1或旧readiness。Readiness fixtures、native argument qualification、实际native operand qualification、strict GPU执行分别保留各自证据；本轮仅交付它们的最短依赖路线。**新增工作执行次数0，累计actualprepare仍1、argumentprep0、Densecapture0、platform/cloud0、registry/registration0、commit0。**


### Actual Dense four-rank CPU prerequisites — 2026-12-07 execution

**本次新增授权结果：4/4 actual CPU prerequisites PASS，4条原命令全部 exit0，无 preparation refusal。** 执行区间 `2026-12-07T15:11:46.293981+08:00` 至 `2026-12-07T15:12:11.157039+08:00`。本节更新前文“未来CPU命令/argument preparation0”的历史状态；只执行 prospective JSON 中四条 `cpu_prerequisites`，没有执行其中的 `native_capture` 或 `cpu_operand_qualification`。此前 Qwen plan-only 没有重跑，Qwen source/admission 状态没有在本轮重新验证。

新 scratch 唯一目录：`/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1`。本次唯一 worktree 写入是向本报告追加本节；production、actual qualification closure、progress/tickets、所有其他报告与已有 owner/job 均未修改，未 commit。

#### Exact invocation, limits and actual prepared outputs

原命令清单 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense_recapture_prospective_commands.json` 与本轮原字节副本 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/authorized_command_spec.json` 的 SHA256 均为 `32898be251b3ef2ad6f96d008637dd2f34c1ee71546ca5debe126d2f7b77b6f6`。副本保留原来的 PROSPECTIVE 字样作为输入原件；本轮实际执行范围以 `execution.json` 为准，不修改旧清单。

实际 driver 命令：

```text
python3 -B /data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/run_cpu_prerequisites.py
```

Driver 依次原样执行上述 JSON 中四条 `command`，原样使用各条 `cwd` 与 `environment`；这三项逐条相等检查 **4/4 PASS**。每条实际 command 前缀是 `timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B`，entry 为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/capture_target_native.py`。60s/30G 是实际施加的限制，未测量 peak RSS。

四条均使用 `--prepare-only --device-capability 9 0 --warmup-steps 5 --timing-mode off`，保持原 Dense training argv 并加历史 native command 的 `--initial-loss-scale 128`。cwd=`/data/ycfeng/tmp/megatron-target-685fb8b`；环境 `RANK=0..3, WORLD_SIZE=4, LOCAL_RANK=0, CUDA_VISIBLE_DEVICES=''`，禁用 pyc、三个线程变量均为1、target-first PYTHONPATH，TMPDIR 保持清单中的 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207`。完整 argv/env/cwd、起止时间、未舍入耗时、原始 stdout/stderr 路径及其 SHA 在 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/execution.json` 与 `rankR/execution.json`，没有凭缩写重建 command。

| Rank | Exit | Elapsed seconds | Actual prepared path | SHA256 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 6.442 | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/rank0/prepared/prepared.json` | `c720c85d8249095ba3dd8cb1a184b17ae20d318bc46485f2837f8da3d5443859` |
| 1 | 0 | 6.122 | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/rank1/prepared/prepared.json` | `7019f5fdbc052955f72e18b9c3bc546b5372556bc4813e430552fde2a80a1e28` |
| 2 | 0 | 6.120 | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/rank2/prepared/prepared.json` | `a3ab97a367406a0be15b6e37cfa2460761f65ab92415229e1b77591a4778fb56` |
| 3 | 0 | 6.175 | `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/rank3/prepared/prepared.json` | `4789647b40093f623cc4d765caaeaf0ed688d49afa964cbfa8b32299be3dbff7` |

四份真实 prepared 均为 `execution_completed=true`、rank正确、training argv逐项等于原 ready argv加loss128，也逐项等于 prospective native command 中 `--audit-work` 后的全部 argv。每份均报告 `microbatches=4`、`helper_calls_exact=2`、`layer_norm=FusedLayerNorm`，Python `3.12.13 (main, May 10 2026, 19:30:01) [Clang 22.1.3 ]` / Torch `2.11.0+cu130`。实际 entry 已完成 parse/validate、model/full configuration validation、runtime services 和本地 dataset helper 调用；不代表 CUDA training/runtime 完成。

每 rank 实际逐样本检查 **train120、valid8、test8**，available分别为 **266368、266248、266746**；检查每个样本的 tokens/labels/loss_mask/position_ids shape、token范围和有限loss_mask。四 ranks合计544次样本检查，不声称544个不同样本。dataset cache通过现有 `--prepare-cache-directory` 写入 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/cache`，prepared实际回读相同目录；原 argv 的 `--data-cache-path /data/ycfeng/tmp/megatron-core020-dense-cache-1115bs` 保持原值，未改旧 cache。

四份 prepared 的9项 source map完全一致，**36/36当前字节比较 MATCH、9 unique pins**。其中 target `pretrain_gpt.py`、`training.py`、pipeline `schedules.py` 和 compiled `helpers_cpp` 四项均与旧原件 `target_native_cpu_ready_1115bw.json` 相同；当前capture和recorder不是借旧哈希认定。执行前后13项相关 production/target source **13/13 unchanged**，最终metadata检查也无新增drift。此9项 map只是 entry 实际输出的 preparation identity，不能替代未来完整native/owner/source closure。

#### Resolved arguments and recorder reachability: observed versus inferred

rank0 stdout实际完整打印：world4、TP1/PP2/EP1/CP1，32layers/hidden4096/FFN16384/32heads，seq256/maxpos2048，microbatch1/globalbatch8，train15、FP16/local、mock/cyclic/NullTokenizer、vocab51200、initial_loss_scale128.0、`num_experts=None`。DP2由world/(TP×PP×CP)推得，原geometry没有换成Dense-overlap或TE case。

ranks1..3没有完整resolved参数打印。已读取 pinned target `megatron/training/arguments.py:1993`：`_print_args` 仅在 `is_rank0()` 成立时输出。其实际 prepared rank、validated argv、microbatches、runtime、datasets和source map已逐项检查；**没有伪造其他 ranks 的 resolved readback**。初版分析脚本错误地要求所有rank都打印参数，产生 `validation.json` 的1/4分析判定；这不是原生preparation失败。初版script/result保留，修正证据分类后仅对原输出做metadata检查，没有重跑prepare：

```text
python3 -B /data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/verify_prepared_final.py
```

最终 `/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/validation_final.json` 为 **4/4 PASS**，明确记录rank0直接readback与其他rank的打印限制，并绑定初版分析结果SHA。stdout原字节数rank0/1/2/3为 **55646/139/139/315**；rank0 stderr950bytes仅包含warnings，其他stderr为空，完整原始日志保留。修正没有忽略实际错误、改prepared或补齐flags。

当前 `capture_target_native.py:257` 的条件为 `options.audit_work and args.num_experts is None`，分支真实调用 `capture_dataloader_flags(args.rank, capture.report)`。rank0实际解析None，其他ranks实际validated相同argv；pinned parser的 `--num-experts` default确为None，future native command显式带 `--audit-work`，且 `NATIVE_WORK_AUDITS` 含None。因此**原Dense argv在未来native execution中满足recorder条件**；该条件可达的结论包含对ranks1..3的源码推断，不是已执行native分支的证明。

capture源 SHA `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1`；recorder源 SHA `50e2d1aa963552fcf44c6943a88510edd15e189d171aff1745992679ff75499e`。`--prepare-only` 在约line229写prepared后return，早于line257安装recorder；本轮四份prepared都**没有** `dataloader_flags` / `dataloader_flags_sent`。未运行WORLD broadcast、未生成native audit/business/qualification、未验证实际GPU flags transport。原1115fk/fo缺flags的consumer blocker仍需真实fresh capture和qualification解决，不能将此次4/4作为解除依据。

#### Minimum fresh consumer binding: precise existing entries, recommendation only

现有直接child已支持fresh默认Dense目录：`target_dense_fake_work.py:main`（line227）→ `run_replay`（line298），显式 `--case dense --native-directory <fresh> --qualification-report <fresh qualification> --rank R`。该默认case不强制registered native_directory；child会核对passed/completed、business SHA、native_directory、audit路径/SHA、initial bytes/mtime，并在line376调用 `replay_dataloader_flags`。line386从新business的真实 `command` 中 `--audit-work` 后恢复完整training args。**这里无需为切fresh目录新增child逻辑或绕过任何flags检查。**

后续最小需要修改的现有外层入口如下；本轮只建议，未实现：

| Existing entry | Smallest required binding change |
| --- | --- |
| `target_timing_cases.py:272`，`CASES["dense"]` / `TimingCase.evidence:223` | 选用真实发布的新native/qualification marker与新四件本地owner/business/report；保留1115fk/fo原件。 |
| `target_dense_timing_matrix.py:269`，`operand_evidence` | 使选定fresh evidence root真实生效；当前default Dense强制ORIGINAL而忽略task。 |
| 同文件 `dense_preparation_sources:274` 与 `dense_operand_prerequisites:596` | 让source closure和prerequisite均读取同一fresh四件，保留release、owner exit、4×15steps、SHA全部检查。 |
| 同文件 `rank_commands:104` 与 `prepare_matrix` 的 `source_aliases:869` | 让实际child argv和两个alias均指向同一真实fresh native directory/qualification；当前default Dense使用1115fk/fo constants。 |
| `prepare_target_dense_timing.py:39`，`require_dataloader_flags`，以及 `prepare_plan:48` / `check_plan:78` | CPU flags guard、closure、childcommands跟随上述同一fresh选择，随后才能冻结新plan/budget；当前guard仍读旧qualification。 |

**不能仅把NATIVE替换成 `case.native_directory()` 就宣称完成**：默认Dense `native_stem="target_dense_operand"` 是singular，而真实历史/拟议cloud store是 `target_dense_operands_...` plural；默认 `qualification_directory()` 也不能直接代替真实 `target_dense_qualification_...`。最小正确选择应以新qualification实际发布并已核对business SHA的 `native_directory`，以及新owner/report记录的explicit store/qualification identity为准，使上述所有消费者一致。

拟议fresh native仍为 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1`，qualification仍为 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_20261207flags1/qualification.json`。这两个cloud路径本轮未访问，也未发布或创建资格。本节没有新budget；前文Dense历史selected payload520454862470bytes与Qwen proposed2TiB仍分别是历史体积和proposal，不因CPU通过变成fresh measured值。

#### Scope counts and retained evidence

本次：**Dense exact CPU prerequisites4/4 exit0；metadata核对4/4 PASS；Qwen prepare0；Dense native capture0；operand qualification0；GPU/platform/cloud0；production/registry修改0；registration0；commit0。** 之前唯一一次Qwen plan-only仍保持其历史计数，不能与此次四条DenseCPU命令混算。无simulation predicted/actual pair，时序绝对/相对误差不适用。

精确证据：`/data/ycfeng/tmp/ticket10-overlap-native-prep-20261207/dense-recapture-20261207flags1/execution.json`、`rankR/execution.json`、`rankR/cpu.stdout`、`rankR/cpu.stderr`、四份上表prepared、`source_before.json`、`validation_final.json`、`verify_prepared_final.py`；初版 `validation.json`/`verify_prepared.py`保留为分析判定修正证据。收尾自检和本轮小文件manifest写入同一新scratch的 `check_progress.md` / `artifact_manifest.json`。没有更新先前scratch的check_progress或manifest，也没有改写旧报告。
