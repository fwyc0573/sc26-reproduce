# Phase M operational allocation measurement adapter

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Lead verified543 combined checks after two isolated test-fixture fixes; recorded red/green evidence and active source-pin limits. |
| 2026-12-07 | 新增最小 diagnostic prepare/worker 与 CPU 验证；采纳 residual-policy bootstrap 澄清；修复 Franklin F1/F2，冻结三个源码文件并交接真实测量入口。 |

## 结果与授权范围

已交付独立可验收的 Phase M operational diagnostic adapter，支持 `dense`、`expert_replicas`、`tensor_parallel`、`dense_overlap`、`expert_replicas_overlap`。最终作者 CPU focused suite **55 passed in 99.77s，exit 0**。Lead 传回 Franklin 独立结果：**11 focused passed in 10.78s，F1/F2 closed，无其他 actionable P0/P1/P2**；reviewed hashes 与本报告三个 frozen source hashes 一致。作者未把 reviewer 的检查计入自己的 55 项。

工作目录 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`。写集仅以下四个新增文件：

- `tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py`
- `tests/integration/megatron_fidelity/run_phase_m_allocation_measurement.py`
- `tests/unit_tests/profiler/test_phase_m_allocation_measurement.py`
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_phase_m_allocation_measurement.md`

未编辑既有 registry、matrix/native executor、B.4 frozen sources、active CPU wrapper、历史证据、requirements/plan/progress/tickets 或其他共享记录；未 stage、commit/push；未进行 GPU、platform、cloud 操作。CPU fixtures 的所有写入位于本地 scratch；没有真实 `nvidia-smi` 调用、GPU child、submission、live admission 或 platform dry-run。没有注册 bounds、accepted residual policy 或 formal PASS。已有 128-unit 上界缺口未因 CPU 软件完成而消失。

## 请求与追加决定

[Original Request] 在此前 0/128 evidence-backed bounds 结论上，实现最小 operational diagnostic adapter，复用 `run_commands`、`strict_verdict`、`validate_capture`、`submit_target_native_timing.execute` 和现有 `operand_diagnostic` admission/release。不得借用缺失 bounds、调用 formal `MatrixRelease`、修改 frozen/shared code、伪造 timing component 或增加准备等待。先完成 expert rank0 strict/rep0 的独立 cold-allocation 计划，再按现有 family/commands 支持五 case。

[Original Request — explicit input selection] 允许显式选择 fresh qualification report 和原 native prerequisite JSON 根，保留 registry 原路径及原件；CPU artifacts 尚未就绪时 plan-only 清晰拒绝。Lead 负责新 CPU qualification、预算、真实提交、平台监控及封存。

[Original Request — diagnostic bootstrap clarification] 缺失 residual policy 只阻止 formal 接受；diagnostic 为 policy 收集 trace 时不要求先有 policy。仅复用原 workload capture/strict 判据，不为未使用 policy 增加 gate。所有 diagnostic 产物保留 `formal_accuracy_passed=False`、`formal_eligible=False`，并记录 policy declaration/missing 状态。

本报告按任务 requirements 的 D1–D3、Source preparation ownership、authoritative plan 与 Ticket09/10 的 allocation/qualification 条款验收此软件切片。Ticket09/10 的 formal numerical completion、MG、Phase C 均未关闭。上述追加决定以本次会话为准，旧 bounds 调查中的 policy refusal 不应解释为 diagnostic bootstrap 的 prerequisite。

## 实现与准入语义

`prepare_phase_m_allocation_measurement.prepare_plan(case_name, marker, rank, unit, *, qualification_report, prerequisite_records, task=None)` 返回冻结计划。`OperandInputs(TimingCase)` 只替换这次输入的 `evidence()['qualification']`，不修改 registry。其余 native/readiness/submission 文件仍按现有 `case.evidence(prerequisite_records)` 选择。命令来自 `rank_commands`，按 family 选择原 Dense/Qwen fake-work 入口，并替换原有的同一 `--qualification-report` / `--native-directory` 参数；没有为五个 case 各写一套分支。

| Unit | 原入口与协议 | 独立性 |
| --- | --- | --- |
| `strict` | 原 `target_dense_fake_work.py` 或 `target_qwen_fake_work.py`；不传 `--timing-mode`，保留 `--warmup-steps 5`，完整 15-step state audit，调用原 `strict_verdict`。 | 单独 cloud directory、plan、receipt、business、observation journal；无需先有 formal matrix。 |
| `rep0` / `rep1` / `rep2` | 对应 repetition 的 `off/on/nvtx/on_nvtx` 四 children，每个保留 5 warmup + 10 measured，原 `validate_capture`；两个 Nsight modes 保留原 profile wrapper。 | 每个 repetition 与 strict 分别申请/封存，诊断计划不借用 strict certificate；三个 repetition 均可独立构造。 |

只复用 `target_timing_release.attempt_rows` 的纯 row-generation，不创建 `MatrixRelease`、不调用 `unit_contract`，不提供 `upper_elapsed_minutes` 或伪造 `units` bound。计划中的现有 allocation policy 仅用于 runtime/placement identity；其中已有 threshold/margin 不构成本次 operational 上界。1 H800 / 8 CPU / 128 GB、现有 pinned image 和 mounts 保持现有机制；budget/time/storage 数值由 lead 的真实 staged approval 决定。

准入验证包括本地 native business identity、完整 world/15-step qualification、全部 rank initialization inventory、现有 native owner release/readiness、case arguments，以及 qualification 实际发布的 source pins。普通 Dense qualifier 的成功 schema 只有 `qualify_target_dense_operands.py` 自身 pin；adapter 接受这个真实 schema，不追补历史 replay pins。Dense overlap / Qwen 保留各自真实 qualifier 发布的 inventories，实际给出的每个 pin 都必须匹配。当前 replay source closure 另行绑定，不能宣称旧 qualification 曾观察未发布的 dependency pin。

普通 Dense 保留显式原件根，并在 source manifest 重新记录当前 bytes 之前调用现有 `target_source_drift`：原 native owner 必须有非空、全部匹配的 immutable TARGET pins；harness drift 按既有语义记录。其他 family/configuration 路径复用 `timing.prerequisites`，不把旧 native source 改成当前 source。worker 再核真实 native business SHA 和该 rank initial-state size/mtime；实际 native audit/reconstruction/state 校验由原 child 和 validators 完成。plan-only 不扫描 cloud payload 或重做完整 CPU qualification。

fresh report 直接以 path/SHA 绑定，历史 qualification owner 仅证明原件历史 release。记录 `fresh_qualification_release_asserted=False`，不伪称 fresh CPU owner 已释放；lead 负责随后真实封存。配置型 overlap 的 native directory 仍遵守现有 child 的 registered-directory 检查。

`residual_policy_missing` / `missing_residual_policies` / `declared_residual_policies` 只描述 registry declaration；`residual_policy_evaluated=False`。不会读取、验证或接受未被 workload 使用的 policy JSON。declared path 不证明文件存在或 policy 有效。缺失和 stale/malformed 的 unused policy 都允许 diagnostic capture；缺原始输入、过期 qualification、失败严格状态仍拒绝。business `passed=True` / child `verdict=PASS` 仅表示此次 diagnostic 的原 capture/strict 判据通过，不表示 formal accuracy。

`check_plan` 从显式选择的输入重新生成并比较完整计划，拒绝 command/protocol/resource/recipe/source 篡改。既有 `task_module_sources` 绑定可达源，加上原 native owner 的 TARGET inventory，未新增历史文件搜索；mutable staged-approval module 沿原机制排除。新的 recipe 补上共享 `placement()` 必须读取的 `REPLAY_IMAGE`，并在 allocation 前用现有 socket-path 算法拒绝过长 marker；没有修改共享接口。

## Plan-only 与后续真实执行入口

以下使用方法中的 `FRESH_QUALIFICATION` 和 `ORIGINAL_RECORDS` 是调用者必须提供的真实绝对路径。此处只展示命令，本切片未对 cloud 执行这些命令。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py \
  --case expert_replicas --marker 20261207phaseMbound1 --rank 0 --unit strict \
  --qualification-report "$FRESH_QUALIFICATION" \
  --prerequisite-records "$ORIGINAL_RECORDS"
```

将 `--unit strict` 改为 `--unit rep0`，即可构造同 rank 的独立四-mode allocation。也支持其他已证明输入完整的 case/rank 与 rep1/rep2。CLI 只输出 JSON，不写 plan/receipt，不调用 resource accounting：成功为 `submitted=false, admissible=true, plan=...`；未就绪为 `submitted=false, admissible=false, error_type=..., error=...` 且 exit 2。打印出的 proposal 不能预先占用最终 `plan_path`；最终 plan 由 executor 在 admission 后 exclusive 发布。

真实提交的唯一 adapter seam 是 `prepare_phase_m_allocation_measurement.execute`，它转交未修改的 native executor：

```python
from pathlib import Path
from prepare_phase_m_allocation_measurement import prepare_plan, execute
from target_timing_admission import require_staged_budget
from brainpp.rjob.struct import Task
from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
from steptron.utils.stepmind_control import RJobWorkers

plan = prepare_plan(
    "expert_replicas", "20261207phaseMbound1", 0, "strict",
    qualification_report=FRESH_QUALIFICATION,
    prerequisite_records=ORIGINAL_RECORDS,
)
authorization = require_staged_budget(
    plan, "operand_diagnostic", plan["resource_allocation_id"], 0,
    Path(plan["receipt_path"]).parent,
)
result = execute(
    plan, False, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks,
    get_rjob_client(), staged_authorization=authorization,
)
```

此片段交由 lead 在规定的 personal StepMind environment 和真实资源批准下调用。既有 executor 负责 admission、reservation、exclusive plan/receipt、source freeze、owner wait/accounting 与 release；adapter 指定 `worker_entry='run_phase_m_allocation_measurement.py'`、`release=release_measurement`。不新增 submit CLI 或替代 executor。未注册这份 exact plan 的 staged budget 时，现有 admission 拒绝，尚未写 plan/receipt、也未 spawn；不能借用 Dense preparation 或其他 marker 的预算。

## 真实观测、产物与证据边界

每次 allocation 的 exact paths 均在 plan 内：

| 字段 | 内容 |
| --- | --- |
| `cloud_directory` | 个人 cloud subtree 下 `phase_m_allocation_measurement_<case>_<marker>_rankN_<unit>`，children 写入其 `capture` 子目录。 |
| `plan_path` / `receipt_path` | task 下同 stem 的 `_plan.json` / `_submission.json`；receipt 沿 native executor lifecycle 更新。 |
| `local_report` | 同 stem 的 `_business.json`，含 command argv、log、returncode、原 validator verdict、artifact path/SHA、placement、source identity、formal flags。 |
| `observation_path` | 同 stem 的 `_observations.jsonl`，独立记录 publication 观察，避免 final report 对自己的 publication 计时。 |

journal 使用真实 `time.monotonic_ns()`，记录 `worker_entry`、`plan_and_owner_check`、`worker_preflight`、逐 child、逐 validation、每次 publication、`source_recheck`、`worker_report_complete` 的 start/end/elapsed 和 plan SHA。子进程 wrapper 在真实 `subprocess.run` 前后取时；完整 child span 包含进程启动、child 写出、退出与 Nsight flush，并记录完整 argv/cwd/log/returncode/error 和各 child 临时 cache 路径。未增加等待、retry、GPU 上 CPU preparation 或分量估算。

validation span 是 child 返回后到 verdict 的实际包络，包含 callback bookkeeping、JSON/trace readback、原 validator、artifact hashing 和 placement 检查；不伪称各内部操作被分别计时。非零 child 明确记录 `capture_validation_attempted=False`。publication span 记录实际 JSON 写出窗口、bytes 和随后读取的真实 report SHA；final marker 绑定已经写完的最终 report、publication count。source recheck 和 journal/hash 等包络内开销均保留真实观察，不补零、不加 margin。

release 复用现有 `verify_release`，再核 owner UID、单 replica、terminal/image/NFS/restart/exit、worker node、plan/source/artifact identity，重跑原 strict/capture validators，逐条核 child/validation/publication journal identity、ordinal coverage、monotonic consistency 和 final report SHA/bytes。成功证据追加 replica UID、node、原 terminated container window，以及原 job creation/start/finish（缺失值保留缺失）。不调用 formal sealing，不注册 bounds。

`worker_entry` 从本模块加载早期的 monotonic 起点开始；Python/process/container startup 之前、最后 journal append/close 及 process exit 尾部不被该 worker span 完整覆盖，必须结合后续真实 terminal container window。首次 allocation 的实际 GPU/runtime/存储缓存状态必须记录，独立计划不证明底层存储页缓存全冷。CPU callback 观察不能用作 GPU 运行时间或 operational 上界。即使真实 GPU diagnostic 成功，仍需逐 unit 上界依据和完整覆盖后才能注册；不能把一次 rank0 观察推广到 128 units。

## CPU 验证、失败纠正与冻结身份

环境：pinned `/data/ycfeng/envs/megatron-core020-cu130/bin/python` **3.12.13**；本地只读/文档检查 `/usr/bin/python3` **3.10.6**。未激活其他 conda environment。`CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`；pytest 禁用 cacheprovider，临时目录在 `/data/ycfeng/tmp/phase-m-allocation-measurement-20261207`。

最终作者命令：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
SIMULATOR_HARDWARE_TYPE=H800_SXM \
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest \
  -q -x -p no:cacheprovider \
  tests/unit_tests/profiler/test_phase_m_allocation_measurement.py \
  --basetemp=/data/ycfeng/tmp/phase-m-allocation-measurement-20261207/native-target-identity \
  > /data/ycfeng/tmp/phase-m-allocation-measurement-20261207/native-target-identity.log 2>&1
```

实际 **55 passed in 99.77s (0:01:39)**，exit **0**，**PASS**。最终日志 SHA-256：`a0a061e36df85320cd4337bedaa7b76acdd8f4433a5aca8660006385ebd3ad01`。

| 验证项 | 通过条件与实际结果 |
| --- | --- |
| 五 case strict/rep0 | 10 个 success scenarios 真走共享 `run_commands` 和原 validators/release；全部通过。CPU callback 产生 synthetic schema/trace，不运行 GPU child。 |
| 最小独立 allocation | expert rank0 strict 与 rep0/1/2 目录、plan/receipt/report/journal 分离；全部四 mode、15 steps 保留。 |
| 输入与状态拒绝 | missing/stale/wrong-native/truncated qualification、缺 initialization inventory、strict mismatch、trace/reduction/profile/source 故障均按预期拒绝。 |
| policy bootstrap | missing 或 stale/malformed unused policy 不 gate；显式 false formal flags 保留；未创建 accepted policy。 |
| plan/identity/publication 拒绝 | command/protocol/resources/recipe/source 篡改、restart/UID、artifact/journal/child identity 和 elapsed 篡改均拒绝。 |
| 现有 executor seam | 注入 CPU resource/job/worker/accounting fixtures，真实 native executor 构造指定 worker；缺 exact staged approval 在 spawn 前拒绝；无 platform call。 |
| runtime/marker | 原 `placement()` 函数使用 CPU 注入的系统查询结果验证 runtime，recipe 提供 REPLAY_IMAGE；过长 socket 在 allocation 前拒绝。 |
| Franklin F1 | 普通 Dense fixture 改为真实 qualifier 单 pin schema，strict/rep0 可准备；不改旧报告、不补历史 pins；missing/stale qualifier pin 仍拒绝。 |
| Franklin F2 | Dense/expert 的原 native TARGET pin 或实际 target bytes 改变均拒绝；Dense intentional harness drift 仍记录并允许；原 owner bytes 不被 adapter 改写。 |

初版 fixture 错误地给普通 Dense 追加 replay pin，导致作者早期 success tests 没暴露 F1；独立 probe 证明真实 schema 被拒绝后，已修正 reader 与 fixture。F2 probe 证明 Dense 重新记录当前 target bytes 前未检查原 native pin，已补现有 `target_source_drift` 检查。独立原始证据保持在 `/data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/{dense_qualifier_contract_probe.json,native_target_contract_dense.json,native_target_contract_expert_replicas.json}`；这些是修复前的负面观察，不改写为修复后 PASS。Lead 确认 Franklin 最终 11 focused checks 已关闭两项，review hashes 与下表一致。

中间作者 suites 为 37、43、45、47、50 passed；它们分别早于 policy 澄清、runtime recipe 和 F1/F2 最终修正，不用来替代最终 55-pass 结论。最初 basetemp 父目录缺失属于测试启动问题，已纠正。一次新增文件 whitespace 检查错误地把 `git diff --no-index --check` 的 diff exit 1 当失败；随后按“无 stdout/stderr 且返回 0/1”复核全部新文件，通过，无需代码更改。

真实旧 expert qualification 的 CPU plan-only probe 返回 exit **2**：`submitted=false, admissible=false`，拒绝的是 3 个 stale qualifier/reconstruction source pins，未要求 residual policy。命令为前述 plan-only 命令，实际 `--qualification-report` 为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_operands_20261118d.json`，`--prerequisite-records` 为其 parent。输出 `/data/ycfeng/tmp/phase-m-allocation-measurement-20261207/existing-qualification-refusal-final.json`，SHA-256 `b2959e3fafff3ba3cacaaadfd38b91a91ebc11cc2e68af4e2bbffbcbb2b628f2`。该 probe 早于只影响 Dense 的 F2 修复；最终 reader 对 expert 的路径未变。

冻结的三个文件通过 `compile(source, path, 'exec')`（未生成 pyc）及逐文件 `git diff --no-index --check /dev/null PATH` 的 whitespace 检查：

| 文件 | SHA-256 |
| --- | --- |
| `tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py` | `1a5f042bb792729d3a975e8b93fe2bc2f8ee2cd0e96b28daa15cc94da7b30561` |
| `tests/integration/megatron_fidelity/run_phase_m_allocation_measurement.py` | `62dddb11841f451f8e81c4ada06662a35cf08c291a20921520028e1cf2081883` |
| `tests/unit_tests/profiler/test_phase_m_allocation_measurement.py` | `1a974754fa06d61ee07ce161c5b18944aef0357768645952ed533ca7b02569b4` |

本地 exact B.4 receipt `target_full_profile_fake_submission_20261207m3_gpt175b_rank0.json` 回读 **48 pins，changed=[]**；receipt SHA-256 `1862b751c65db87941531c84766c4dd6879c34d1ae25bcb5b7ce421c1e4df9c4`。这是本地 immutable source identity 检查，不是平台状态、GPU 业务或 terminal 证据。共享 worktree 其他 dirty/untracked 文件属于并行工作，本切片不改动或封存它们。Lead 将执行 combined affected suite，再负责 commit/push。

无模拟 predicted/actual 数值对、绝对或相对误差；本次没有 GPU timing/fidelity 结论。真实测量前仍需 lead 提供完整 fresh CPU qualification、exact staged budget、prepared inputs 和有效平台资源准入，后续保留真实 worker/business/journal/terminal 产物。software ready for review/lead integration 不等于 GPU ready 或 128-unit bounds ready。

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 2｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Ticket09/10 本次 diagnostic adapter 切片 | PASS | 三个 frozen 新文件，显式 inputs、最小 strict/rep0、现有 executor/release。 |
| 本次 CPU 验证与交接报告 | PASS | 作者最终 55 passed；lead 转回独立 11 passed 与 F1/F2 closed。 |
| Ticket09 完整 operational bounds | BLOCKED | 仍缺真实 cold-allocation 观察与覆盖；本切片不注册数值。 |
| Ticket09/10 formal numerical completion | TODO | 任务 requirements 的原 5/10/3、5%/10% 条件保持；未新增 formal evidence。 |
| Ticket11 / Ticket12 (MG) | TODO | 属于 lead/其他并行切片；本切片不关闭这些 tickets。 |
| 本切片 GPU/platform/cloud/commit | SKIPPED | 明确分工给 lead；未执行。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进；先前 residual-policy bootstrap 误读已按用户追加决定纠正。
**检测窗口：** 最小 diagnostic adapter 请求至冻结验收｜**当前前沿：** 将已验收软件与 lead 的 fresh CPU evidence、预算和真实测量衔接。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | tests 只覆盖本 adapter 的真实 runner/release、准入与故障；通过后冻结，不扩展通用 API。 |
| D2 细节反复重试 | CLEAR | F1 对应真实 qualifier schema，F2 对应 immutable native target pin；分别按已复现原因修复，无参数 workaround。 |
| D3 支线问题修补 | CLEAR | 仅修改授权的新增文件，未扩到 frozen/shared code。 |
| D4 可并行任务停滞 | CLEAR | lead 负责 CPU qualification、历史 attribution、资源和平台；本切片不等待或操作它们。 |
| D5 超范围镀金 | CLEAR | family/既有 commands 复用，无新 registry、formal release、policy acceptance 或 bound mechanism。 |
| D6 分析空转 | CLEAR | 旧 bounds 调查结论直接转为可执行 adapter；未重复全 repo 历史扫描。 |
| D7 路线违背 | CLEAR | 最新 policy 澄清生效，diagnostic/formal 的 false flags 和证据边界保留。 |

**文档检查：** S1–S6 在本次软件切片未发现需改既有 plan/tickets 的缺陷。历史 formal gate 不被解释为 diagnostic bootstrap prerequisite；追加决定已记入本报告，既有共享记录保持原件。
**归因：** 无尚未纠正的执行偏离。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动；本报告已采用用户最新 clarification。

**需停止的偏离行为：** 无。三个代码文件已冻结，不再加功能或新 review rounds。

**接下去的路线：**

1. Lead 按分工完成单次 combined affected suite、整合与发布；完成标志为 exact frozen 文件的 combined 验证与真实 commit/push 记录。
2. Lead 将 fresh qualification、exact staged budget 与本入口衔接；完成标志为独立 strict/rep0 的真实 child、validation、publication、artifact/source identity 及 terminal window。其他 case 继续各自证据准备，不能从 rank0 推广上界。

## 4. 最值得关注的 3 点

1. 55 项作者 CPU tests 与 reviewer 11 项 focused checks 关闭软件缺陷；没有新增 operational 上界或 formal PASS。
2. 普通 Dense 消费真实单-pin qualifier schema，同时严格保留原 native TARGET pins；不会以当前 rehash 改写历史来源。
3. residual policy 可以由 diagnostic trace 后续形成；本入口不替 formal 接受，真实资源、CPU evidence 与后续封存仍归 lead。


## Lead integration result — 2026-12-07

**PASS: 543 passed,19 warnings in133.65s,exit0**, with no deselections. The exact reviewed adapter hashes above remain unchanged. The first combined run had538passed/5failed in133.45s; these five failures are independent of the earlier20historical-policy exclusions. A narrow reproduction returned5failed/3passed in5.44s. Four nodes relied on an empty real staged registry; a watchdog test directly assigned timing.TASK and polluted the following case. Changed only those test fixtures to monkeypatch the empty registry and restore TASK automatically. The same narrow command then passed8nodes in5.12s. Production validation and the actual budget registrations remain intact.

Final exact command (cwd is the worktree in this report):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
timeout 300s systemd-run --user --scope --quiet -p MemoryMax=30G \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
 tests/unit_tests/profiler/test_phase_m_allocation_measurement.py \
 tests/unit_tests/profiler/test_target_dense_timing_matrix.py \
 tests/unit_tests/profiler/test_target_native_reference_identity.py \
 tests/unit_tests/profiler/test_target_timing_budget.py \
 tests/unit_tests/profiler/test_target_timing_cases.py \
 --basetemp=/data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/pytest \
 --junitxml=/data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/junit.xml \
 > /data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/pytest.log 2>&1
```

The minimal red/green commands use the same environment/interpreter/scope, a60s limit, and these nodes in order: test_target_timing_cases.py::test_native_mock_dry_run_resources_hashes_mounts_and_admission, test_target_timing_budget.py::test_staged_watchdog_stops_at_elapsed_cap_and_records_observed_cost, test_target_timing_cases.py::test_dense_te_cp1_uses_only_its_own_inputs_and_full_window. Their basetemp/JUnit/log directories are fixture-red and fixture-green respectively.

Durable validation-time log identities:

```json
{
  "initial_combined": {
    "log": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/complete/pytest.log",
    "log_sha256": "c89a44d542b2cf2885b93b0c3f23ede12a2d76dce9fd72d3a09cbd36956dcc44",
    "junit": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/complete/junit.xml",
    "junit_sha256": "db778943bf51f050ba6dc6d1bcb349acdcf1cf3af7d34fbd459b76cafdf7aa18"
  },
  "minimal_red": {
    "log": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/fixture-red/pytest.log",
    "log_sha256": "fe9e8754740fab3dccd1a94a20eb60e6aa6e99005d63df075c2ffb8acf59c3c9",
    "junit": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/fixture-red/junit.xml",
    "junit_sha256": "942adc824dbc4e331b1ba7564b4045fe8f061ed384e7ca4b9bfe0fc900d5ae0c"
  },
  "minimal_green": {
    "log": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/fixture-green/pytest.log",
    "log_sha256": "80f857e868335e8bc060b84f9f00b1a48de6e6e6013f36b42d7f20ad851b0e0d",
    "junit": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/fixture-green/junit.xml",
    "junit_sha256": "858b124e9da6c519a9ae8615f451e5a471cbb59f703535976b4fe1a749794e7e"
  },
  "final_combined": {
    "log": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/pytest.log",
    "log_sha256": "a6b4437e28686b20c110440c7535e4396b61a6b0456495fc0e8881a26b3d7176",
    "junit": "/data/ycfeng/tmp/phase-m-measurement-lead-20261207/final/junit.xml",
    "junit_sha256": "0cc2b93ff48e17e94f42289b4a437f5981d8cc09b17ba03b24fe02e3d113c584"
  }
}
```

The prior first combined command capped at60s exited124 before a final verdict; it is not a test failure/pass. The rerun above uses300s and a memory cap while remaining asynchronously observable. The19warnings are the existing PyTorch/fusion/AMP warnings in the recorded log. All tests are CPU fixtures; no GPU time or simulation error values are measured.

Actual source readback after fixture changes: B.4 has48/48 unchanged pins, and neither fixture file occurs in the active B.4 or two CPU qualification inventories. The two CPU plans each independently reveal one **pre-existing** drift in target_timing_resource_approvals.py from Dense registration commitd723a83 (13:37), after their13:30submission. Other1723/1722pins agree. This adapter suite does not repair, conceal or promote that active-job source mismatch; the eventual actual qualifier report and wrapper terminal result require separate verification.
