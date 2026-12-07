# Dense preparation independent review and F1 remediation — 2026-12-07

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Reviewed the Dense preparation working-tree slice against 317b56a, reproduced one P2 artifact-closure defect, verified focused CPU execution, and statically checked the subsequently authorized staged budgets and fixture change. |
| 2026-12-07 | Applied the explicitly authorized three-file F1 fix using existing hashes, added mutation regressions, and recorded focused validation and unchanged B4 pins. |

## 结论与范围

首次只读审查发现 **1 个 P2 correctness finding（F1）**，未发现 P0/P1。用户随后授权本 reviewer 在三个指定文件内修复。**F1 已修复并关闭：原 11 项加新增 6 个 mutation nodes，17 passed in 162.14s。当前限定范围内无剩余 actionable finding。** 执行入口的 `worker_entry` / `release` 复用已通过此前的本地非 dry-run 模拟链验证；追加 registry、fixture 和四份预算/实际 prepared plans 的修复前静态检查未发现新的 actionable finding。

仓库：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`。基线和审查开始时 HEAD 均为 `317b56a22e2b34aa210cb85278a47e442ecadd01`；被审查内容是该基线之上的未提交 diff 与新增文件。没有后续已提交 commit 可供 three-dot diff 审查，因此使用 `git diff 317b56a -- <scoped files>` 并直接读取新增文件。

依据当前 `requirements.md`、`plan.md`、Ticket09 和本次明确指令，检查 fresh capture 替代 mandatory historical fit、完整 15 steps / 三条 optimizer CMD / 一次实际 update 的校验契约、current-source closure、released owner 和 artifact 绑定、真实 simulator 的四 rank / ordinals 5–14，以及 CPU/GPU/fidelity 证据边界。独立审查由当前 reviewer 完成；没有读取另两位 agent 的报告。`context_readiness.py` 仅做字节摘要对比，没有审查其内容。B4 job 和 source freeze 未被本次审查操作。

## Spec finding

### F1 — [P2, original finding] 在 admission 和后续消费时校验实际 artifact 字节

以下是修复前的缺陷与原始复现，保留用于追溯。原始主要位置：`tests/integration/megatron_fidelity/prepare_target_dense_timing.py:133`（`released_fit`）；相关位置为同文件 `:153`、`:163`、`:183`、`:191`。消费后果位于 `target_dense_timing_matrix.py:330` 与 `:586`。

`release_fit()` 在释放时会校验 capture artifact 的实际哈希，但 `released_fit()` 随后只是从已冻结的 business report 重建 artifact 清单；它没有再次将清单与实际文件比较。`admit()` 只给 `Inputs.expected` 赋清单，复用的 `analyze_admission()` 实际只读取 `on` 的 business/trace，所以 release 后变化的 `on_nvtx` trace/profile 或 log 可以绕过这一步。发布前的最终校验也只有 `sources | inputs`，不含 capture artifacts。

同样，`read_preparation()` 校验 `source_sha256 | input_sha256`，再比较两份 artifact 字典是否相等；它没有校验该字典对应的实际文件，也未重验 admission 中各 sample 的 `simulation_sha256`。因此已变化的 capture/模拟结果依旧可以伴随 `passed=True`、`four_rank_admission_completed=True` 和 `admission_capture_is_current=True` 被消费。这里确认的是已保留证据与实际文件不一致，不推断不存在过原先的成功执行。

**确定性复现：** 所有修改均发生在新建的本地 synthetic scratch；没有修改任何生产或 cloud artifact。

1. 用原 fixture、真实 `run_commands` / `validate_capture` 完成四 rank、两种 mode，并通过实际 `release_fit` 和 synthetic terminal reader 释放。
2. 在 release 之后给 rank0 的 `on_nvtx` trace 追加无效行。该文件的实际哈希与 receipt 中摘要不同，`admit()` 仍完成十次真实 analytical simulator subprocess 并发布通过的 preparation。
3. 恢复 scratch trace 后，分别在发布后的 `on` trace、Nsight profile、capture log 和一份 `simulation.json` 追加字节。每次 `read_preparation()` 都仍返回原 preparation；`on` trace 变化时，实际 `source_paths()` 加 `prerequisites()` 也仍返回 `admission_capture_is_current=True`。

保留的 probe 输出：

```json
{
  "admit_accepts_changed_released_nvtx_trace": true,
  "changed_released_nvtx_trace_hash_matches": false,
  "read_accepts_changed_on_trace": true,
  "matrix_accepts_changed_on_trace": true,
  "read_accepts_changed_nvtx_profile": true,
  "read_accepts_changed_capture_log": true,
  "read_accepts_changed_simulation_result": true
}
```

修复建议：在 admission 和 preparation 消费入口，将 released capture artifact 清单与实际文件哈希核对；对十个 simulator 结果也使用已经记录的 `simulation_sha256` 核对实际字节。缺失或变化必须拒绝消费，并补充以上生命周期阶段的 mutation regression。不要仅比较两份从相同 report 派生的清单。首次只读审查未实施修复；用户之后明确授权的实现和验证见本报告末节。

`test_report_2026-12-07_ticket09_dense_preparation.md:29` 关于 capture artifact 验证的表述只在 release 时完整成立；现有测试不能支持 admission/read 阶段也已闭合的更强结论。这是 F1 的证据缺口，不另计重复 finding。

## Standards 与其余需求检查

没有另行报告命名、样式或非 correctness 建议；未发现独立的 P0/P1/P2 standards finding。

| 需求 | 本次观察 | 结论/限制 |
| --- | --- | --- |
| Fresh preparation 替代 old fit | Dense diff 不再要求 `20261119zzdj` fit 或 `20261119do` admission；新 plan 不含其 pins，原 native operands/readiness 继续保留 | 本次检查通过 |
| 完整工作量 | 四 rank 两 mode 均调用现有 validator；rank0/1 每 mode 160 coarse records，rank2/3 为 200；15 sample 的 update count 必须为 1；缺 reset、update count=3 和 truncated window 被拒绝 | 校验契约通过；实际 GPU 执行未由 reviewer 验证 |
| Current-source closure | 1,752 pins，包括 producer、worker、实际 native executor、capture/CMD、simulator 代码/配置；executor import closure 唯一排除项是允许后续注册的 resource approvals 文件 | 首次源码检查通过；当时的 artifact closure 缺口由 F1 记录，修复见末节 |
| Terminal release | 实际 release callback 拒绝 restart=1/unreleased receipt；非 dry-run executor 本地模拟成功写出 terminal Succeeded、owner exit0、business digest，`released_fit` 可消费 | 真实 platform reader、admission 和 spawn 使用本地 mocks |
| 实际 simulator allrank5–14 | 十次实际 analytical subprocess，逐样本检查四 rank，每 rank optimizer batches `[0,1,2]`、三条不同 UID、三段 1 ms 原始 fixture duration | 功能检查通过；首次发现的结果字节校验 F1 已有后续修复 |
| CPU 不冒充 GPU/fidelity | `formal_accuracy_passed=False`，native `actual_ms=None`；报告明确 synthetic profile/输入边界 | 未发现错误的 GPU/fidelity 宣称 |

## 追加 staged budgets / fixture 静态复核

本节记录修复前的静态检查。用户随后明确加入真实 staged budgets 和对应 fixture 修改。检查现有注册机制，没有改 registry/schema/执行器。四份 `resource_budget_dense_preparation_20261207m1denseprep_rank*.json` 均通过现有 `require_staged_budget()` 的本地文档校验，并与 `/data/ycfeng/tmp/dense-preparation-live-20261207/prepared_rank*.json` 的 canonical plan digest、contract、source map、case、marker、allocation 和 cloud 路径匹配。

| Rank | Registry 中的 budget SHA-256 | GPU / CPU / memory | Cap / artifact bytes / attempts |
| --- | --- | --- | --- |
| 0 | `d31b2742ad103fe8cb31669cb655662c9bea5034ab761c372cb259dc97d0bcc0` | 1 H800 / 8 CPU / 128 GB | 105 min / 17,179,869,184 / `[0]` |
| 1 | `6492ed861b271016a997355e7ba169ee63f98c45cdc17de720171d2c2b065344` | 1 H800 / 8 CPU / 128 GB | 105 min / 17,179,869,184 / `[0]` |
| 2 | `906a56973f54bad84ea0a0d8632d2fc48937b4e3cfdef67b987ff0b0575e23c7` | 1 H800 / 8 CPU / 128 GB | 105 min / 17,179,869,184 / `[0]` |
| 3 | `3d01b1aef279874639f95dce799b12451d540cb64b0fd6184e60f06a6ca31e2f` | 1 H800 / 8 CPU / 128 GB | 105 min / 17,179,869,184 / `[0]` |

每份仅一个 rank allocation / 一个 submission，`replacement_authorized=False`，105 GPU-min / 840 CPU-min，`max_concurrent_gpu=4`；四个 plan 的 1,752 个 source pins 完全一致并匹配本地文件。105 min 在批准文字中明确是 diagnostic cap，未当成 measured elapsed bound。每份 recipe 仅在原 `worker_recipe` 之后增加 `nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader`，查询输出进入作业标准日志；本次只读取该文本，没有执行。

`test_target_timing_budget.py:63` 将测试 fixture 的初始 registry 用 `monkeypatch` 隔离为空，替代对生产 registry 必须为空的断言。所有其余 refusal test 源码相对基线保持不变，teardown 会恢复生产 registry。Lead 报告的 budget/native identity `22 passed` 是 supplied evidence，本 reviewer 未重新执行或独立认证该测试结果。

追加静态 checker 首次运行曾错误假设每份预算的 `max_concurrent_gpu` 必须为 1。读取四份文档后确认其值为 4，而各文档实际只批准一个 1-GPU allocation/attempt；纠正 reviewer scratch 中这个无依据断言后 4/4 通过。原始失败保留于 `budget-static-first.log`，不是生产缺陷。

## Inspected files / lines

下表保留首次只读审查时的行号；修复后的两份代码行号见末节。依赖代码仅用于确认指定 slice 的调用和产物契约，不作为其他 slice 的独立 review。

| 文件 | Inspected lines / fields |
| --- | --- |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | Diff: 274–333、586–621；相关 validator/source context: 72–148、365–402、931–983、1055–1115 |
| `tests/integration/megatron_fidelity/prepare_target_dense_timing.py` | 全部 1–222；重点 26–36、68–95、98–202 |
| `tests/integration/megatron_fidelity/run_target_dense_preparation.py` | 全部 1–43 |
| `tests/unit_tests/profiler/test_target_dense_preparation.py` | 全部 1–276；重点 155–166、211–268 |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket09_dense_preparation.md` | 全部 1–105 |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | 155–240；243–276 用于区分函数复用与原生 CLI 默认行为 |
| `tests/integration/megatron_fidelity/release_target_dense_timing_matrix.py` | 15–33 |
| `tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py` | 45–142 |
| `tests/integration/megatron_fidelity/analyze_target_dense_q6.py` | 69–104、322–350、576–634、1102–1130 |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | 147–162；调用入口由实际 subprocess 验证 |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | 468–486 |
| `tests/integration/megatron_fidelity/target_dense_fake_work.py` | 1–42、175–209、240–270；仅 capture/report 上下文 |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | 26–197、221–309；本地 budget validator/owner receipt contract |
| `tests/integration/megatron_fidelity/target_timing_resource_approvals.py` | 全部 1–8，四条 registry entry |
| `tests/unit_tests/profiler/test_target_timing_budget.py` | Diff 的 fixture 60–65；原 refusal context 69–116；完整 diff 确认其他 tests 未改 |
| 四份 `resource_budget_dense_preparation_20261207m1denseprep_rank*.json` | 各 1–1809，全部字段经 JSON 读取和现有本地 validator 检查；关键预算字段 1778–1806 |
| 四份 `/data/ycfeng/tmp/dense-preparation-live-20261207/prepared_rank*.json` | rank0/1 各 1–1934、rank2/3 各 1–1936；全 plan digest、commands、recipe、source map 和资源绑定 |
| 当前 task `requirements.md` / `plan.md` / `tickets/09-legacy-non-overlap-simulation.md` | requirements 69–87、154–175；plan 152–184；Ticket09 全部 1–23；关闭前重读需求和 Ticket09 |
| 当前 task `progress.md` | 最近 checkpoint 用于 self-check 识别主线；未读取其他 agents 的 review/test reports |

## Executed commands 与证据

所有命令在指定 worktree 执行。解释器 `/data/ycfeng/envs/megatron-core020-cu130/bin/python`，Python 3.12.13、pytest 8.4.1；安装 metadata 的 torch 版本为 2.11.0，未由 reviewer 做 GPU/runtime qualification。`CUDA_VISIBLE_DEVICES=''`；没有 conda 切换。

只读发现/检查使用 `git rev-parse`、`git status --short`、`git diff 317b56a -- <上述 scoped files>`、`git log 317b56a..HEAD --oneline`、`rg --files` / `rg -n`、`nl -ba`、`sed`、`cat` 和 `tail`。最初的环境发现命令 `python` 不存在，随后全部使用上述固定解释器；两个不存在的猜测文件名查询没有产出证据。未通过这些查询执行任何 platform/cloud 操作。

实际 focused verification：

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
  tests/unit_tests/profiler/test_target_dense_preparation.py \
  /data/ycfeng/tmp/review-dense-preparation-20261207-131701/test_dense_review_probes.py \
  -k 'fresh_plans or existing_executor or worker_retains or release_requires or artifact_mutation_probe' \
  --basetemp=/data/ycfeng/tmp/review-dense-preparation-20261207-131701/pytest-focused \
  > /data/ycfeng/tmp/review-dense-preparation-20261207-131701/pytest-focused.log 2>&1
```

结果：**10 passed, 3 deselected in 57.81s**。其中 8 个原 focused nodes 验证 plans、dry-run、五个工作量/产物/source refusal 和 release；另外两个 reviewer scratch probes 验证非 dry-run executor 成功链及实际四 rank simulator/产物 mutation。Fault probe 的 pytest PASS 意味着成功复现了 F1，不能写成 artifact closure PASS。没有重复已报告的 479 suite。

追加静态校验（首次错误 reviewer 断言修正后，同命令重跑一次）：

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=tests/integration/megatron_fidelity \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  /data/ycfeng/tmp/review-dense-preparation-20261207-131701/check_dense_budgets.py \
  > /data/ycfeng/tmp/review-dense-preparation-20261207-131701/budget-static.log 2>&1

git diff --check 317b56a -- \
  tests/integration/megatron_fidelity/target_dense_timing_matrix.py \
  tests/integration/megatron_fidelity/target_timing_resource_approvals.py \
  tests/unit_tests/profiler/test_target_timing_budget.py
```

结果：预算 **4/4 PASS**，无真实平台调用；`git diff --check` PASS。另用固定解释器的 `ast.parse` 检查四个原 code/test 文件，PASS；用 `hashlib.sha256(Path(...).read_bytes())` 对比审查前保存的六个原输入，以及追加的 registry/fixture/budgets/plans 摘要。首次只读审查阶段没有修改被审查源码或原测试报告；后续授权修改限于末节的三个文件。

Source closure 检查命令为固定解释器在 integration `PYTHONPATH` 下读取 `prep.preparation_sources(prep.timing.TASK)`，并比较 `prep.timing.task_module_sources([Path(prep.__file__).with_name('submit_target_native_timing.py')])`；实际观察为 1,752 pins、executor 已绑定、唯一排除项 `target_timing_resource_approvals.py`。没有调用 submission 或 resource reservation。

Raw logs、仅本地 synthetic inputs 和本次 review 使用的临时复现脚本 位于 `/data/ycfeng/tmp/review-dense-preparation-20261207-131701/`：

- `test_dense_review_probes.py`、`pytest-focused.log`。
- `artifact_probe.json`：F1 的实际布尔结果；`executor_probe.json`：成功 release 链、7 个 artifacts、0 platform calls。
- `check_dense_budgets.py`、`budget-static.log`、`budget-static-first.log`、`budget_static_check.json`。
- `frozen_inputs.json`、`added_frozen_inputs.json`、`final_input_check.json`：审查输入摘要。
- `check_progress.md`：focused/static milestone 后按 skill 执行的自检，D1–D7 CLEAR、S1–S6 未发现当前 spec/plan/ticket 缺陷；下一步仅报告交付。

## Tests limits 与剩余事项

实际 simulator 已执行，但输入是 synthetic 1 ms CMD 和 synthetic profile bytes。十个样本的预测值均为 **32.36 ms**，native actual 均为 **None**；未计算 absolute/relative timing error，不能推断 GPU prediction accuracy、Nsight 有效性、实际 optimizer 更新或 Q6 fidelity。非 dry-run executor probe 复用了真实函数、worker 和 release callback，但 staged authorization/admission/spawn/live reader 是本地 mocks，shell recipe 没有执行。

追加 budget 检查仅验证本地 JSON/源码和已注册授权的一致性；不认证平台实时占用、quota、作业状态、真实 mount、watchdog 运行或实际存储使用。首次只读审查没有生产修改；整个审查及本轮修复均未运行 `nvidia-smi`、GPU/platform/cloud/SSH 操作、commit 或 push。B4 48-pin freeze 未变化。原报告的 479 pass 和 lead 追加的 22 pass 未由本 reviewer 复跑。

本报告的后续修复只关闭 F1 的本地 artifact 一致性缺口。真实 GPU captures、terminal/runtime 证据、真实 artifact admission 和正式 fidelity 仍由主任务完成，本报告不将其标为通过。


## F1 有界修复与 focused 验证

### 授权、实现与当前行号

用户明确要求直接修复，仅编辑本 producer、对应 preparation test 和本 review；不改 formal semantics、registry、schema 或 48 个 B4 pins，不 commit/push/GPU。平台监控、后续启动和预算重新封存由 lead 负责。本轮没有编辑其他 task records 或原 test report，没有重新审查 `context_readiness.py` 或读取另两位 agents 的报告。

| 修改路径 | 当前 inspected lines / 实现 |
| --- | --- |
| `tests/integration/megatron_fidelity/prepare_target_dense_timing.py` | 全文件 1–228；`released_fit` 115–137，在 135 使用 `timing.verify_hashes(artifacts)` 核对 capture 实际字节；`admit` 140–174，在 164–167 发布前复核 capture/source/input 与每个 sample 已有的 `simulation_sha256`；`read_preparation` 177–208，复用 `released_fit` 并在 206–207 核对模拟结果字节 |
| `tests/unit_tests/profiler/test_target_dense_preparation.py` | 全文件 1–357；128–139 为仅操作测试 scratch 并恢复字节的 mutation context；239–288 新增 release/admission 与执行期间 mutation 拒绝测试；291–349 保留真实十样本 simulator 验证并扩展 read/matrix mutation 检查 |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/review_2026-12-07_dense_preparation.md` | 保留原 F1、原始复现与只读证据，更新修复结论、精确命令、验证范围和限制 |

所有新增判断复用现有 `timing.verify_hashes`（`target_dense_timing_matrix.py:336–343`，仅查看，未编辑）。未增加字段或新 hash 规则。缺失文件由既有 hash verifier 返回 False；变更或缺失均拒绝。发布前 hash 失败继续保留 admission report，但不会写出 `target_dense_preparation.json`。原 `formal_accuracy_passed=False`、protocol、三条 optimizer CMD / 一次 update、15 steps 和 ordinal 5–14 契约保持原样。

### 精确测试命令与结果

工作目录为本报告开头的 worktree。环境仍为 Python 3.12.13、pytest 8.4.1，torch 安装 metadata 为 2.11.0；没有导入其 GPU runtime 做资格验证。CUDA 对测试和实际 simulator subprocess 均隐藏；没有 conda 切换。本轮独立 scratch：`/data/ycfeng/tmp/fix-dense-preparation-20261207-132656/`。

先只加入测试，保持 producer 为修复前字节：

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
  tests/unit_tests/profiler/test_target_dense_preparation.py \
  -k 'released_capture_artifact_mutations or admission_rejects_artifacts_changed_during_execution' \
  --basetemp=/data/ycfeng/tmp/fix-dense-preparation-20261207-132656/pytest-red \
  > /data/ycfeng/tmp/fix-dense-preparation-20261207-132656/pytest-red.log 2>&1
```

预期：六个新增 nodes 暴露未拒绝 mutation 的缺口。实际：**6 failed, 11 deselected in 49.40s**，exit 1；六项均为 `DID NOT RAISE ValueError`，不是环境或 fixture setup 错误。这是 F1 的 regression red 证据。

应用最小 producer 修复后，只运行本 preparation 文件：

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
  tests/unit_tests/profiler/test_target_dense_preparation.py \
  --basetemp=/data/ycfeng/tmp/fix-dense-preparation-20261207-132656/pytest-final \
  > /data/ycfeng/tmp/fix-dense-preparation-20261207-132656/pytest-final.log 2>&1
```

预期：原 11 nodes 和新增 6 mutation nodes 全部通过。实际：**17 passed in 162.14s (0:02:42)**，exit 0；没有 deselection。**F1 在本次授权范围内关闭。**

| 检查 | 明确通过条件 / 观察范围 |
| --- | --- |
| Release 后、admission 前 | rank0 两个 mode 的全部 7 个 artifacts 各执行 changed/missing，共 14 个 mutation 状态；`released_fit` 和 `admit` 均拒绝，admission output/report/preparation 均未创建；每次恢复字节后 release 可消费 |
| Admission 执行期间 | 4 个 fault-injection nodes：capture / simulation 各 changed/missing；simulation 选择 ordinal 14，capture 选择 `on_nvtx` trace；保留 admission report 且不发布 preparation |
| Preparation 消费 | 真实 admission 的全部 28 个 capture artifacts 和全部 10 个模拟结果各 changed/missing，共 76 个 mutation 状态；`read_preparation` 均拒绝，恢复字节后可再次消费 |
| 实际 matrix 消费入口 | `on` trace 和 ordinal14 模拟结果各 changed/missing；每种状态下 `source_paths` 与 `prerequisites` 都拒绝，共 8 次入口拒绝断言 |
| 原始功能 | 15 steps、3 optimizer CMD / 1 update、四 rank 的实际 analytical simulator ordinals 5–14、source drift/缺 profile/不完整窗口拒绝、live release contract、CLI/dry-run 和不回退 historical inputs 继续通过 |

执行期间 mutation 的四个 nodes 在 `analyze_admission` 返回边界注入本地文件，使用测试替身，专门验证 producer 的发布判断；它们不另行重复十次 simulator。实际 simulator 验证仍由原 all-rank node 完成，并对其真实输出实施后续 read/matrix mutation。所有 mutation 仅作用于新建的 synthetic 本地 scratch。

### 字节保护、自检与剩余边界

修复前副本为 scratch 下的 `prepare_target_dense_timing.py.before`、`test_target_dense_preparation.py.before`、`review_2026-12-07_dense_preparation.md.before`。通过 `git diff --no-index -- <scratch>/<filename>.before <current-file>` 检查实际修改；正常的 diff exit 1 表示存在预期修改。固定解释器的 `ast.parse` 对两份代码均通过；使用 `git diff --no-index --check -- <before> <current>` 对三个修改文件检查空白错误，均 PASS。修复后、通知 lead 重封存前，`hashlib.sha256(Path(path).read_bytes())` 对比 `protected_inputs.json` 的 14 个保护文件和 `b4_pins.json` 的 48 个冻结 sources，均无变化；该时点结果保存为 `fix_integrity_check.json`，不是对 lead 后续重封存操作的约束。Focused run 后再次确认 48/48 B4 pins 一致、28 个 scratch capture artifacts 已恢复原 hash；实际输出有 10 份 `simulation.json`，ordinals 5–14，每份 4 ranks，预测均为 32.36 ms。最终静态与输出检查保存为 `final_verification.json`。这些都是本地文件检查，不读取平台状态。测试末尾故意损坏 admission JSON 验证原 refusal；留下的 scratch 不是可用于生产提交的 preparation。

在通知 lead 重封存前的检查时点，四份旧 prepared plans 均绑定修复前的 producer SHA，已观察到其 producer pin 全部过期。这是本次 source 修复的预期后果：本报告中预算/plan 的 4/4 PASS 仅指修复前的历史检查，**不表示旧预算能授权修复后的计划**。Lead 按已分工的流程重新生成与封存 Dense plans/budgets；本轮没有代其修改 registry、预算或 prepared plans。固定 producer SHA-256 为 `72d7607536fc1bfcdf5b23a230ab6be724a72c4b1888018d8534b920117d74ba`；固定 test SHA-256 为 `d580ec0131a57ec4519c21a7417ee9375b943dc1c79925d65740901ce4188401`。

Focused milestone 后按 `check-progress` 自检：修复、focused 验证和 B4 保护均 PASS，交付报告为当时唯一 TODO；D1–D7 全部 CLEAR，本次 bounded scope 内未发现 S1–S6 明显文档缺陷，采用分支 A。完整 checkpoint 为 scratch 的 `check_progress.md`。源码固定及 17-pass 结果已在报告完成前立即通知 lead；此后仅更新本报告。

本轮没有重跑 479 suite，也没有重跑 lead 的 22-test budget/native-identity suite。CPU 输入仍是 synthetic CMD/profile；实际 simulator 输出不能证明 GPU 时延、Nsight profile 有效性或真实训练更新。Native actual 为 None，绝对/相对 timing error 无可计算的实测基准，formal fidelity 继续为 False。没有 GPU、platform、cloud、SSH、nvidia-smi、commit 或 push 操作。
