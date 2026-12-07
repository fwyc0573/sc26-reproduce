# Ticket09 allocation-v1 路由与 Dense operand registry 验证

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | 实跑 expert_replicas_overlap 当前源码八 rank CPU preparation，发布独立 current1 JSON；复核全部 source pins、历史字节保持及 native plan-only 成功，未提交 GPU。 |
| 2026-12-07 | 对 28 个已注册 worktree 的六个 registry basename 做定点定位；记录全部缺失、历史 CPU preparation 的 source drift 和现有 producer/readiness 入口。 |
| 2026-12-07 | 实现五个 Phase M case 的 allocation evidence 路由，记录实际 bounds 证据缺口；按追加请求支持真实 Dense business schema 和 qualification 文件名，并验证历史 schema2 与 sealed CP。 |
| 2026-12-07 | 保留 lead 的 released_native_reference/native_marker prerequisite 链；在该改动后复验 63 个 focused cases，通过并记录完整命令与日志身份。 |

范围：共享 worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`，起点 `5b9b3bbe75e6ec7b33e2db3c9f27435168ba080c`。这是 Ticket09 的 CPU 软件切片；Ticket09/10 的正式测量及 MG 均未完成。

本次授权：只编辑 timing case registry、matrix 的 allocation 函数、focused tests 和本报告；追加请求授权修复 registry 的 Dense 参数提取与 evidence 文件名。lead 负责 Q6、fresh Dense、producer admission、matrix prerequisites/source_paths/reference 区域。没有 GPU/cloud 操作、commit/push、其他 agent 或 CLI review，也没有改共享 progress、requirements、plan 或 tickets。

## 实现与验收结论

| 要求 | 结果与证据 |
| --- | --- |
| 五个 Phase M case 的 allocation-v1 路由 | `ALLOCATION_EVIDENCE` 明确注册 `dense`、`expert_replicas`、`tensor_parallel`、`dense_overlap`、`expert_replicas_overlap` 为 operational；路由本身没有注册数值 bound。 |
| 非 CP 不要求 CP operand_pilot receipts | 真实 `unit_contract` 在测试中禁止导入 `operand_pilot_evidence` 后，仍对五个 case 的完整 operational fixture 通过。只对两个 `RECORDING_CASES` 选择 operand-pilot 校验。 |
| 未知 case、缺失 evidence 拒绝 | 即使为未知 case 注入 bounds，也会拒绝未注册的 evidence route；缺失 rank/unit、外来 case、空 source、CP-shaped source、错误 component 总和、负 component、超限 bound 和多余 unit 均拒绝。生产五个 case 仍在读取 prerequisites 前拒绝 missing bound。 |
| 完整 unit 覆盖 | 对每 rank 的 strict 和 rep0/1/2 检查 exact members、strict dependency、attempt0/1、独立目录及 evidence 深复制；每 repetition 保留全部四种 mode。 |
| overlap residual 不被 allocation 代替 | 两个 overlap case 在 allocation fixture 可通过时，native/fake residual 仍返回 `qualified=False`、`policy_applied=False` 和 `No accepted case-specific residual policy.`；未注册新 residual policy。 |
| 历史 schema2 和 sealed CP | 保留原 policy、bounds、SHA pins 和读取路径；真实 cold2 CP1/CP2 unit_contract、tamper refusal 和 canonical projection 测试通过。 |
| 真实 Dense 参数 | `training_arguments` 读取历史 Dense business 顶层 command 的 `capture_target_native.py` 入口，移除 capture-only 参数，原样返回训练参数；不补写原件中不存在的 EP flag。验证四 rank、每 rank 有序 15 步、总 60 rank-steps 及 TP/PP/EP/global batch/train-iters。 |
| Dense evidence 文件名 | 修正为 `target_dense_operand_qualification_submission_1115fo.json` 和 `target_dense_operand_qualification_1115fo.json`。仍尊重 `evidence(task)` 的目录参数；不复制、改名或重标历史 artifacts。matrix 选择 ORIGINAL/active task 由 lead 负责。 |

本次编辑的代码与测试文件：

- `tests/integration/megatron_fidelity/target_timing_cases.py`
- `tests/integration/megatron_fidelity/target_dense_timing_matrix.py`：本切片只改 `_allocation_units` 的缺失证据文案和 `unit_contract`；其他区域的并行 diff 属于 lead。
- `tests/unit_tests/profiler/test_target_timing_cases.py`
- `tests/unit_tests/profiler/test_target_dense_timing_matrix.py`

## 注册前实际检查的 operational / measured evidence

下面是本地保留文件的观察，未读取 cloud，也不声称审计了所有外部历史存储。

| Case / artifact | 实际观察 | 为何没有注册 Phase M bound |
| --- | --- | --- |
| `dense`，`target_dense_timing_submission_20261119formal_rank{0,1,2}.json` | 三个本地旧 owner 均为 `Stopped`、`freeze_released=False`；rank0 SHA-256 `c6ed3abbf27dc8c47bdae6e6fc32ec29695f48ca97d4db61fb3c89993920e8a7`。 | 被截断、未释放的旧整 rank allocation 不能证明新 strict 与每个 repetition 的完整上界。旧 Dense Q6 PASS 不等于 current-source allocation 证据。 |
| `expert_replicas`，`target_qwen_expert_replicas_timing_submission_20261120qwenformal3_rank*.json` | 本地 8 个已释放成功 owner，ranks 0–7；各 owner 12 个 timing children；container startedAt→finishedAt 范围 **27.933333–32.700000 min**。 | 这些是旧整 rank/三 repetition 的观察值，没有对应新 strict unit 的上界，也没有新 allocation 启动至发布的逐 unit 注册依据；不能直接除以三或自行加 margin。 |
| `tensor_parallel`，同 marker 的 `target_qwen_tensor_parallel_timing_submission_*` | 本地 7 个已释放成功 owner，ranks 0,1,2,4,5,6,7；各 12 children；container 范围 **31.400000–33.950000 min**。 | 同上，且本地这组 receipt 缺少 rank3；没有补造或借用另一 rank 的 bound。 |
| 上述两组 Qwen source identity | owner 中 matrix 源码 SHA-256 均为 `7799400138939283683d279c8b2f038fa949db4a7fa29b55070bc8ccb3f17ea7`。 | 原始 source pin 保留；没有把历史执行升级为当前源码 formal evidence。 |
| `dense_overlap`，`target_dense_overlap_native_inputs_submission_20261121b3inputsb.json` | `Succeeded`、released、owner exit 0；container **93.65 min**；SHA-256 `318bad680e1010db4205c8c3164c8b21f65167d084ae087c8185c2019926fcb5`。 | 这是 distributed native operand recording，不能作为 singleton strict 或四 mode replay repetition 的 elapsed bound。 |
| `expert_replicas_overlap` | 本地匹配前缀的 JSON 是 `..._operand_cpu_20261121b3inputs.json` 和 `..._operand_cpu_20261121b3inputsb.json`，没有该前缀的已完成 singleton timing owner。 | CPU qualification 不证明 GPU allocation elapsed。 |
| 两个 overlap residual registry | native/fake entries 都仍为 `None`。 | 没有观察到可注册的 case-specific residual policy；显式保持 unqualified。 |

五个 Phase M case 的生产 bounds 仍未注册，分别缺少完整的 **16 / 32 / 32 / 16 / 32** 个 rank/unit bounds（合计 128；这里按未拆分的 strict + 三 repetition 计数）。需要各 case 自己的操作记录/测量，覆盖 allocation startup、cold child/model initialization、operand/check I/O、完整 15 步、profile flush、validation/publication，并有明确的上界依据及 source/runtime identity。若要拆 repetition，还需当前 `_allocation_units` 已要求的 measured split justification、reader/profile flush rates 和全部 mode 的不重不漏覆盖。本次没有从旧 elapsed observation 推导新的常数。

现有 sealed CP 文件仍使用原数值：

| Case | cold2 report SHA-256 | Units | 最大 bound (min) | formal_eligible |
| --- | --- | ---: | ---: | --- |
| `dense_te_cp1_s4096_pp4_det` | `5d220684733cdd965b533dc5ff32d4ce1c4f7254cb428e92293f415407cd7406` | 16 | 78.93862502301843 | false |
| `dense_te_cp2_s4096_pp4_det` | `eed28a7de0df5d71b10770b52b8c0d3ee6db73948094e7594345a98dffd0d827` | 56 | 101.0329101965063 | false |

两份文件均 `blockers={}`。它们的真实 source/owner/canonical projection 检查通过；它们的数值没有用于 Phase M。

## Dense 原件身份与目录交接

原件位于 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`：

| Artifact | SHA-256 |
| --- | --- |
| `target_dense_operand_submission_1115fk.json` | `d54da1c4719805ff9434146a12695ca43983f4bb6bfacaefb8be64c7a327dc0d` |
| `target_dense_operand_business_1115fk.json` | `7a5b35f74f7d5fd016b55cad1af09f6bb35b757638e381b260f58a5cf16cff17` |
| `target_dense_operand_qualification_submission_1115fo.json` | `8ad9597e4c37bf2630c09e3a8cb99c40c7dccd3b68f7646fae9b606f1be87fb1` |
| `target_dense_operand_qualification_1115fo.json` | `a03f4db6da88a5817c45a8d4e2c21cec0d7438298b7d2853e28f207f857b8dff` |

qualification 的 `native_business_sha256` 与上述原件一致，`ranks=4`、`steps=15`。真实 command 使用 TP1/PP2、global batch8、local transformer、fp16，未显式设置 EP。focused test 比较完整 argv tail，而不是只对参数数量断言。

已向 lead 提示另一个现存目录差异：qualification 中 `native_directory` 是 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk`，而当前 `case.native_directory()` 会生成 `target_dense_operand_1115fk`；`case.qualification_directory()` 仍生成 `target_dense_operands_1115fo`，实际历史 qualification store 使用 matrix 的 `QUALIFICATION` 常量。此次未改这两个目录方法；lead 的 Dense matrix 路径绑定须使用原件及现有 `NATIVE`/`QUALIFICATION` 身份。此项是交接事项，不是本报告证明已完成的 fresh Dense pipeline。

## 验证命令、结果与限制

工作目录均为上述共享 worktree。测试 Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python` = **3.12.13**；只读 JSON 检查使用 `/usr/bin/python3` = **3.10.6**。未激活其他 conda environment。临时输出都位于 `/data/ycfeng/tmp/ticket09-allocation-20261207`，`CUDA_VISIBLE_DEVICES=''`；测试未分配 GPU。

最终命令：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/ticket09-allocation-20261207 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/profiler/test_target_timing_cases.py tests/unit_tests/profiler/test_operand_pilot_bounds.py -k 'phase_m or unknown_allocation_route or overlap_allocation or operand_pilot_allocation_route or elapsed_admission or prospective_policy or cp2_has_no_timing_bound or dense_training_arguments or dense_operand_evidence or all_rank_commands_counts_order_and_short_socket or dense_registry_preserves_default_protocol or registered_cold2_allocation or cold2_bounds_do_not_authorize_other_cases or cold2_registration_rejects_invalid_report or released_two_step_analysis or registration_compares_entire_canonical_projection' --basetemp=/data/ycfeng/tmp/ticket09-allocation-20261207/final > /data/ycfeng/tmp/ticket09-allocation-20261207/final.log 2>&1
```

Passing condition：所有被选择的 supported/refusal tests 通过，实际 sealed CP readback 和 schema2 readback 通过；没有要求所有 Phase M 的 production `unit_contract` 成功。

最终结果：**81 passed, 650 deselected in 18.84s**，exit **0**，**PASS**。日志 SHA-256 `64c927b04bb65d59682fe8c67a16c4ce7a5d26251ce0aa6d35338650ef74f9b9`。

lead 最新 prerequisite 链改动后的复验命令（保留 `_matrix_prerequisites -> released_native_reference`、optional `native_marker` 与 native producer 直接使用 `prerequisites` 的调用关系）：

```bash
PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/ticket09-allocation-20261207 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/profiler/test_target_timing_cases.py -k 'phase_m or unknown_allocation_route or overlap_allocation or operand_pilot_allocation_route or elapsed_admission or prospective_policy or cp2_has_no_timing_bound or dense_training_arguments or dense_operand_evidence or all_rank_commands_counts_order_and_short_socket or dense_registry_preserves_default_protocol' --basetemp=/data/ycfeng/tmp/ticket09-allocation-20261207/lead-chain > /data/ycfeng/tmp/ticket09-allocation-20261207/lead-chain.log 2>&1
```

结果：**63 passed, 380 deselected in 0.77s**，exit **0**，**PASS**。日志 `/data/ycfeng/tmp/ticket09-allocation-20261207/lead-chain.log`，SHA-256 `337d5e2ca243e0d6cfe19ee85775ccf12504367f73254adc58d58099c1b41a7d`。`PYTHONPATH` 包含 profiler unit-test 目录以支持现有 cross-test imports；未改 lead 的 prerequisite 或 fresh-reference 区域，也未修改 fixtures 绕过新的正式 native-reference 要求。本次重跑验证选定的 allocation/Dense registry 路径与现有 replay fixture 兼容，不将其扩大为 fresh Dense pipeline 或全量 suite PASS。

中间验证：`focused2.log` 为 **34 passed, 397 deselected in 0.73s**；`cp-preservation.log` 为 **18 passed, 270 deselected in 20.08s**；`final-focused.log` 为 **63 passed, 380 deselected in 0.80s**。最初 `focused.log` 为 32 passed / 2 failed：新 residual fixture 写错了字段，真实 reader 报 `KeyError: unknown_activities`；已改为真实 schema 的 `unknown_activities` / `activities`，没有修改生产 residual 行为。初始 shell 没有 `python` 命令；后续明确使用上述两个解释器。

静态检查命令：

```bash
git diff --check -- tests/integration/megatron_fidelity/target_timing_cases.py tests/integration/megatron_fidelity/target_dense_timing_matrix.py tests/unit_tests/profiler/test_target_timing_cases.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py
```

四个 Python 文件通过 `compile(source, filename, 'exec')`；不会生成 pyc。历史数值 policy、sealed report SHA、原件 receipt 均未编辑。验证只证明 CPU admission、参数/文件名绑定和拒绝语义；未证明当前源码的正式 GPU fidelity、strict replay completion、资源准入或 fresh Dense reference readiness。

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 2｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 注册前检查实际 evidence | PASS | 上述 receipts、terminal timestamps、hashes 和完整性缺口已检查。 |
| 五 case 路由及 supported/refusal 验证 | PASS | unit_contract 真实入口覆盖；没有新增生产 bound。 |
| 追加 Dense registry 参数与文件名修复 | PASS | 真实 ORIGINAL receipts 及拓扑/步数负例验证。 |
| Phase M 完整生产 bounds 注册 | BLOCKED | 上述 128 个 unit 的完整 source-bound 上界证据未建立。 |
| 正式 GPU 测量、MG、commit/push | SKIPPED | 本切片的 lead 分工限定为 CPU；GPU 与 commit/push 由 lead 负责。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次 bounded allocation-v1 切片开始至最终测试｜**当前前沿：** Ticket09 allocation 软件交接；正式证据另行取得。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | focused tests 直接验证 Ticket09 第二项和追加 Dense 请求；没有扩展通用工具。 |
| D2 细节反复重试 | CLEAR | 一次 fixture 字段修正后通过；未反复尝试生产 workaround。 |
| D3 支线问题修补 | CLEAR | Dense 修复来自本次显式追加请求。 |
| D4 可并行任务停滞 | CLEAR | lead 分配文件所有权，lead/agentB/agentC 的工作独立继续；没有启动额外 agent。 |
| D5 超范围镀金 | CLEAR | 没有新 budget、fallback、policy schema 或 numerical correction。 |
| D6 分析空转 | CLEAR | 已交付路由代码、真实 evidence 缺口与可执行验证。 |
| D7 路线违背 | CLEAR | 保持无 GPU、无 commit 和历史 FAIL/pilot 隔离。 |

**文档检查：** S1–S6 均未发现本切片内的明显缺陷；Ticket09/10 的正式 acceptance 仍开放，不将本次软件验证标成 whole-ticket PASS。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. lead 整合 Dense ORIGINAL/current-task 路径和 producer/prerequisite 改动，并处理上述真实 cloud-directory identity 差异；完成标志为实际 prepare_plan/prepare_matrix 读取正确原件。
2. 在已有用户资源授权下取得五个 case 自己的 allocation 上界及 overlap residual 证据，审查后注册；完成标志为每 rank、每 unit 有完整依据，所有拒绝测试保留。
3. 并行继续 Ticket09 D1、Ticket10 native overlap 和 Ticket11 simulator 工作；共享 source candidate 达标后再进行正式 Phase M 测量。

## 4. 最值得关注的 3 点

1. 五个 Phase M case 的 operational 路由已支持，但生产 bounds 仍缺失，CPU fixture 的 12 min 不是测量或注册值。
2. sealed CP 和 schema2 保持独立历史身份；overlap 缺少 residual policy 时继续 unqualified。
3. Dense 原件参数与 qualification 文件名已修复；matrix 目录选择和真实 cloud store identity 是 lead 的后续整合事项。


## expert_replicas_overlap 六份正式原件定点定位（2026-12-07）

观察时间 **2026-12-07 12:53:12 HKT**（04:53:12 UTC），共享 checkout HEAD `f22ffc71ee55a9d66692dc8e38ab78fbdbbae233`。从真实 `case.evidence()` 取六个 basename，并在 `git worktree list --porcelain` 的 **28** 个注册目录中逐一检查固定相对目录 `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`，共 **168** 个确切路径；**找到 0，读取错误 0**。优先检查 qwen-overlap、overlap-timing、overlap-simulation、qwen-formal、qwen-output-shapes、target-reductions、cp2-consolidation；完整目录与逐路径结果保存在下述 scratch。没有递归扫描、cloud 操作、复制/重标证据、代码修改或 commit。

| 原件 | registry 确切 basename | 实际路径 | SHA-256 | 状态（限上述范围） |
| --- | --- | --- | --- | --- |
| Native submission | `target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json` | 未找到 | N/A | ABSENT |
| Native business | `target_qwen_expert_replicas_overlap_native_inputs_business_20261121b3inputsb.json` | 未找到 | N/A | ABSENT |
| Native verified | `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_verified.json` | 未找到 | N/A | ABSENT |
| Qualification submission | `target_qwen_expert_replicas_overlap_operand_qualification_submission_20261121b3inputsb.json` | 未找到 | N/A | ABSENT |
| Qualification | `target_qwen_expert_replicas_overlap_operands_20261121b3inputsb.json` | 未找到 | N/A | ABSENT |
| Timing readiness | `target_qwen_expert_replicas_overlap_timing_cpu_20261121b3formal.json` | 未找到 | N/A | ABSENT |

补充对两个已知 CPU preparation basename 的 **56** 个确切路径检查：找到 **34** 个文件、**2** 个内容身份，各身份出现在 17 个 checkout；读取错误 0。以下实际路径的共同父目录为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`；manifest 自身记录的 producer checkout 是 **trace-fidelity-target-reductions**，不因本地文件出现位置改变来源身份。

| CPU preparation 文件（不是上述六份正式原件） | SHA-256 | 文件内状态 / 当前观察 |
| --- | --- | --- |
| `target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputs.json` | `ff71304c2e781c3c481f9fffeafc2c3b5687e90863f5fb12f1943f5983e78ceb` | passed/execution_completed=true，world8、ranks0–7；7 个 repository pins 中 3 个已变化。 |
| `target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputsb.json` | `fa3a86a05d6f28436cf640b13e06b78cb88b6daf71eefdb230ec6eec4cebb500` | 同上；7 个 repository pins 中 2 个已变化。 |

两份 CPU report 的 argv 仍与当前 registry 一致，但 `b3inputsb` 在其原始 checkout 的 `megatron/profiler/core020_capture.py` 与 `tests/integration/megatron_fidelity/target_timing_cases.py` hash 已变化；`b3inputs` 另有 `capture_target_native.py` 变化。每份共有 1,660 个 source pins；本次仅核对 7 个 repository pins，未重新验证全部 target/runtime，不能宣称 current-source READY。完整 expected/observed hashes 见 `cpu-preparation.json`。

确切检查命令（工作目录为共享 checkout，`/usr/bin/python3` **3.10.6**；两条均 exit **0**）：

```bash
PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity PYTHONDONTWRITEBYTECODE=1 timeout 30s /usr/bin/python3 /data/ycfeng/tmp/expert-overlap-originals-20261207/locate_originals.py > /data/ycfeng/tmp/expert-overlap-originals-20261207/locate.log 2>&1
PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity PYTHONDONTWRITEBYTECODE=1 timeout 30s /usr/bin/python3 /data/ycfeng/tmp/expert-overlap-originals-20261207/inspect_cpu_preparation.py > /data/ycfeng/tmp/expert-overlap-originals-20261207/cpu-preparation.log 2>&1
```

原始 scratch 全部在 `/data/ycfeng/tmp/expert-overlap-originals-20261207`；本次未使用 `/data/ycfeng/tmp/trace-fidelity-q6-20261207`。`originals.json` SHA-256 `f09b8d6a291e06d9c1e10f67d92c8d7444f754c7746580a3a37e33d583912f66`；`worktrees.txt` `35db95c638d6843c8c33355fd57b01a17d06cd8e1dc8bc857d8410d681325a53`；`cpu-preparation.json` `aae854cec231d8a4bd8d11bee5a323f57ccfb557f09a25a7524487c4af4f5428`。

现有 native producer 入口如下，**本次未执行**；该命令引用真实历史 CPU report，因上述 source drift 不能作为当前通过命令。先用现有 `prepare_target_overlap_cpu.py --case expert_replicas_overlap --target-source ... --temporary-directory ... --output ...` 在冻结源码下生成新的 all-rank argument qualification，再将真实新输出传给 `--cpu-qualification`，保留历史文件。

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/submit_target_overlap_operands.py --case expert_replicas_overlap --cpu-qualification /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputsb.json --plan-only
```

直接 native 前置缺口是当前源码的 CPU report：world8 全 ranks、完整 manifest、未变化 source pins、registered argv/bucket/deterministic 配置；producer 还检查既有 released Dense runtime recipe 与 runtime pins，实际提交需要 `formal_operands` staged budget 和 live admission，本次均未重新验证或提交。**Qwen 的该 native producer 不直接要求缺失的 timing readiness**，不能把 `b3formal` readiness 当成其前置条件而制造循环。

后续正式证据链仍缺：native 三份成功发布/释放原件与真实逐 rank bucket layout -> `submit_target_dense_overlap_qualification.py --case expert_replicas_overlap` 的 CPU operand qualification（该 Qwen DP4 路径还要求真实 `--ring-schedule`）-> `prepare_target_dense_overlap_timing_cpu.py --case expert_replicas_overlap --target-source ... --temporary-directory ... --native-cpu-output ... --output ...` 的当前源码 timing readiness。后者必须包含通过的 capture/bucket fixtures、Qwen overlap operand/timed replay，以及 parallel replay 的 **40** 个 exact boundaries 和 **40** 条 metadata；没有从非 overlap 或 Dense 借用 readiness。这里列的是正式消费者所需证据，CPU readiness producer 本身可独立准备，不依赖先提交 native。

验收：**定点定位 PASS；六份正式原件均未取得，正式 readiness/数值 fidelity 不作 PASS**。范围只覆盖注册 checkout 的固定 task 目录与指定 marker，不推断其他目录、未注册 checkout 或 cloud 中全局不存在。按 check-progress 自检 D1–D7 无偏移，停止扩大搜索；Ticket09/10 的正式证据仍开放。


## expert_replicas_overlap 当前源码八 rank CPU preparation（20261207current1）

**结果：CPU preparation PASS；native plan-only PASS。** 本次独立前置 CPU 工作使用当前 consolidation 源码和实际 pinned target；没有等待 Ticket11 数值/源码候选完成，也不将本次结果作为正式 source candidate。唯一新增 repository JSON 为 `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json`，SHA-256 **`ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4`**。这是原 producer 通过 `--output` 新写的完整15-step配置 CPU argument qualification；新身份由明确输出路径区分，没有添加字段、改 registry 或借用 CP-only `--recording-marker`。它不是 native operand capture、operand replay qualification 或 timing readiness。

工作目录 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`，起点 HEAD `f22ffc71ee55a9d66692dc8e38ab78fbdbbae233`。解释器 `/data/ycfeng/envs/megatron-core020-cu130/bin/python`，**Python3.12.13 / Torch2.11.0+cu130**；Python executable SHA-256 `202c17d1671602a4ef1d43e9b2fdbef0769443f37bf5e51f6b603e0b2c27d9d8`。target source `/data/ycfeng/tmp/megatron-target-685fb8b`，配置/已释放 runtime recipe 的 target commit 为 `685fb8bd970185e9ac3283fe32a5d6667bf4b268`；该 source 目录没有 Git metadata，未声称从其 git HEAD 解析 commit。native planner 实际核对了其 pinned target manifest 与 released recipe 的一致性。

实际 preparation 命令（exit **0**；`prepare.log` 输出 `TARGET_OVERLAP_ARGUMENTS_CPU_PASS expert_replicas_overlap`）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/expert-overlap-cpu-20261207current1/tmp PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 600s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/prepare_target_overlap_cpu.py --case expert_replicas_overlap --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/ranks --output /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json > /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/prepare.log 2>&1
```

Passing conditions 为 registered argv/bucket/deterministic 配置、所有 ranks 的真实 preparation 完成、逐 rank manifest 一致且全部源文件 hash 当前匹配。**2026-12-07 13:01:21 HKT** 的实际回读结果：`passed=true`、`execution_completed=true`、world8，ranks **0–7** 全部通过生产 `prepared_rank_matches`；TP1/PP2/EP2/CP1，8 microbatches，global batch32，train-iters15，bucket40,000,000。每 rank 实际检查 train480 / valid3,200 / test3,200 样本，总 **55,040**，native dataset helper exact calls 总 **16**。**1,661/1,661 source pins MATCH**，8 份 rank manifests 与 aggregate 完全一致；全 manifest 保存在新 JSON 的 `source_sha256`。其 sorted-key compact JSON SHA-256 为 `35fd887647312fc235e8a49fc093c8c59f4d111fc02700c6f8940f5fc86d60dd`。

本次 producer checkout 的 repository source hashes（相对当前 worktree）：

| Source | SHA-256 |
| --- | --- |
| `tests/integration/megatron_fidelity/prepare_target_overlap_cpu.py` | `228edc8283df7b260eefcd91bfa73bfa06f9cb8a41742231c5524c0999631a57` |
| `tests/integration/megatron_fidelity/capture_target_native.py` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` |
| `tests/integration/megatron_fidelity/overlap_cases/expert_replicas_overlap.json` | `7a68b7ee33019025736970adf60adce588712000b24b12b580ae18f7fdbe9fc4` |
| `megatron/profiler/cmd.py` | `9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb` |
| `megatron/profiler/core020_capture.py` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` |
| `megatron/profiler/cp_primitives.py` | `68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b` |
| `megatron/profiler/core020_process_groups.py` | `7ac1ed7a99083003d106a0668e80920d9450b360d209382645f6ff1499d17a3b` |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9` |

Dataset extension `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/datasets/helpers_cpp.cpython-312-x86_64-linux-gnu.so` SHA-256 `1b96587de5df965624478bfe98c1d363694196c43a9b7f02f99b4b415a4c658c`。独立核查脚本只写 scratch，使用真实生产 checker，命令如下，exit **0**：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/expert-overlap-cpu-20261207current1/tmp PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/validate_qualification.py > /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/validation.log 2>&1
```

历史 `b3inputs/b` 保持：开始时记录前一定位任务发现的 **34** 个实际文件 SHA-256，完成后 **34/34** 完全不变。两种原始内容仍是 `ff71304c2e781c3c481f9fffeafc2c3b5687e90863f5fb12f1943f5983e78ceb` / `fa3a86a05d6f28436cf640b13e06b78cb88b6daf71eefdb230ec6eec4cebb500`。没有替换其字节或修改证据来源路径。

Native plan-only 最终实际命令，exit **0**：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/expert-overlap-cpu-20261207current1/tmp PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/submit_target_overlap_operands.py --case expert_replicas_overlap --cpu-qualification /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json --plan-only > /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/native-plan-after-dense-source.json 2> /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/native-plan-after-dense-source.log
```

最终 plan SHA-256 **`b614408bcb8c92de5bf54a2024553f93efd9bbc00ab16c01441b10fa59720868`**。**2026-12-07 13:03:04 HKT** 回读通过：qualification 路径/hash 与上述新 JSON 完全一致，**1,848/1,848 source pins MATCH**；描述8 GPU/64CPU/256GiB、15steps、8microbatches、`formal_operands`。这是计划资源描述，实际分配 GPU 为 **0**。registry 保持不变，故 plan 的 native marker 仍为 `20261121b3inputsb`；未把 current1 CPU report 冒充旧 native store。`plan_path`、`receipt_path`、`local_report`、`verified_path` 均实际不存在，stdout plan 仅在 scratch。

回读命令，exit **0**：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/expert-overlap-cpu-20261207current1/tmp PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/inspect_native_plan.py > /data/ycfeng/tmp/expert-overlap-cpu-20261207current1/native-plan-readback.log 2>&1
```

首次同参数 plan-only 的 stdout/stderr 分别是 scratch `native-plan.json` / `native-plan.log`，exit **1**：`task_module_sources` 访问当时尚不存在的 `tests/integration/megatron_fidelity/prepare_target_dense_timing.py`。随后共享 checkout 出现该模块及 matrix 的并行 Dense preparation 改动，因此按实际 source 变化重跑一次并通过；本 agent 未修改或绕过该 source checker。首次失败日志 SHA-256 `b1b2bd29dab225799eab4b535727297f504c1945755e828e472dc95e0d65aa5a`。系统级 `systemd-run --scope` preflight 曾因 `Interactive authentication required` 失败，实际执行改用已验证可用的 user scope，没有改系统权限。

限制与下一步：本次仅证明当前 argument preparation 和本地 native plan 构造，不证明 GPU native operand capture、qualification、timing readiness、strict replay 或数值 fidelity。**Ticket11 CODE milestone 已在317b56a验证；正式 shared source candidate 仍需 lead 完成整体 source validation**；之后 source 漂移必须重新核对，实际 submission 还需独立 staged budget/live admission。本 agent 只新增上述 output JSON、追加本报告；无 registry/production edits、GPU/platform/cloud 操作、commit/push。scratch 全部位于 `/data/ycfeng/tmp/expert-overlap-cpu-20261207current1`，**未使用 `/data/ycfeng/tmp/trace-fidelity-q6-20261207`**。按 check-progress 自检 D1–D7 无偏移；CPU prerequisite 已交付，正式六份原件仍未产生。
