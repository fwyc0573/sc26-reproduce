# Ticket10 overlap residual / native CPU preparation

最新结果：actual extraction 与逐 step JSONL 审查完成，见 section10；此前 Running/未提取状态为历史记录。Accepted policies 仍未生成。

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Closed the actual historical diagnostic with per-step counts, observed categories, provenance limits and exact retained source/artifact paths; no accepted policy. |
| 2026-12-07 | Recorded Lead-confirmed submission through the unchanged launcher in live session35598; handed submission/terminal evidence and commit ownership to Lead while keeping all execution inputs stable. |
| 2026-12-07 | Added exact personal-SSH formal5 raw/SQLite stat, a task-local historical diagnostic CPU worker and pinned plan using the unchanged existing 0GPU launcher; recorded final CPU checks and submission/output commands without submitting. |
| 2026-12-07 | Completed bounded local CPU inspection, identified successful Dense formal5 native originals, verified current1 native operand planning and fresh native timing planning, and recorded exact prerequisite/producer routes without changing production code or historical evidence. |

首轮（只读调查）结论：**CPU 调查与可执行准备 PASS；四份 overlap residual policy BLOCKED，未生成 policy JSON。** Dense 有真实成功的历史 native timing 原件，优先恢复其 raw profiles 做 CPU attribution；不能把 registry 默认 formal4 的失败扩大成“没有 native reference”。Qwen current1 可以准备 registry 原 slot 的新 native operand capture；标准 operand CLI 不支持 fresh native marker。Formal GPU、platform、cloud、commit 均未执行。

首轮最终 steering：Lead 已续接；Planck 确认 128 allocation bounds 缺依据，Dense F1 由 Franklin 修复。这里不新增 bounds、不接管 F1、不扩 inventory。B4 首个 job 的平台状态由 Lead refresh；本轮只验证本地 receipt 的 48 source pins，不能据此推断 job 当前状态。


**第二轮交付：task-local CPU worker / plan 已准备完成，可由 Lead 用既有 launcher 提交。** 用户后续已授权 CPU 和个人 cloud 读写；本轮实际只做个人 SSH exact stat、local scratch 准备与本报告更新，未提交或停止任何 job。Sections1–5 和首份自检保留首轮检查时的证据/权限边界；section6 记录后续授权与交付，并替代首轮“尚未 stat cloud / 只准写报告”的当前行动限制。四份 overlap accepted policy 仍缺失。

路径约定（以下表中的 basename 均相对于对应绝对目录，未复制或重标原件）：

- `W = /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- `T = W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`
- `O = /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`
- `C = /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112`；首轮未读取 cloud，第二轮 exact SSH stat 见 section6。
- `L = /data/ycfeng/tmp/sc26-dense-compare-inputs-20261119`，既有 analyzer 本地 data root。

实际审查：当前 requirements/plan 的 2026-12-07 authoritative 部分、Ticket10、progress 的直接相关记录、`test_report_2026-12-07_ticket09_allocation.md`、`target_dense_residuals.py`、五份既有 case-specific policy、native operand/timing/qualification/readiness producer 和 Q6 attribution 消费路径。没有重复搜索 28 worktrees。

## 1. Existing native/fake evidence 与 policy 判定

`dense_overlap` / `expert_replicas_overlap` 的 registry 都为 `residual_policies={"native": None, "fake": None}`。`explain_case` 要求独立、case 一致的 policy；`explain_fake` 同时要求 capture kind、evidence、未变的原 source pins、逐 rank exact counts、匹配训练线程/step 的 NVTX launch provenance，以及每条 residual 的唯一归属。native 与 fake 必须分别举证。成功 operand capture、CPU fixtures 或 planned profile 路径均不能提供 out-of-CMD launch counts。

| Case / capture | 已知真实 evidence | 当前是否足以写 policy |
| --- | --- | --- |
| dense_overlap native | inputs/qualification 已成功；默认 formal4 timing 失败；后继 formal5 六窗口成功且 verified 对应 business。 | **否**：本轮可读原件只有 receipts/summary；三个 formal5 raw profiles 及本地派生文件缺失，未审查实际 residual rows。可先恢复现有 profiles，无需仅为这项历史调查立即重跑 GPU。 |
| dense_overlap fake | formal6 48-command matrix；ranks1–3 receipts Succeeded/released，rank0 Stopped、未 release；历史 progress 记录 rank0 仅 2/12、其余 12/12。 | **否**：未取得实际 launches；rank0 矩阵不完整，不能从 ranks1–3 推导 rank0 counts。 |
| expert_replicas_overlap native | current1 是完整八 rank CPU argument preparation；六份正式原件未取得。 | **否**：缺正式 native capture、真实 bucket layout 和 native timing profiles。 |
| expert_replicas_overlap fake | 本轮指定来源未提供这个 case 的完整 released native/qualification/readiness 链或逐 rank fake launch evidence。 | **否**：不能借用非 overlap expert policy / trace。 |

### Dense 原 native operand 与 qualification 原件

下表全部直接读取 `O` 原件，状态是文件记录，未重新查询平台。

| Basename | SHA-256 | 观察 |
| --- | --- | --- |
| target_dense_overlap_native_inputs_submission_20261121b3inputsb.json | 318bad680e1010db4205c8c3164c8b21f65167d084ae087c8185c2019926fcb5 | Succeeded / released / owner exit0 |
| target_dense_overlap_native_inputs_business_20261121b3inputsb.json | cf049ea4af3c5afd72ae9a40e5799ea16f980d7d06aece66bb39986076a683ba | execution_completed / qualified_native_operands；60 rank-steps |
| target_dense_overlap_native_inputs_20261121b3inputsb_verified.json | 002385c7b0a6ee2d5227187cbbcd1f2ccede41d79f9bedabeec0c356de89cca0 | passed |
| target_dense_overlap_operand_qualification_submission_20261121b3inputsb.json | 64358f2bcce317ebcf8730ac415b2b98defa37f0c45772bfbb19d42979ac9e30 | Succeeded / released / exit0 |
| target_dense_overlap_operands_20261121b3inputsb.json | 3cd937677205da51e7651a39c886c67767621388c939c7a09e99e0f27602c396 | passed；4 ranks ×15 steps |
| target_dense_overlap_timing_cpu_20261121b3formal4.json | df55210f8c76019790fc89adf11c20e6b8ee7bf4ab6e2b7a7c1bc64b6aac7883 | CPU readiness passed |

Operand capture 使用 timing off / work audit，提供 bucket/operand evidence，不等于 native/fake residual provenance。

### Dense timing：默认失败与后继成功必须区分

`O/target_dense_overlap_native_timing_submission_20261121b3formal4.json` SHA `51615c6259b78077610122bad1953a044a386f1a0e52fc5f22c06a0dd23c9e99`：Failed / released / exit1。其 business SHA `cbdde3a12a2436f08abce7c960e82652b8a2d742db690dfd55d08ea5fec27055` 为 execution_completed=false，仅 repetition0/off return0，没有完成的 NVTX window；verified 不存在。历史记录解释失败为 bucket wait-list order 与真实 launch order 的区别，不能据此推断 profile 已产生。

从 `O/progress.md` 的 “2026-11-25: dense overlap native timing succeeded on the fourth attempt” 记录直接定位并读取成功后继：

| O 下 formal5 原件 | SHA-256 |
| --- | --- |
| target_dense_overlap_native_timing_plan_20261121b3formal5.json | 738f264eb9c2781bd19102696e67283355f8cc34f4f8abaf81754e6039eaeaff |
| target_dense_overlap_native_timing_submission_20261121b3formal5.json | 72d30db5ff609f76ba1826f07b0856410df173a7c84f09c62d83587c46004810 |
| target_dense_overlap_native_timing_business_20261121b3formal5.json | d586e13add65262fd518591e3efa5de4af7cf83b68d5164353dce8698e3d8d98 |
| target_dense_overlap_native_timing_verified_20261121b3formal5.json | 9b56ec179e0ed05f228ef7d1def5c3812247f3341240e771cf89ac71dd12fcbf |
| target_dense_overlap_timing_cpu_20261121b3formal5.json | 1a049aa7a5057bae51d0b625c0ff11522bd82a65c2b06ee6741d68cb7090a5b7 |

正式原件观察：submission Succeeded / released / exit0；business execution_completed=true，six commands return0 / qualified_work=true，每窗口 1,980 条 actual-domain DDP bucket events；verified.business_sha256 与上表 business 一致。三次 off median 为 **360.410669 / 354.537523 / 353.175222 ms**，三次 Nsight NVTX median 为 **558.050536 / 555.330171 / 652.300913 ms**。这是历史 native wall-time 观察，不能当 fake/simulator prediction 或 residual counts；NVTX wall time 不替代 off reference。

formal5 native receipt 的 1,710 pins 中当前原路径有 4 项变化：`audit_old_dense_work.py`、`target_dense_fake_work.py`、`target_timing_cases.py`、`target_work_audit.py`。formal6 fake plan 的 1,705 pins 中有 2 项变化：`audit_old_dense_work.py`、`target_work_audit.py`。这些是**当前路径与历史 capture 的 source drift**；不能重 hash receipt/policy 来抹去。需要的原版本按 receipt 原 digest 保留/恢复，不能把历史测量提升成当前 source candidate 的测量。

formal6 fake plan SHA `efac48322118959cf775bb5f25ff6399aa1d31cde91b71e68cb62acb01ec3f7b`。ranks0–3 receipt SHA 分别为：`847f29c88c3f1c36585b02ec21ede10ef11f934195b803ca4be47b8808647421`、`b50bce7ed858c10cfd89e7a697633c0f880e3eba894534f7c81eb260fbf3df9f`、`abd45cff79f2be222cf000a0c184f2ddda7e7c8409a11488b6da8cfdb18cf1b0`、`5eabb154aac6ba622d69e64be774f92fdf468b718fd6b39d453132e92cab0bcd`；basename 为 `target_dense_overlap_timing_submission_20261121b3formal6_rankR.json`。

### 原 policy 字节与 fail-closed 实跑

| T 下历史 policy | SHA-256（未修改） |
| --- | --- |
| target_dense_fake_residual_policy_20261120.json | 63efe12f172f64185d3917736318c498123f64fa9456890becfca3de475ceaa0 |
| target_qwen_expert_replicas_native_residual_policy_20261120.json | 36a2e94f955f6a167f464432baf605dbc6becd29d5715b1a94f24bf7ab1158b1 |
| target_qwen_expert_replicas_fake_residual_policy_20261120.json | e3460ef90b05af6b1610bf116146b0cd8e9a74d2aa41d46e17767892a7abf3f2 |
| target_qwen_tensor_parallel_native_residual_policy_20261120.json | f1d84080438e9104d087995d918adf28812887642863c2eed526c6c92eca1c9a |
| target_qwen_tensor_parallel_fake_residual_policy_20261120.json | 799eb9ffcb8c6a64368baffcfa86f6d405a06b16838393d79f1a8d88731cce16 |

五份 policy 经真实 `explain_fake` 均被原 source drift 拒绝。共同 `trace-fidelity-target-reductions/megatron/profiler/core020_capture.py` expected `a50a7360b9c55a1f062e76b4297cf24cee10e3ad187a920721aa1f723b48f0c8`，actual `42057bb1cdbb2e8d710608a6d35ce5e4b90b95a2b6d260302cde9161c70d042d`；fake policies 还各有原 fake work source drift。向两个 overlap case 提供非 overlap policy，均得到 `Residual policy must be bound to this case`。

四次 missing-policy 检查（两个 case × native/fake）全部返回 `qualified=false, policy_applied=false`。这些检查使用空 activities 的最小拒绝输入，**不是实际 trace**，只证明不会因没有 policy 而自动合格。

## 2. 最短 residual evidence 获取路线

本轮先从 formal4 submission 与 formal6 matrix 中取 27 个确切 profile 字符串，再将 `C/<relative>` 按 `Inputs.resolve` 映射到 `L/<relative>`，定点检查 profile / 同 stem `.sqlite` / `.launches.json` 共 81 项，全部缺失；定位 formal5 后追加其 3 个 profiles 的 9 项检查也全部缺失。共 **90 次 exact local path checks，0 present**。没有递归 inventory，没有读取 cloud；`.launches.json` 也可能由 analyzer 写入另外的 output directory，因此这个检查不证明所有本地目录都没有派生结果。

先取现有原件，保留路径/marker/source 身份：

1. **Dense native producer**：`submit_target_native_timing.py` → `run_target_native_timing.py` → `capture_target_native_timing.py`。已有成功 capture 的准确路径为 `C/target_dense_overlap_native_timing_20261121b3formal5/repetition{0,1,2}_nvtx.nsys-rep`。后续获准读取 cloud 时，优先恢复这三个 profiles 及对应 sample/identity 原件到 `L` 的相同 relative paths；本轮未执行下载。历史 progress 记录 producer job `exp-1125-172619-975101`，不据此推断当前存储可达性。
2. **Dense fake producer**：formal6 plan 的 `commands[*].profile`；可先恢复完成 ranks1–3 的 18 个 profiles：`C/target_dense_overlap_timing_20261121b3formal6/rank{1,2,3}/repetition{0,1,2}_rankR_{nvtx,on_nvtx}/capture.nsys-rep`。rank0 缺完整执行证据，不能用这 18 份填补；正式补采使用 allocation-v1，不恢复 cleanpolicy 截断矩阵作 formal PASS。
3. **CPU attribution producer**：现有 `analyze_target_dense_q6.observed_profile` → `analyze_nsys_launches.analyze`，保留 `.launches.json` 的逐 rank/step unknown activities、correlation、launch tid/time、enclosing NVTX scopes。先用 native/fake 实际记录分开归类，逐 rank 验证 exact counts 和唯一 provenance，再写新的 case-bound JSON。没有自动“生成 accepted policy”的 producer；不能从名字、shape、非 overlap policy 或 receipt 的 wall time 猜 counts。

下面是**恢复已有 Dense native profiles 后的确切 CPU 下一命令**，本轮未执行，因为本地 raw inputs 缺失且输出不在本轮写授权内。它直接使用现有函数，不新建机制，也不通过缺失 policy 放行数值 gate：

```bash
# Run from W, using the environment in section 5. Raw profiles must already be recovered.
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$T10_PYTHON" -B - <<'PYCPU'
from pathlib import Path
from analyze_target_dense_q6 import Inputs, observed_profile
inputs = Inputs('/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119')
base = Path('/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_timing_20261121b3formal5')
out = Path('/data/ycfeng/tmp/ticket10-residual-formal5-native')
for repetition in range(3):
    stem = f'repetition{repetition}_nvtx'
    observed_profile(inputs, base/(stem+'.nsys-rep'), base/(stem+'.sqlite'),
                     out/(stem+'.sqlite'), include_overlap=True)
PYCPU
```

CPU prerequisite：上述三个 raw profile 或其真实 SQLite、可用 `nsys export`（若只有 profile）、原 capture/source manifests，以及逐 rank 完整 step labels。这里没有验证 `nsys` 本机版本/可用性，也没有导出文件。此命令只做历史 launch attribution；当前 formal source candidate 仍需自己的新测量。Dense formal5 profile 恢复前不必再分配 GPU 来重复同项调查。

## 3. Qwen current1 与 fresh marker：实跑结果

`T/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json` SHA **ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4**。

2026-12-07 **13:21:48 HKT** 起的最终现场复核：

| 检查 | 期望 | 实际 / verdict |
| --- | --- | --- |
| prepared_rank_matches | ranks0–7 全 true | 8/8 true，PASS |
| current1 source manifest | 全部匹配原文件 | 1,661/1,661 MATCH，PASS |
| native operand CLI --plan-only | 无 client / 不写 plan，输出有效 JSON | exit0，1,848/1,848 pins MATCH，PASS |
| plan output / receipt / business / verified | 本地未占用 | 4/4 absent，PASS；不代表 cloud slot absent |
| plan protocol | 正式15 steps，8 microbatches | TP1/PP2/EP2/CP1，DP4，bucket40,000,000，formal_operands |
| plan resources | 只描述，不分配 | 8 GPU / 64 CPU / 256 GiB；没有 job_created |

CLI stdout **325,183 bytes**，SHA `4f454751315a768effb5458e4d617dac29ba76f66a221038ea80008faf791837`，在 subprocess memory 捕获，未写新 JSON。plan marker 仍为 **20261121b3inputsb**，native destination 仍为 `C/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb`。

同一真实 CLI 的三个独立参数拒绝检查：

| 追加参数 | exit | error |
| --- | --- | --- |
| --marker 20261207t10inputs1 | 2 | unrecognized arguments: --marker 20261207t10inputs1 |
| --recording-marker 20261207t10inputs1 | 1 | Operand recording requires its own two-step window |
| --pilot-steps 2 --recording-marker 20261207t10inputs1 | 1 | expert_replicas_overlap: shortened operand windows require a registered fit case or CP operand protocol |

因此 current1 **可准备新 capture 的原 registry slot plan**；不能凭 fresh marker 另开正式 native operand slot。worker 的 cloud mkdir 使用 `exist_ok=False`；将来正式 capture 前必须检查该确切 cloud slot 和当前 source/budget/admission，不能依据四个本地文件 absent 就提交。128 allocation bounds 尚无依据，本报告不补造；不得移除 --plan-only 直接启动。

`submit_target_native_timing.prepare_plan('dense_overlap', '20261207t10native1', prerequisite_records=O)` 则已实际成功：6 off/NVTX windows、1,771/1,771 pins MATCH、四个新输出路径 absent，cloud destination 为 `C/target_dense_overlap_native_timing_20261207t10native1`。这是**native timing** 的 fresh marker 能力，不能套用到 operand CLI。一次初测误传 `timing.ORIGINAL`（实际指 native-mp-analysis）而缺 Dense business；改用上文明确的 `O` 后通过。没有重试 GPU，也没有修改 producer。

## 4. Qwen 六原件与后续 qualification/readiness 链

六份正式原件缺失沿用 `test_report_2026-12-07_ticket09_allocation.md` 在 12:53 HKT 的固定路径检查结论；本轮不重复其 28-worktree 搜索，也不宣称 cloud 全局不存在：

| T 下正式 basename | Producer / 取得条件 |
| --- | --- |
| target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json | submit_target_overlap_operands.py；完整 native owner/release |
| target_qwen_expert_replicas_overlap_native_inputs_business_20261121b3inputsb.json | run_target_overlap_operands.py；8×15=120 rank-steps、真实逐 rank bucket layout/operands |
| target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_verified.json | release_operands；business digest 与成功 release 对应 |
| target_qwen_expert_replicas_overlap_operand_qualification_submission_20261121b3inputsb.json | submit_target_dense_overlap_qualification.py；0-GPU CPU RJob，仍属 platform 操作 |
| target_qwen_expert_replicas_overlap_operands_20261121b3inputsb.json | qualify_target_qwen_operands.py；all-rank pipeline 与 local+peer reduction reconstruction |
| target_qwen_expert_replicas_overlap_timing_cpu_20261121b3formal.json | prepare_target_dense_overlap_timing_cpu.py；CPU fixtures/replays/source manifest |

最短链：**current1 → native 成功三原件及真实 all-rank layout → CPU operand qualification → source-bound native timing / strict all-rank replay → allocation-v1 完整5/10/3 → raw attribution → 独立 native/fake policy → Q6**。Readiness 可以在 CPU 上与 native 获取并行，不需要先等 native。

必须处理的现有路径绑定：正式15-step `submit_target_dense_overlap_qualification.prepare_plan` 默认仍读取 registry 的旧 CPU basename `target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputsb.json`；只有 pilot 分支才自动跟随 native_owner.cpu_qualification。该旧文件 SHA `fa3a86a05d6f28436cf640b13e06b78cb88b6daf71eefdb230ec6eec4cebb500`，既有报告记载其 2 个 repository source pins 已变。只在 native producer 传 current1，不能假设随后标准 qualification CLI 会自动选择 current1。不得覆盖旧文件或重 hash。

现有 `TimingCase.argument_qualification` 字段和 `get_case(TimingCase)` API 可在单次 qualification planning 中显式选 current1，不改 CASES registry、不改 marker/native directory。CPU 现场验证了该选择、training_arguments/native_directory 不变及 registry object 未修改；带真实 ring 调用 planner 后，在缺 native submission 处阻塞。**尚未获得完整 qualification plan，更未声称 API 链端到端通过。** 下面是原件到齐后的具体 prepare 调用，不新增 wrapper / production path：

```bash
# NOT EXECUTED: writes a future qualification plan after successful native publication.
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$T10_PYTHON" -B - <<'PYQUAL'
from dataclasses import replace
from pathlib import Path
import target_dense_timing_matrix as timing
from target_timing_cases import get_case
from submit_target_dense_overlap_qualification import prepare_plan
cpu = timing.TASK/'target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json'
case = replace(get_case('expert_replicas_overlap'), argument_qualification=cpu.name)
ring = Path('/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_ring_20261118d.json')
plan = prepare_plan(case, task=timing.TASK, ring_schedule=ring)
assert plan['cpu_qualification'] == str(cpu)
timing.write_json(Path(plan['plan_path']), plan, exclusive=True)
print(plan['plan_path'])
PYQUAL
```

原 ring JSON SHA **b4cdfdd2aad81d5cf937ce3306c2f1457fa9980e713692f40b434c75f96f5692**；parameters SIMPLE / channels16 / chunk524288 / minimum1024 / channel_local，groups [0,1,2,3] 和 [4,5,6,7]。文件明确是历史 fixed arithmetic hypothesis、all_step_qualification pending；可 unchanged 作为新 capture 的 qualification candidate，不能借此认定新 overlap reductions 已通过，不调参掩盖失败。无 ring 的 planner 已实际拒绝 `A four-member data-parallel group requires its fixed ring hypothesis`。

成功 prepare 后的现有 launcher 是 `submit_target_dense_overlap_qualification.py --case expert_replicas_overlap --plan "$T10_TASK/target_qwen_expert_replicas_overlap_operand_qualification_plan_20261121b3inputsb.json"`；正式执行需要 `STEPMIND_BACKEND=rjob` 和授权的 platform CPU job，本轮未执行。即使 --dry-run 也会初始化 platform client，不属于本轮纯 CPU 检查。

Readiness 的具体命令（**未执行**；会新写两个 JSON 和 scratch，超出本轮写授权）：

```bash
timeout 600s systemd-run --user --scope --quiet -p MemoryMax=30G "$T10_PYTHON" -B \
 tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py \
 --case expert_replicas_overlap \
 --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
 --temporary-directory /data/ycfeng/tmp/ticket10-qwen-readiness-20261207ready1 \
 --native-cpu-output "$T10_TASK/target_qwen_expert_replicas_overlap_operand_cpu_20261207ready1.json" \
 --output "$T10_TASK/target_qwen_expert_replicas_overlap_timing_cpu_20261121b3formal.json"
```

它会重新运行 all-rank CPU argument preparation，**不复用 existing current1**；两个 output 和 scratch 必须不存在。通过标准包括 capture 16 cells、真实 bucket/replay patch 检查、Qwen operand/timed replay、parallel replay 40 exact boundaries / 40 metadata，以及统一当前 source manifest。生成后需重新验证 source pins；本轮没有正式 readiness PASS。若 native slot 已存在，不能临时替换 native marker：Qwen qualifier 明确要求 registered native directory，fresh namespace 需另由 owner 提出可审查变更，本轮不绕过。

## 5. 实跑 CPU 命令、环境与 limits

所有较重检查均在 `W`，使用下列环境与 `timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G`；inline Python 不写 scratch，不生成 pyc。Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python` **3.12.13**，current1 记录 Torch **2.11.0+cu130**；轻量 JSON/path/hash 检查用 `/usr/bin/python3 -B` **3.10.6**。未激活 conda。

复现环境（后续代码块共用；变量均为 task-specific）：

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
T10_TASK=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
T10_PYTHON=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

真实 native operand CLI 命令已执行成功，stdout 仅在内存捕获：

```bash
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$T10_PYTHON" -B \
 tests/integration/megatron_fidelity/submit_target_overlap_operands.py \
 --case expert_replicas_overlap \
 --cpu-qualification "$T10_TASK/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json" \
 --plan-only
```

上述命令分别追加 section3 的三个参数组也已执行，退出码/原始 error 见表。以下为实际 fresh native timing API 检查，可直接复现；**只建内存 plan，不调用 CLI --dry-run，不初始化 client**：

```bash
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$T10_PYTHON" -B - <<'PYPLAN'
from pathlib import Path
import target_dense_timing_matrix as timing
from submit_target_native_timing import prepare_plan
original = Path('/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration')
plan = prepare_plan('dense_overlap', '20261207t10native1', timing.TASK,
                    prerequisite_records=original)
assert len(plan['commands']) == 6
assert all(timing.verify_hashes(plan['source_sha256']).values())
assert all(not Path(plan[k]).exists() for k in ('plan_path','receipt_path','local_report','verified_path'))
print(len(plan['source_sha256']), plan['cloud_directory'])
PYPLAN
```

直接执行的其他 inline checks：`prepared_rank_matches(case, rank, row, training_arguments(case,None))` 的八 rank 检查、`timing.verify_hashes(current1['source_sha256'])`、`explain_case` 四项拒绝、`explain_fake` 五历史 source-drift 拒绝、两项 wrong-case 拒绝；`prepare_plan` 无 ring / 有真实 ring 的缺 prerequisite 拒绝；`hashlib.sha256` 原件检查；按 receipts/matrix 中 profile 字符串映射本地路径检查。其预期和实际值均见 section1–4；所有预期拒绝均符合原错误，PASS。没有新增 persistent tests、没有运行 pytest suite；本轮验收是现有真实输入的 producer preflight 与证据判定。

最终 B4 本地检查读取 `T/target_full_profile_fake_submission_20261207m3_gpt175b_rank0.json` 的 source_sha256：**48/48 MATCH，freeze_released=false**。本轮审查时共享 HEAD `317b56a22e2b34aa210cb85278a47e442ecadd01`；共享 checkout 已有其他 owner 的 dirty/untracked files，本轮不归因、不提交它们。首轮唯一新增文件为本报告，没有生产代码、registry、历史 policy 或其他 task 文件写入。

没有 formal simulation comparison，因此本轮没有 predicted/actual error verdict，也不生成相对误差数字。历史 native wall times 仅作观察。未验证 raw profile 内容、当前 cloud slot、native worker / NCCL / GPU、正式 operand 数值、fresh readiness 或128 bounds。Ticket10 formal5/10/3、strict all ranks、simulator/Q6 gates 继续开放。

# check-progress 自检（只记录于本报告）

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 3｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 本轮 existing overlap evidence 判定 | PASS | 直接审查 Dense 原件，区分 formal4 failure 与 formal5 success；无跨 case promotion。 |
| 本轮 native/current1 CPU producer preflight | PASS | current1 1661 pins / native plan1848 pins；Dense fresh timing1771 pins；marker 负例明确拒绝。 |
| 本轮 exact producer / prerequisite / readiness 路线报告 | PASS | 本报告给出原件路径、命令、CPU path binding 与未执行条件。 |
| Ticket10 独立 native/fake policies | BLOCKED | 缺可读实际 launch provenance；Dense fake rank0 incomplete，Qwen正式链缺失。 |
| Ticket10 Qwen 六份正式原件 | BLOCKED | native capture 尚未取得；readiness 可独立生成但本轮只准写报告。 |
| 本轮 GPU/platform/cloud/commit | SKIPPED | 用户明确禁止，B4 pins冻结。 |
| Ticket10 all-rank strict / allocation-v1 / simulator / Q6 | TODO | 四 policy、正式完整矩阵与128 bounds仍未完成。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本轮 bounded CPU 前置开始至报告交付｜**当前前沿：** independent native/readiness/residual preparation；formal work 的 source/admission prerequisites 单独保留。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 没有新工具/通用机制；调用现有 producer，停止于报告所需证据。 |
| D2 细节反复重试 | CLEAR | 三次 marker 拒绝为独立协议检查；错误 prerequisite root 定位后修正一次即通过。 |
| D3 支线问题修补 | CLEAR | 没有生产修补；F1 归 Franklin，bounds 归 Lead/Planck 已知结论。 |
| D4 可并行任务停滞 | CLEAR | 本轮只准写报告；readiness 的写入/正式 capture 明确受本轮权限边界约束。 |
| D5 超范围镀金 | CLEAR | 未写新 policy、wrapper、registry、代码或 tests。 |
| D6 分析空转 | CLEAR | 用户指定调查交付；formal5 从明确 progress 原路径取得新证据，不再扩 inventory。 |
| D7 路线违背 | CLEAR | 原 source 与历史失败保留；无重 hash、GPU/platform/cloud/commit，48pins匹配。 |

**文档检查：** S1 无新增错误 dependency；S2 缺 policy/原件由 Ticket10 拥有，共享接口由09拥有；S3 本轮不把完整正式验收当 CPU 可达结果；S4 15-step/5/10/3与5%/10%界线明确；S5 历史 marker 与 authoritative 计划的差异已标示，不改历史；S6 本轮为已明确划定的独立 CPU preparation，没有扩大 ticket。S1–S6 未发现本轮必须修改的 spec/ticket 缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Lead 在获准存储读取后恢复 Dense formal5 三 profile 与原 source身份，执行 section2 CPU attribution；完成标志为实际逐 rank/step residual rows，可审查 exact counts/provenance。fake ranks1–3可并行恢复，rank0缺失保持开放。
2. 并行：Qwen current1 原 slot native preflight / 资源准入 ‖ section4 readiness CPU producer。当前只能保留本报告；后续写入和 platform 由 Lead 接续，不假定128 bounds已具备。
3. 正式 native 后，使用既有 case API 选择真实 current1 + unchanged ring 做 qualification；完整原件与源码闭合后才进入 allocation-v1全矩阵、独立 policies、Q6。

## 4. 最值得关注的 3 点

1. Dense formal5 native 六窗口确实成功；最短 residual 路线是恢复已有 raw profiles 做 CPU attribution，不能只看默认 formal4。
2. current1 可以通过 operand plan，但没有 fresh operand marker CLI；后续 qualifier 的旧 CPU basename 选择必须显式处理，禁止覆盖历史文件。
3. 128 bounds 缺依据、Qwen六原件未取得、fake rank0不完整；CPU preflight不等于正式policy/数值PASS，B4的48pins继续冻结。


## 6. 第二轮：formal5 native 实际 CPU attribution worker 交付

本次仅解决 Ticket10 Dense historical native launch evidence 的 CPU 获取。**worker preparation PASS；实际 export/attribution 尚未运行；accepted native/fake residual policies 仍未生成。** 使用历史成功 producer `exp-1125-172619-975101`、marker `20261121b3formal5`、target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`。当前 analyzer 的身份与历史 capture 的身份分开保存；不要求原 receipt 内的旧 source hashes 与今天原 checkout 匹配，不改 receipt、不将历史结果提升为当前 formal-source 结果。

### 6.1 实际个人 SSH exact stat

已于 **2026-12-07 13:28:44 HKT** 首查、**13:36:10 HKT** 复查。SSH host `shai-ycfeng`，`id -un = i-fengyicheng`，uid `10250`；只读 stat 指定的六个 raw/SQLite 路径和一个新 output 路径，没有目录扫描、下载或远端 platform 操作。

Remote prefix：`/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_timing_20261121b3formal5`。

| Exact basename | exists | size (bytes) | mtime_ns |
| --- | --- | --- | --- |
| repetition0_nvtx.nsys-rep | true | 83822179 | 1795600307428235737 |
| repetition0_nvtx.sqlite | false | — | — |
| repetition1_nvtx.nsys-rep | true | 83505601 | 1795600385904202042 |
| repetition1_nvtx.sqlite | false | — | — |
| repetition2_nvtx.nsys-rep | true | 83441719 | 1795600454505085382 |
| repetition2_nvtx.sqlite | false | — | — |

三个 raw 都是 regular files、owner uid0。三个大小分别与原 business 中对应 NVTX command 的 `profile_bytes` 相等。**原 business 没有 raw profile SHA-256**；size/mtime 不是 capture-time content digest。worker 会记录当前读取内容的 SHA-256，并保留原 stat 和 historical identity，不能把新计算的 digest 宣称为 capture-time pin。

同次 exact stat 确认以下 cloud output 尚不存在（worker 挂载下使用同一相对路径）：

```text
/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1
```

本次实跑 SSH 命令形态如下；第一/第二次均使用相同 identity guard，第二次增加唯一 output path：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng \
 'test "$(id -un)" = i-fengyicheng && python3 -' <<'PYSSH'
from pathlib import Path
import json
base = Path('/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112')
raw = base/'target_dense_overlap_native_timing_20261121b3formal5'
paths = [raw/f'repetition{rep}_nvtx{suffix}'
         for rep in range(3) for suffix in ('.nsys-rep', '.sqlite')]
paths.append(base/'ticket10_residual_formal5_native_20261207cpu1')
for path in paths:
    row = {'path': str(path), 'exists': path.exists()}
    if path.exists():
        observed = path.stat()
        row.update(size=observed.st_size, mtime_ns=observed.st_mtime_ns,
                   uid=observed.st_uid, is_file=path.is_file())
    print(json.dumps(row))
PYSSH
```

### 6.2 交付文件、source pins 与历史身份

全部 local scratch 位于 `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/`；repo 内仅更新本报告。

| File | Purpose / SHA-256 |
| --- | --- |
| `worker.py` | CPU-only attribution worker；`65a97d929d020a6406909655ee9d2fd2234d935f1a8b8f6b9631f6aa1403a594` |
| `cpu_plan.json` | 本次唯一提交 plan；`1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e` |
| `analysis_source/` | 15 个必要 current analyzer dependencies 的逐字节快照；全部绝对路径、原路径与 SHA-256 在 plan 的 `analysis_source_origin` / `source_sha256`。包含 `observed_profile`、`analyze`、`explain_case` 及实际 path-loaded dependencies。 |
| `historical_identity/` | formal5 submission/business/verified 三原件的逐字节快照；原绝对路径保留于 plan。 |
| `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/launch_cpu.py` | 用户已验证的既有 launcher，未修改；`566ee5fd228df019d2d07c48f995d9a485de7b1fb7e0b1445fa1126ba0b2934d`。 |

最终 plan **21 个 source pins**：15 analyzer sources + 3 historical JSON snapshots + worker + 实际 Python executable + 既有 launcher。plan 自身 SHA 由 launcher receipt 的 `plan_sha256` 绑定；worker 实际运行时核对这个 receipt，并校验其中的 source manifest 与 plan 相等。离线 `--check` 由命令显式传 plan SHA，不需要 receipt、不接触 cloud。

历史原件 digest 保持：

| Historical basename | SHA-256 |
| --- | --- |
| target_dense_overlap_native_timing_submission_20261121b3formal5.json | 72d30db5ff609f76ba1826f07b0856410df173a7c84f09c62d83587c46004810 |
| target_dense_overlap_native_timing_business_20261121b3formal5.json | d586e13add65262fd518591e3efa5de4af7cf83b68d5164353dce8698e3d8d98 |
| target_dense_overlap_native_timing_verified_20261121b3formal5.json | 9b56ec179e0ed05f228ef7d1def5c3812247f3341240e771cf89ac71dd12fcbf |

旧 `plan.json` / `launch.py` 是用户补充复用 launcher 指示前的草稿，**已弃用，不在最终 source pins 或提交命令中**；保留其文件但不使用，不修改既有正在运行的 launcher。

### 6.3 worker 的确切行为与 CPU prerequisite

Plan 为 `case=dense_overlap, marker=20261207cpu1, cpu=4, memory_gb=64, gpu=0, charged_group=codesign`，`scope=historical_dense_overlap_formal5_native_launch_attribution_diagnostic`，`historical_snapshot=true, formal_timing_fidelity=false, accepted_policy=false`。固定 image：

```text
hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4
```

使用本机 `/data/ycfeng` NFS mount，以及既有 launcher 的 cloud mount：

```text
juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp
```

1. 校验 plan、21 pins 和历史三原件快照；设置 `CUDA_VISIBLE_DEVICES=''`，使用 mounted Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python`（3.12.13）。不安装 dependencies，不初始化 GPU。
2. **优先读取 exact 已有 SQLite**。目前三个均不存在，因此预期使用 pinned image 的现有 `nsys`。先检查 `which nsys`、`nsys --version`、`nsys export --help`；失败即保存失败摘要，**不读取/下载大 raw**。本机 `command -v nsys` 无输出，没有本机大 profile 下载或 export。
3. 若只有 raw，核对 plan 中的 exact size/mtime，计算当前 raw SHA，在 worker-local `/workspace/tmp/ticket10-residual-formal5-native-20261207cpu1/formal5_sqlite/` 做 CPU export：`nsys export --type=sqlite --force-overwrite=true --output=<local sqlite> <exact raw profile>`。导出失败保留原 error/log，不改源 raw。
4. 复用快照中原字节的 `analyze_target_dense_q6.observed_profile` → `analyze_nsys_launches.analyze`，`include_overlap=True`。仅为保存所有15步 launch provenance，传 `warmup_steps=0`；独立 `formal_protocol` 仍为5 warmup/10 measured/3 repetitions，summary/JSONL 的 measured 标记为 ordinal>=5。不是重新解释正式测量窗口。
5. 逐 step 保留原 `unknown_activities`，包括 analyzer 提供的 launch tid/time、correlation、activity/kernel/API 字段、`enclosing_nvtx`；同时保留 label、training global_tid、step start/end、phase_ranges 和 overlap command/bucket ranges。逐 step 真正调用 `explain_case(..., 'dense_overlap', 'native')`，要求仍 `qualified=false, policy_applied=false`。counts 只来自实际 rows，不填 fixture 或预测值。
6. 验证每 repetition 的4ranks×15steps exact coverage。summary 明确分开 extraction、coverage 和 residual qualification；正常 exit0 要求 extraction 完整、pins 未变且三组 coverage 完整，**不要求或宣称 accepted policy**。原始 analyzer `qualified`、orphan correlations 和异常如实保存；失败 repetition 不覆盖其他 repetition 的已写证据。
7. 完成 SQLite 写入个人 cloud 后校验 copy SHA；大型 SQLite、launch records、unknown JSONL 和 logs 只放个人 cloud。本地只写小 summary；cloud `summary.json` 是该 worker 的完成/失败记录，不能只凭目录存在认定完整。

**尚未验证的运行前提**：worker image 内 `nsys` 的实际 export 能力/版本与此 `.nsys-rep` 的兼容性、云端 worker 的实际内容解析及4×15 coverage。image 是历史 producer 固定 image，并不等于本轮已实际验证 exporter。无需为此分配 GPU；Lead 可立即提交这份0GPU plan 来验证。没有 CPU prerequisite 要求旧 capture source paths 恢复到旧 hash。

### 6.4 Lead 的完整提交命令（本 agent 未执行）

在本机持续存活的 Bash launcher session 中执行；不要加 `timeout`，不要在提交后退出 session。该命令会创建一个0GPU RJob，**本 agent 没有执行**：

```bash
set -euo pipefail
set +x
cd /data/ycfeng/steptron
source task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export PYTHONPATH=/data/ycfeng/steptron:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity
"$STEPMIND_PYTHON" -B -u \
 /data/ycfeng/tmp/phase-m-qwen-qualification-20261207/launch_cpu.py \
 /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json \
 2>&1 | tee /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/launcher_20261207cpu1.log
```

原生 launcher 使用 personal client、`spawn_tasks()`、GPU0、固定 image/local NFS；记录 receipt 的 creator/NFS/resources，并在 terminal 保留 `source_hashes_unchanged`。launcher 保持存活直到 worker terminal；本报告不再添加 controller、重写它或 bypass launcher lifecycle。

| Path | 本轮观察 / 将来用途 |
| --- | --- |
| `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json` | 本次新建、已pin的 plan；创建前不存在。 |
| `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/submission_20261207cpu1.json` | **未占用**；将由既有 launcher 创建，包含 plan SHA/source pins/terminal。 |
| `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/summary.json` | **未占用**；worker 小摘要。 |
| `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/launcher_20261207cpu1.log` | **未占用**；Lead 的本机 launcher log。 |
| `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1` | **未占用，13:36:10 HKT SSH stat**；exclusive cloud output directory。 |

Cloud output 内预期文件：`preflight.json`、`cpu_plan.json`、`worker.py`、历史三个 JSON、`summary.json`；每 repetition 的 `repetitionN_nvtx.sqlite`（本次新export时）、`.export.log`、`.launches.json`、`.overlap_ranges.json`、`.unknown_activities.jsonl`；失败时保留 `worker.error.log` 或 `repetitionN.error.log`。若复用后来出现的既有 SQLite，只在 summary 中 pin 它，不重复复制其大文件。已有 SQLite 的内容 SHA 是本次 diagnostic input identity，不是新增 capture-time证明。

Lead 完成后仅需读本地小文件：

```bash
python3 -B - <<'PYRESULT'
from pathlib import Path
import json
base = Path('/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207')
receipt = json.loads((base/'submission_20261207cpu1.json').read_text())
summary = json.loads((base/'summary.json').read_text())
print(json.dumps({
    'name': receipt.get('name'), 'creator': receipt.get('creator'),
    'terminal': receipt.get('terminal'),
    'plan_sha256': receipt['plan_sha256'],
    'launcher_source_hashes_unchanged': receipt.get('source_hashes_unchanged'),
    'extraction_completed': summary['extraction_completed'],
    'all_rank_steps_complete': summary.get('all_rank_steps_complete'),
    'residual_qualified': summary['residual_qualified'],
    'accepted_policy': summary['accepted_policy'],
    'profiles': summary['profiles']}, indent=2))
PYRESULT
```

如果失败且没有 summary，先读同一 launcher log 与 exact job 的 worker log；不要覆盖 receipt/output 或以一个成功退出码推断 profile 内容合格。

### 6.5 本轮实跑 CPU 检查与限制

最终 worker preflight 命令已执行：

```bash
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G \
 env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp \
 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
 /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/worker.py \
 --plan /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json \
 --plan-sha256 1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e --check
```

实际输出：`check=PASS, source_pins=21, python=3.12.13, gpu=0`；快照 imports 和四 rank case registry missing-policy 前提通过。没有 cloud read、platform client 或 job_created。AST parse、`bash -n -c plan['worker_command'][2]`、九个最少 plan keys、worker command 的 exact plan 路径、三份历史 snapshot/original byte equality、receipt/summary absent 均 PASS。

补充离线检查使用 `/data/ycfeng/tmp/stepmind-env/bin/python` **3.10.6**、`PYTHONPATH=/data/ycfeng/steptron`，只构造 `ResourceConfig` / `RJob` 并调用 `job.job.to_dict()`，没有 client 或 submit。构造/序列化已执行，但本 agent 的额外字段断言先后误用 platform `taskSpecs`、`nvidia.com/gpu` 和 client `memory_in_mb` 字段而出现 `KeyError: 'taskSpecs'`、`AssertionError`、`KeyError: 'memory_in_mb'`。**不将这项额外检查记为PASS**；停止继续修补该 probe，复用用户已实际验证的原生 launcher。未因这些 probe 修改任何 launcher/production source。已有 Paramiko TripleDES deprecation warnings 不被解释成 job failure。

最终保护检查实际读取 `target_full_profile_fake_submission_20261207m3_gpt175b_rank0.json`：**48/48 pins MATCH，freeze_released=false**；本报告section1列出的五份历史 residual policy **5/5 SHA 未变**；共享 launcher SHA 与最终plan一致。上述仅为本地字节证据，不查询/推断当前 B4 platform phase。代码/registry/B4 pins/历史policy均未改，无 commit。

本次没有实际 export、SQLite查询、unknown counts、accepted policy或formal numerical结果；四份 residual policies 继续拒绝，Dense fake rank0 incomplete 与 Qwen 六正式原件等缺口保持section1–4结论。最短下一步是 Lead 执行section6.4这**一个0GPU worker**，读取真实unknown provenance；若 image 没有可用 export 能力，保留原拒绝和具体 exporter error，先修复 CPU exporter prerequisite，不能编 counts 或另跑 GPU补偿。

# 第二轮 check-progress 自检（仅更新本报告）

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 3｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Ticket10 exact existing native evidence availability | PASS | formal5 三 raw存在、三 SQLite缺；13:36 HKT个人SSH exact stat。 |
| 本轮 task-local CPU worker 与既有 launcher plan | PASS | 新 cpu_plan、21pins/import/command检查通过；没有新controller提交路径。 |
| 本轮 exact submission / source identity / output交付 | PASS | section6完整命令、历史身份、未占用receipt/output已记录。 |
| 实际 CPU export/attribution | TODO | 待Lead提交，image nsys和真实coverage未验证。 |
| Ticket10 四份独立 residual policies | BLOCKED | 真实launch attribution未完成，其余case/capture缺口仍在。 |
| 补充离线 payload字段断言 | FAILED | 本agent probe的client/platform字段假设错误；已停止该非必要检查。 |
| 本agent platform/GPU submit/stop/commit | SKIPPED | 用户明确只要求准备，未执行。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2，已执行纠正。
**检测窗口：** 用户指定复用既有 launcher 至本次交付｜**当前前沿：** Lead提交现成0GPU plan获取真实native provenance。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | worker仅实现用户指定的历史CPU extraction；额外probe重复问题归D2。 |
| D2 细节反复重试 | HIT | 已验证launcher之外，对离线payload字段连续三次猜测断言；没有推进worker实际证据。已停止。 |
| D3 支线问题修补 | CLEAR | 未接管F1/bounds或其他case producer。 |
| D4 可并行任务停滞 | CLEAR | Lead/Franklin拥有其他并行任务；本agent范围固定为CPU attribution准备。 |
| D5 超范围镀金 | CLEAR | 未扩机制，弃用原controller草稿并复用用户launcher。 |
| D6 分析空转 | CLEAR | 新增exact cloud可用性证据及可执行worker/plan；未扩inventory。 |
| D7 路线违背 | CLEAR | 最新授权允许个人cloud与task-local准备；无platform控制、GPU或冻结源码修改。 |

**文档检查：** S1–S4、S6未见本轮必须修改项；S5首轮权限/未stat叙述是历史窗口，已在报告顶部和section6明确后续授权，不改全局spec/tickets。
**归因：** D2执行偏离；并非spec/ticket缺陷。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** D2：停止额外payload字段检查与controller工作；直接交付已通过pins/import检查的worker和既有launcher命令。已执行。

**接下去的路线：**
1. Lead用section6.4提交单个0GPU plan并保持launcher存活 → 完成标志：exact worker输出及terminal/sourcehash闭合，失败也保留具体error。
2. 读取个人cloud的真实unknown JSONL和SQLite → 完成标志：逐rank/step完整provenance；满足既有strict policy要求后才另行生成独立policy，否则继续拒绝。

## 4. 最值得关注的 3 点

1. 三个历史raw确实可读；目前没有SQLite，worker先检查nsys再读大raw。
2. cpu_plan与21pins已闭合，复用现有launcher；receipt/cloud output未占用，本agent没有提交。
3. historical source身份原样保留，当前analyzer另pin；尚无实际counts/accepted policy或formal PASS，B4的48pins未变。


## 7. Lead compaction 后定点复核 — 2026-12-07 13:44 HKT

Lead 要求续接原 task-local 准备，不提交平台作业、不改生产源码。13:44:03 HKT 使用 `ssh shai-ycfeng` 和相同个人身份 guard，再次 stat section6.1 的六个准确输入路径及唯一 cloud output：三份 raw 仍存在，size/mtime 与 plan 全部一致；三份 SQLite 仍不存在；`ticket10_residual_formal5_native_20261207cpu1` output 仍不存在。没有扩大 inventory。

13:44:02 HKT 本地复核 `cpu_plan.json` SHA 仍为 `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e`，21/21 pins 匹配；receipt 与 local summary 均不存在。重跑 section6.5 的 exact worker `--check` 命令，得到 `PASS / source_pins=21 / Python3.12.13 / gpu=0`。worker、plan、既有 launcher 均未修改。

状态仍为 **准备可提交；实际 attribution 未运行，accepted_policy=false**。继续使用 section6.4 的唯一既有 launcher 命令；保持 session 存活。Lead 告知两个 qualification jobs 与 B.4 launcher 仍存活，本轮没有查询或控制它们。路线复核继续采用上一检查点的纠正：不重开额外 payload probe，不写 controller，不扩大来源搜索；下一步仅由 Lead 提交既有0GPU plan。


## 8. Lead submission handoff — 2026-12-07

**Worker/plan preparation READY；submission 已由 Lead 执行，terminal evidence 由 Lead 接管。** Lead 在本轮消息中确认已核验 `cpu_plan.json` SHA-256 `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e`、21个source pins以及提交前receipt不存在，随后通过未修改的 `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/launch_cpu.py` 提交，live session **35598**。这是Lead提供的提交证据；本agent没有额外查询平台，也不补写job name、UID、creator、worker状态或terminal结果。

执行输入保持稳定：`cpu_plan.json`、`worker.py`、`analysis_source/`、`historical_identity/` 和既有 `launch_cpu.py` 均不再修改；本次仅更新本报告。最终worker SHA-256为 `65a97d929d020a6406909655ee9d2fd2234d935f1a8b8f6b9631f6aa1403a594`。

交接后的职责：Lead保持launcher session存活，收集原生receipt、worker输出和terminal/source-hash闭合，并负责commit。本agent的task-local准备交付完成。实际image exporter能力、attribution、逐rank/step coverage与unknown counts仍待worker输出；accepted policy和formal timing verdict未通过本报告提升。此前各节的“未提交／receipt未占用”是当时的检查结果，当前提交状态以本节Lead确认为准。

路线自检：继续执行既定纠正，不重开payload probe，不扩大inventory，不提交/停止job，不改执行输入或生产源码。下一步由Lead验收实际worker证据；本报告准备状态READY不等于Ticket10正式验收完成。


## 9. Preparation final READY；Lead-reported CPU worker Running — 2026-12-07 13:47:38 HKT

Lead 报告实际CPU attribution worker于 **13:47:38 HKT Running**，node `gpu-h800-0084`，requested GPU **0**，creator `i-fengyicheng`、pinned image、restart **0**；尚无final summary。该状态来自Lead消息，本agent未查询平台。节点名包含H800不改变该job的GPU0请求。

**准备交付最终READY。** 保持原 `cpu_plan.json` SHA-256 `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e`、21 source pins、worker、snapshots、launcher不变。session35598及submission/terminal/sourcehash证据由Lead接管；实际attribution与policy结论仍待worker输出。


## 10. Actual JSONL findings — bounded diagnostic closed

**Historical diagnostic extraction/classification PASS；accepted_policy=false、residual_qualified=false。** Lead 的 terminal/source-release 结果见同目录 `test_report_2026-12-07_ticket10_historical_attribution.md`；本节只归档已完成的实际 JSONL 审查，不再准备 extraction。三 repetition 共180/180 rank-step，零 orphan correlations。以下 counts 是逐步检查，绝非 aggregate 均摊：每个 repetition 的 measured ordinals5–14，ranks0/1各自恒定16条、ranks2/3各自恒定19条；每个 rank 跨三 repetitions 的30个 measured steps均具有同一种完整launch序列。

| Actual NVTX category / launch position | Ranks0/1, each per step | Ranks2/3, each per step |
| --- | ---: | ---: |
| `zeros -> zero_ -> fill_` kernel, before first forward | 1 | 1 |
| `add_` kernel, after first forward / before optimizer | 4 | 4 |
| `vstack -> cat`, `sum`, `div` kernels, after optimizer | 0 | 1 each, 3 total |
| `to -> _to_copy -> copy_` memcpy, before optimizer | 2 | 2 |
| `item -> _local_scalar_dense` memcpy, before optimizer | 2 | 2 |
| Construction memcpy, after optimizer | 2 | 2 |
| Scalar-read memcpy, after optimizer | 5 | 5 |
| **Total per measured step** | **16 = 5 kernel + 11 memcpy** | **19 = 8 kernel + 11 memcpy** |

120个 measured rank-step合计 **2,100 = 780 kernel + 1,320 memcpy**；每 repetition为700条，逐rank合计160/160/190/190。Measured provenance guards全部通过：launch在step内、launch tid与训练线程一致、enclosing scope的线程/时间及准确step label匹配；op/kind/cmd_uid为空；无CMD、replay-I/O或autograd enclosing scope。原始activity/correlation ID、launch tid/time、GPU interval、stream与NVTX文本保留在小摘要examples中。

Warmup60个rank-step另有 **355,572 = 328,404 kernel + 7,440 memcpy + 19,728 memset**。其中186,768条同时不满足训练线程、step-scope及autograd排除guard，不能当成measured bookkeeping allowance。rep0定点检查的20个warmup rank-step均无CMD phase ranges；与历史receipt hash一致的CoarseCapture/CMD在ordinal>=5才启用CMD NVTX。所有warmup原始记录保留，不统称初始化、不套用16/19规则。

**Exact retained artifacts**（local小文件；large输出只在个人cloud）：

| Artifact | Absolute path / identity |
| --- | --- |
| Measured counts, sequence and provenance examples | `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_unknown_stream_summary_20261207cpu1.json`; 84,281 bytes; SHA256 `16b6f14ea4f4950592b774f69e86ce96b41aa37fff64e365ec443fdea67af9de` |
| Warmup counts and guard results | `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_warmup_stream_summary_20261207cpu1.json`; 35,463 bytes; SHA256 `cfb620e55d76fb5433c62cbefb9e767d67c201470948dd9ed305fa869e2c5b9c` |
| rep0 boundary counts and original warmup examples | `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_step_boundary_probe_20261207cpu1.json`; 5,184 bytes; SHA256 `3689aaa2911e3f739eecc01d7bf41f462a997a8e86a91d0a77eed9ae5ff1b3a5` |
| Durable output root | `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1`; exact files `repetition0_nvtx.unknown_activities.jsonl`, `repetition1_nvtx.unknown_activities.jsonl`, `repetition2_nvtx.unknown_activities.jsonl`, corresponding SQLite/launches/overlap outputs and `summary.json` |
| SSH mapping of that same root | `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1` |
| Original raw profile root | `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_timing_20261121b3formal5`; exact inputs `repetition0_nvtx.nsys-rep`, `repetition1_nvtx.nsys-rep`, `repetition2_nvtx.nsys-rep` |
| Original capture source map | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_overlap_native_timing_submission_20261121b3formal5.json`; producer `exp-1125-172619-975101`, target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` |
| Frozen historical receipt/business/verified copies | `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/historical_identity/`; exact three basenames/digests in section6.2 and plan |
| Current analyzer source map and byte snapshots | `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json` (`analysis_source_origin` and `source_sha256`); snapshots `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/` |

**Actual CPU checks:** personal SSH identity guard plus `timeout 60s python3 -`, streaming the exact JSONL files with RLIMIT_AS=2GiB using `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/stream_unknowns.py` and `stream_warmup_unknowns.py`. No whole launches JSON load; largest JSONL line7,266,776 bytes. All180 coordinates checked, measured/warmup counts reconcile, read-before/after stat stable, JSONL SHA agrees between both passes. Local small-summary assertions independently confirmed every measured step16/19 and all30 sequences/rank identical. Frozen execution inputs last rechecked21/21 MATCH; plan SHA256 `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e`. No new jobs or platform probes.

**Qwen existing next command, for Lead's initialized personal RJob environment; not executed here:**

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
STEPMIND_BACKEND=rjob PYTHONPATH="/data/ycfeng/steptron:$PWD:$PWD/tests/integration/megatron_fidelity" "$STEPMIND_PYTHON" -B tests/integration/megatron_fidelity/submit_target_overlap_operands.py --case expert_replicas_overlap --cpu-qualification "$PWD/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json"
```

The identical producer with `--plan-only` was actually rerun successfully:1,848/1,848pins,8ranks x15steps,8microbatches,8GPU/64CPU/256GiB,marker20261121b3inputsb,all4local output paths absent. It needs neither another all-rank CPU preparation nor aggregate readiness nor completion of the current non-overlap qualification jobs. Last observed submission gates remain: no registered staged budget for this exact `formal_operands/whole/attempt0` plan; submit CLI references `os.environ` at line374 without importing `os` (isolated expression reproduces NameError). Lead must resolve those before executing it and use existing GPU admission/exact cloud-slot checks; this diagnostic does not infer current platform or slot availability.

**Limitation and close:** observed signatures/counts support historical native candidate review; repeated scalar signatures do not by themselves prove semantic source ownership or current-source applicability. Native/fake remain independent; incomplete fake rank0 and missing Qwen own-case evidence are not repaired by this result. No accepted policy, historical rehash, production edit or commit. No further probes are required for this bounded diagnostic; Lead owns evidence use and publication.
