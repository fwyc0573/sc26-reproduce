# Phase M allocation-v1 上界候选与最小真实测量设计

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | 定点回读现有 owner、逐 child 时间、输入体积与源码绑定；拒绝无依据注册，交付 128-unit 缺口清单和真实测量设计。 |

结论：**当前不能从本次指定证据完整、保守地注册 128 个 unit 上界。候选数 0/128，正式启动缺口仍为 128。** 能恢复的是 45 个 Qwen repetition 的真实历史跨度、180 个成功 child 的时间和 profile 字节数；它们是观察值，不能改称当前 allocation 上界。没有使用整 rank elapsed 除三、任意 margin、CPU fixture 的 12 min、CP bounds 或其他 rank 的数值。

工作目录 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`；检查时 HEAD `317b56a22e2b34aa210cb85278a47e442ecadd01`。本次只新增本报告与 `phase_m_allocation_bound_candidates_20261207.json`；未编辑 production、B4 的 48 pins、registry、requirements/plan/progress/tickets、旧报告、历史原件或 README，未 commit。没有 GPU、platform、cloud 操作，也没有执行任何 GPU child、submission、dry-run/live admission 或 GPU 查询。JSON 中的 `/mnt/...` 都是原记录或未来设计的路径文字，未访问这些路径。

## 请求、执行范围与判断标准

[Original Request] 在共享 worktree 继续 Ticket09 的五 case allocation-v1 缺口，读取 requirements/plan/Ticket09/10 和 allocation 报告，只依据真实 operational、每 child 时间、体积和有依据速率给出完整候选；不能时交付最小真实 GPU 测量设计。禁止 production edits、GPU/platform/cloud 操作和 commit，仅写 candidate/report。

本次按 `requirements.md` 的 D1–D3、Source preparation ownership、`plan.md` 的 authoritative graph 与 Ticket09 第二/五项、Ticket10 第一/二/五项判断。Ticket09/10 的完整数值验收和 MG 均未关闭。本次证明的是“能否注册”及下一次测量的必要内容。

首次文件定位命令的目录范围过宽，输出被截断；随后停止该路径，只读上述任务文件、指定 integration 文件和报告已引用的确切 owner/business/qualification 路径。未再次递归搜索 worktree、cloud 或旧 artifacts；没有把未检查范围的缺失推断成全局不存在。

## 当前真实 schema

当前 `target_timing_cases.py` **没有 `_bound` 或 `ALLOCATION_BOUNDS` 符号**；实际接口是 `_cp1_bound`、`resolve_allocation_bounds` 和 `REPLAY_POLICIES["allocation-v1"][1]`。现有 CP allowance 不能作为 Phase M 的数值来源。五 case 的 `ALLOCATION_EVIDENCE` 都是 `operational`，只确定验证路由。

未来非拆分 bound 的现有内容格式是 `{"case": case_name, "rank": rank, "upper_elapsed_minutes": total, "source": nonempty_string, "components": [{"minutes": nonnegative_number, "evidence": nonempty_string}, ...]}`。`rank` 是可保留的 provenance，当前 checker 不用它替代 key；key 必须是确切 `rankN/strict`、`rankN/rep0`、`rankN/rep1`、`rankN/rep2`。`case` 应明确写出，不能依赖允许的默认值。

`unit_contract` 对 operational 要求 source 为非空字符串、各 component 为非负有限数、普通 Python `sum(parts)` 与 upper **严格相等**，且 `0 < upper <= 105 min`；105 来自现有 120−15 policy，**不是本次推导的 bound，也不是可另加的 15 min allowance**。strict 无 dependency；每个 repetition 依赖同 rank strict，包含 off/on/nvtx/on_nvtx 全部 mode；attempts `[0,1]`、独立目录，不能缺失或多出 unit。`prepare_matrix` 先调用 `unit_contract`，所以现有 formal matrix 不能拿假值启动测量自身的缺失上界。

非拆分 operational 没有强制 12 类 per-mode component inventory，可按互不重叠的真实完整时间窗口登记；**校验能接受文字和数字并不证明它们有测量依据**。拆分额外要求 measured `unsplit_upper_elapsed_minutes > 105`、正的 `slowest_reader_MBps`、各 profile mode 的 flush rate、`split_reason` 一致、全部 mode 不重不漏和 component inventory。现有证据不足以支持拆分，本次不提出任何 split。

JSON 顶层 `allocation_v1` 是现有 case→rank/unit registry 映射的空候选；每 case 内也保留空 `allocation_v1`。`cases[*].unit_evidence` 是审计附表，**不得导入 registry 当 bound**；不在 bound 内塞 null、fixture 数值或假 component。每份输入的绝对路径、SHA-256、大小在 `evidence_files`，每个 case/rank/unit 的来源和缺项均列在 JSON。

## 观察结果与为什么不能注册

| Case | 必需 unit | 可注册 | 直接缺口 |
| --- | ---: | ---: | --- |
| dense | 16 | 0 | 已引用旧 owners 为 Stopped/未释放；两个保留 business 均未完成；当前 Dense preparation record 未发布。 |
| expert_replicas | 32 | 0 | 8 个成功 released 旧 owners、24 个 repetition 有逐 child 时间；无本次 strict 和独立 allocation 上界。 |
| tensor_parallel | 32 | 0 | 7 个成功 released 旧 owners、21 个 repetition；指定 rank3 owner/business 缺失；strict/新 unit 开销同样缺失。 |
| dense_overlap | 16 | 0 | 原 native distributed capture 成功，93.65 min/4 GPU；不是 singleton strict/repetition。 |
| expert_replicas_overlap | 32 | 0 | current1 CPU argument preparation PASS；指定六份正式原件在该 task 中缺失；没有真实 singleton timing 上界。 |
| 合计 | 128 | 0 | 45 个旧 repetition 观察不能覆盖 128 个当前 unit。 |

逐 child 数据来自对应 `...timing_business_20261120qwenformal3_rankN.json` 的时间字段，按每 repetition 的最早 start 到最晚 finish 计算，**没有除三**。原始 cloud fake.log/profile 内容本次未读，不能声称做了日志或 Nsight 内容复核。profile 字节数来自 retained business 字段。

| Case | 成功 owner/总 rank | 有时间的 repetition | repetition 实际跨度 min | 单 child 实际跨度 min | 最大记录 profile bytes |
| --- | ---: | ---: | --- | --- | ---: |
| `expert_replicas` | 8/8 | 24 | 9.135972–11.004241 | 2.003380–3.053352 | 69,860,268 |
| `tensor_parallel` | 7/8 | 21 | 10.343878–11.418813 | 2.196883–3.289699 | 100,266,205 |

| Case | Rank | rep0 / rep1 / rep2 观察跨度 min | Source basename |
| --- | ---: | --- | --- |
| `expert_replicas` | 0 | 10.177545/9.686209/9.649193 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank0.json` |
| `expert_replicas` | 1 | 9.664856/9.468351/9.522961 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank1.json` |
| `expert_replicas` | 2 | 10.173347/9.703957/9.830660 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank2.json` |
| `expert_replicas` | 3 | 10.939109/10.717651/11.004241 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank3.json` |
| `expert_replicas` | 4 | 10.399415/9.920461/9.758422 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank4.json` |
| `expert_replicas` | 5 | 10.231389/9.778862/9.964768 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank5.json` |
| `expert_replicas` | 6 | 9.897737/9.474733/9.567189 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank6.json` |
| `expert_replicas` | 7 | 9.464147/9.135972/9.305885 | `target_qwen_expert_replicas_timing_business_20261120qwenformal3_rank7.json` |
| `tensor_parallel` | 0 | 10.567556/10.496217/10.438150 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank0.json` |
| `tensor_parallel` | 1 | 11.095654/10.843497/10.789180 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank1.json` |
| `tensor_parallel` | 2 | 10.644775/10.343878/10.379082 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank2.json` |
| `tensor_parallel` | 3 | 缺失 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank3.json` |
| `tensor_parallel` | 4 | 10.766515/10.480934/10.560273 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank4.json` |
| `tensor_parallel` | 5 | 11.011535/10.624756/10.625977 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank5.json` |
| `tensor_parallel` | 6 | 11.196179/11.303194/11.418813 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank6.json` |
| `tensor_parallel` | 7 | 11.117829/10.856011/10.870301 | `target_qwen_tensor_parallel_timing_business_20261120qwenformal3_rank7.json` |

15 个成功 Qwen owner 均保留 source manifest 和成功 release 记录；旧 matrix source pin 是 `7799400138939283683d279c8b2f038fa949db4a7fa29b55070bc8ccb3f17ea7`，当前 matrix 为 `96a7113cd107501c4edc91c12dc228eab72369e6d9f0e4e2d84681cd708e6b43`。逐 owner 的指定五个源文件 old/current 对照在 JSON；历史执行 source unchanged 不代表当前代码相同。使用一个旧整 rank 成功跨度原值可以包住该**旧执行内部**某个 repetition，但不能自动包住当前独立启动、额外 hash/check、strict dependency 与 publication；本次没有据此注册。

输入体积也有真实依据：Dense initial state 每 rank 20,591–20,641 MB；Qwen expert 每 rank约 1,398 MB，TP约 700 MB。expert rank0 的已列 MoE 文件共 **7,934,437,745 bytes**、pipeline **63,103,800 bytes**；TP rank0 对应 **6,872,191,729 / 31,646,520 bytes**。JSON 列出所有 rank 的 exact extents。它们不包含全部 reduction/parallel 读取、重复 hash、mmap 实际 fault bytes、缓存行为和所有发布写入，所以不是完整 reader inventory。

关键数学限制是 `T_io <= B / r_min` 需要适用的**速率下界** `r_min` 与完整字节数 B。当前没有对应 cold reader / profile flush 的该类证据。`profile_bytes / 整个child elapsed` 把计算、读取、初始化与 flush 混在一起，不能识别 flush 时间或提供对新情景适用的下界；硬件峰值是速率上限，不能推导时间上限。`mtime` 或 `.nsys-rep` 大小也不补足时间分解。不能把缺失 component 记 0。

另外，在 target-reductions 原路径对两个 Qwen qualification **各 4 个本地 pins**回读，均有 **3 个已变化**：`qualify_target_qwen_operands.py`、`qualify_target_dense_operands.py`、`dense_reduction_replay.py`；其余一个匹配，无 missing。`target_qwen_fake_work.py` 会逐项强校验这些原路径，不能直接拿旧 qualification 启动并等待在 GPU 上报错。原路径、期望/观察 hash 已写入 JSON，旧文件未修改。CPU 重做 reconstruction qualification 是 GPU 分配前的实际先决条件，不需要先重录 native 数据才可开始此项 CPU 工作。

## 最小一次真实 GPU 测量设计

**最小有用切片：`expert_replicas` rank0，1 张 H800，8 CPU、128 GB，两个串行独立 cold allocations：strict + rep0，合计 5 个真实 child、每 child 15 steps。** 第二个 allocation 保留四种 mode，每种 5 warmup + 10 measured；第一个执行全部 15 strict steps。用新的 diagnostic marker `20261207phaseMbound1`，仅采 operational 证据，不标 formal numerical PASS，不占用 formal attempt，不伪造 matrix 或在 registry 暂填常数。两个 allocation 分别测启动，不能在一个常驻 allocation 里跑完再声称测到了第二次 cold startup。

准确现有入口：`target_dense_timing_matrix.rank_commands(cloud, 0, "expert_replicas")` 生成参数；`target_timing_release.attempt_rows` 依 strict/rep0 的结构定义选出本次命令；`run_target_dense_timing_matrix.run_commands` 实际执行并调用原 `strict_verdict` / `validate_capture`。JSON `measurement_design.minimum_useful_run.commands` 已保留 1+4 条完整未来 argv 与所有输出路径，并在 CPU 上实际生成/检查。strict 删除 `--timing-mode`，保留 `--warmup-steps 5`，原实现仍执行全部 15 步；rep0 是 off/on/nvtx/on_nvtx，profile 命令由原生成器产生。

代表性的 strict 子进程命令如下，**仅为设计，未执行**：

```text
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_qwen_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_20261117x --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_operands_20261118d/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_20261207phaseMbound1/expert_replicas/rank0/strict/attempt0/samples --case expert_replicas --rank 0 --warmup-steps 5
```

输入使用 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_20261117x/business.json` 及其原 per-rank operands；qualification 的本地旧原件为 `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_operands_20261118d.json`。**该旧 qualification 的 3 个 pins 已变化，因此它只是确切输入身份线索，当前不能提交**。先在 CPU 从确切 native 原件重做 qualification/readiness、保持旧原件不变，取得新 output 后替换计划中的 qualification 参数并重新封存 argv/source/input SHA；不能重写旧 qualification 或仅重算它的 hash。

当前没有一个现成、通用的 Phase M “无 bounds 诊断采集 CLI”。`run_target_dense_timing_matrix.py` 的 CLI 必须读 formal MatrixRelease，不能拿它直接 bootstrap。需要在 GPU 提交前完成**task-local 小型 diagnostic controller/worker**，只复用上述现有函数，冻结到独立 diagnostic manifest，不改 production 文件。它必须复用现有个人 StepMind Python RJobBackend、现有 `operand_diagnostic` staged budget/计数/stop 机制及 local mount；不能用旧 submitter 省略当前准入。此 adapter 本次仅给设计，**没有写入或执行**。这项 CPU 工作是明确前置条件，不把计划说成已经可执行的现有 CLI。

先决条件顺序：CPU qualification/readiness 和完整 input inventory -> stable diagnostic source/argv/input manifest -> exact staged resource/存储/stop 计划 -> CPU 验证 controller/worker 的实际执行与拒绝语义 -> 在后续授权的窗口由 lead 提交。source list 只取现有 reachable manifest，CPU 预先完成完整内容验证；worker 仅廉价结构/identity/change-since-validation 检查和 replay 必需的本来读写。原 image 为 `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`，target `/data/ycfeng/tmp/megatron-target-685fb8b`，Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python`；thread/runtime/device 必须匹配既有 policy。所有 retained outputs 只在 `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_20261207phaseMbound1`，本地 adapter/原始日志在 `/data/ycfeng/tmp`。本报告没有制定或批准任意 wall-time/storage 数字，需依据 CPU 完整体积和已批准 stop 条件填入 staged plan；不能拿 105 min 当测量预期。

观测与 component 划分必须覆盖完整窗口：

1. 记录 allocation 实际开始、container start、worker entry、source/input/initial hash 检查完成、strict certificate 验证完成、每 child launch/join、每次 validate/hash/publish 完成、最终 business publication 与 container terminal。worker 内用 `monotonic_ns`；UTC 对齐必须核对同 node/time source，不能直接相减不相干 host 时钟。排除 queue 和 post-terminal host release。每 child 使用新 TMPDIR/TRITON/TORCHINDUCTOR 目录，不声称能在未经观测时清空共享存储缓存。
2. 通过 `run_commands` 的 `runner` callback 在真实 `subprocess.run` 外记录 launch/join，通过 `save` callback 记录写入完成。Nsight 包装进程退出包含 profile finalization，完整 child span已包含冷模型、所有读/check、15步和 in-command flush，禁止再把同一 flush 加一次。所有间隔以不重叠区间划分，startup/prechecks + child span(s) + parent inter-child validation/publication + final publication 必须覆盖实际总窗。
3. input/output 字节分别记录 initial/checkpoint、PP、DP/EP/TP/reduction、MoE、metadata、strict audit、log/trace/profile 和 business/hash/publication。如果保留完整实测 child span 作为 operational component，不强行从计算/I/O中拆出虚假速率。若为外推、额外文件或 split 使用 B/r，则必须另外观测实际 bytes 与对应 read/write/flush duration；没得到适用的速率下界，就保留 blocker。
4. 保存 owner UID/replica UID/creator、local source mount、GPU identity/runtime、input/source SHA、child argv、exit code、exact strict/state、所有15步及完整 artifact refs。终态 Succeeded、owner exit0、no restart、source unchanged、发布文件可回读且 hash一致才是成功。strict 必须 `comparison.exact=True` 且 ordinals0–14全存在；rep0 四mode均 PASS，10 measured样本齐全、Nsight文件非空并完成flush；capture不能遗漏 optimizer work。
5. 确定有依据的 operational upper components，说明适用 pinned scenario，并对照实际完整总窗验证 `observed <= proposed <=105`。**成功完成一次运行本身只给 observation；若上界外推仍含未知率/未覆盖开销，就仍不注册。** 不采用固定比例安全系数，也不把现有15min policy margin再加到 components。

这两个测量单元会推进 rank0 strict/rep0 的真实证据，**不会清除其余126个缺口**。全覆盖、不进行未经证明的跨 rank/repetition 复用时，32 个 logical ranks × (strict + rep0/1/2) = **128 个独立 cold allocations / 416 个 child / 6,240 rank-steps**，物理 concurrency 最小仍为1，task上限仍为8。只测 strict+rep0 的64 allocations/160 children只是减少后的调查方案；除非证明 rep1/2 的全部输入、代码路径、cache隔离、dependency和发布工作等价且上界覆盖，否则不能把它写成已补齐128项。最小切片不是重跑全部 formal3，也不是收集一个代表rank后向全case借用。

两个 overlap case 的先决条件继续是各自真实 native bucket/operand qualification/readiness；`expert_replicas_overlap` 的 CPU current1 不是 native capture替代品。如果缺失 inputs 需新 native recording，则是另一项后续4/8GPU前置工作，不能算在上述1GPU replay测量里。缺失 residual policy继续独立拒绝；allocation evidence不替代 residual acceptance。

## 可立即复用的 Dense preparation 路径

如果 lead 先推进已经存在的、不需新增 diagnostic adapter 的 GPU入口：`prepare_target_dense_timing.prepare_plan(marker, rank, task)` -> `submit_target_native_timing.execute(..., worker_entry="run_target_dense_preparation.py", release=prepare_target_dense_timing.release_fit)`。这条现有路径走 `operand_diagnostic` stage，1 H800 /8CPU/128GB，rank0运行15步 `on` 和 `on_nvtx` 两个真实child；需要先封存来源和真实staged计划。本次未构造会遍历 source closure 的 plan、未调用 executor或platform。

这能推进 Dense current-source capture/simulator admission，并给两个 child 的完整 elapsed/profile 观察，**仍不覆盖 strict/off/nvtx 或整个四mode repetition**。所有四rank真实preparation释放和CPU admission完成后，`target_dense_preparation.json` 才满足 Dense 的当前source前置条件。不要把这个两mode preparation改名为完整 unit测量。`submit_operand_pilot_modes.py` 明确只支持两个 CP deterministic PP4 recording case；不能用 `--operand-pilot`/两步协议为本次五case省略15步。

## 本次 CPU 验证与边界

环境：`/usr/bin/python3` **3.10.6**；`CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`、`PYTHONPATH=tests/integration/megatron_fidelity`，未激活 conda。GPU runtime版本只引用现有policy，未在GPU验证。本次使用 `exec_command` 的 Python heredoc进行JSON定点读取/时间运算/真实函数调用和exclusive输出，没有生成额外脚本或原始日志文件。

| 检查 | 通过条件 | 实际 | 结果 |
| --- | --- | --- | --- |
| 生产 unit_contract | 五case仍明确拒绝缺失bounds | 五次真实调用均为 expected ValueError，均指 rank0/strict | PASS |
| 真实时间提取 | 只读成功记录，不除三 | 15 owners /180 timed children /45 repetitions；逐条start/end/argv/路径保留 | PASS |
| exact inventory | 覆盖五case的每个rank和strict/rep0/1/2 | 16/32/32/16/32，共128；0个伪造数值 | PASS |
| qualification原路径pins | 实际回读并暴露drift | expert和TP各4pins，均3changed/1match，无missing | PASS，GPU前置仍需修复 |
| diagnostic argv | 从现有生成器提取，不调用formalplan/平台 | 1strict+4timed rows；strict无timing-mode、warmup5；四mode齐全 | PASS |
| 注册可行性 | 128项有完整上界来源和component | 0/128；保留全部blocker | BLOCKED |

最终回读结果：**PASS**。128个exact unit key、45个repetition、180个成功child时间运算、全部60份本地证据/源码SHA-256、5条未来argv和5个生产拒绝均核对通过；candidate为952,400 bytes。实际最终复核使用同一 `/usr/bin/python3 -B -` heredoc，无新脚本或日志。可独立重做产物覆盖与来源检查：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B - <<'PYCHECK'
from pathlib import Path
import hashlib, json
p = Path('task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_allocation_bound_candidates_20261207.json')
d = json.loads(p.read_text())
assert d['required_units'] == 128 and d['proposed_units'] == 0
assert sum(len(c['unit_evidence']) for c in d['cases'].values()) == 128
assert sum(len(c['historical_repetition_observations']) for c in d['cases'].values()) == 45
for name, c in d['cases'].items():
    expected = {f'rank{rank}/{unit}' for rank in range(c['world_size']) for unit in ('strict', 'rep0', 'rep1', 'rep2')}
    assert set(c['unit_evidence']) == expected
    assert c['allocation_v1'] == d['allocation_v1'][name] == {}
for path, record in d['evidence_files'].items():
    assert not path.startswith('/mnt/')
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == record['sha256'], path
print('PASS: 128 missing units, 45 retained repetition observations, all local evidence hashes match')
PYCHECK
```

该命令检查的是记录时的source snapshot；共享worktree之后的合法并行改动可能使hash复核拒绝，不能改写旧pin掩盖变化。本次末尾git status另外出现了resource approval/test和Dense budget并行修改；本次唯一写入仍是candidate和本报告。

可重复的只读CPU入口（不生成GPU计划、不读cloud）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/integration/megatron_fidelity /usr/bin/python3 -B - <<'PYVERIFY'
import target_dense_timing_matrix as timing
for name in ('dense','expert_replicas','tensor_parallel','dense_overlap','expert_replicas_overlap'):
    try:
        timing.unit_contract(timing.get_case(name))
    except ValueError as error:
        print(name, error)
    else:
        raise AssertionError('Unexpected production admission')
PYVERIFY
```

本次模拟比较不适用：没有生成 predicted/actual GPU时间、绝对/相对误差或numerical PASS。JSON内 `observed_span_minutes` 只表示历史实测区间。

检查时主要生产源码身份：

| Path | SHA-256 |
| --- | --- |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9` |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | `96a7113cd107501c4edc91c12dc228eab72369e6d9f0e4e2d84681cd708e6b43` |
| `tests/integration/megatron_fidelity/target_timing_release.py` | `7598e9cedf6ca4b1652232fe56989621876b38ae0fb0cd79c67598431398d54a` |
| `tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py` | `be483f24b1e0ebd2eb360c0a5e6828e5e17c17f24844ef00d7551929a836891c` |
| `tests/integration/megatron_fidelity/target_dense_fake_work.py` | `56bcda75b8776e974f12c5d64c1399f7a01e88916044926222992c605d9b34bb` |
| `tests/integration/megatron_fidelity/target_qwen_fake_work.py` | `b0e063357d96917ef569ee542dae347e81fbd15ac7f28e3adb83cb378e520a8e` |

全部定点证据的路径/hash在candidate，不重复拷贝大型原件。本报告包含下列self-check；未创建第三个报告或改动共享tracker。

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 1｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 读取09/10要求、schema和指定证据 | PASS | requirement/plan/tickets和逐child原记录已核对。 |
| 128项来源与缺口candidate | PASS | exact unit集合、45个旧rep跨度及source/input身份写入candidate。 |
| 最小真实测量设计 | PASS | 1H800、两个cold allocations、5child、确切入口/argv/先决条件/观测/成功标志。 |
| 当前完整生产bounds注册 | BLOCKED | 0/128；本次不授权production修改或GPU。 |

## 2. 偏离检测

**结论：** 初始文件定位命中D7，已停止并纠正；后续沿Ticket09 bounds缺口交付。
**检测窗口：** 本次请求开始至candidate交付｜**当前前沿：** Ticket09 allocation真实证据、Ticket10各自输入前置。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 未修改或扩展测试/工具；只做必要定点回读与交付。 |
| D2 细节反复重试 | CLEAR | 没有参数workaround或GPU重试；缺证据后转测量设计。 |
| D3 支线问题修补 | CLEAR | 未修复无关问题，qualification drift只作为真实先决条件记录。 |
| D4 可并行任务停滞 | CLEAR | 本次明确串行只读/两文件范围，未占用其他执行者文件。 |
| D5 超范围镀金 | CLEAR | 不改registry、schema、production或B4 48pins。 |
| D6 分析空转 | CLEAR | 证据不足后给出明确不可注册决定与可推进测量切片，不再扩大搜索。 |
| D7 路线违背 | HIT | 首次文件定位范围过宽；随后改为确切任务/源码/证据路径，未继续全repo扫描。 |

**文档检查：** S1–S6均未发现本次需改的缺陷。CPU bounds工作与正式numerical验收保持分开；已有ownership明确，bootstrap diagnostic是证据采集前置，不是新增ticket验收范围。
**归因：** D7执行偏离，已纠正。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** D7停止过宽文件定位，后续只用candidate列出的exact来源。

**接下去的路线：**

1. 在CPU刷新实际漂移的Qwen qualification/readiness并完成task-local diagnostic adapter/manifest；完成标志为真实输入与所有源pins可匹配且无GPU等待准备。
2. 后续由lead按既有准入实施1H800 rank0 strict/rep0切片；完成标志为两个真实cold worker完整发布、exact 15步和四mode、互不重叠时间分解。
3. 按确切剩余rank/unit取得并审查bounds，继续独立推进overlap真实inputs；完成标志为128项都有可核对来源与component，不改变5%/10%验收。

## 4. 最值得关注的 3 点

1. 45个旧rep时间确实存在，读取它们仍无法补出strict、当前startup/publication和两个overlap的证据。
2. 两份Qwen qualification各有3个实际source drift；必须在CPU处理，不能先分GPU等待或绕过checker。
3. 最小1H800切片只推进两个unit；完整128项仍需对应证据，不能把部分测量或Dense两mode preparation写成已解除正式启动阻塞。
