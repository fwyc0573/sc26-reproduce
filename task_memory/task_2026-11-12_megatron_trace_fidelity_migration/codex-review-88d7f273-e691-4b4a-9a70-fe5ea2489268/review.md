## 1. 审查上下文

**审查对象**：`cp2-memory-pilot` 上两步、默认 attention kernel 的 memory pilot，以及修正请求 `fbafdb70-9124-4996-8251-5013c368fe64` 对旧 F001–F009、Q6/Q7 的处理。比较范围从 `348c5526b35227122540429be80ff752600642ac` 到**当前工作树**，包含 HEAD `4d8047055274a3ec022a599bbe3d3d51a74228d0`。相对 base 有 34 个受跟踪文件变化，其中 29 个是 Python 文件；相对 HEAD 有 22 个未暂存修改，无暂存修改。另有两个未跟踪的实现记录 `implementation.md`、`execution.json`，按审查材料处理。

工作根 `W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot`；下文 `H=tests/integration/megatron_fidelity`、`U=tests/unit_tests/profiler`、`D=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`，均相对 `W`。依据为相邻 `trace-fidelity-cp2-consolidation` 工作树的 `D/requirements.md:750–787`、`D/plan.md`、ticket 05 的 **Current state, 2026-11-27**（第 44 行起）和 `D/issues.md:94` 的 I003；同时核对了 `D/codex-review-96643a4c-08db-49ac-94a4-9d06b325e71d/review.md`、`/data/ycfeng/tmp/codex_requests/implement_memory_pilot_corrections_v2.md`、原始 memory-pilot 委托，以及本次实现报告。未发现适用的 `AGENTS.md` 或 `CLAUDE.md`。审查模型 `gpt-6.2-astra-azure-sys-bg`，effort `xhigh`。

检查了 recorder、CPU qualification、PP/CP 与 reduction replay、optimizer、child reader、release 和 rung 汇总，也读取了固定版本 Megatron 和已安装 TE 的实际调用方。反例在私有 scratch 中运行，使用生产 `validate_child`；其中 H800 设备观测和平台 release 是 fixture，训练与审计使用缩小的 CPU 模型。没有修改仓库、执行 Git 写操作、提交作业或访问云端 operand 数据。

## 2. 评估

**`changes_required`；当前工作树 No-Go。** 不建议把它作为已完成的修正提交、合入 `trace-fidelity-cp2-consolidation`，或启动 To-do 2 的 24 个 H800 children。旧审查最关键的两个反例——跳过第二次 inner update、丢弃非零 reduction peer——现在都被拒绝。但在新的端到端反例中，传错接收字节、非有限 optimizer 状态、相互矛盾的 loss 证据仍可得到 `fit`；另外，纯诊断故障仍能中断健康训练。

| 原审查项 | 本次裁决与证据 |
|---|---|
| F001：inner optimizer dispatch | **已修复原反例；真实 CUDA kernel 未执行。** `H/memory_pilot_work.py:19–51` 在底层调用返回后登记参与参数，按 FP32 main parameter 的实际存储位置映回 BF16 model parameter；`H/memory_pilot.py:310–318` 每步核对完整名称多重集。零梯度无需改变权重，`grad=None` 或省略 dispatch 不计数。CPU 实跑了 SGD，并走过已安装 FusedAdam 的分组、过滤、分块和 `.data` alias 路径；FusedAdam 测试替换了末端 CUDA kernel。dispatch 返回也不等于测到了 CUDA 完成时间。 |
| F002：live reduction | **已修复原算术反例。** `H/dense_reduction_replay.py:360–404,444–501` 用更新前的独立 CPU snapshot 与已核验的 peers，按 qualified scalar tree 或实际 in-place 顺序分块重算；与 native 的距离另算。`H/target_reduction_capture.py:43–58` 和 `H/target_dense_fake_work.py:97–105` 在 coalescing 退出后复核结果。两案旧 qualification 的 45/78 条 reduction 记录与允许的 singleton、pair、scalar tree、status 路径相符。通用 ring 分支未把 schedule 传给 `_check_output`，但这两个 Dense case 的 planner 明确拒绝 ring（`H/submit_target_dense_overlap_qualification.py:24–28`），不是本 rung 的可达崩溃。protected loss lane 的独立读回仍有 R003。 |
| F003：CP saved KV | **round 规则满足；完整 receiver wire 违反。** `H/memory_pilot.py:83–85,336–356` 与 `H/context_operand_runtime.py:258–283` 共用同一规则：两步 backward round 0 的 defined KV 都必须一致；backward round 1 dKV、以及输入权重已变的第二步 forward round 0 KV 才可不同。odd sender 的未定义半区未扩大。磁盘 wire 改一位会被拒绝，复制后的 receiver 改一位却可通过，见 R001。 |
| F004：实际 PP post | **post 配对满足；接收字节另见 R001。** `H/memory_pilot_work.py:64–118` 调用真实 c10d primitive 后，按 group、方向、peer 建 FIFO，同时核对对象和存储位置；`H/target_dense_replay.py:102–147` 在 schedule 端配对。pinned fake backend 和负例覆盖了同形 peer 对调、漏 post、不同 buffer。 |
| F005：reader 独立执法 | **部分满足。** 现有测试已拒绝违规 `int32` control SUM、错误 role/layout、坏 digest 格式、非法统计、错误 loss key、禁改的 forward/saved KV。reader 仍会接受已经记录在 audit 中的 receiver 原始位不符，以及互相矛盾的 loss 全张量和受保护后缀，见 R001、R003。`finite=True` 的依据也不完整，见 R002。 |
| F006：诊断隔离 | **部分满足。** 对 outgoing PP 文件的可选重读失败，两次更新可以完成，reader 判 `unverified`；真正缺少 incoming operand 仍会终止训练。CP2 实际安装的 `ReplayCosts` 不具备同样的隔离，见 R004。 |
| F007：marker 与 release | **所查替换路径满足。** `H/memory_pilot.py:17–75`、`H/fit_wire_preparation.py:67–114,128–153`、`H/report_fit_screen_inputs.py:14–41,82–108` 及 qualification planner 把 marked operands 绑定到 case、window、native directory、producer 路径和哈希。旧↔marked、A↔B 的 substitutions 测试均通过；原始 full structural release 的四个文件及十六个 sidecars 已实际复核，未将它们改名为新录制。 |
| F008：attention 设置 | **当前 marked recorder 与 singleton 满足；声明式复用未闭合。** recorder 明确向训练子进程传 `NVTE_ALLOW_NONDETERMINISTIC_ALGO`，qualification 逐 rank 核对八层 `core_attention.deterministic`；`off`/`nvtx` 与 singleton 的 worker recipe 均显式导出 case 值。分布式 fit 观测只读环境和 Torch 开关，逐层凭据来自 recorder；marked singleton 的逐层结果由 `compare_memory` 核对。普通 deterministic CP1 strict 路径仍会忽略逐层结果，见 R005。 |
| F009、Q6、Q7 | **F009、Q6 满足；Q7 部分满足。** `DenseReductionReplay._read_report` 已恢复 `read_text()`；普通 strict 的 manifest 编码与原 `exact` 含义保持。`purpose='strict-replay-memory-pilot'`、整数 `receipt_version=1`、`memory_marker` 分立，formal reader 拒收。新计划没有复用 2026-11-26 的八个 distributed children，旧 `long_fit_pilot2.json` 逐字节未变。memory 专用的 PP 全模块 hash 替换已移除，但 CP2 训练栈内仍有 `ReplayCosts` 的模块级替换，见 R004。 |

**启动路径核对**：两案先分别做 `--fit-preparation --memory-pilot M`；配对 launcher 先检查两案准备状态，再逐案做 fresh recorder → release → CPU qualification → 测量 → 独立 `validate_child` → 汇总。CP2 可引用原 full structural mirror 并重跑 BF16/Gloo gate。每案 2 个 `off`、2 个 `nvtx`、4 个选定 rank 各 2 次 singleton，共 12 个测量 children；CP1 选 `[0,1,2,3]`，CP2 选 `[0,2,4,7]`。recorder 和 distributed child 分别用 4/8 张 H800，singleton 用 1 张；CPU qualifier 不用 GPU。`--validator-seconds 1800` 只约束 validator。拓扑和 marker 计划正确，不足以消除下面的错误裁决。

## 3. 按严重度排序的发现

### R001 · P1 · 高置信度：PP 和 CP2 都能把与原 wire 不同的字节交给消费者并得到 `fit`

**位置与契约。** PP：`H/target_dense_replay.py:66–76,110–117`、`H/target_work_audit.py:252–255,265–268`、`H/memory_pilot.py:327–330`、`H/compare_dense_work_audits.py:8–13`。CP：`H/context_operand_runtime.py:41–53,68–83,163–176,249–256`。原委托第 18–20、50–55 行要求从原 sender 到实际 receiver 的完整字节相同，包含 odd sender 在本地数值比较中被豁免的半区。

**实际反例。** 保持 qualified 文件、post 对象、shape、dtype 和 wait 不变，仅在真实复制返回后改接收缓冲。CP1 rank 1 的一个零梯度 microbatch 在两步均从 FP32 `+0` 变成 `-0`；audit 的 canonical SHA 相等、`raw_sha256` 明确不同，两步完成，`validate_child → fit`。CP2 rank 0 第二步收到 rank 1 的 backward round 1 dKV 后，将未定义半区一个 BF16 零的存储位从 `0x0000` 改为 `0x8000`；正常 wait、inventory 和两步训练均完成，`validate_child → fit`。这两个反例改的是**实际 destination**，未改 receipt 来制造结果。

**原因与影响。** PP 在复制前完整核验源文件，随后 reader 在比较已采集的 destination identity 时又删掉了 `raw_sha256`。CP 在 preload 校验完整文件，但消费回调只表示 wait 已排序并移除 inventory，没有绑定 destination 的完整内容。故当前 `fit` 不能证明接收字节符合硬规则。**修正与验收**：marked PP 直接比对已有的 `input`、`output_gradient` 完整 identity；CP 在正确的消费流边界提供与 qualified raw digest 绑定的 destination 凭据，不扩大 sender 的 defined view、不新建或延长 GPU replay buffer。上述两种 post-copy 位翻转必须不能 `fit`；合法的 sender 未定义半区差异仍应允许。

### R002 · P1 · 高置信度：非有限 optimizer 状态仍被报告为 `finite=True`

**位置与契约。** `H/target_work_audit.py:25–45,139–148,333–350`、`H/memory_pilot.py:157–179,289–294,368–372`。11 月 27 日规则要求有限值；实现允许记录与 native 不同的 optimizer state，其 digest 不能证明有限性。固定 Megatron `megatron/core/optimizer/optimizer.py:1190` 还把真正的 FP32 main parameters 放在 `fp32_from_fp16_params` 中。

**实际反例。** CP1 rank 3 两次都调用真实 SGD 更新；仅在第二次更新返回前、模型权重已写完后，把真实 `momentum_buffer` 填为 `+inf`。最终 audit 的 momentum digest 与 `tensor_identity([+inf])` 一致，loss、模型权重、梯度和 dispatch 检查均通过。预期不能 `fit`；实测 `memory_comparison.finite=True`、`validate_child → fit`。

**原因与修正。** 梯度和模型权重的 `_named_identities` 使用 finite callback；`state_identities(optimizer.state_dict())` 不使用。reader 又允许 momentum、`exp_avg`、`exp_avg_sq`、FP32 main state 的 SHA 变化，最后无条件写 `finite=True`。给相关 floating state 复用已有 CPU snapshot 的有限性检查，保留 digest-only 存储，检查失败进入 observer errors。验收应覆盖最后一步的非有限 momentum/Adam moment、FP32 main parameter，以及同样路径下有限但不同的状态。以上实测是 SGD；Adam 风险来自共用状态观察路径，未声称测到 H800 出现溢出。

### R003 · P1 · 高置信度：reader 可同时接受指向不同 loss 分母的完整 digest 与后缀 digest

**位置与契约。** `H/qualify_target_dense_operands.py:289–299`、`H/memory_pilot.py:218–239,314–326,389–408`。第二步权重变化时，`loss` 只允许 numerator 变化，token count 仍须精确。固定目标的普通训练分支在 `megatron/training/training.py:3600–3603` 直接返回 reduction 后的 `val[0] / val[1]`。

**实际反例。** CP1 末段第二步的真实输出是 `[79.921875, 1]`。保持 native、qualification、release、protected digest 及统计示例原样，只把 audit 的完整 `output_sha256` 换成 **`[79.921875, 2]` 的真实 digest**，按生产逻辑重算 summary。`validate_child → fit`。另一项独立变体保持 reduction 完全不动，同时令 `memory_loss` 和 `returned_loss` 的 scalar identity 表示 `457.25`，也得到 `fit`。这是 reader 的反例；正常 producer 对 live reduction 输出本身的重算没有被绕过。

**原因与修正。** reader 分别检查了完整 digest 的格式、后缀 digest 和 index 0 的统计，却没有证明三者描述同一个两元素张量。它把 loss 绑定到返回边界，但两个返回字段同步改变时，与已知 reduction 的矛盾仍可见而未拒绝。只为这个固定 `[2]` 边界保留 CPU 上的两个标量或等价可重算凭据；reader 用声明 dtype 重算完整与后缀 digest，并核对该配置的返回比值。无需存储大梯度。两个反例都应拒绝，合法 numerator 漂移应继续 `fit`。

### R004 · P1 · 高置信度：CP2 的可选成本统计能中断第二步训练

**位置与契约。** `H/target_dense_fake_work.py:223–227,394–401,455–471`、`H/replay_costs.py:104–122,135–154,197–207`。旧 F006 要求纯诊断错误进入 `observer_errors`，健康训练继续，结果为 `unverified`；交付必需 operand 的错误仍应传播。

**实际反例。** 在 CP2 rank 7 让第二步必需的 `activation_to_rank7_iter1_mb0.pt` **成功读取**，只让 `ReplayCosts` 随后为计数所做的 `Path.stat()` 抛 `OSError`。预期完成两次更新并留下诊断错误；实际异常退出，只完成 **1** 次更新，`observer_errors=[]`。单独令 `identity_payload()` 的字节统计失败，实测在第一次更新前退出，同样没有 observer error。

**原因与修正。** marked CP2 无条件安装继承自 strict 的 accounting wrapper；它在 `original()` 成功后直接运行 `byte_counts`。它也在训练期间替换 `dense_reduction_replay.tensor_identity`、`target_work_audit.tensor_identity` 等模块名字，因此 Q7 的字面答案仍是“有”。保留原 workload 调用和真实异常，仅隔离计数、诊断 event、额外 `stat` 及成本回执失败；能用局部 callback 的观察改用 callback。验收时第二步的 stat 故障应完成两次更新、给出明确 observer error 和 `unverified`；真正的输入读取失败仍要中止。不要通过包住整个 `original()` 来吞掉训练异常。

### R005 · P2 · 高置信度：普通 CP1 strict 路径不会执行 case 声明的逐层 attention 验证

**位置与契约。** `H/target_timing_cases.py:74–92`、`H/target_work_audit.py:304–306`、`H/target_dense_fake_work.py:17–46,285–287,403–408`、`H/memory_pilot.py:260–262`。F008 的已接受要求是让 case 声明属性，下一项 deterministic qualification 能用相反值直接复用；不要求本次注册新 case。

**实际反例。** 在 CPU 上构造非 memory、`attention_deterministic=True` 的 CP1 case，保持环境 `'0'` 和其余 audit 相同，reference 的八层全为 `True`、candidate 八层全为 `False`。生产 `compare_work(...)[ 'exact' ]` 仍为 `True`。普通 replay 启动只核对 `modules=False` 的环境读数；运行时虽然采集了模块值，只有 `compare_memory` 会比较。CP2 的 exchange layout 另有 dispatch 校验，不能替 CP1 补证。

**修正与验收**：在 `case.requires_attention_readback` 时，让 ordinary strict 和 memory 调用同一 rank readback 校验，并与 qualification 绑定；未声明该属性的历史 case 保持原字段语义。用非 memory CP1 case 测试相同环境、相反模块值必须拒绝，正确值通过。这不否定当前 marked singleton 已做的校验。

## 4. 验证与边界

使用 zsh、固定 target `/data/ycfeng/tmp/megatron-target-685fb8b` 和 `/data/ycfeng/envs/megatron-core020-cu130/bin/python`。以下是审查所用命令；`S/env` 设置 target 优先的 `PYTHONPATH`、隐藏 CUDA、禁用 pytest 自动插件，并把缓存与临时文件导向 scratch。

```zsh
S=/data/ycfeng/tmp/codex-review/88d7f273-e691-4b4a-9a70-fe5ea2489268/tmp
source "$S/env"
cd "$S"
U="$H/../../unit_tests/profiler"
"$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --basetemp="$S/suite" "$U"/test_{pp4_operand_qualification,dense_reduction_replay,target_overlap_operands,dataloader_flags,fit_screen_route,fit_screen_inputs,context_operand_refusals,target_dense_timing_matrix}.py "$H/test_native_backward_probe.py" --junitxml="$S/suite.xml" > "$S/suite.log" 2>&1
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot review88 > pair.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot review88 --case dense_te_cp1_s4096_pp4 > cp1.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot review88 --case dense_te_cp2_s4096_pp4 > cp2.json
"$P" -B /data/ycfeng/tmp/codex-implement/fbafdb70-9124-4996-8251-5013c368fe64/tmp/wire.py > wire.log 2>&1
"$P" -B "$S/freeze.py"
"$P" -B "$S/probes.py"
"$P" -B "$S/pp_wire.py"
"$P" -B "$S/cp_wire.py"
"$P" -B "$S/cost_stat.py"
```

| 检查 | 结果 |
|---|---|
| 九套 pytest；预期无新增失败 | **套件 FAIL，基线对照 PASS**：376 passed、8 failed、17 errors，107.13 秒。逐项用 JUnit 的 classname、test name、failure/error 与 base 的 `pre.xml` 及实现方 `final.xml` 比较，25 项完全相同；包括旧 `screen-v4` receipt 指向另一工作树的错误。不能称全绿。 |
| 三个离线计划；预期 single 合起来等于 paired | **PASS**：逐项相同，8 个新 distributed + 16 个新 singleton，全部带本次 marker。另以实际控制端解释器运行 `PYTHONPATH=/data/ycfeng/steptron STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python -B "$H/submit_fit_screen.py" --memory-pilot review88 --plan-only`，输出与 `pair.json` 逐字节相同。 |
| 原 full structural mirror + BF16/Gloo gate | **PASS**：8 ranks、1,536 endpoint rows、768 对传输、25,769,803,776 structural bytes；11,520 blocks；native/strict/timed/off 各 120 rank-steps，pilot native/strict 各 16，40 项 refusal controls。`freeze.py` 将实际 gate 结果和 20 个原始 release/sidecar 文件交给 `check_wire_proof`，通过。 |
| 源闭包与权限 | **PASS（当前主机）**：marked measurement 闭包的 52 个 harness 源包含 `memory_pilot_work.py`，普通 strict 闭包不含该 helper。检查了对应文件、固定 target Python 源、相关 TE 文件和结构证明路径的 worker 可读性；旧 recipe 冻结的 126 个环境文件哈希一致。 |
| 定向反例；预期错证据不能 `fit`、可选错误不中止 | **FAIL**：`probes.py` 的健康对照为 `fit`，但非有限 momentum、矛盾 loss 和错误 deterministic readback 均未被相应 reader 拒绝；`pp_wire.py`、`cp_wire.py` 的真实 destination 位翻转均 `fit`；`cost_stat.py` 在完成一次更新后退出。分别对应 R001–R005。 |
| Git 与旧 rung | **PASS**：在 `W` 运行 `git diff --check 348c552`。`git show 348c552:task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json \| sha256sum` 与工作树文件均为 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`；两案及 rung 仍为 `unverified`。 |
| 在最终 checkout 发布 marked CPU preparation、实际 RJob/H800 执行 | **NOT_RUN**：前者会写入仓库准备目录，后者超出本次只读授权。未测得 GPU 峰值、真实 fused kernel 完成情况或 H800 跨流 copy 行为。 |

## 5. 未验证问题与下一步

1. **先修会产生假 `fit` 的证据链**：R001 的 PP/CP destination 字节、R002 的 optimizer state 有限性、R003 的 loss 完整性。保留每个失败样本及对应的正对照；尤其不要为了拒绝坏 wire 而收紧合法的 odd-sender defined-lane 规则。
2. **再修诊断隔离和共用校验**：按 R004 把成本统计失败同 operand 交付失败区分开；按 R005 把 attention 验证接到声明该属性的普通 strict case。重新驱动生产 `validate_child`，而不只测试 helper 返回值。
3. **最后才冻结并启动新 rung**：在最终 worker 可读 checkout 重新做两案的 marked CPU preparation、source/release 检查及 CP2 gate。之后才使用新 marker 启动已规划的 24 个 children。待实机确认的是 BF16→FP32 FusedAdam dispatch 与实际同步、H800 消费流的 copy 顺序，以及第二步 allocator/board 峰值；这些是未验证事项，不是本报告对硬件故障或容量的断言。旧 rung 不应改写，新 memory 收据也不应作为 formal matched-work 或 timing 通过凭据。
