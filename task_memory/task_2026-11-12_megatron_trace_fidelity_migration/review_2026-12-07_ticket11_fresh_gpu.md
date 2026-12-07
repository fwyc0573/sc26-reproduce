# Ticket11 fresh B.4 GPU business 与 receipt 独立只读验收

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | 复核两份 Qwen 实际原件，追加 source rank224 last-stage capture、完整 simulator 和精确 pins；独立确认4/4 functional gate满足，P1/P2均0，可由lead关闭Ticket11。 |
| 2026-12-07 | 在已采纳 GPT175B 2/4 验收基础上，追加 Qwen3-A30B source rank0 实际 artifact、timeline 与 pins 核验；当时确认3/4，Qwen224尚未验收；现由本次4/4结论接续。 |
| 2026-12-07 | 核验首个 fresh GPT175B rank0 actual capture，并按后续请求在同一报告加入 rank896 last-stage actual representative；仅功能验收。 |

## 验收结论

**GPT175B source rank0/rank896 和 Qwen3-A30B source rank0/rank224 四个 fresh representatives 均通过独立功能验收，Ticket11 的4/4 functional gate满足，可由lead关闭Ticket11。P1：0；P2：0。** 已采纳的两份GPT及Qwen stage0结论保留；本轮再次读取两份Qwen的原始business、独立rank report、原始trace、prepared traces/schedule与完整standalone simulation，补齐Qwen last-stage验收。lead负责更新ticket/progress和closure；本报告不宣告MG或Phase M整体完成。

四份结果均必须保留 `scope=single_gpu_fake_capture_stage_replicated_offline_sim_smoke`、`formal_timing_fidelity=false`。这是现有 fake 功能路径和两逻辑 rank 的 offline simulator 消费验收；没有数值正确性、参数更新数值正确性、真实 full-size（GPT1024/Qwen256 ranks）分布式通信或 timing fidelity 结论。

Reviewer：本次独立只读 Codex reviewer。记录时间：`2026-12-07T06:29:04.481032+00:00`。记录时 worktree HEAD：`e4ef77f5acabc7ea1811ebb4d2ea196cde68a39b`。Qwen stage0追加核验时间：`2026-12-07T06:32:38.348660+00:00`，追加时worktree HEAD：`a8331e4c42bbaad7f76e1774263cce3f703d25d4`。本轮两份Qwen原件核验时间：`2026-12-07T06:37:50.922697+00:00`，追加Qwen source rank224 last-stage实际结果。审阅范围由原始请求及rank896、Qwen两stage后续补充限定；不复跑测试 suite，不修改 shared code、ticket、progress，不 commit，不提交或控制平台任务。

## 依据与方法

验收依据为 `requirements.md:50` 起的 2026-12-07 Phase M 共识，特别是 D2 的 B.4 功能边界；`plan.md:151` 起的 authoritative plan；`tickets/11-full-size-offline-simulator-smoke.md` 的实际 logical-rank 消费、no-pending、input/source hashes 与历史 capture 兼容性条款。关闭前重新读取 requirements 的现行共识。本次读取的Ticket11状态仍为in-progress；本报告提供其fresh 4/4功能门槛已满足的证据，状态由lead更新。历史四份不兼容capture的拒绝结论不变。

静态审阅了 `run_target_full_profile_fake.py:36` 的输入/启动身份校验、`:174` 的功能 validator，`simulate_trace_step.py:61` 的投影、`:90` 的完整 step 选择、`:147` 的 simulator source manifest、`:165` 的实际 simulator 调用与输出 pins，以及 `:344` 起的 scheduler 完成校验。另核对 `core020_capture.py:673` 的真实 optimizer 返回值记录和 reset 包装，以及现有 `test_target_full_profile_fake.py:36` 的 fake 非有限 norm 语义；只读测试源码，未执行测试。

实际检查命令入口为本 worktree 的 `python3 -B -` 内联只读脚本，以及：

```sh
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -B -'
```

SSH stdin 脚本先以 `pwd.getpwuid(os.getuid()).pw_name == 'i-fengyicheng'` 验证身份，只读取下文四个精确目录，不扫描 cloud 其他目录、不写 cloud。本地与远端都用 `Path.read_bytes()`、`hashlib.sha256()` 和 Python JSON 选字段；不会打印巨大 business 或 timeline 全文。原始 trace 的 UID 等字段按仓库 `parse_megatron_cmd()` grammar 解析，prepared trace 逐字段对照约定投影，再核对输出 compute/bucket UID multiset 与完成顺序。

本地 Python 为 3.10.6，SSH 检查 Python 为 3.12.3；四份 worker 与 simulator 记录 Python 3.12.13、Torch 2.11.0+cu130、CUDA runtime 13.0，各可见一张 NVIDIA H800，driver 570.124.06。未切换 conda。GPT两个worker的GPU UUID分别为 `GPU-7d515f08-bba9-1778-d8d5-05ac64eb6c37` 与 `GPU-1a00082d-4fda-5429-74e1-39f434361fbc`；Qwen stage0为 `GPU-68bac969-9c44-80bd-5a37-3d1a7aa7e6e3`，Qwen last-stage为 `GPU-fe38357a-85bf-3fdb-82a3-1f54165869cd`。

早先一次通用 Python AST 解析原始 trace 在未加引号的 `cmd_uid=cmd-...` 上返回 SyntaxError；这是检查脚本不符合现有 trace grammar，未运行训练或改变业务。改用既有 grammar 后所有 artifact 核对通过。此异常不被计为业务失败，也没有修改 artifact。

## 首个 representative：GPT175B source rank0

Owner 为 `exp-1207-131135-374901`，marker 为 `20261207m3_gpt175b_rank0`，pipeline stage 为 0。以下期望均满足：

| 检查 | 期望 | 实际与判定 |
| --- | --- | --- |
| 配置 | GPT175B、CP1、TP8/PP8/DP16、world1024、48 microbatches、已批准 full recompute | 固定 target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`，96 layers / hidden12288 / seq2048 / global batch768；PASS |
| 实际 capture | 单 step 的 F48/B48、一次 optimizer 返回成功 | 独立 rank report 与 embedded report 相同；`forward_count=48`、`backward_count=48`、`optimizer_count=1`、`update_successful=true`；PASS |
| coarse 与 pipeline | get_batch48、F48、B48、DP finalize1、optimizer CMD3；stage0 send_forward48/recv_backward48 | 原始 trace、sample command counts、business 一致；148 个 coarse records、loss0；PASS |
| microbatch 身份 | 完整且无重复的 48 个 get_batch/F/B IDs | 三组均为 0..47，集合相等；PASS |
| buckets | 所有实际 buckets 完成，有 completion 和 wait-end | 38 个不同 bucket IDs / comm UIDs，38 completed，缺失 completion/wait-end 均 0，source DP world16；PASS |
| bucket 归属 | trigger/wait 均指向实际保留 parent | 全部绑定 `cmd-69b0ccf4922f`，trigger=`dp_allreduce`，parent `op_semantics=wait_flush_only`；无无效链接；PASS |
| 实际 simulator | 两 logical ranks 完整消费、overlap on、no pending | standalone simulation 与 business embedded simulation 相同；`completed_ranks=[0,1]`、`execution_completed=true`、`no_pending_work=true`；PASS |
| prepared 与 consumed 身份 | 投影仅执行已声明转换，所有 parent/bucket 均被消费 | 每 rank186条=148 coarse+38 overlays；schedule148条；两个投影差异0；compute parent UID 和 bucket UID multiset 均匹配原始 capture；PASS |
| finalize 顺序 | 所有 buckets 完成后 wait 返回，随后 optimizer update | 两 rank 的最后 bucket finish、wait finish、update join 均为11261.2 ms；PASS，数值仅为 simulator 内部顺序证据 |
| 保存的终态 receipt | worker/owner/container 成功且 source release | worker_returncode0、owner_exit_code0、terminal Succeeded、replica exits[0]、restarts[0]、source unchanged/released=true；PASS |

保留三个 optimizer CMD 的 UID 分别为 `cmd-5b17f0064946`、`cmd-10920c46abba`、`cmd-2a0b83d42cd6`。根据 pinned capture 包装，前两条分别记录 model gradient buffer reset 与 optimizer zero_grad，第三条记录实际 optimizer step 返回；因此逻辑 update1 与 optimizer CMD3 一致，不能解释成三次 optimizer update。

`grad_norm=Infinity`、`grad_norm_finite=false` 在原始 report 与 business 中一致保留。当前 pinned validator 明确把 fake gradient norm 当作观察值：要求该字段存在且非 None，要求真实 `optimizer.step()` 返回 success 并满足完整 F/B、pipeline、buckets 等功能条件，不以 `isfinite` 拒绝本 B.4 smoke。注释说明 fake P2P/collectives 的 receive/output buffers 没有数值意义，现有测试源码明确覆盖 inf/nan。**Infinity 在这一既有功能语义下允许，不构成 P1/P2；本报告不判定该非有限值的具体生成位置，也不证明数值健康或正确。**

## 追加 representative：GPT175B source rank896

Owner 为 `exp-1207-141850-381957`，marker 为 `20261207m3_gpt175b_rank896`，pipeline stage 为7（last stage）。此段依据新增实际业务独立核验，不以 rank0 的 PASS 代替。

| 检查 | 期望 | 实际与判定 |
| --- | --- | --- |
| 完整配置/参数 | 与已批准 GPT175B profile 一致，source rank896 | rank report arguments 精确等于 profile argv（去掉 entry）加末尾 `--eval-iters 0`；配置/CPU qualification/source pins 全匹配；PASS |
| 实际 capture | F48/B48/update1，并执行 last-stage loss | report仅1 sample；F48/B48、optimizer_count1、update_successful=true；loss_func48；PASS |
| coarse 与 pipeline | get_batch48/F48/B48/loss48/DP finalize1/optimizer CMD3；recv_forward48/send_backward48 | 原始 trace、rank report 与 business 相同，196 coarse records；PASS |
| microbatch 身份 | get_batch/F/B/loss 各48个不同 ID，集合一致 | 四组 count/unique 均48，集合相等；PASS |
| 实际 bucket | last stage 的1个 bucket 完成，保留 completion/wait 证据 | completed1、缺失 completion/wait-end 均0、source DP world16；trace 与 report bucket UID 匹配；PASS |
| bucket 归属 | 实际 trigger/wait parent 可解析且被保留 | 唯一 trigger/wait=`cmd-eeddb462ae2a`，trigger=`dp_allreduce`，`op_semantics=wait_flush_only`；无无效链接；PASS |
| 实际 simulator | 两 logical ranks 完成且 no pending | 完整远端 simulation 核对了摘要删去的 ranks/timelines；`completed_ranks=[0,1]`、`execution_completed=true`、`no_pending_work=true`、overlap on；PASS |
| prepared 与 consumed 身份 | 完整 last-stage loss 与3 optimizer CMD均保留 | 每 rank197条=196 coarse+1 overlay，schedule196条；两个投影差异0；compute与bucket UID multiset全部匹配；每rank196 compute/1 communication；PASS |
| 顺序与区间 | 所有 buckets 完成后 wait 返回，再进入 update；时间区间有限且非负 | 两 rank bucket finish / wait finish / update join均13357.62ms；异常区间0；PASS，仅为结构顺序证据 |
| 保存的终态 receipt | 完整成功与 source release | worker/owner exit0、Succeeded、replica exits[0]、restarts[0]、source unchanged/released=true；PASS |

三条 optimizer CMD 的 UID 为 `cmd-2cc1d5dbf7ac`、`cmd-e8c0ea367bb6`、`cmd-208d00c66ca1`，含义同 rank0。`grad_norm=0.0`、`grad_norm_finite=true` 在 report/business 中一致；有限且为零也只能作为 fake 观察值，不能推出正确梯度、参数更新幅度或训练正确性。

## 追加 representative：Qwen3-A30B source rank0

Owner 为 `exp-1207-142146-514064`，marker 为 `20261207m3_qwen3_a30b_rank0`，pipeline stage 为0。首次只读核验发生在2026-12-07T06:31:22.889023+00:00；本轮于`2026-12-07T06:37:50.922697+00:00`与rank224共同复核实际原件，全程未查询或控制平台。用户给定的原始business为2,063,110 bytes、SHA `2ed8740a0efc4928e4d840dcb74526bdc867c9c77fdfff68ab3b6a5b77b8ff64`，本次实际SSH回读逐项相符。

| 检查 | 期望 | 实际与判定 |
| --- | --- | --- |
| 配置与参数 | 已批准Qwen profile、source rank0、32 microbatches | world256、TP8/PP8/DP4/EP4、CP1，48 layers / hidden2048 / experts128 / seq256 / global batch128；无recompute；rank report arguments精确等于profile argv去掉entry、追加`--eval-iters 0`；PASS |
| 实际capture | 单step的F32/B32/update1 | 独立report与embedded report一致；仅1 sample，warmup0、timing_mode=on，optimizer_count1、update_successful=true；PASS |
| coarse与pipeline | get_batch32/F32/B32/DP finalize1/optimizer CMD3；stage0 send_forward32/recv_backward32 | 原始trace、sample command counts、business一致；100 coarse records，loss0；PASS |
| microbatch身份 | get_batch/F/B各32个不同ID、集合一致 | 三组均为0..31，count/unique均32、集合相等；PASS |
| 实际buckets | 4个bucket全部完成且有completion/wait-end | completed4、4个不同comm UIDs，缺失completion/wait-end均0；source DP world4的1个bucket、world1的3个bucket；PASS |
| bucket归属 | trigger/wait指向实际保留parent | 四个均绑定`cmd-e1db1ee30f4f`，trigger=`dp_allreduce`、parent `op_semantics=wait_flush_only`；无无效链接；trace/report bucket UID multiset相等；PASS |
| 实际simulator | logical ranks[0,1]完整消费且no pending | 本次读取完整原始simulation，补足摘要删去的ranks/timelines；standalone与embedded simulation相同；execution_completed=true、completed_ranks=[0,1]、no_pending_work=true、overlap on；PASS |
| prepared与consumed身份 | 保留全部coarse parents、3 optimizer CMD及4 overlays | 每replica104条=100 coarse+4 overlays；schedule100条；逐字段投影差异0，schedule parent UID顺序相同；两个rank各100 compute/4 communication，compute/bucket UID multiset均匹配；PASS |
| finalize顺序与区间 | bucket完成后wait返回，再进入update | 两rank最后bucket finish / wait finish / update join均为13454.64ms；全部operation时间区间有限、非负、无倒序，异常0；PASS，仅作内部结构证据 |
| input/source pins | 原始trace、3 prepared inputs和完整已列source pins不变 | 原始trace1/1、prepared3/3、receipt48/48、simulator29/29、capture report8/8均匹配；完整business source map等于receipt；PASS |
| 保存的终态receipt | 完整成功与source release | worker/owner exit0、terminal Succeeded、replica exits[0]、restarts[0]、source_hashes_unchanged=true、freeze_released=true；PASS |

三条optimizer CMD UID为 `cmd-da9f48874722`、`cmd-d8d159be648f`、`cmd-dc315ca0d028`，仍是buffer reset、zero_grad和一次实际optimizer step，不能计为三次update。

原始report、business和readback均记录 `grad_norm=NaN`、`grad_norm_finite=false`。比较含NaN的JSON时使用保留特殊值的规范化序列化比较，不以`NaN == NaN`判断相等。既有pinned validator及已读测试源码将inf/nan保留为fake观察值，完整F/B、success返回、pipeline与bucket功能条件仍须满足；本例逐项满足。**NaN在该既有fake功能语义下允许，不形成P1/P2；本报告不据此证明梯度、权重或训练数值正确，也不定位NaN的具体生成位置。**

本轮原件复核中，rank0 business的2,063,110 bytes及SHA、其余六份artifact SHA、原始trace与prepared inputs、standalone/embedded结果、完整消费和顺序证据均与首次验收相同，未见变化。

两份Qwen source buckets的world sizes均为[1,4]。stage0的4个bucket中world4一个、world1三个；last-stage的2个bucket中world4一个、world1一个；既有投影把全部bucket映射为逻辑DP2。这是声明过的two-replica scheduler消费检查，不保留原Qwen expert/dense collective成本或拓扑。simulation的`case=dense_overlap`是这一投影所选的现有scheduler配置，并非声称完整Qwen EP4路径已在两rank中复现。omitted domains与formal_timing_fidelity=false仍适用。

## 追加 representative：Qwen3-A30B source rank224

Owner为 `exp-1207-142820-516308`，marker为 `20261207m3_qwen3_a30b_rank224`，pipeline stage为7（last stage）。本轮直接读取该精确目录内的原始business、独立rank report/trace及完整simulation，独立核验其capture和消费结果。原始business为2,252,433 bytes、SHA `9bc33ec06ae885db3021ece76db4365341e11e10ebc80d8de7cdbc230b384ff9`，与用户给定值及本地readback一致。

| 检查 | 期望 | 实际与判定 |
| --- | --- | --- |
| 配置与参数 | 已批准Qwen profile、source rank224、32 microbatches | world256、TP8/PP8/DP4/EP4、CP1，48 layers / hidden2048 / experts128 / seq256 / global batch128；无recompute；report arguments精确等于profile argv去掉entry、追加`--eval-iters 0`；PASS |
| 实际capture | 单step的F32/B32/update1，并执行last-stage loss | standalone report与embedded report相同；仅1 sample，warmup0、timing_mode=on；F32/B32/loss32、optimizer_count1、update_successful=true；PASS |
| coarse与pipeline | get_batch32/F32/B32/loss32/DP finalize1/optimizer CMD3；recv_forward32/send_backward32 | 原始trace、sample command counts与business一致；132 coarse records；PASS |
| microbatch身份 | get_batch/F/B/loss各32个不同ID且集合一致 | 四组均为0..31，count/unique均32，集合相等；PASS |
| 实际buckets | 两个bucket全部完成且保留completion/wait-end | completed2，两个不同comm UIDs；source world4一个、world1一个；缺失completion/wait-end均0；PASS |
| bucket归属 | trigger/wait绑定实际保留parent | 两个均绑定`cmd-20a4f941c914`，trigger=`dp_allreduce`、parent `op_semantics=wait_flush_only`；无无效链接；trace/report bucket UID multiset相同；PASS |
| 实际simulator | 两logical ranks完整消费、32 microbatches、overlap on、no pending | 读取完整原始simulation补足摘要删去的ranks/timelines；standalone与embedded相同；execution_completed=true、completed_ranks=[0,1]、no_pending_work=true；PASS |
| prepared与consumed身份 | 保留132 coarse parents及2 overlays | 每replica134条=132 coarse+2 overlays；schedule132条；逐字段投影差异0，schedule parent UID顺序相同；两个rank各132 compute/2 communication，compute/bucket UID multiset完整匹配；PASS |
| finalize顺序与区间 | 所有bucket完成后wait返回，再进入update | 两rank的最后bucket finish / wait finish / update join均为11332.61ms；全部operation interval有限、非负、无倒序，异常0；PASS，仅作内部结构证据 |
| input/source pins | 原始与prepared inputs、capture与simulator code不变 | 原始trace1/1、prepared3/3、receipt48/48、simulator29/29、capture report8/8均匹配；完整business source map等于receipt；PASS |
| 保存的终态receipt | worker/owner/container成功且source release | worker/owner exit0、terminal Succeeded、replica exits[0]、restarts[0]、source_hashes_unchanged=true、freeze_released=true；PASS |

三条optimizer CMD UID为 `cmd-3866058e4790`、`cmd-f032d2b5069f`、`cmd-12423209f0e2`，分别对应buffer reset、zero_grad和一次实际optimizer step；update1与CMD3一致。原始report、business及readback保留 `grad_norm=NaN`、`grad_norm_finite=false`、`update_successful=true`，含NaN的结构通过规范化序列化比较一致。**按已核实的既有fake功能语义允许该NaN；本例不形成P1/P2，也不证明梯度、权重更新或训练数值正确性。** simulator内部step为11396.99ms，仅记录输出，不作timing accuracy判定。

## 精确 source/input pins 与原始 artifact 绑定

四份 receipt 的 source maps 完全相同。每份都实际读取并逐文件重算 **48/48 receipt pins**；每个 simulation 的 **29/29 simulator pins** 都是 receipt 的同值子集；四份原始 capture report 各自的 **8/8 capture pins** 也是 receipt 的同值子集。当前文件无缺失、无 SHA mismatch；原始 business 完整 source map 与各自 receipt 相等。逐项验证的是 receipt 已列明的文件，不扩称未记录的第三方依赖全量证明。

GPT两个receipt的 `source_commit` 分别为 `317b56a22e2b34aa210cb85278a47e442ecadd01` 与 `c12e0016902a0b5ed70b7c783b0dea090be663e1`；Qwen stage0为 `c12e0016902a0b5ed70b7c783b0dea090be663e1`，Qwen last-stage为 `e4ef77f5acabc7ea1811ebb4d2ea196cde68a39b`，保留各自原始值。审阅 HEAD 后续变化没有被当成 capture-time identity；本次对应的48份内容 pins与29份 simulator pins均一致，未见相关 capture/simulator 字节差异。历史 capture 缺 metadata/semantics 的兼容性问题不被抹除或重新赋予当前 hash。

| 关键 source/input | SHA-256 |
| --- | --- |
| `megatron/profiler/cmd.py` | `9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb` |
| `megatron/profiler/core020_capture.py` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` |
| `megatron/profiler/core020_process_groups.py` | `7ac1ed7a99083003d106a0668e80920d9450b360d209382645f6ff1499d17a3b` |
| `megatron/profiler/cp_primitives.py` | `68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b` |
| `megatron-sim-engine/src/core/megatron_trace.py` | `4ac75c439d36ca944921fb3d0191db206737d47aa4a1c3388173cc2ccc80f48b` |
| `megatron-sim-engine/src/core/simu_engine.py` | `3aa4cb3e7014b1ab83caa625d54c48fdbab4ef2ba4febe218b0f25afe84a7ea7` |
| `tests/integration/megatron_fidelity/capture_target_native.py` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py` | `351022423b696801625e60dd172efa6a7166514ee6b6009d8f53433d37cd8c0a` |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | `1fec58af246d9c5903db46ba5d3b7a1677b44372cd3e932c7378351c899272cd` |
| `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py` | `556a0978eb5510b724675915809f0fc3b212bbb2b76619ab8d08af0e5ed2f660` |
| `full_model_target_configuration_20261121recompute.json` | `907d4e20d3f541ac8319261b9fe4c2028a4200d39748f017a90990dc01f7f4d4` |
| `target_full_profile_cpu_qualification_20261121recompute.json` | `dcdcbb18ac60ac7c2680b14980c9aa732b9393e546684d31f200d273faf9e332` |
| `target_source.json` | `46270ffa7a28baee3166f699b797796fd9d798dbc849a1a731e2f152b49cad1c` |

完整48-entry清单由下面精确 receipt 文件及其 SHA 绑定，29-entry simulator 清单由各自原始 business/standalone simulation 绑定。

| 本地输入 | Bytes | SHA-256 |
| --- | ---: | --- |
| `/data/ycfeng/tmp/ticket11-fresh-20261207/gpt175b-rank0-business-readback.json` | 329930 | `19d4d42a316ff846fc6eca3b3f3fe2684685e9b7547cac68b6ddcea404a5c258` |
| `target_full_profile_fake_submission_20261207m3_gpt175b_rank0.json` | 17476 | `de04fa0f7fba315def84dcf59724f5b14c0b8ebd2cf270c1aabd87e4c328077c` |
| `/data/ycfeng/tmp/ticket11-fresh-20261207/gpt175b-rank896-business-readback.json` | 11787 | `4fdc663b2c8c73e4743aa80ce34dc2c959b7702ac86955e927c7ee42c6eaf6e0` |
| `target_full_profile_fake_submission_20261207m3_gpt175b_rank896.json` | 17502 | `5e347d3a7068aea1054ea2177e0f8b68f991cea03e892668b815c5096ca28ec5` |
| `/data/ycfeng/tmp/ticket11-fresh-20261207/qwen3_a30b-rank0-business-readback.json` | 11777 | `9b49a9ec60464a6bd2ba9f86eb196bb81b045aa5d68cd8bbef0d9df2aecb5f7b` |
| `target_full_profile_fake_submission_20261207m3_qwen3_a30b_rank0.json` | 17517 | `e82a8b23c2523c955d8848d54985a8196de483210406c6ba0172b873ef2c028c` |
| `/data/ycfeng/tmp/ticket11-fresh-20261207/qwen3_a30b-rank224-business-readback.json` | 11823 | `0270b40d47ebdb05a8968486158e2f347c6ea7391a40c469de5b872fb01b031e` |
| `target_full_profile_fake_submission_20261207m3_qwen3_a30b_rank224.json` | 17540 | `6e4d6e80e4b4f4f9384a51eabe39e27413a496edf553fa6f5267d746272f90f3` |

SSH 实际读取的四个精确 base 目录为：

- `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261207/20261207m3_gpt175b_rank0/`
- `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261207/20261207m3_gpt175b_rank896/`
- `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261207/20261207m3_qwen3_a30b_rank0/`
- `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261207/20261207m3_qwen3_a30b_rank224/`

它们分别对应 receipt 中把前缀 `/mnt/ws-jfs/ycfeng` 换成 `/mnt/codesign-exp/ycfeng` 的 worker 输出目录。下面路径相对于各自 base；所有 bytes/SHA 都来自实际远端 read，business 与本地 readback 的原始 path/bytes/hash 完全相同。rank896及两份Qwen摘要虽删除巨大 ranks/timelines，本次读取原始文件补足了该检查，未用删减摘要代替完整完成证据。

| Model / source rank | Artifact relative path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| GPT175B / 0 | `business.json` | 2634152 | `09157e15af2d1d3c2a5fc222ffeb6e6ec115e9bb7387618af4c75136c5ae987f` |
| GPT175B / 0 | `rank0.json` | 2300028 | `3408689cbe87e09835b51ad385f7b91b737c4ef368e07257ab13c61962432447` |
| GPT175B / 0 | `rank0.txt` | 1166324 | `4a192df22947e48d1712735989ef0c500b7e1656b5db6175bc7c4aefea0f6c86` |
| GPT175B / 0 | `offline_sim/simulation.json` | 291282 | `13d4b5043fd41e2e4191d44d3a269313861675027e803ed530dd97044565e278` |
| GPT175B / 0 | `offline_sim/traces/rank0.txt` | 72831 | `1db6baee5366b821730566d3d1397f4dd72ff417a810891dd3dbd6679a1f34b8` |
| GPT175B / 0 | `offline_sim/traces/rank1.txt` | 72831 | `acd9067047eee2a31f887af42199b4ecd25cc5d2014f6a9e27f930aaa48c185e` |
| GPT175B / 0 | `offline_sim/schedule/stage0_scheduling_plan.txt` | 31127 | `1f1772549c5b6531dbbe763d73b72b44866295e96e879823ed1be2e4969bdf09` |
| GPT175B / 896 | `business.json` | 2684095 | `9bf8d4796a7054c206177733b64e17dcc047ed88181b02199ef89db062ac24af` |
| GPT175B / 896 | `rank896.json` | 2466973 | `7479387100e1de4d972945a0dfe4a1d0de6ef55e053248dbb537af76733a8025` |
| GPT175B / 896 | `rank896.txt` | 1247472 | `843df9f2d6ff62363225a60e8a88425e734ca490915ab29f135a3a5c348778cf` |
| GPT175B / 896 | `offline_sim/simulation.json` | 182820 | `c4d2acacce76a440b46ab51ffeec1a477202803392239680f29d87025b61d432` |
| GPT175B / 896 | `offline_sim/traces/rank0.txt` | 52235 | `ea3d483d54b712dd88487a0d87d1689e373a88390078adb688094f14b2d29425` |
| GPT175B / 896 | `offline_sim/traces/rank1.txt` | 52235 | `b8910e1710edf28e2bc079980affb29fceb1a80a9e028cc0daf27feb56e7d0f3` |
| GPT175B / 896 | `offline_sim/schedule/stage0_scheduling_plan.txt` | 41087 | `30dcf4b14f5e811ee59dc971fc7c03c60f8d806f46671691fa16ef89f2c3e35f` |
| Qwen3-A30B / 0 | `business.json` | 2063110 | `2ed8740a0efc4928e4d840dcb74526bdc867c9c77fdfff68ab3b6a5b77b8ff64` |
| Qwen3-A30B / 0 | `rank0.json` | 1924301 | `c0eff9557fe9484a626bf1567eb38596fed51a94f98761ed0024c020f3f077a7` |
| Qwen3-A30B / 0 | `rank0.txt` | 965878 | `b63cd10cead7f3c3b2b1be7e218d0c2dd01fbbc2bb6ad75f01760c057df4c957` |
| Qwen3-A30B / 0 | `offline_sim/simulation.json` | 112063 | `54e3824ebc874f37b854f5364906e93e1213a0a312f205278034ca0b3a9f260a` |
| Qwen3-A30B / 0 | `offline_sim/traces/rank0.txt` | 29973 | `aaef5d3ea213a0bf5ab999429b0f880f274eac7bd081da64cf1674a600212740` |
| Qwen3-A30B / 0 | `offline_sim/traces/rank1.txt` | 29973 | `2485953ec4ce146d7a60793db44a5033ac42b0201155eaabfb5d74f24eb2480d` |
| Qwen3-A30B / 0 | `offline_sim/schedule/stage0_scheduling_plan.txt` | 21031 | `a141d5260e87a23831fe37072fc57aa93eebf2fd18b992c9cb8212a9fe8f4f78` |
| Qwen3-A30B / 224 | `business.json` | 2252433 | `9bc33ec06ae885db3021ece76db4365341e11e10ebc80d8de7cdbc230b384ff9` |
| Qwen3-A30B / 224 | `rank224.json` | 2092400 | `fb786f897f6cb8a5e4fa26d33bab37721346ca99872dce9e53860636152b7b6d` |
| Qwen3-A30B / 224 | `rank224.txt` | 1050844 | `4ce971d7c9d96832f56e4430ef20db7522709b4ddfb130daf36e209e5140e0bf` |
| Qwen3-A30B / 224 | `offline_sim/simulation.json` | 131318 | `c27478bf798a087038a02a1440d60149d6198ebc20fbac3f183b250c79a797da` |
| Qwen3-A30B / 224 | `offline_sim/traces/rank0.txt` | 36363 | `d7c98f6cb4cb81f54a9ce8141c3090277ae5ac0fb2a627a2e79c3aa8c00fce54` |
| Qwen3-A30B / 224 | `offline_sim/traces/rank1.txt` | 36363 | `c2310e2c21a998784d6ed515359a00ecc2b3e640fb007eabfacad1ffde998a63` |
| Qwen3-A30B / 224 | `offline_sim/schedule/stage0_scheduling_plan.txt` | 27663 | `a76abac10eb74598066b8a79a984aa8e4af8fc1a6d4cf683c2964ca5fc5eb7b0` |

四份原始 trace 的 SHA 与各自 `source_trace_sha256` 相符；每个 case 的2条 replica trace及1份schedule均与 `prepared_input_sha256` 的原始3/3 pins相符。每份 standalone `simulation.json` 与 business embedded结果相等；每份 standalone rank report与 embedded training report相等。

## Scope、omitted domains 与剩余限制

GPT两个业务来自原始GPT175B world1024，两份Qwen来自world256（TP8/PP8/DP4/EP4）；均为单个stage的单GPU fake执行。四份offline均使用 `replica_world_size=2`、world/local2、PP1/TP1/EP1/CP1/DP2、`no-pipelining`、analytical backend。四份结果中的 `[0,1]` 都是投影后的逻辑 replicas；不能解释成 source ranks0/1，更不能解释为完成GPT1024或Qwen256个原始rank。

投影保留 coarse parent durations、3个 optimizer CMD及bucket overlays，把 parent `sub_operations` 清空，把stage映射为0，按F顺序映射microbatch IDs，把bucket group/world改成 `[0,1]` /2。原始trigger/wait UID及实际consumption对应关系保留。四次capture的全部buckets均由finalize `dp_allreduce`触发，overlap_mode=on 证明对应overlay路径被消费，不证明真实backward/communication时间重叠或分布式加速。

四份结果显式列出相同的 `omitted_source_domains`：

- `pipeline_communication`
- `full_size_data_parallel_collectives`
- `tensor_parallel_collectives`
- `expert_parallel_collectives`
- `model_parallel_collectives`

原始pipeline counts（GPT每类48、Qwen每类32）已实际核对，仍不意味着这些pipeline通信进入offline模拟。原始full-size DP/TP/PP/EP/MP通信拓扑没有在two-replica投影中完成。四份 `timing_claim` 均为 `none; this is an offline functional simulator-consumption smoke`。

本次各capture只有0 warmup/1 measured step；这满足该B.4功能smoke的既有执行语义，不是Phase M正式数值矩阵的5 warmup+10 measured×3。simulator保存的GPT12209.0ms、13533.94ms及Qwen stage0/last-stage的13521.98ms、11396.99ms只能视为此次投影的内部输出，不能拿capture wall time充作matched distributed native reference。没有独立matched native reference，**timing绝对误差与相对误差均不可得（N/A）**，不报告0误差或5%/10% PASS。若未来真实比较的actual=0，其相对误差必须标为undefined；rank896的grad_norm=0.0不是timing比较的actual值。

平台终态、container exit和release来自本地保存的receipt，本次不重新查询平台；SSH身份只证明读取者为i-fengyicheng，不额外证明job creator。no-pending由实际simulation结果、完整消费UID/计数、顺序及pinned scheduler中的queue/global-waiting/pending-bucket检查共同支持，本次没有重新执行scheduler或读取已结束worker的内存。参数/state的数值差分没有被本次验证。

## 范围自检与交付

按check-progress对本次审阅自检：本窗口从已采纳3/4至本轮两份Qwen原件核验及报告完成；现行requirements/plan/Ticket11已重读，四个representative的实际artifact/pins检查与唯一报告更新均为PASS。主线和当前前沿是Ticket11 fresh 4/4功能证据交付lead；D1/D2/D3/D4/D5/D6/D7均CLEAR，S1–S6在本次B.4标准与证据范围未见需改变验收条件的矛盾，采用分支A，spec/tickets不改。接下去由lead依据本报告关闭Ticket11功能项，Ticket12仍依赖09/10/11整体Phase M证据；没有把功能验收提升为MG或数值完成。此自检只覆盖本次审阅，不检查整个长期任务的完成情况。

**P1/P2 actionable findings：无。** 两份Qwen原件独立审核均PASS，连同已采纳GPT两份，确认Ticket11要求的两profile × stage0/last-stage共4/4 fresh captures及实际offline simulator消费已满足。按现行Ticket11条款，功能gate可关闭；ticket/progress状态和正式closure交lead。MG、Phase M数值与Phase C门槛保持不变。

本地收尾复核时间：`2026-12-07T06:40:45.365688+00:00`；worktree HEAD：`a8331e4c42bbaad7f76e1774263cce3f703d25d4`；重新读取的`requirements.md` SHA256为`b03315b237ef976e356618b089426c6f7b5b4fae83cc41adbdb65f0fc8ddd016`。收尾以本地`python3 -B -`只读选字段脚本检查：四份receipt/readback文件bytes/SHA绑定8/8通过，每份当前receipt pins48/48与simulator pins29/29通过，四份source maps相同；全部capture计数、终态receipt、scope/omitted domains及4/4报告内容一致，结果PASS。Qwen224的7份原始artifact绑定均已写入本报告；未重复远端原件审核或测试suite。

唯一写入路径：`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/review_2026-12-07_ticket11_fresh_gpu.md`。未创建独立test report、临时脚本或其他task文件；未编辑shared code/ticket/progress，未commit/push，未进行cloud写入或平台提交/控制。
