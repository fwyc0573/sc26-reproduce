# Qwen overlap native / CPU qualification 独立只读审查

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | 直接审查已完成的原始 native/CPU JSON、实际 module 契约、cloud SHA、terminal release；记录 release 后唯一 source drift 与 qualification 的验收边界。 |

## Inspected artifacts

审查者：本会话 Codex。审查完成时间：`2026-12-07T16:07:18.054133+08:00`，时区 HKT / UTC+08:00。Worktree：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`。审查起始及 JSON 检查时 Git HEAD：`60ac8b3bacbaa584a0c40be38689aa7200b9328e`；以 working-tree 实际文件为准，不把 HEAD 等同于无未提交修改。任务根目录：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`。下文 JSON 文件名均相对于任务根目录，Python module 文件名均相对于 `tests/integration/megatron_fidelity/`。

已读取用户提供的 AGENTS 指令、`requirements.md` 的 2026-12-07 D1–D5 / Phase M 决策、`plan.md:152` 起的 authoritative execution plan / verification，以及 `tickets/10-legacy-overlap-simulation.md`。沿相关父目录和指定 worktree 检索，未找到额外的本地 `AGENTS.md` / `CLAUDE.md`。仅审查指定的已完成中间结果，不接管主任务或其他票据。 最终完整性检查时并发工作已使 HEAD 变为 `abb3854dcced005963416e32f5cfda8a99841bb8`；本审查未执行 commit，且基线登记的9份原始 JSON 均未改变。

直接检查的原始产物：

- Native plan / prepared plan、submission、business、verified；owner `exp-1207-152429-354250`。
- CPU qualification plan、submission、`target_qwen_expert_replicas_overlap_operands_20261121b3inputsb.json`；owner `exp-1207-153626-203347`。
- 两个计划真正绑定的 `target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json`，而非较早的 `operand_cpu_20261121b3inputsb.json`。原 current1 SHA 为 `ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4`。
- `overlap_cases/expert_replicas_overlap.json`、原 fixed-ring schedule、1858 项 CPU source manifest 和 1848 项 native source manifest。
- 实际调用链：`submit_target_overlap_operands.py`、`run_target_overlap_operands.py`、`capture_target_qwen_parallel_inputs.py`、`target_work_audit.py`、`dense_reduction_replay.py`、`run_target_qwen_native_work.py`、`submit_target_dense_overlap_qualification.py`、`run_target_dense_overlap_qualification.py`、`qualify_target_qwen_operands.py`、`qualify_target_dense_operands.py`、`parallel_collective_replay.py`、`target_timing_cases.py`、`release_target_dense_timing_matrix.py`、`audit_old_dense_work.py`、`compare_dense_work_audits.py`；并检查 `qwen_parallel_replay.py` 的后续消费契约。
- 通过一次只读 SSH 精确读取 cloud native `business.json`、CPU `qualification.json` 和 `worker.json`，未扫描其他 cloud 目录或查询平台故障。

AGY 补充审查未完成：唯一调用返回 `error: Error: empty prompt. Usage: agy --print "your prompt here"`，原因是本会话调用时 prompt 参数传递错误。没有切换模型或重试，没有可用的 AGY 审查意见；以下结论来自本会话直接审查。

## Findings

**结论：接受本次已完成的 native acquisition 和 CPU operand qualification。未发现阻断这两个中间结果接受的 P0/P1/P2 问题。此结论不关闭 ticket 10，不构成 strict replay、simulator overlap scheduling、compute 或 step timing PASS。**

**F1 — 当前 checkout 只有 1857/1858 项 CPU pins 匹配；唯一差异发生在 owner release 之后。** 性质：source 使用范围说明，高置信度，不是本次 in-run failure。

- 原 CPU plan/submission 的 source maps 完全相同，均有 1858 项；submission `source_release_evidence.source_count=1858`，`freeze_released=true`、`source_hashes_unchanged=true`。Cloud worker 也记录执行结束时 `source_hashes_unchanged=true`。
- CPU 原 container `finishedAt=2026-12-07T07:57:35Z`，即 **15:57:35 HKT**；replica `finishTimestamp=15:57:36 HKT`。用户 integration note 确认原 launcher 73767 在 **15:57:40 HKT** exit 0；submission 自身独立记录 `owner_exit_code=0`。
- 唯一当前差异是 `target_timing_resource_approvals.py:9` 新增 expert strict approval。文件 mtime/ctime 均为 **16:00:06.503814 HKT**；`git diff` 仅显示 registry 增加一条，原 HEAD blob SHA 仍等于 CPU 原 pin。
- 原 pin：`8a01462c772ffbf9a880ba3b0cedd029a553e74943ad74445956e841b77bd77b`。当前 SHA：`a8a5c6bc663ab89adde8f133fc3645fdac92931b1b762e0a0f8ff1d836d9ef33`。其余 1857 项匹配，无缺失；native 的 1848/1848 项当前仍匹配。
- 证据位置：CPU plan `:242`、CPU submission `:3377` / `:3460`；`run_target_dense_overlap_qualification.py:67` 的结束时 source 检查；`release_target_dense_timing_matrix.py:15` 的 terminal/source/matrix release 契约。
- 影响与处置：历史 release 证据成立，不能声称“当前仍 1858/1858 匹配”。后续 owner 应绑定自己的现行来源；原 plan / submission / qualification JSON 保持原字节，不回填或改写。按当前 checkout 重新调用原计划的全量 `verify_hashes`，应如实报告这一项不符。

**F2 — 两处沿用的元数据文案与实际完成状态或 topology 不一致。** 严重度 P3，高置信度，不影响已保存的逐项 exact 结果。

- CPU qualification `:590259` 的 `ring_schedule.all_step_qualification` 仍为 `pending; candidate must reproduce every original reduction across all 15 steps`。原因是 `qualify_target_qwen_operands.py:325` 原样复制旧 ring hypothesis。实际本轮 1866 条 reduction 结果全部为 `completed_outputs_exact=true`，包括 30 条使用 fixed ring 的 dense buckets；`scalar_schedule` 也已通过全部 15 steps。因此这里的 pending 是复制的 hypothesis 文案，不是本轮 reduction 仍未完成。
- CPU qualification `:65933` 的 parallel scope 写着 `TP2/EP2`，来自 `parallel_collective_replay.py:182` 的通用字符串。本 case 的真实 configuration / native command 是 **TP1 / PP2 / CP1 / EP2**；实际检查对象是 EP2 的 5760 次 all_gather 和 34560 次 all_to_all，不是 TP2 验证。
- 影响与建议：读取结论应依据具体 case、command、逐项 checks 和完成 flags。若将来改进报告生成器，可区分 hypothesis 原文与本轮验证状态，并由 case 输出 topology；本次只读审查不修改旧 JSON 或生产代码。

**已排除的误判：** bucket canonical layout 的列表顺序不是每步实际 launch 顺序；需要用 `peer_ordinals` 还原。`qwen_parallel_replay.py` 是后续 fake replay consumer，不由本 CPU qualifier 执行；其额外 hash 出现在 nested parallel readiness 中，不在这次 1858 项执行清单中，不能将它误报为已执行 qualifier module 漏 pin。该 consumer 的记录 hash 与当前文件一致，详见 Evidence。

## Evidence

### 1. 全部 8 ranks × 15 steps

直接遍历原 JSON 的所有记录，检查唯一键、完整 ordinal 集合、exact flags、各 rank/step 覆盖及与 native summary 的一致性，没有只抽查首尾记录。

| Rank | Steps | Pipeline operands | MoE snapshots / records | Parallel results | Native reduction rank calls | Buckets per step / rank calls |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 15 | 120 | 15 / 720 | 5040 | 152 | 5 / 75 |
| 1 | 15 | 120 | 15 / 720 | 5040 | 152 | 5 / 75 |
| 2 | 15 | 120 | 15 / 720 | 5040 | 152 | 5 / 75 |
| 3 | 15 | 120 | 15 / 720 | 5040 | 152 | 5 / 75 |
| 4 | 15 | 120 | 15 / 720 | 5040 | 482 | 2 / 30 |
| 5 | 15 | 120 | 15 / 720 | 5040 | 482 | 2 / 30 |
| 6 | 15 | 120 | 15 / 720 | 5040 | 482 | 2 / 30 |
| 7 | 15 | 120 | 15 / 720 | 5040 | 482 | 2 / 30 |
| Total | 120 rank-steps | 960 | 120 / 5760 | 40320 | 2536 | 28 across ranks / 420 |

- **Initial：PASS。** 8 个不同 rank 各一份，原 native path/bytes 与 CPU report 相同，`model_optimizer_rng_scheduler_exact=true`。`qualify_target_qwen_operands.py:24` 检查 model、optimizer、RNG 和 scheduler，并检查 checkpoint 在 qualification 期间 size/mtime 不变。
- **Pipeline：PASS。** 全部 `(rank, step, microbatch)` 960 个唯一组合，8 microbatches/step；rank0–3 收到 rank+4 的 gradient，rank4–7 收到 rank−4 的 activation。所有 `receive_and_peer_send_exact=true`。实际契约见 `qualify_target_qwen_operands.py:54`，同时匹配 receive audit 和 peer send audit。
- **MoE：PASS，限既有契约。** 120 个不同 rank-step snapshots，每份 48 records，所有 forward identity flags 为 true；代码逐一核对 6 个 forward tensor identity、token counts、layer/microbatch order。Backward 检查的是 shape/dtype 布局，不是 backward gradient 数值相等。见 `qualify_target_qwen_operands.py:90`。
- **Parallel：PASS。** 每个 rank-step 恰有 ordinal0–335 共 336 条，完整 40320 条、无重复。5760 all_gather + 34560 all_to_all，所有 `input_only_output_exact=true`。每组为本 rank 所属的相邻 EP2 pair；`parallel_collective_replay.py:177` 用 peer 原始 sends 独立 assemble，再对比本地 saved native output identity。
- Native 生产检查额外要求每 step 的 forward/backward/finalization/optimizer counts 为 8/8/1/1，optimizer finite/successful，所有必要 state boundary 存在；原 native summary 的 rank/step 和其 command 内副本一致。对应 `run_target_overlap_operands.py:42` 及 `run_target_qwen_native_work.py:52`。

### 2. Reductions、bucket 布局与归约来源

**全部 reduction 记录 PASS。** CPU 的 1866 条是每个 collective group 只在最小成员 rank 保留一次结果，native 的 2536 是各参与 rank 的原始调用总数。两者精确闭合：

| Group size | CPU group results | Expanded native rank calls |
| --- | --- | --- |
| 1 | 1440 | 1440 |
| 2 | 334 | 668 |
| 4 | 77 | 308 |
| 8 | 15 | 120 |
| Total | 1866 | 2536 |

全部 `original_inputs_exact=true`、`completed_outputs_exact=true`。把每条结果展开到 `members`，并用 `peer_ordinals` 展开本地 ordinal，逐个 rank-step 与 native reduction count 相等，ordinal 恰为 `0..count-1`，无遗漏或重复。不是用总数相等代替逐 rank-step 检查。

实际来源契约：`dense_reduction_replay.py:35` 在调用原 all_reduce 前保存本 rank 的原始输入；native bucket 标识来自 `target_work_audit.py:81` 的 `id(bucket.grad_data)`，不是由 size 猜测。`qualify_target_qwen_operands.py:124` 读取各 rank 原始 manifest，按相同 members 的调用次序匹配 peer（`dense_reduction_replay.py:218`），核对输入 payload 的 rank/step/ordinal/members/op、bytes 和 input identity，再仅由这些 inputs 重建输出并比较 native 输出 identity。不是把 saved reduced output 作为归约输入。

CPU `bucket_layouts` 与 native business 的每个 rank layout 完全相同。28 个 rank-local buckets 每步完整出现，CPU 的 180 个 bucket group results 展开为 420 个 rank calls；每条 bucket 的参数名序列、dtype、offset、numel、member group 与 native 一致。`parameters` 长度等于 `param_count`，各 buffer offset 连续，bucket_id 连续；所有桶的 `bucket_numel_unpadded == bucket_numel`。

| Pipeline stage / ranks | Buffer | Bucket IDs | Numel per bucket | Offset per bucket |
| --- | --- | --- | --- | --- |
| Stage0 / 0–3 | dense | 0 | 81999360 | 0 |
| Stage0 / 0–3 | expert | 0,1,2,3 | 40894464,40370176,40370176,29360128 | 0,40894464,81264640,121634816 |
| Stage1 / 4–7 | dense | 0 | 82000384 | 0 |
| Stage1 / 4–7 | expert | 0 | 150994944 | 0 |

Dense groups 分别为 `[0,1,2,3]`、`[4,5,6,7]`；expert groups 为 `[0,2]`、`[1,3]`、`[4,6]`、`[5,7]`。配置中的 40000000 是 bucket size 选择参数，不是每个 native bucket 的硬上限；本次接受的是实际 `grad_data` 布局，包括 stage1 的单个 150994944-element expert bucket。

**实际 bucket launch 次序已保留：** 对各 rank 的结果按本 rank `peer_ordinals` 排序，ranks0–3 的 step0 为 dense0 → expert0 → expert1 → expert2 → expert3，steps1–14 为 expert0 → expert1 → expert2 → expert3 → dense0；ranks4–7 全部15steps为 dense0 → expert0。Canonical layout 以 buffer/bucket 排序，两者含义不同。这些是 native 调用顺序证据，尚未验证 simulator 的 triggers、completion 或 consumer dependencies。

30 条四成员 dense buffer reductions 全部使用同一原 fixed ring schedule / cycle，无逐 call 选择；原 schedule SHA 为 `b4cdfdd2aad81d5cf937ce3306c2f1457fa9980e713692f40b434c75f96f5692`，plan 也 pin 住该文件。Scalar schedule 的三个 group 均覆盖 steps0–14，有固定 tree 的全步匹配。本证据验证这些原输入上的 arithmetic 重建，不推断 NCCL 实际 algorithm/protocol。

### 3. Case / runtime / native binding 与 source closure

Case 始终为 `expert_replicas_overlap`；marker 为 `20261121b3inputsb`，无 pilot/memory/recording-marker 混入。Configuration SHA、current1 argument SHA、native command、CPU plan / submission / worker command 互相绑定。Topology 为 world8、TP1、PP2、CP1、EP2、global batch32、8 microbatches、15steps；`overlap_grad_reduce=true`、`ddp_bucket_size=40000000`、native deterministic backward 为 true。

Native worker 在 `gpu-h800-0346.host.platform.shaipower.com`，business 记录 8 个不同 H800 UUID；CPU worker 在 `cpu-0122.host.platform.basemind.com`，plan 0GPU / 16CPU / 64GB，recipe `CUDA_VISIBLE_DEVICES=''`。两份 business/qualification 和 cloud worker 的 Python 字符串完全一致：Python3.12.13；native / qualification 的 Torch 为 `2.11.0+cu130`。镜像为 `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`，saved terminal container imageID 一致；release 证据确认本机 NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`。

固定 target commit 在 configuration、argument receipt、native plan/submission/business 均为 `685fb8bd970185e9ac3283fe32a5d6667bf4b268`；本地 target `package_info.py` 为0.20.0，相关 target/runtime 文件实际 SHA 在 manifest 内核对。该 target 是无 `.git` 的提取目录；对其执行 read-only `git rev-parse HEAD` 返回“not a git repository”，因此不能把该目录当作可独立解析的 Git checkout，commit 标签以原 binding 和冻结文件 hashes 为依据。

CPU plan/submission 的 1858 项 maps 完全相同，原生 source map 的 1848 项经 `Path.resolve()` 统一 symlink 后全部保留，另外增加10项，包括 native business/submission/verifier、qualifier/wrapper、ring schedule 和 approval registry。`libcuda.so.1` 在 native map 中为 symlink 路径，在 CPU map 中为 resolved library 路径，实际内容 SHA 一样，不能误算成缺 pin。当前情况为 native1848/1848、CPU1857/1858，唯一后续 registry drift 见 F1。

五个直接在 qualification report 中记录的 module hashes，均等于原1858map且等于当前实际文件。Nested parallel 另记录 `parallel_collective_replay.py` 和 `qwen_parallel_replay.py`；后者是未来消费端，未在本轮 CPU qualifier 中 import/execute，其 SHA `31ebe0ae3cb2d9989a08820c6b18bac824786db9c36fcf532bdfdd07623709ee` 与当前文件相等，未来 consumer 会自行核验该记录（`qwen_parallel_replay.py:17`）。不把这项额外 consumer pin 伪称为原1858项中的一项。

| 实际检查的关键 module | 原记录/当前 SHA-256 |
| --- | --- |
| `qualify_target_qwen_operands.py` | `b319d1495a858c0ed467593e0f7b0c7b01c85c2a13ce8c551d80db0eeff93dfb` |
| `qualify_target_dense_operands.py` | `59a31151494844988a4ddde6390b705c39a2281eb95dce6ed8b51ddb724c444e` |
| `dense_reduction_replay.py` | `3fbf3aacbd8950ffbb96d95cdce0ce7000b9e7e583b4f52ec8769adb53992a13` |
| `parallel_collective_replay.py` | `945871b0b33f8698dee11e422223c77f148c8fd210a1964b27db043dfee46d39` |
| `target_timing_cases.py` | `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9` |
| `run_target_dense_overlap_qualification.py` | `a713c5408822cc90340dd4aac80f5751132f3e02de2e4b410fb8fe0c22e77b57` |
| `target_work_audit.py` | `ba3e3511a50e848a68387eaa462e7cf6803633813250d1e61da3e27ca99327c1` |

`run_target_dense_overlap_qualification.py:22` 先核对 plan/receipt matrix SHA、1858 source pins、cloud native business SHA 和 CPU argument SHA；child return0 后核对 complete120rank-steps，再在 finally 复核全部 source pins并写 `worker.json`。结束后的 controller `verify_release` 继续要求 terminal/container exit、zero restart、image/NFS、source map 和 matrix SHA 一致。以上契约与这次保存的 worker/submission/verifier 一致。

### 4. 真实 terminal / release 与原产物 SHA

| 项目 | Native owner | CPU qualification owner |
| --- | --- | --- |
| RJob | exp-1207-152429-354250 | exp-1207-153626-203347 |
| Job UID | 74b5a064-0ba2-413d-ba83-1245c3cd7f5e | 82babf76-1e3a-4cf4-8769-d7a4f9eb4481 |
| Replica UID | 67bd757f-889d-423d-a11f-8316bf5eedaf | e66215e2-76cf-42d5-adb3-e3ec30b522f4 |
| Saved job / replica phase | Succeeded / Succeeded | Succeeded / Succeeded |
| Container exit / restart | 0 / 0 | 0 / 0 |
| Container finishedAt, HKT | 2026-12-07 15:33:40 | 2026-12-07 15:57:35 |
| Replica finishTimestamp, HKT | 2026-12-07 15:33:42 | 2026-12-07 15:57:36 |
| Owner exit / freeze_released | 0 / true | 0 / true |
| Release source_count | 1848 | 1858 |
| Release image / source mount verified | true / true | true / true |
| release_error | absent | absent |

Native verified 的 `release_evidence` 与 native submission 完全相等。CPU 不仅有最终 `passed`：cloud `worker.json` 同时有 child `returncode=0`、`execution_completed=true`、`passed=true`、`source_hashes_unchanged=true`，并指向原始 qualification SHA；submission 有对应原 replica/container 的真实 terminal 记录。原 launcher73767的退出时间来自用户 integration note，其 exit0 也与 saved owner exit0 一致。本审查未重新调用平台 API，仅核对这些原始终态记录与精确 cloud worker。

以下 SHA 均由**原始文件字节**计算，没有先 parse/reformat 再取 SHA：

| 原始本地产物 | Bytes | SHA-256 |
| --- | --- | --- |
| `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json` | 325,257 | `72fc7d5f05bd2ee6c0bff463490383c1b11097f0aacd70bec0e81589ff1b54a1` |
| `target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json` | 522,482 | `c52f0c9aa7dbf7f0b87c76a322430015d7005beed43a0e3a2baeb8de15300080` |
| `target_qwen_expert_replicas_overlap_native_inputs_business_20261121b3inputsb.json` | 330,710 | `320eb629e462bbe4eff87488dbb471e8cbbc073a72f20bf12404e2316d3c7f82` |
| `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_verified.json` | 517 | `b7a43dde2702b1471260c11950d48537174fcd1578b098a0d1da6c1d0d1e2e32` |
| `target_qwen_expert_replicas_overlap_operand_cpu_20261207current1.json` | 325,650 | `ecab8894b51b1f1da5cc3a113339143063db3ee761a9c990342488713f1a44f4` |
| `target_qwen_expert_replicas_overlap_operand_qualification_plan_20261121b3inputsb.json` | 323,333 | `c82ebe737fe14a5743a1d2adf317e63059d56f1654e4bb389a5fa2adcef6f079` |
| `target_qwen_expert_replicas_overlap_operand_qualification_submission_20261121b3inputsb.json` | 524,971 | `bede733b9cebc8f1a291897b7836ef35ee94aeb4e2a2633ec23e7e9779bee209` |
| `target_qwen_expert_replicas_overlap_operands_20261121b3inputsb.json` | 12,855,087 | `c3b46e1c509ad95fa4dae89c963f51bcdceca60e4267010d68825ba314f71cb3` |

`native_inputs_20261121b3inputsb_plan_prepared.json` 与上表 native plan 原字节相同，SHA 同为 `72fc7d5f05bd2ee6c0bff463490383c1b11097f0aacd70bec0e81589ff1b54a1`。

Cloud 精确原文件及绑定：

| Cloud 原文件路径 | 原字节 SHA-256 | 核对结果 |
| --- | --- | --- |
| `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb/business.json` | `320eb629e462bbe4eff87488dbb471e8cbbc073a72f20bf12404e2316d3c7f82` | 与本地 native business、verifier、CPU plan/qualification/worker 引用一致 |
| `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_operands_20261121b3inputsb/qualification.json` | `c3b46e1c509ad95fa4dae89c963f51bcdceca60e4267010d68825ba314f71cb3` | 与本地原 qualification 完全一致，12855087bytes |
| `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_operands_20261121b3inputsb/worker.json` | `3b81ddb672c41150f6d62fe6efaf9f9af7ae09e82077aac4e6bd1b3176dd6ea3` | 原 worker 的 `qualification_sha256` 等于上行原 qualification SHA，1810bytes |

Remote `/mnt/ws-jfs/ycfeng` 对应 worker 的 `/mnt/codesign-exp/ycfeng`；只读取这三个精确文件。没有原生 local `worker.json` 副本可作字节比较；本地保留的是本次读取结果 `cloud-check.json`，不将重新序列化后的 worker 对象误称为原文件字节相等。

### 5. 执行过的只读检查

本次审查解释器为 host `/usr/bin/python3` **3.10.6**，没有激活 conda 或加载 Torch 执行 workload。关键命令及记录：

```bash
/usr/bin/python3 /data/ycfeng/tmp/ticket10-overlap-qualification-audit-20261207/audit_json.py
# stdin script with fixed paths; only reads the three cloud JSON files:
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'python3 -'
git diff -- tests/integration/megatron_fidelity/target_timing_resource_approvals.py
git log -5 --format='%H %aI %cI %s' -- tests/integration/megatron_fidelity/target_timing_resource_approvals.py
```

SSH 的完整 stdin 脚本即逐一 `read_bytes()` 上表三个精确 cloud 文件、计算 `hashlib.sha256` 并解析其 flags/worker binding；未调用任何平台 CLI。结果保存在 `/data/ycfeng/tmp/ticket10-overlap-qualification-audit-20261207/cloud-check.json`。全部本地断言和记录在 `audit_json.py`、`audit-results.json`、`audit-results.log`；原字节快照在 `baseline.json`。断言结果 **55 PASS + 1 当前 source-map mismatch**；该唯一 mismatch 是 F1 的 release 后 registry drift，不能记成原 qualification FAIL，也不能略去后宣称当前全量匹配。

检查脚本最初错误地假定 canonical bucket layout 的列表顺序就是 launch 顺序，并假定额外的未来 replay consumer pin 必在执行 manifest 中；在检查实际 module 契约后纠正了这两个审查假设。最终按 peer ordinals 检查实际顺序，并区分本次执行 module 与后续 consumer；没有更改 production 或重算 qualification。

## Limits

- 本次只读审查确认的是已保存结果的完整性、实际 qualifier 契约、原发布绑定和终态证据。没有重新加载大 tensor、重做初始化/归约/MoE/parallel 数值计算或运行 pytest；逐 tensor 的计算结果以原 JSON、其 source-bound producer 和 cloud 原文件身份为依据。
- `exact` 遵循仓库已有 tensor identity 契约：`audit_old_dense_work.py:48` 生成完整 tensor SHA，并对可比较为零的浮点值做规范化；`compare_dense_work_audits.py:8` 比较时去掉 `raw_sha256`。因此 initial/pipeline/reduction 的 value-exact 不应额外宣传成所有原存储位模式在正负零及 flush-to-zero 情形下都相同。MoE backward 仍仅 shape/dtype qualification。
- 未在本次审查重新查询平台 live API、creator 或 quota，未做平台 RCA。terminal/source release 结论来自原 submission 的 job/replica/container 细节、原 verifier、source contract 和精确 cloud worker 的一致证据。
- CPU 原 plan 的1858pins历史 release 与当前1857/1858匹配分别记录；本次未改写旧清单。未来 strict/simulation owner 的新 source binding、case readiness 和 runtime 前置条件由其自身验证。
- 用户提供 integration note 时 case-specific readiness 尚缺；审查期间 lead 独立生成了 `target_qwen_expert_replicas_overlap_timing_cpu_20261121b3formal.json`，mtime **2026-12-07 16:01:56.923855 HKT**，SHA `aef09a11420c8ab9c3b174a041512a4fd65860e34d8debe298fd76482520d4ae`。本审查只观察到它记录 `execution_completed=true`、`passed=true` 和五个 returncode0 probes，未重跑或全面审查它，不替换原 current1 prerequisite，也不把该 CPU readiness 当 strict PASS。
- 没有 all-rank strict replay 结果、simulator overlap trigger/launch/completion/dependency 验证、allocation-v1 全 rank/repetition formal matrix 或5warmup+10measured×3repetitions的 compute/step prediction-vs-native 比较。这次没有可报告的 timing 预测值、实际比较值或误差；compute<=5% / step<=10% 的 PASS 不成立，也不从本轮推断 FAIL。Ticket10、Phase M gate/source freeze 与后续 Phase C 验收保持开放；既有 Qwen Q6 FAIL 不受本审查改变。
- 本审查使用0GPU，未操作当前 Dense4GPU；未提交/停止任何作业，未做 cloud 写入，未重跑计算，未改 production/progress/checkpoint/原 JSON，未 commit。按 check-progress 做了本次范围自检，未发现路线偏离；自检仅保存在指定临时目录。正式工作区唯一由本审查创建的交付物是本文件。
