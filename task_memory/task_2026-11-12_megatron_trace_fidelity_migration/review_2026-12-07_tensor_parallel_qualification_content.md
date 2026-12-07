# Tensor-parallel CPU qualification independent content audit

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Completed the bounded TP content audit against published evidence, actual qualifier closure and exact personal cloud files; preserved original wrapper failure and release state. |

**结论：QUALIFIED_CONTENT_ONLY；37/37 内容检查 PASS，无新增 P1/P2 内容缺陷。** 审核对象为 `exp-1207-133011-221429` / UID `3694cc34-3a61-434c-a2e7-ab338868b675`，case=`tensor_parallel`，marker=`20261207m1qualification1`。审阅时间 `2026-12-07T08:00:59.569961+00:00` UTC。这是独立报告，不修改原 qualification、worker business、source maps、receipts、production、progress 或 checkpoint。

原 child `returncode=0`，qualification `passed=true` / `execution_completed=true`。原 wrapper 仍为 `passed=false` / `execution_completed=false` / `source_hashes_unchanged=false`。原本地 receipt 保留终态 `Failed`、container exit1、restart0，finishedAt=`2026-12-07T07:45:08Z`（15:45:08 HKT）；本审计没有查询平台状态或事件。`freeze_released=true` 仅为 launcher 生命周期标记。**`fresh_qualification_release_asserted=false`、`formal_timing_fidelity=false`、`overlap_readiness_asserted=false`。**

内容核验沿用 expert 的37项方法，逐项读取实际 TP JSON。完整集合、唯一性及 peer ordinals 均与原 native business 对齐，而非只接受顶层 PASS 或日志完成标记。

| 项目 | 实际核验结果 |
| --- | --- |
| Native dimensions/topology | 8 ranks ×15 steps=120 rank-steps；TP2/PP2/DP2/EP2/CP1、BF16、8 microbatches，5 warmup；native command returncode0，120步 optimizer successful/finite |
| Initialization | 8/8 ranks；model/optimizer/RNG/scheduler exact；path/bytes与原 native receipt一致 |
| Pipeline | 960/960 exact；480 activation+480 grad；每个rank-step 8 microbatches；peer为rank±4，kind/path完整且无重复 |
| MoE | 120/120 snapshots，每份48 records，共5,760；forward identities exact，backward operand layouts checked |
| Parallel | 107,640/107,640 exact；rank0–3每step 881，rank4–7每step 913；每rank-step ordinals连续无重复，peer/group ordinals完整一致，52,380个unique group calls |
| Parallel operations | reduce_scatter29,760；all_gather41,760；all_to_all34,560；all_reduce1,560 |
| Reductions | 3,993/3,993 original inputs/completed outputs exact；展开8,236个member-rank calls；全部120 rank-step与native每rank ordinal清单完全相等 |
| Per-rank reductions | rank0–3：step0各58，step1–14各56；rank4–7：step0各83，step1–14各81 |
| Reduction groups/ops | group size1:120、2:3,750、4:92、8:31；SUM3,690、MAX273、MIN30 |
| Reduction dtypes | int64 2,880；float32 1,065；int32 48，后者均为现有qualifier支持的status scalar |
| Scalar arithmetic | 3 groups均覆盖steps0–14，每group固定一棵FP32 SUM tree；四成员tree也与每个matching_scalar_trees记录匹配 |
| Ring applicability | TP的DP=2，不传--ring-schedule；无ring_hypothesis/ring_schedule、0 fixed-ring rows；37项中的3个ring项检查这一必要缺省，不套用expert ring |
| Source closure | 4 outer pins、2 nested parallel pins全部匹配；actual closure15/15匹配；原plan直接pin其中12项，另2份原plan及hash-only qwen_parallel_replay按独立closure/nested pin核对 |

三个 scalar groups 为 `[0,1,4,5]`、`[0,1,2,3,4,5,6,7]`、`[2,3,6,7]`，shape均为`[1]`；两组四成员tree=`(((1+2)+3)+0)`，八成员tree=`(0+((((((1+2)+3)+5)+4)+7)+6))`。这证明本次记录的所有调用匹配同一算术，不声称推断NCCL protocol。

cloud/local SHA 核验只读取以下三个个人根目录文件。SSH身份为`i-fengyicheng`，于`2026-12-07T07:58:02.795554+00:00` UTC以1MiB chunks计算SHA256；每文件读取前后size/mtime/inode一致，三者均与local原件同字节：

| Artifact | Bytes | SHA256 |
| --- | ---: | --- |
| Qualification / cloud qualification.json | 30,694,776 | `6ed7d5bd9ba74dd559c3a162353d422a234cf4afdee18ea3720b6186fc84be10` |
| Worker business / cloud refresh.json | 293,049 | `bc1b4877c39471c0cdfe493a364791c801f0aa9dd0ee49c50bf0372b8cce332b` |
| Original native business.json | 39,948 | `04ac0aeb4dbc30130a5b188320159fe2a02b5a8adcf57ea8afbc94f92f14a23c` |
| Original refresh plan | 297,151 | `5c4d08569b087b47ea35917d85e274d79ac5817f172715caa1f4c0f8c7d029b7` |
| Original submission receipt | 295,921 | `c7dadeedc16be365a1799baf44325a61a220a14f2701c014625fb6be423e9577` |

精确cloud路径：

- Qualification：`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tensor_parallel_qualification_20261207m1qualification1/qualification.json`
- Worker business：`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tensor_parallel_qualification_20261207m1qualification1/refresh.json`
- Original native business：`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_native_work_20261118r/business.json`

SSH只将`/mnt/codesign-exp/ycfeng/`映射为`/mnt/ws-jfs/ycfeng/`，并检查resolved路径仍在该个人根目录内。未读取其他cloud文件或做inventory。Local文件完整绝对路径及stat/hash见compact JSON的`local_artifacts`和`cloud_probe`。

实际writer路径为`qualify_target_qwen_operands.py:264–269,285–347`：本case令`overlap_case=None`，执行initialization → pipeline → MoE → parallel → reductions，再写同一report到cloud/local。`qualify_initial:26`的deferred import会加载`target_work_audit.state_identities`及其imports，已包含在十个local modules中。`qualify_target_dense_operands`只调用`input_identity/reduction_identity`，其main/qualify_capture及CP/pilot分支未执行；parallel只执行现有qualify/assemble函数。`qwen_parallel_replay.py`只被读取hash、未import，原broad map没有它，因此独立核对nested pin。没有用四个outer pins冒充完整closure。

实际closure reference：`/data/ycfeng/tmp/phase-m-qualifier-closure-before-fixes-20261207.json`，SHA256=`ed54e18c36d882d7b96f409c46865351b0f5ff8a806bde7bfab498c651e73b45`，记录时间`2026-12-07T06:45:47.166803+00:00`；以下15项当前均与reference一致。十个执行/import modules、hash-only dependency、wrapper/launcher和两份原plan均保留：

- `audit_old_dense_work.py` — `ddc545e6c8751e87547ba8293f3e1e19ddc529f63918b88047269177b994d61f`
- `compare_dense_work_audits.py` — `a922f4a56f3f029175961245767eb13dc98e6cfbc9ee947259b8e3e759ed1fde`
- `dense_reduction_replay.py` — `3fbf3aacbd8950ffbb96d95cdce0ce7000b9e7e583b4f52ec8769adb53992a13`
- `parallel_collective_replay.py` — `945871b0b33f8698dee11e422223c77f148c8fd210a1964b27db043dfee46d39`
- `qualify_target_dense_operands.py` — `59a31151494844988a4ddde6390b705c39a2281eb95dce6ed8b51ddb724c444e`
- `qualify_target_qwen_operands.py` — `b319d1495a858c0ed467593e0f7b0c7b01c85c2a13ce8c551d80db0eeff93dfb`
- `target_reduction_capture.py` — `beab8c25bc93f4de74d6063531032acfe86ec81ae98f665a55fa6aadc309ddde`
- `target_timing_cases.py` — `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9`
- `target_work_audit.py` — `ba3e3511a50e848a68387eaa462e7cf6803633813250d1e61da3e27ca99327c1`
- `tensor_difference.py` — `fcf133c16e4ad50286fa64d6a9480715a970136f47af1f3ba3ce39f4006c530f`
- `qwen_parallel_replay.py` — `31ebe0ae3cb2d9989a08820c6b18bac824786db9c36fcf532bdfdd07623709ee`
- `worker.py` — `a913ac6d5f84c0b4a830c2e304e4e1b527d981511a11ceaf234219799c6e3bc1`
- `launch_cpu.py` — `566ee5fd228df019d2d07c48f995d9a485de7b1fb7e0b1445fa1126ba0b2934d`
- `target_qwen_expert_replicas_qualification_20261207m1qualification1_refresh_plan.json` — `f35f7c778603b869c552961c5e3ea83f50ef29619ba51c7add29fecbe908e3e4`
- `target_qwen_tensor_parallel_qualification_20261207m1qualification1_refresh_plan.json` — `5c4d08569b087b47ea35917d85e274d79ac5817f172715caa1f4c0f8c7d029b7`

原plan/receipt/worker business的1,723个source pins完全一致，逐文件重算结果1,717 match、6 drift；**broad-map PASS仍为false**。下表记录本审计时的原/现SHA，未reseal或改写原map。六项均不在上述已检查non-overlap实际调用闭包内；其中approval现值可随lead独立工作变化，表中是本审计时刻观测，不能沿用expert之前的现值。

| Path under tests/integration/megatron_fidelity | Original SHA256 | Observed SHA256 |
| --- | --- | --- |
| `prepare_target_dense_timing.py` | `72d7607536fc1bfcdf5b23a230ab6be724a72c4b1888018d8534b920117d74ba` | `5ed49b7a261858b5608da6870e67c0f4b129fe27ec336a54c2b7ab063b5d7221` |
| `submit_target_native_timing.py` | `ca4f76d149551b0f76693bf43b15cc18057d3213c7d863333f4f7d7005112beb` | `0a5bf705b514de1cf234dc29876b6869a370472d0b1c1969d3dcb9d123b284a1` |
| `submit_target_overlap_operands.py` | `871bbeaceb67c58128507726b3744aa316ff9d0e07d86bc390d8ffdecbf291b8` | `fd3eb5b8375de4244542325f261308c39822fc60fc003e2d9359caf10ed8299a` |
| `target_dense_residuals.py` | `cbd17e53561ab57894d61bec7e1263827f0f2807054e367b12b48e718b9a7e71` | `7693c759ebdc82f53615d65e6c3f86adef24f312041f7470e63941a899a08b87` |
| `target_timing_admission.py` | `8288ab524fef4c949e59da8991628c8937d9e2dd36d4f92a70a35723bdc5fb0e` | `875db72ace241e84064c258a31d37726557c4c77082e0497c0d87bda0bb3f03e` |
| `target_timing_resource_approvals.py` | `f71e5278efd03fa81109d91c32d560fbed19c7fdda1e6692598c90ba4e9a5bde` | `a8a5c6bc663ab89adde8f133fc3645fdac92931b1b762e0a0f8ff1d836d9ef33` |

**对existing operational route的判断：operand content条件已满足，可以按此前`review_2026-12-07_phase_m_qualifier_closure.md`规定，以同一native/report/closure的精确hash继续content-only消费；无需仅为本次wrapper FAIL重跑qualification。自动admission/release仍须遵守原gate。** 当前所查consolidation代码`target_qwen_fake_work.py:232–241`接受完整native-bound qualification并校验outer pins；本报告补齐37项内容与实际closure。但`target_dense_timing_matrix.py:549–565`仍要求prerequisite receipts为`Succeeded`且`owner_exit_code=0`；本次Failed refresh receipt不能充当该成功release。该planner在`:122–124`按registry生成历史non-overlap qualification路径，`target_timing_cases.py:279–282`仍是`20261118v`，没有自动把本次fresh report接入。故本审计不宣称实际planner/admission已PASS，且不通过改旧receipt、绕过gate或伪造release来完成绑定。Lead若消费本证据，须保留上述区别并精确绑定已审字节；本轮未实现任何consumer/registry变更。

验证命令及环境：

```bash
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/tp-content-audit-20261207-independent-v2.py > /data/ycfeng/tmp/tp-content-audit-20261207-independent-v2.log
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -'
```

第二条命令stdin为只读hashlib/stat脚本，仅允许上列3个exact文件。审计Python3.12.13；SSH Python3.12.3；producer记录Python3.12.13/Torch2.11.0+cu130、16threads、chunk_elements1,048,576。初次audit自设dtype清单漏列48个int32 status reductions，得到36/37；读现有`dense_reduction_replay.py:16–19`确认合法语义后，只修正audit预期并重新读取JSON/source，最终37/37。两轮scratch证据均保留，未加载tensor或复跑任何qualification/训练/reduction计算。

| # | Expert-method check adapted to TP | Result |
| ---: | --- | --- |
| 1 | `child_returncode_zero` | PASS |
| 2 | `wrapper_fail_preserved` | PASS |
| 3 | `plan_identity` | PASS |
| 4 | `original_maps_equal` | PASS |
| 5 | `case_identity` | PASS |
| 6 | `qualification_completed` | PASS |
| 7 | `dimensions` | PASS |
| 8 | `worker_qualification_digest` | PASS |
| 9 | `native_identity` | PASS |
| 10 | `native_command_completed` | PASS |
| 11 | `initial_states` | PASS |
| 12 | `pipeline_full_grid` | PASS |
| 13 | `pipeline_exact` | PASS |
| 14 | `moe_full_grid` | PASS |
| 15 | `moe_exact` | PASS |
| 16 | `parallel_full_grid` | PASS |
| 17 | `parallel_exact` | PASS |
| 18 | `parallel_ordinals` | PASS |
| 19 | `parallel_operation_counts` | PASS |
| 20 | `parallel_native_identity` | PASS |
| 21 | `reductions_exact` | PASS |
| 22 | `reduction_full_rankstep_grid` | PASS |
| 23 | `reduction_unique_calls` | PASS |
| 24 | `reduction_peer_shape` | PASS |
| 25 | `reduction_group_sizes` | PASS |
| 26 | `scalar_schedule` | PASS |
| 27 | `ring_identity` | PASS |
| 28 | `ring_schedule_identity` | PASS |
| 29 | `fixed_ring_reductions` | PASS |
| 30 | `outer_report_sources` | PASS |
| 31 | `nested_report_sources` | PASS |
| 32 | `actual_closure_15` | PASS |
| 33 | `actual_closure_original_plan` | PASS |
| 34 | `terminal_failed_preserved` | PASS |
| 35 | `cloud_local_digests` | PASS |
| 36 | `drift_outside_actual_closure` | PASS |
| 37 | `published_inputs_stable` | PASS |

限制：本审计验证已完成producer发布的证据及writer/import闭包，未重新读取原tensor内容；source一致性由原plan、运行中closure reference、最终child pins和当前逐文件hash支撑，不声称有process-memory快照。MoE backward只验证既有writer所声明的operand布局，不将其表述为完整梯度数值相等。没有simulation predicted/actual比较，绝对/相对误差不适用。Pascal负责平台失败RCA；本轮只引用保留的local receipt，不查平台事件、不重提job、不等待GPU。

check-progress自检：本轮仅完成用户指定的TP内容audit，D1–D7均CLEAR，在本轮scope未发现S1–S6缺陷；无source修复、额外测试、其他票或平台RCA。下一步交给Lead消费本内容证据；Tickets09/10/MG及数值验收状态不变。不写progress/checkpoint、不commit/push。

本轮新增的task文件仅本review与`target_qwen_tensor_parallel_qualification_20261207m1qualification1_content_disposition.json`。后者为compact单行JSON，20,645bytes，SHA256=`0967a8aef8467176cfcc98de45c71989102a90cd0f8551c298cfb258ce361f0e`；包含37个检查、全部计数、cloud/local和closure的精确hash、6个drifts、原wrapper/terminal及operational边界。
