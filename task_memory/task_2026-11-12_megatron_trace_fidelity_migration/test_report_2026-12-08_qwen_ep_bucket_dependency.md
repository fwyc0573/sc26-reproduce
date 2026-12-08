# Ticket 10：真实 Qwen overlap 的 EP → bucket ready 因果核实（只读，2026-12-08）

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Recorded the input/output match, bucket membership and limits of the hardware evidence. |

**可证明一个特定的必要输入；不能证明它就是触发 ready 的最后一个 EP，也不能从现有记录写出逐桶设备完成时间或完整等待集合。** 固定对象是 rank 0、训练 ordinal 5、最后一个 microbatch 7、stage 0 的本地第 4 层和 expert bucket 0。下面的硬件证据来自真实的 8×H800 native operand capture，不是 strict fake、CPU 模拟或其他 step 的外推。

## 同一个真实调用的两端

1. 原生 `business.json` SHA-256 `320eb629e462bbe4eff87488dbb471e8cbbc073a72f20bf12404e2316d3c7f82`；它所绑定的 `samples/audit/rank0.json` SHA `fb3b71d6f51d649e73702db4111e74f5e59521199ce2113cccb88e4bdebd558a` 已回读匹配。step 5 原始 EP 组 `[0,1]`：336 个 collective（288 all-to-all、48 all-gather）；另一个 reduction manifest 有 10 条，其中 5 条是 DDP；MoE 快照有 48 个 layer/microbatch。两个 manifest 的 ordinal 各自独立，不能直接相等连接。`group_ordinal=321` 含 48 个 gather 在内计数，并非第 321 次 all-to-all。
2. 只从 `samples/audit/moe/rank0/step5.pt` ZIP 读取 `data.pkl` 与该层/MB 的 3 个 storage（8,192 + 524,288 + 2,531,328 B）；保留 BF16 原始位，不作浮点近似。用路由 mask 按 expert/token 排列该层 `output_gradient`，复原 inverse-combine 发送端；根据每个 expert 的 token 总数及本 rank 路由计数，把 `expert_output_gradient` 从 expert 顺序还原成 sender 顺序，独立复原接收端。两端分别与 288 条记录比对，**各自唯一命中 321**。发送 `abf9cd64398fafa6e577bf8b4d1030a07b8c17c0b18be055560f5ab6619db6fe`；接收 `b88d612360efd098e0408a08f25b05c676b0e88cdc0092f1fe9dc71a6d96a37d`。split `[612,412] → [612,624]`，本地 1,236 个 token，expert 15 有 21 个。
3. 真实 bucket layout 与 reduction 记录逐项相等：`decoder.layers.4.mlp.experts.linear_fc2.weight15` 属于 `[0,2]` 的 expert bucket 0（55 个参数），**不是** `[0,1]` 的 EP group，也不是 dense bucket 0。线性层该权重的梯度使用上述 21 行 expert 输出梯度。源代码因此给出一个必要的数据前驱：**EP 321 本地接收值可用 → 第 4 层 expert 15 的本 microbatch FC2 权重梯度 → 包含该梯度的 bucket 可供归约**。这不是“所有 peer 均已完成”，不是某个 hook 的主机时间，也不是从文件时间得到的推断。
4. 同步 diagnostic capture 的文件时间提供了有用的反证线索：按同一个 rank 的 336 条 parallel 记录，expert 0/1/2/3 的 reduction 输入文件分别落在 `321|322`、`327|328`、`330|331`、`333|334` 之间，dense 0 在 `335` 后；无同 mtime。文件时间表示写入，不能作为 CUDA 时间或逐桶 wait 集合；也不能单靠某个文件较晚断定对应 kernel 较晚启动。此证据支持将末段调用作为对照，不应上升为通用排序。数据记录是 operand audit，有 D2H clone/同步，不作原生 timing 证据。

## 判据与固定代码

- 源版本 `685fb8bd970185e9ac3283fe32a5d6667bf4b268`，检查的 10 个 target 文件与原预算逐文件 SHA 一致，详见 `qwen_ep_bucket_20261208_source_pins.tsv`。`transformer/moe/moe_layer.py:640,644,654,751–756`、`transformer/moe/experts.py:1145`、`transformer/moe/token_dispatcher.py:711,724,823,870,897`、`tensor_parallel/mappings.py:474–484`：dispatch 分 token 与 prob；combine 的反向按原组交换 split，把输出梯度送回 expert。输入梯度向更早层传播，与本层权重梯度不是同一个值。
- `distributed/distributed_data_parallel.py:488–502,592–612` 和 `distributed/param_and_grad_buffer.py:332–341,924–946`：参数 hook 进入所属 group；稳态、`is_last_microbatch` 时，逐参数到达计数向量达到首批学到的整组目标，才从该分支 `start_grad_sync`。即使某个参数是必要成员，也不等于它是最后到达的参数。`param_and_grad_buffer.py:1837–1851` 给出普通非 FP8/非强制合并分支的一桶一组。`pipeline_parallel/schedules.py:2495–2525` 区分最后一次 backward 的自动 hook 与 pipeline bubble 显式发射；不能用其他 stage 的 launch 替代 rank 0 ready。
- O 的 `megatron/profiler/core020_capture.py:357–405,418–431,534–560` 在 `start_grad_sync` 收集当前父命令、bucket ID/count、发射及其 stream prefix；通信用 group、split 和嵌套命令标识。父 backward UID 可以相同，没有记录“哪个成员/哪次累积满足 ready，或其计算 stream 消费了哪个 EP 完成事件”。这些是 O 的**代码语义**，不把后来版本当作历史运行版本。operand audit 中有参数名、快照梯度值、group ordinal 与 split；缺的不是需要再保存一次的张量。

## 最小物理判别（建议，未执行、未获预算）

1. CPU 先准备只观察该切片的 observer，核对相同训练参数、初始化和前缀状态、DDP 首批计数已建立；离线用保留的 321 双端匹配和原 bucket 参数名做身份核验。现有命令不能直接输出所需证据；本次未实现 observer。物理运行须保留同样的 8-rank TP1/PP2/EP2/CP1、DP4、8 microbatches；所有 rank 正常参与真实通信，**仅 rank 0 的 ordinal 5 最后 backward 开观测**。若无已验证可直接开始 step 5 的状态，按原配置初始化、运行必要前缀但不采集/评分其他 ordinal，到该步即止。
2. 第一目标只取 expert bucket 0：将已知 `(rank,step,mb,layer,role,EP group/ordinal)` 对应到本地 NCCL work 和真实 consumer stream。在该 stream 的实际等待边/通信 kernel 完成处和 FC2 wgrad 消费点标记，不把 Python API return 当设备完成；用同一设备时域，跨 stream 有明确 event record/wait，再在 step 结束后读结果。保留 bucket group 成员映射、该组每次 hook 的参数身份/计数、达标 hook、发射来源及实际 all-reduce 提交。观测现有依赖，不插入每桶同步/全局 barrier，不启用会强制 synchronize 的 NVTX 模式。如果还要区分同组其他 EP 对 ready 的影响，保存该组被执行的梯度生产者到所消费 EP 的实际 autograd/stream 边；仅记录 321 的完成和最后 hook 的两个时间不足以得出完整集合。对紧邻的 322 及其后的 EP 留同一 stream 的顺序标记作对照；不可达/未观测分别报告，不从相邻时间推导数据边。
3. 验收：同一次 backward 能关联 `321 → FC2 weight15` 和 bucket 0 的实际达标参数/实际发射分支，辨明必要值、仅同 stream 串行、以及未证明的关系；只有观察到设备依赖链才给出物理完成顺序。若缺任一连接，结果仍 `unknown`；不新增 all-EP 等待，不能外推其他桶、rank 或 ordinal。
4. 资源建议：同型号单机 8×H800（EP `[0,1]`、expert DP `[0,2]`、dense DP `[0..3]`、PP 等参与者不可裁为单 GPU）；沿用历史资源请求 64 CPU、256000 MiB（250 GiB）。建议 running 上限 15 分钟/120 GPU-min，非实测新耗时：原容器 526 s 完成初始化及 15 步全量诊断 I/O；这里目标一步、保留启动余量，超时停止并报告，不扩额。存储只留摘要和运行/源身份：按 1 个 rank，336 个 collective 各不超过 4 个 marker、235 个参数按 8 次 hook 的**估算**、每行 512 B 约 1.6 MiB；建议连同相关 stream/graph 边和日志以 16 MiB 为轻量输出上限，截断即标未验证。仅该窗口的设备原始活动若须单独保留，先按 CPU 预检的活动缓冲/字节上限显式另计，不假定 16 MiB 能容纳完整 profiler trace。不存 tensor/权重/full nsys；worker 本地缓存，持久化仅用 `/mnt/codesign-exp/ycfeng/` 下新的 probe 目录，不覆盖旧采集。原 2 TiB/105 min 是 operand 采集的历史授权上限，不可沿用。

## 复核

在 `/data/ycfeng/tmp/ticket10-ep-causality-20261208.1ivMHL/` 运行 `ssh -o BatchMode=yes shai-ycfeng 'OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -' < read_rank0.py`。输出对应 `qwen_ep_bucket_20261208_rank0_step5.json`，含两个 manifest 指纹、所选原始字节 SHA、单步 EP 尾部及五个 bucket 的全量参数名。脚本仅在内存处理所选切片，不写云端。原生报告为 O 的 `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket10_qwen_overlap_native.md:30`。未采集新的物理时间，未运行训练、replay、其他 ordinal 或平台作业。

同切片的取证脚本第二次回读与保存 JSON `cmp=0`（含断言双端唯一匹配、参数归桶、计数）；`qwen_ep_bucket_20261208_rank0_step5.json` SHA256 `c79d4c719e5ebdd168a3cff58f692d776a3be7b46b485a7de70c4e382f2936e1`。原 CPU qualification `c3b46e1c509ad95fa4dae89c963f51bcdceca60e4267010d68825ba314f71cb3` 另钉住 `parallel_collective_replay.py` 为 `945871b0b33f8698dee11e422223c77f148c8fd210a1964b27db043dfee46d39`，与 O 文件相同；它不是 native budget 中的 pin。O 工作树结束时 `git --no-optional-locks status --short --branch` 只有 `## phase-m-overlap-clock`，HEAD `87029a99bc3664f3b2589692370cc5c5dddfd495`。独立 `/home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print` 在 `timeout 215s` 内没有给出报告，exit 124、stderr `error: interrupted`；没有独立评审通过结论。路线检查见同一 scratch 的 `checkpoint.md`。
