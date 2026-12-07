# Phase M qualifier closure 独立只读 review

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | 追加三文件 production diff 代码复核：无 P1/P2；不代替 lead 正在进行的验证。 |
| 2026-12-07 | 审核两个 non-overlap qualifier 的实际调用路径、原 maps 与两处拟议修复的证据边界。 |

**结论：ACCEPT_WITH_CONDITIONS。** 可以在两个 CPU qualifier 结束前修复 mount field 和 missing `import os`；两者不在这次实际执行路径中。原 maps、所有 drift 和最终 wrapper FAIL 必须保留。此结论不验收尚未完成的修复，也不批准 report 消费、fresh release 或 MG。

范围按 `/data/ycfeng/tmp/phase-m-freeze-recovery-review-20261207.txt`，经本轮用户指令收窄为两处修复；residual 候选未审、不集成。权威依据：`requirements.md:50–161`、`plan.md:152–220`、Tickets09/10；MG 冻结实际可达代码，Ticket10 可在 shared CODE candidate 后独立推进。

**P1：目前缺少终态内容证据，不能宣布 qualification 成功。** 2026-12-07 14:42:53 HKT 本地检查，两份完整 report/refresh business 均不存在，receipts 的 terminal/owner_exit_code 为 null。原 expert/TP plan SHA 与 preflight 一致；逐项重算其 1724/1723 个 source pins，分别 1723/1722 匹配，唯一 drift 是 `target_timing_resource_approvals.py`：

```text
original f71e5278efd03fa81109d91c32d560fbed19c7fdda1e6692598c90ba4e9a5bde
current  c2d52d249e06b6941c9facdaa83d13c4b8e9c39b8ad91db757f8953dafb65b9a
```

实际 `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/worker.py:28–45` 先等 child、读取 report，再检查 broad maps；因此 child 可返回0并完整发布，wrapper 随后仍失败。保持该 drift 时 wrapper 不可能 PASS，但本轮尚未观察到终态 FAIL。其 `all(...)` 只留下布尔值，不能代替逐文件 drift 记录。

**P2：两处独立缺陷成立，未发现它们会污染这次 qualifier 内容。** 以下源码均在 `tests/integration/megatron_fidelity/`：

- `qualify_target_qwen_operands.py:264–269,311–346` 对两个实际 case 都令 overlap_case=None。后续完整路径为 initialization → pipeline → MoE → parallel collectives → reductions → report。`qualify_initial:26` 延迟导入 `target_work_audit.state_identities`，再调用 `tensor_identities/_cpu_identity`；parallel 调用 `assemble_collective`；reductions 调用 `peer_collective`、input/reduction identity、scalar trees，expert 另调用固定 ring。逐项检查这些函数及 deferred imports，没有 admission/approval/overlap submitter。Dense qualifier 的 main/qualify_capture、memory replay 和 native capture hooks 均未被调用。不是仅凭 import probe 判断。
- 十个实际 local modules 当前全部匹配两个原 maps；`qwen_parallel_replay.py` 在 qualifier:320–321 仅被读取 hash，没有 import，且不在原 broad maps，仍须保持并核对 nested pin。既有 preflight 的 reject-import/state probe 与上述调用链一致。
- `target_timing_admission.py:388` 错读 container.mounts；给定 mismatch JSON 确认该字段缺失，实际 BrainPP SDK `struct.py:865–902,933` 将去掉 `juicefs+` 的值写入 pod-template annotation `mount.brainpp.cn/juicefs`。`submit_target_overlap_operands.py:361,374` 使用 os.environ 却未 import os。这些调用都不由本次 qualifier 触发。

唯一推荐路线及必要条件：

1. 现在仅做上述两处最小修复及对应回归。mount 校验必须严格匹配批准 URI 经实际 SDK 序列化后的 annotation；验证真实 SDK 正例、缺失/错 URI 拒绝，并保留其余资源校验。os 修复须覆盖实际 CLI 分支；import 成功不等于 CLI 成功。未审查 scratch 候选。
2. 编辑前后保留实际 closure、wrapper、原计划/maps、runtime、原 native inputs、ring 和 report writers；每个新增 drift 记录路径、原/新 hash、时间及不可达理由，不按文件名一概豁免。已运行证据不 reseal；仅重封尚未执行的 Dense proposals，保留旧证据并重新走 unchanged admission。
3. 消费前取得同一次 child returncode0、完整8 ranks×15 steps=120 report、初始化/PP/MoE/parallel/reduction 完整通过、cloud/local 同 digest、native business/ring 绑定一致；核对四个 outer pins、nested pins、上述十模块及原 map 其余项。四个 report pins 单独不足以证明完整 closure。任何可达 drift 均使本结论不适用。
4. 等同一 writer 完成并取得真实终态/exit/source 证据后才消费内容；原 wrapper FAIL、失败原因和原 receipts 原样保留，`fresh_qualification_release_asserted=false`。只绑定 content-only 资格，不升格为 release、timing fidelity 或 MG。无需因这两处不可达修改重提 job 或重扫 immutable tensors。

验证：本地 Python3.10.6，使用 nl/sed、AST deferred-import 检查及 Python3 hashlib 对原 maps 全项只读比对；未加载 tensor、复跑 qualifier、访问平台或调用外部 reviewer。无 simulation 数值比较。唯一待补证据是同一次 jobs 的完整发布及终态来源；它阻塞消费，不阻塞两处独立修复。check-progress 自检未发现本轮范围扩张；Tickets09/10/MG 不因本 review 完成。

**2026-12-07 14:47 HKT 实际 diff 复核：无 P1/P2。** 仅审核本轮指定三文件，未重跑测试或重复 qualifier closure review。

- `target_timing_admission.py:367–393`：当前 native/replay 路径均由 `CLOUD_MOUNTS` 绑定单个 `juicefs+s3://` mount。真实 SDK `/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/brainpp/rjob/struct.py:874–902,930–933` 去掉 `juicefs+`、将结果写入 template metadata annotation；新校验与此一致。它要求整个 `mount.brainpp.cn/` 子字典严格相等，拒绝缺失、错值、额外 mount annotation，以及非支持类型/多个 approved mounts；普通非 mount annotations 不受影响。CPU/GPU、replicas、image、两种 memory 单位、hardware tags 的原校验和 config 精确 mount 比较均保留，没有放宽资源。
- `submit_target_overlap_operands.py` 仅新增 `import os`，修复实际 submit/release 分支的名称解析，不改 admission 或提交行为。`test_target_timing_budget.py:187–222` 将 fixture 和错 mount 负例改到真实 annotation，保留 image/GPU/memory/tag 拒绝断言，未减弱这些测试。

本结论绑定以下实际文件 SHA256：

```text
target_timing_admission.py       e89e50ac29e44443743e466223dec9646402d5aa1dde6edaa51b1999f92e3cb4
submit_target_overlap_operands.py fd3eb5b8375de4244542325f261308c39822fc60fc003e2d9359caf10ed8299a
test_target_timing_budget.py     7102c21c3aa7904fa71f1ae8de6ab22ad23591b1ee1c4082274e79a8bb26c7f4
```

已读取 lead 的 `/data/ycfeng/tmp/phase-m-qualifier-closure-before-fixes-20261207.json` 前置记录，不另做15路径 closure 验证。真实 SDK 22 scenarios、3 个 CLI mock 分支及两个 pytest 文件由 lead 验证，本轮不宣称它们通过。原 review 的证据消费条件继续适用；后续仅 reseal 未执行 Dense proposals。check-progress 自检：本轮只读 diff/SDK 并追加本文件，无范围扩张。
