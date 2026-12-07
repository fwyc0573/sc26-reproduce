# Independent review: Dense native flags and residual CMD guard

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Independent local read-only review of the Dense flags diff and Carson's separate CMD guard candidate; recorded two P2 integration/verification gaps and acceptance limits. |

Reviewer: Codex independent review. Worktree: `trace-fidelity-cp2-consolidation`.
Authority inspected: `requirements.md` accepted 2026-12-07 D1–D5; `plan.md:152–212`; Tickets09/10. Both tickets remain in-progress; Phase M precedes MG and Phase C. This review changes no ticket, production file, registry, receipt or historical evidence. No commit, platform operation, cloud read, full stream rerun or read of the 36,665,645-byte result was performed.

**结论：未发现 P1；两项 P2 是落地/验证缺口。Dense 新检查可用于拒绝当前历史输入，不能据此宣布输入修复或 GPU readiness。CMD guard 在实际输入格式上成立，可连同正确的 fixture 和持久回归最小采用。**

## Prioritized findings

1. **P2 — Dense 受影响回归尚未形成源码稳定后的全绿证据。**
   - 位置：`tests/unit_tests/profiler/test_target_dense_preparation.py:334–380`；现存 `/data/ycfeng/tmp/dense-native-flags-preflight-20261207.log` 和同 stem `.junit.xml`。
   - 已有完整运行是 **23 passed / 1 failed，143.78s**，不是24/24。失败断言期待 `capture artifacts changed`，实际先收到 `Dense preparation sources changed`。新增的五项 invalid-flags、实际历史拒绝和 check_plan 再检查共七项均通过。
   - 独立只读核对该失败 case 的1,752个本地 source pins，当前唯一 mismatch 是 `submit_target_native_timing.py`：plan pin `ca4f76d149551b0f76693bf43b15cc18057d3213c7d863333f4f7d7005112beb`，检查时字节为 `0a5bf705b514de1cf234dc29876b6869a370472d0b1c1969d3dcb9d123b284a1`，mtime14:59:53 HKT，落在该次测试时间窗口内。source 与 capture artifact inventories 没有交集。证据支持并行源码变更干扰；没有证据把此失败归因于 flags 逻辑或错误消息本身。
   - **行动：**待共享源码写入结束，用新 scratch 路径重跑这一个受影响文件，保留旧 FAIL，再记录新结果。不要放宽 source gate，也不要用更宽的异常匹配把本次失败改成 PASS。此处未审查并行进行的 mount 修复。

2. **P2 — CMD 候选直接落入生产会使现有 residual fixture 抛 KeyError。**
   - 位置：候选 `target_dense_residuals.py:210–214` 对 `scope["text"]` 的访问；现有 `tests/unit_tests/profiler/test_target_dense_residuals.py:21–30` 的 `native_step` 只构造 fields，没有 text。
   - 在内存中对四个 rank 调用现有 fixture：原 matcher **4/4 qualified**，候选 **4/4 KeyError('text')**。这是单测输入与实际 analyzer schema 不一致；实际 analyzer 的范围都有 text，不是实际 trace 已证实的回归。
   - **行动：**采用 guard 时，同步将该 fixture 的 CMD phases 写成实际 formatter/parser 格式，包含 text、rank/stage/iter 和原有 operation/UID；保留现有缺失/多余活动、thread/provenance、scalar order 和 residual 不计入 compute 的回归。不要添加 `scope.get("text", "")` 兼容分支来绕过身份检查。

## Scope1: enough for refusal; native-input recovery remains open

- `prepare_target_dense_timing.py:39–55,78–85` 在 prepare_plan/check_plan 均调用现有 `target_dataloader_flags.bits`。prepare_plan 只做本地读/check 后拒绝；实际本地 launcher `/data/ycfeng/tmp/dense-preparation-live-20261207/launch.py:17–21` 在 client/executor 调用前先 check_plan。worker 再检查属于第二道检查，不能替代该 host 顺序。
- 现存 child log `/data/ycfeng/tmp/dense-preparation-live-20261207/rank0-child-failure.log` 的 traceback 明确停在 `native_record`，错误为 native recording predates the dataloader flag record。新 guard 检查的是该 native recording 所对应 qualification 的 `dataloader_flags_sent`，足以提前拒绝这套已知旧输入。
- 原1115fo qualification仍没有该字段，SHA256仍为 `a03f4db6da88a5817c45a8d4e2c21cec0d7438298b7d2853e28f207f857b8dff`。原1115fk business与qualification的 business hash绑定仍匹配。四份原 receipt/business/qualification 的字节均与已有原始 hash相同。
- `test_target_dense_preparation.py:36–48` 先复制四份原文件到 tmp_path/operands，再仅在临时 qualification添加 `[1,1,1]` 并 monkeypatch ORIGINAL。独立比较保留的 fixture：其余三份与原件逐字节相同，qualification唯一变化键为 `dataloader_flags_sent`。这个正例是 synthetic contract fixture，不证明真实 native flags存在。
- 新 guard仅验证三位整数0/1，没有赋值、默认值或强制 `[1,1,1]`。在内存中执行实际函数体与实际 bits函数体，历史输入被拒绝；`[1,0,0]`、`[1,0,1]`、`[1,1,1]`、`[0,0,0]` 均不被修改，bool和空数组被拒绝。原 capture/qualification/replay 对 rank0 sent、各 rank received、effective flags和 training state的检查仍保留；没有把 sent和effective强行等同。
- **恢复条件：**按Ticket09绑定新的 native marker/capture，实际各 rank audit记录 dataloader_flags，完成真实 CPU qualification并保留其实际 dataloader_flags_sent，再让 preflight与worker消费同一套 source-bound文件。当前 `operand_evidence`/`dense_operand_prerequisites` 仍固定读取 ORIGINAL/1115fk/1115fo，命令仍消费对应原 cloud slots；本 diff没有实现这一步。不得修改原历史文件或复制 synthetic bits来让提交通过。
- 建议补两类有意义的持久检查：非全1的有效 sent保持原值；实际 host调用链在 flags拒绝时不触达 client/spawn。全量 per-rank audit语义由已有 qualifier/replay负责，新检查本身只提供资格报告字段的提前拒绝。

## Scope2: minimal adoption and regression boundary

- 候选使用真实 `cmd_trace|` prefix识别 CMD范围，然后调用既有 `analyze_nsys_launches.breakdown.parse_cmd_nvtx_label`。parser要求rank/op/state/stage/batch/iter；候选额外要求phase、parsed fields与stored fields完全一致，且rank/stage/iter等于调用rank、rank//2、label sample。真正 CMD缺字段不会因为字段缺失而被跳过。
- 完整 label被 fullmatch；label rank与调用rank一致，显式step.rank/ordinal存在时必须一致。原 analyzer输出不总带这两个显式键，因此此处允许缺省是可达输入格式所需。rank//2仅适用于该既有四rank、两stage Dense算法；没有新增其他case或geometry能力。
- 非CMD范围只跳过坐标检查：没有过滤、重建或从step移除 phase_ranges，原 phase_boundaries、ordered ownership、全部八组expected counts、provenance和residual_report继续使用原输入。对 expected表起至文件尾逐字节比较，候选与frozen源完全相同。没有扩大 counts或把 residual计入compute。
- 独立内存复核原实际rank0/sample5 projection通过，错误同stage rank1被拒绝。抽取既有 validator的四个函数，在当前 parser下重跑 local_checks：**29/29负例拒绝**；内存SQLite实际生成的legacy finalize/collective/replay_io三个synthetic phases可与原projection共存，仍qualified；其中混入缺rank的真实CMD仍拒绝。只执行这些函数，未调用validator main或写其结果。
- 对小 summary逐行核算：exact **3 repetitions × 4 ranks × samples5–14 =120**，每rank30行；120行qualified、0 unexplained、共2,100 residuals。rank0/1每行16，rank2/3每行19；780 kernels+1,320 memcpys。CMD检查394,140，non-CMD394,800；实际行负例120次错误same-stage rank+720次缺/错rank/iter/stage，共840次。全部与报告一致。这是对保留summary/validator/provenance的核对，没有独立重读120份原raw rows。
- 候选、diff、hypothesis、validator、local_result的五个hash均匹配summary；6/6相关原source pins与historical receipt hash匹配；active residual源仍与frozen源逐字节相同。summary SHA256为 `c8aac6629d4fbd87eb59ff5c1005cfd2124a9bf5943a4e2fe474897b773f3358`；候选SHA256为 `7693c759ebdc82f53615d65e6c3f86adef24f312041f7470e63941a899a08b87`。
- **最小采用：**只采用这次import调整和explain_native前置guard，连同修正后的fixtures及持久回归；不变更默认dense_overlap policy、不添加registry/schema或cost allowance。新回归覆盖四rank正例、same-stage错rank、label/显式ordinal冲突、text与stored fields单边/双边缺错坐标、synthetic scopes保留、原ordered residual拒绝。先解决P2 fixture，随后跑现有residual suite及其native summarizer调用链。
- **验证限制：**本次缺坐标负例是对传入matcher的phase对象注入；不等于证明原始NVTX在进入analyzer之前的任意损坏都会保留到phase_ranges。历史full manifest drift仍存在；`accepted_policy=false`、`formal_timing_fidelity=false`不能改变。JSONL没有owned compute rows，不能据此给出compute duration、5%/10%数值PASS或Ticket10完成结论。

Read-only verification used `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -` with `PYTHONDONTWRITEBYTECODE=1` (Python3.12.13), local imports, in-memory AST function extraction and `sqlite3.connect(':memory:')`. No pytest or GPU workload was rerun by this reviewer. An initial isolated local_checks invocation omitted sqlite3 from its execution namespace and stopped with NameError; supplying that standard-library dependency completed the29-control check without changing any source or retained result.

Scope self-check (check-progress): both requested review slices delivered; findings concern Tickets09/10's active prerequisite/acceptance path. No new task scope, execution retry, policy relaxation or ticket-completion claim. Apply the two P2 corrections before treating either slice as a verified implementation milestone; fresh native inputs and current-source formal validation remain the executing lead's next steps.
