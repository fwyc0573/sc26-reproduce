# Phase M live GPU accounting — read-only sidecar

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Completed exact-name and complete personal RJob reads, recorded task GPU commitments and physical-accounting limits, and diagnosed the prior local receipt-discovery timeout without changing production code. |

## Result and authorization

This bounded sidecar implements the user's read-only request before Phase M formal submission. The only new repository file written is this report. All scripts and raw diagnostic output are under `/data/ycfeng/tmp/live-gpu-accounting-20261207`. No RJob was submitted, stopped, updated or deleted; no cloud volume, SSH fallback, other agent, CLI review, commit or push was used. The lead's integration, publication, production admission code and shared progress remain outside this write scope.

**Observed control-plane result:** at `2026-12-07T04:46:32.660681+00:00` (**December 7, 2026, 12:46:32 HKT**), this task has **0 nonterminal GPU RJobs / 0 GPU commitments** within the personal `i-fengyicheng`, namespace `shai-core` inventory. This zero comes from current API coverage and exact owner/replica verification, not from historical terminal receipts or a failed query.

**Personal account result:** one unrelated **Starting RJob requests 24 H200 GPUs**. Its actual physical active-GPU count is **UNKNOWN**, because a Stopped replica retains a running-container field and a direct Pod query is forbidden. Neither 24 requested GPUs nor an empty task count is reported as the personal account's physical utilization.

| Quantity | Observed result | Scope and evidence |
| --- | --- | --- |
| Current personal RJob inventory | 160 unique names and UIDs; 113 Succeeded, 46 Stopped, 1 Starting | Creator-filtered live CRD LIST; all 160 creator labels verified, no continuation and no query errors. |
| Current task owners retained by the API | 3: 2 Succeeded, 1 Stopped | All three have actual task source/entry-point markers; exact GET preserves each UID; complete replica LIST returns zero replicas for each. |
| Task nonterminal GPU commitments | **0** | The sole personal nonterminal owner is positively identified as a different workload. |
| Personal nonterminal GPU request | **24** | `exp-1204-205735-068901`: 3 replicas × 8 GPUs, H200, `step_main`, preemptible. |
| Personal physical active GPUs | **UNKNOWN** | Two Starting replicas are unbound; the third replica is Stopped on `gpu-h200-1094.lgcm.sh.istep.fun` but retains `state.running`; Pod LIST HTTP403. |

## Query method and coverage

Read `/data/ycfeng/codex-home/skills/stepmind-gpu-worker/SKILL.md` and the authoritative `/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md`, especially sections 2 and 6. Applied the `diagnosing-bugs` skill for targeted timing probes and the `check-progress` self-check below. Local reads use `steptron.utils.stepmind.get_rjob_client()` and its authenticated Python APIs after sourcing the runbook's existing personal environment initializer. Credential contents were not inspected, printed or archived; environment dumps and full RJob payload dumps were avoided.

Runtime: local host `kun-workspace-vgen2`, `/data/ycfeng/tmp/stepmind-env/bin/python` **3.10.6**, `brainpp` **2.8.6**, `kubernetes` **36.0.3**. Filesystem probes use `/usr/bin/python3` **3.10.6**. No GPU was allocated by these probes.

1. Extracted eight recent distinct exact job names from the last 180,000 characters of this task's existing `progress.md`. That file contains 352 historical names; the eight are anchors, not a claim that all historical jobs were queried. One anchor is an unrelated workload recorded by an older resource audit.
2. Queried each anchor first with `client.api.get_namespaced_custom_object(group=client.group, version=client.version, namespace=client.namespace, plural=client.plural, name=<exact-name>, _request_timeout=(5,12))`. No receipt discovery is on this path. Eight requests completed in 0.0066–0.0425 seconds each; four returned 404, four returned current objects.
3. Listed current personal objects using `client.api.list_namespaced_custom_object(..., plural=client.plural, label_selector="kubebrain.brainpp.cn/creator=i-fengyicheng", limit=500, _request_timeout=(5,20))`. The first list at `04:43:59.197362Z` returned 160 objects in **0.038156 s**, no continuation, resourceVersion `1763195466`. All creator labels matched; no duplicate names or UIDs.
4. Re-read every personal nonterminal owner by exact name. Queried its replicas with the SDK constant `brainpp.rjob.struct.label_rjobname` (`rjob.brainpp.cn/rjob-name`) and checked owner name/UID on all three replicas. The job's UID is `80b09e7d-df93-44f5-af98-130b377c07a3`.
5. Checked the nonterminal job's real task specification: H200, `step_main`, 3 × 8 GPUs; command script paths point to `/data/ycfeng/sota-engine/RL/.worktrees/mopd-elastic-shared/tests/manual/mopd/{run_on_rjob.py,validate_run_inputs.py}`. This is positive evidence of a different workload, not merely failure to find a Phase M marker. No secret-bearing env/command payload is copied to the report.
6. Exact task owners and their replica lists were rechecked. A final personal LIST at `04:46:32.660681Z`, resourceVersion `1763203805`, again returned the same 160 name/UID pairs, no continuation, all creators matching, and exactly the same single unrelated Starting owner. Both lists are current snapshots, not a guarantee against jobs created after the final query.

| Exact anchor | Current result | Requested GPUs in object | Classification |
| --- | --- | ---: | --- |
| `exp-1128-192348-816879` | HTTP 404 | UNKNOWN | no task markers / absent |
| `exp-1128-193049-445034` | HTTP 404 | UNKNOWN | no task markers / absent |
| `exp-1129-052420-527215` | HTTP 404 | UNKNOWN | no task markers / absent |
| `exp-1129-055504-721295` | HTTP 404 | UNKNOWN | no task markers / absent |
| `exp-1202-150811-760082` | Succeeded | 32 | no task markers / absent |
| `exp-1202-170524-902198` | Succeeded | 8 | task source markers |
| `exp-1203-163835-999870` | Stopped | 8 | task source markers |
| `exp-1203-190149-672917` | Succeeded | 8 | task source markers |

The three current task owner UIDs are `9bcf5b65-4d42-4470-ab9f-fd7e78e8c69b`, `d8d45432-2e91-4485-a16d-fcb476f6c794`, and `f9621a3c-13f6-4483-9069-e638d91a4ecc`, respectively for `exp-1202-170524-902198`, `exp-1203-163835-999870`, and `exp-1203-190149-672917`. All exact creator labels are `i-fengyicheng`. Historical 404s establish only that those exact objects are absent from this API; they do not establish success, a stop cause or retention policy.

## Prior 180-second timeout: observations and diagnosis

The user's reported stack stopped inside a historical roughly 512 KiB receipt read in the cp2-observer worktree, before any exact-job query. The retained `/data/ycfeng/tmp/trace-fidelity-q6-20261207/live_jobs.log` contains only Paramiko deprecation warnings; it does not retain the original stack or exact blocked file name. The following findings separate observed behavior from inference.

- `audit_live_jobs.py` invokes `admission.repository()` and then `audit_jobs()`. `repository()` enumerates 28 Git worktree roots. `audit_jobs()` first calls `inventory(directories)`; only after that returns does it start `reader(client, name, ...)` requests.
- `inventory()` recursively walks every `*.json` in every task directory, performs unbounded `Path.read_text()` before even checking for the text `"gpu"`, then parses the whole matching document. It neither selects submission receipts first nor applies a per-file deadline. Thus a historical local read can prevent every live-platform query. This ordering and missing bound are directly observed in source; no production source was modified.
- Three falsifiable possibilities were considered: cumulative whole-inventory work, a transient individual read/storage stall, and JSON parsing cost. Only the named observer directory and three exact receipts were probed; the all-worktree inventory was not rerun.

| Exact historical sample | Bytes | Read time | JSON parse time |
| --- | ---: | ---: | ---: |
| `target_dense_timing_submission_20261119formal_rank0.json` | 514,511 | 0.000853 s | 0.001896 s |
| `target_dense_te_cp2_native_inputs_submission_20261125cp2inputs_pilot2.json` | 466,482 | 0.000527 s | 0.001477 s |
| `target_qwen_expert_replicas_timing_submission_20261120qwenformal3_rank0.json` | 519,444 | 0.000667 s | 0.001592 s |

A single-directory call to the real `admission.inventory([<cp2-observer task directory>])`, using scratch-only read timing, completed in **0.338854 s**, read **1,343 JSON files / 128,075,907 text bytes**, found 168 historical owners and zero receipt blockers, and made **zero platform queries**. Total measured read time was **0.094446 s** with no read longer than 50 ms. A nonrecursive metadata inspection counted 1,297 top-level JSON files / 127,295,522 bytes. `findmnt -T <observer worktree> -o TARGET,SOURCE,FSTYPE` reported `/data /dev/rbd1 xfs`; this is not evidence of an NFS fault.

**Diagnosis:** the original discovery path has a confirmed unbounded local-I/O dependency before live queries. The 180-second incident itself did **not** reproduce in this bounded sample. Neither a persistent single-file read problem nor expensive JSON parsing was observed here. Cumulative scans across other worktrees and transient storage/scheduling contention remain possible, unproven causes. The exact previous blocked pathname, contemporaneous per-file timing and OS I/O-wait trace are missing. No specific RBD, NFS, CPU or platform failure is asserted. Direct personal LIST/exact GET bypassed the local discovery dependency and successfully established the live snapshot.

## Exact commands and validation

Working directory for the three authenticated query commands: `/data/ycfeng/steptron`; shell `/bin/bash`, login disabled. The existing initializer loads personal credentials only into the process and configures the approved proxy route. Scripts use GET/LIST only, with explicit API timeouts and an outer 60-second bound.

```bash
set -e
set +x
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
timeout 60s "$STEPMIND_PYTHON" /data/ycfeng/tmp/live-gpu-accounting-20261207/query_live_jobs.py > /data/ycfeng/tmp/live-gpu-accounting-20261207/live-query.log 2>&1
```

Result: **exit 0 / PASS**; eight exact anchors, complete 160-object personal list, one exact nonterminal owner and three bound replicas. Query window `04:43:59.103758Z–04:43:59.212514Z`.

```bash
set -e
set +x
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
timeout 60s "$STEPMIND_PYTHON" /data/ycfeng/tmp/live-gpu-accounting-20261207/verify_live_identity.py > /data/ycfeng/tmp/live-gpu-accounting-20261207/live-identity.log 2>&1
```

Result: **exit 0**; unrelated H200 identity and all three replica owner UIDs verified. Physical accounting **BLOCKED/UNKNOWN**, with direct Pod LIST returning **HTTP403 ForbiddenException**; the query error is retained, not converted to an empty Pod list. Query window `04:45:10.343168Z–04:45:10.508728Z`.

```bash
set -e
set +x
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
timeout 60s "$STEPMIND_PYTHON" /data/ycfeng/tmp/live-gpu-accounting-20261207/verify_task_coverage.py > /data/ycfeng/tmp/live-gpu-accounting-20261207/task-coverage.log 2>&1
```

Result: **exit 0 / PASS** for the stated task control-plane scope; three task owners are terminal with empty complete replica lists, unrelated Starting owner unchanged, refreshed 160-object inventory identical by name/UID. Query window `04:46:32.458616Z–04:46:32.660982Z`.

Filesystem commands ran from `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`:

```bash
timeout 20s /usr/bin/python3 /data/ycfeng/tmp/live-gpu-accounting-20261207/probe_receipt_io.py > /data/ycfeng/tmp/live-gpu-accounting-20261207/receipt-io.log 2>&1
PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity PYTHONDONTWRITEBYTECODE=1 timeout 20s /usr/bin/python3 /data/ycfeng/tmp/live-gpu-accounting-20261207/probe_inventory_observer.py > /data/ycfeng/tmp/live-gpu-accounting-20261207/observer-inventory.log 2>&1
findmnt -T /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-observer -o TARGET,SOURCE,FSTYPE
```

All three commands exited **0**. The bounded directory probe completed; it did not reproduce the prior stall. Its 50 ms reporting threshold is diagnostic instrumentation, not a production admission policy.

An offline assertion pass over `live-snapshot.json`, `live-identity.json` and `task-coverage.json` checked completeness, creator labels, unique names/UIDs, exact anchor responses, final-list identity, terminal task owners/empty replicas, the 24-GPU H200 specification and the preserved HTTP403. It returned **passed=true**, written to `validation.json`. No unit suite, GPU execution or formal fidelity claim is required or implied by this read-only accounting task.

Scratch artifacts below are redacted/selected fields only. The scripts and outputs are retained for reproduction; no raw secret-bearing RJob/env payload was written.

| Scratch file (under `/data/ycfeng/tmp/live-gpu-accounting-20261207`) | SHA-256 |
| --- | --- |
| `known-task-jobs.json` | `625c2187c105a72d2fb0f6ce30f234f1e626cd5f20f9f8d3ec500e70059112e2` |
| `query_live_jobs.py` | `8aaff627927013f99c058eceb8f9d97350510df0e8ed5c3e9b5cb4cff0a5314f` |
| `live-snapshot.json` | `7f87b95eb73874aad9bc9d5d2790d61e5be472c3bf955cdb2f001073d35ca93a` |
| `live-query.log` | `c816f5e45713f813c0df0a27552cf3b5a72c8d422b2d606eea70247844d4c804` |
| `verify_live_identity.py` | `8381b22b13ebc43f966bbe5138b10000fd79cc83284bf736e2f72b7201f0e02d` |
| `live-identity.json` | `4594763f365f7720a363d5575d1784efe78f05cecb4b8d0fe4593734da183f9a` |
| `verify_task_coverage.py` | `c9b4904a215a638465272953223132faac99d4131299c91a705aa91b540b50f3` |
| `task-coverage.json` | `4d295cf48ccba280bfd12e9e0807ebcfa3ae161fef1425311141b8dd13e524e1` |
| `probe_receipt_io.py` | `a601633d181abe3a5a26602d9f8e792f260d58aa2ce47ee4684e06f9cd63739f` |
| `receipt-io.json` | `0e175decd75c7ce382c7d6e9a39819505dba53b483caebd712e298231c6055fe` |
| `probe_inventory_observer.py` | `b03028f1c648fb8ed9e3ef73791473e19f7644cbc1183380d93d0ead171b8764` |
| `observer-inventory.json` | `6de90f263848bbd98c481d66156b798ecfb9152a97306710fa3549c91adfead9` |
| `validation.json` | `bf83ac00287949815212e587e5f3161ee099377976c734fad5f82a9a090edd4d` |

Production source identities inspected, not edited:

| Path (relative to shared worktree) | SHA-256 at inspection |
| --- | --- |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | `8288ab524fef4c949e59da8991628c8937d9e2dd36d4f92a70a35723bdc5fb0e` |
| `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py` | `5beb2de68d859e890dd37625adc45e9ac238e6b555e2134dcc5d662f621e5c80` |

## Limits and formal-submission handoff

- Coverage is the complete current RJob list for personal `i-fengyicheng` in **`shai-core`**, plus exact owner and replica checks described above. It does not cover other namespaces, other identities, deleted historical objects, or orphan physical Pods no longer represented by current RJobs.
- This task's current control-plane GPU commitments are verified as **0** at the final timestamp. Personal physical GPU occupancy remains **UNKNOWN**. Resolving it needs an authorized current Pod/container or node-allocation read for the unrelated H200 replica; this account's Pod LIST returned 403. No permission escalation, SSH substitute or RJob control was attempted.
- This sidecar deliberately does not recursively inspect all worktrees for local reservations or launchers that have not yet created an RJob. Therefore it does not certify the absence of an outstanding local reservation, and its report is not a replacement for the existing admission lock, reservation reconciliation or staged authorization. Submission must use a fresh accounting result in its own serialized admission window; this snapshot does not reserve GPUs or bypass a refusal.
- The original 180-second stall's exact OS/storage cause remains unverified. Its original exact file name and contemporaneous I/O/scheduling trace would be needed to distinguish a transient read from another-worktree cumulative scan. This bounded pass stops after the supported accounting and diagnosis; no source repair or all-worktree retry is performed.

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 2｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 定点检查原 discovery 路径与 I/O | PASS | 确认平台 query 前的无界 JSON 扫描；单目录实测 0.338854 s，未复现 180 s。 |
| exact IDs 与完整个人任务清单核算 | PASS | 两次 160-object 清单一致；本任务三个终态 owners 均无 replicas。 |
| 只读报告与可复验 artifacts | PASS | 精确命令、结果、UID、hash 和 coverage 已保留；只写指定报告与 scratch。 |
| 个人账号物理 active GPU 总量 | BLOCKED | unrelated H200 replica 状态矛盾，Pod 查询 HTTP403。 |
| 原 180 s 事件的精确存储/调度根因 | BLOCKED | 原 exact path 和同期 I/O trace 缺失，本轮未复现。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次只读 accounting sidecar 开始至最终快照｜**当前前沿：** 向主线交付有 coverage 的 task GPU 计数。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 五个小型 scratch probes 直接核算或区分 I/O/状态疑点，未扩展生产工具。 |
| D2 细节反复重试 | CLEAR | 一次定点目录 probe；未重跑全 worktree 扫描或反复追查未知物理状态。 |
| D3 支线问题修补 | CLEAR | 未修改无关 workload 或代码，403 和旧状态明确留作局限。 |
| D4 可并行任务停滞 | CLEAR | 只写本报告，主线集成测试/push 可并行。 |
| D5 超范围镀金 | CLEAR | 未添加生产 admission API、policy、fallback 或新 registry。 |
| D6 分析空转 | CLEAR | 已产出两次实际平台快照、exact queries 与实测 I/O 结果。 |
| D7 路线违背 | CLEAR | 无提交/停止/修改 RJob，无 secret 输出，无其他 repo 编辑。 |

**文档检查：** S1–S6 在本次明确只读范围内未发现明显缺陷；未据此关闭 Phase M 的 formal tickets。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**

1. 主线使用本报告确认的 task/control-plane scope，正式 submit 时在自己的 admission window 刷新 live accounting，并保留本地 reservation 检查；完成标志为同一窗口内无未知 commitment。
2. 若后续确需个人账号物理总量，取得对 exact H200 replica 的授权 Pod/container read；完成标志为冲突状态由当前证据消解，不能用 terminal 字段猜零。
3. 原 I/O 根因仅在取得旧 exact path 与同期 trace 后继续定点调查；此次不再扫描所有 worktrees。

## 4. 最值得关注的 3 点

1. 本任务在最终完整个人清单内为 0 个非终态 GPU RJobs；这是有 UID 和 replica coverage 的平台观察。
2. 个人账号仍有另一个 24-H200 Starting request，物理占用因旧状态冲突和 Pod403 保持 UNKNOWN。
3. 原 audit 的本地无界扫描会阻塞 live query；本轮定点 I/O 正常，不能编造原 180 s 的磁盘根因或用快照替代正式 admission。
