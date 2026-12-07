# Current-source Qwen operand CPU qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Both completedchildreports independently pass37/37contentchecks; originalexpertandTPwrapperFAILs remain, with exactTPRCA and successfulcontent-only diagnostic route kept separate. |
| 2026-12-07 | Launched two current-source CPU qualifications of unchanged original Qwen operands; recorded preflight, exact input hashes, resource/mount identity and live-state limits. |

## Result and scope

Latest result: both child CPU qualification reports completed and independently pass37/37 content checks. Both original wrapper/platform results remain Failed/exit1 because their broad source maps changed outside the inspected actual qualifier closure. Disposition is QUALIFIED_CONTENT_ONLY, fresh_qualification_release_asserted=false. This does not replace either original FAIL or establish timing fidelity. Earlier running-state observations below are historical. B.4 functional/offline smoke subsequently completed as Ticket11, with formal_timing_fidelity=false. These CPU qualification jobs allocated no GPUs.

The old Qwen qualification reports pin three source files that have changed at their original paths. They are retained unchanged. The current qualifier fully rechecks original initialization, pipeline, MoE, parallel collectives and reduction operands before publishing a new report. This is CPU content verification, not native GPU recapture or numerical fidelity acceptance. The wrapper checks actual original business bytes before invoking the existing qualifier, and checks its frozen current source before and after execution.

## Exact inputs and prepared execution

| Case | Original business SHA256 | Current sources | Job / UID |
| --- | --- | --- | --- |
| expert_replicas | 2e729bc7b2e1ac474b688cd174ad18cc5b51f98822f534a44f8ff8e63d384384 | 1724 pins | exp-1207-133011-073554 / 2ed23078-feed-4338-b4b3-babc8270f779 |
| tensor_parallel | 04ac0aeb4dbc30130a5b188320159fe2a02b5a8adcf57ea8afbc94f92f14a23c | 1723 pins | exp-1207-133011-221429 / 3694cc34-3a61-434c-a2e7-ab338868b675 |

Read-only SSH verified both exact cloud business files as i-fengyicheng under /mnt/ws-jfs/ycfeng; they match the local original business hashes. expert business has 78,357 bytes and the TP-only business has 39,948 bytes. Both report complete 8-rank, 15-step native inputs. No tensor-content scan occurred during this cheap identity preflight; the new CPU qualifier performs the required full checks.

Each job requests 0 GPU / 16 CPU / 64 GB, codesign, one replica, the pinned b7072775 company image, and local NFS 100.96.128.195:/data/ycfeng:/data/ycfeng. The personal Python API confirmed creator=i-fengyicheng, zero GPU in the actual resource requests/limits, image and local mount. The expert worker started on cpu-0131; TP was creating its container on gpu-h800-0084 with zero requested GPUs. Node type does not change its resource request.

Exact commands are frozen in each *_refresh_plan.json as qualification_command and worker_command. Each uses /data/ycfeng/envs/megatron-core020-cu130/bin/python and the existing qualify_target_qwen_operands.py, original native directory, 16 threads and chunk_elements=1048576. expert additionally binds the unchanged original ring hypothesis b4cdfdd2aad81d5cf937ce3306c2f1457fa9980e713692f40b434c75f96f5692. New reports and refresh.json are written exclusively to the distinct personal cloud directories named in those plans. Old qualification files are never overwritten.

The task-local wrapper and launcher are /data/ycfeng/tmp/phase-m-qwen-qualification-20261207/{worker.py,launch_cpu.py}, frozen in both source maps. They use the existing spawn_tasks -> StepMind Python RJobBackend and native RJobWorkers wait lifecycle; no external CLI submission or alternate host mount. The wrapper exists because the historical qualification submitter first requires unchanged historical harness sources; requalifying changed sources needs current-source evidence rather than rewriting those old pins.

## Commands, observations and limits

CPU import preflight:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B - <<'PYCPU'
import sys, torch
import qualify_target_qwen_operands as qualifier
print(sys.version.split()[0], torch.__version__, qualifier.__file__)
PYCPU
```

Observed: Python3.12.13, Torch2.11.0+cu130 and the current checkout qualifier imported successfully. No conda activation. Both wrappers parse successfully, and actual source readback matched all 1,724 / 1,723 pins before submission. The unpublished launcher preparation was corrected to retain only selected safe platform fields, then both unsubmitted plans were sealed before any receipt or job existed. No running source was rehashed to hide drift.

For each case, after the runbook personal-auth initialization:

```bash
export PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/steptron
export PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM
/data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/phase-m-qwen-qualification-20261207/launch_cpu.py ABSOLUTE_REFRESH_PLAN_PATH
```

Launcher interpreter is Python3.10.6. Live launcher sessions are expert1714 and TP56149; retain them through terminal state. Raw local logs are expert-launch.log / tp-launch.log and the selected platform snapshot is platform-latest.json in that same scratch directory. GPU launcher69769 remains unchanged.

| Check | Passing condition | Actual at this checkpoint | Result |
| --- | --- | --- | --- |
| CPU imports / frozen sources | Required imports work; exact current sources match | Imports passed;1,724/1,723pins match | PASS |
| Cloud business identity | Matches original local immutable business | Both exact hashes match | PASS |
| Platform identity / resources | Personal owner, pinned image, correct local NFS,0GPU | Both confirmed in exact live job objects | PASS |
| Full operand content qualification | passed=true,execution_completed=true,8ranks,15steps,120rank-steps,all original identities exact | Workers have no final report yet | IN-PROGRESS |
| Terminal release | Succeeded,all containers exit0,restart0,source unchanged | Not terminal | IN-PROGRESS |

No predicted/actual timing pair exists in this step; absolute/relative simulation error is not applicable. These jobs neither populate 128 operational bounds nor close Ticket09, Ticket10, MG or a Phase C ticket.


## Running-state checkpoint

At2026-12-07 13:38:23HKT both exact CPU owners wereRunning with restart0 and actual imageID b7072775. At13:40:12–14HKT both remainedRunning; logs show both have passed initial-state checks for all8 ranks and have moved into per-rank/per-step MoE operand checks. These partial log observations do not establish full120-rank-step qualification, reductions or terminal success.

The broad reachable source manifests also retain the pre-existing local context_readiness.py digest. That dirty Phase C file has not been edited or staged in this continuation. These manifests identify actual local bytes; the recorded source_commit alone does not claim a clean Git tree or reproduce the pre-existing uncommitted file. Direct qualifier source identities and original input hashes remain separately recorded. MG must audit relevant shared code and commit provenance before formal source freeze; no formal acceptance is inferred from this CPU checkpoint.


At 2026-12-07T05:44:55.731101+00:00 (UTC), exact personal API inspection again confirmed both CPU owners Running, restart0 and pinned image. Both logs contain all8 initial-state PASS markers and MoE checks into rank3; this is still partial content evidence, with no final report or terminal release. The B.4 owner remained Starting/Unschedulable with no node. A transient inspection-only Python TypeError occurred while serializing the log Response object; reading response.json() corrected the inspector without touching jobs or frozen worker code.

## Expert terminal content audit — 2026-12-07

**QUALIFIED_CONTENT_ONLY: expert local publication and content audit PASS; original wrapper remains FAIL.** This subsection supersedes the earlier expert running-state observations only. No TP content or platform state was queried. Original job `exp-1207-133011-073554` / UID `2ed23078-feed-4338-b4b3-babc8270f779` terminated at2026-12-07 15:08:39HKT, as preserved in its original local receipt: Failed, container exit1, restart0. The child qualifier returned0; refresh.json retains passed=false, execution_completed=false and source_hashes_unchanged=false. These verdicts and original maps were not edited.

Both plan-specified local files are present. Worker-recorded cloud/local qualification digests equal the independently recomputed local digest. One bounded, read-only `ssh shai-ycfeng` probe confirmed SSH identity `i-fengyicheng` and hashed only the exact cloud qualification.json, refresh.json and original native business.json, in1MiBchunks with unchanged before/after stat. All three match their local counterparts:

| Artifact | Bytes | Exact SHA256 |
| --- | --- | --- |
| Qualification / cloud qualification.json | 11,716,958 | `03ed45751dc2736fb25dc50c6889e2bbf62d0c94ee0d06ae915caf90bad07979` |
| Wrapper business / cloud refresh.json | 293,289 | `ba7b888609b8538f9a620fbf55831a8e7894f1fbf1e9218f226af794c4944d7b` |
| Original native business.json | 78,357 | `2e729bc7b2e1ac474b688cd174ad18cc5b51f98822f534a44f8ff8e63d384384` |

Plan: `target_qwen_expert_replicas_qualification_20261207m1qualification1_refresh_plan.json`; immutable plan SHA256 `f35f7c778603b869c552961c5e3ea83f50ef29619ba51c7add29fecbe908e3e4`. Exact local reports are `target_qwen_expert_replicas_qualification_20261207m1qualification1.json` and `target_qwen_expert_replicas_qualification_20261207m1qualification1_refresh_business.json`. Cloud qualification/refresh root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_qualification_20261207m1qualification1`; original business: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_20261117x/business.json`. SSH paths replace `/mnt/codesign-exp/ycfeng` with `/mnt/ws-jfs/ycfeng`.

| Audited content | Actual result |
| --- | --- |
| Producer completion and coordinate matrix | passed=true;execution_completed=true;8ranks x15steps=120ranksteps; exact grids verified |
| Initialization | 8/8ranks; model/optimizer/RNG/scheduler exact |
| Pipeline | 960/960exact;480activation+480grad; all8microbatches at each rankstep, correct peer/kind |
| MoE | 120/120snapshots;48records each,5,760total; forward identities exact and backward operand layouts checked |
| Parallel | 40,320/40,320input-only outputs exact;336unique consecutive ordinals per rankstep;5,760all_gather+34,560all_to_all |
| Reductions | 1,776/1,776original inputs and completed outputs exact; all15steps and120member/rankstep coordinates covered |
| Fixed arithmetic | 30fixed-ring buffer calls across all15steps match the original ring settings; three scalar groups each retain one tree across all15steps |
| Producer identity | Original native business, ring hypothesis,4outer source pins and2nested parallel source pins match |
| Actual closure | 15/15match `/data/ycfeng/tmp/phase-m-qualifier-closure-before-fixes-20261207.json`, including10local modules, nested hash-only dependency, wrapper, launcher and both original plans |
| Bounded audit checks | 37/37PASS; no tensor replay or qualification rerun |

The exact original1724-pin expert map was checked without resealing:1718match and6drift. Changed paths are prepare_target_dense_timing.py, submit_target_native_timing.py, submit_target_overlap_operands.py, target_dense_residuals.py, target_timing_admission.py and target_timing_resource_approvals.py. The independent closure review and unchanged actual non-overlap qualifier call paths exclude these six from executed content code; each original/observed hash is retained in the independent JSON. Broad-map source PASS is false and stays false. Receipt freeze_released=true is a launcher lifecycle flag, not a fresh qualification/source release.

The embedded historical ring hypothesis still says all_step_qualification=pending; it was copied unchanged. This run separately records all completed reduction outputs and the actual fixed-ring checks above. No historical hypothesis or release was rewritten to change that text.

Independent content disposition: `target_qwen_expert_replicas_qualification_20261207m1qualification1_content_disposition.json` (18459bytes), SHA256 `963e66ca80eb2a4664efce0df45ed71cf14bc853635df7d16d03d3bc187a0e85`. It binds the exact plan/receipt/business/report hashes,37checks,actual closure, six broad-map drifts and the observed cloud stat/digests. Audit interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -` (Python3.12.13), scoped with `timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G`; producer reports Torch2.11.0+cu130,16threads,chunk_elements1048576. The exact SSH command prefix was `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -'` with an inline hashlib/stat script restricted to the three paths above. No platform client or CLI was invoked.

Check-progress self-check: the explicitly assigned expert publication/content/digest/closure audit is complete; no extra inventory, source repair, retry or job action was needed. The next action is Lead review of content-only consumption and the separately owned platform RCA. `fresh_qualification_release_asserted=false`, `formal_timing_fidelity=false` and `overlap_readiness_asserted=false`; this audit does not close Ticket09/10/MG or prove current overlap bucket readiness. Original tensors were not reloaded by this auditor; this is verification of the completed producer evidence and its writer/import closure. Residual production source remains frozen. Only this expert subsection and the new independent disposition JSON were written; original maps, reports, receipts, releases, actual closure and TP inputs remain unchanged. No commit or push.


## Lead exact-owner failure RCA

The exact personal API collector binds RJob2ed23078-feed-4338-b4b3-babc8270f779 to replica a31a0d4b-8b7b-4620-bf9a-ff1b8dd39858 on cpu-0131. Container finished at07:08:39UTC/15:08:39HKT with exit1/restart0; platform finished Failed at07:08:42UTC. The original refresh business explicitly records child returncode0, equal cloud/local qualification digests, source_hashes_unchanged=false and wrapper passed/execution_completed=false. The unchanged wrapper code returns1 on precisely that condition after a successful child. Thus the direct application failure is the broad source-manifest check; it is not a failed native reduction or incomplete child. Source-related wrapper FAIL stays preserved alongside the independently audited content result.

Collector completed six of eight query sources. Exact three-minute incident window07:07–07:10UTC returned635rows, limit3000, has_more=false; final row is ExitCode=1 at15:08:39HKT. Historical RJob events returned one startup event and replica events zero, complete pagination; both live Event lists were empty. Existing DeepScan count0. Both all-operation audit requests reached30-second ReadTimeout and were not retried. Stop actor/reason/request time remain UNKNOWN; Some critical tasks failed is later cleanup, not a manual-stop initiating reason. No positive OOM/preemption evidence was returned; empty or failed queries do not prove absence. No job stop, replacement, new DeepScan or deeper log request occurred.

Exact executed command after the documented personal rjob_env.sh initialization, with Python3.10.6/BrainPP2.8.6:

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1207-133011-073554 --replica exp-1207-133011-073554-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-12-07T07:07:00Z --end 2026-12-07T07:10:00Z --timeout 30 --output /data/ycfeng/tmp/rca-exp-1207-133011-073554 > /data/ycfeng/tmp/rca-exp-1207-133011-073554-collector.log 2>&1
```

Collector exit1 means incomplete query coverage; it does not change the independently observed child/content or wrapper verdicts. Selected exact-object evidence is target_qwen_expert_replicas_qualification_20261207m1qualification1_rca.json. Raw responses remain in the named scratch directory.


## Tensor-parallel terminal content audit and RCA

**QUALIFIED_CONTENT_ONLY —37/37 independent checks PASS; original wrapper FAIL preserved.** Owner exp-1207-133011-221429/UID3694cc34-3a61-434c-a2e7-ab338868b675, replica exp-1207-133011-221429-cfcd2084/UID2c359a5a-6b99-4fb5-882f-2f362b1c8e07. Container exit1/restart0 at15:45:08HKT; original launcher56149 later returned1. Child exit0 published complete qualification. RCA establishes the wrapper post-child source check as the application exit cause. Six of eight platform queries returned; both audits timed out once, without retry. Manual-stop actor/reason remain UNKNOWN; creator is not substituted for either.

Actual content:8 initialization states,120 rank-steps,960 pipeline operands,120 MoE snapshots/5,760 records,107,640 parallel outputs and3,993 group reductions expanding to8,236 member-rank calls. Complete rank/step/ordinal grids and source binding were checked. Actual qualifier closure15/15 and nested pins match. The original1,723-pin broad map remains failed, with six changed files outside the inspected non-overlap execution closure. No reseal, qualification rerun, stop or relaunch occurred.

Exact qualification SHA256: `6ed7d5bd9ba74dd559c3a162353d422a234cf4afdee18ea3720b6186fc84be10` (30,694,776 bytes). Wrapper business SHA: `bc1b4877c39471c0cdfe493a364791c801f0aa9dd0ee49c50bf0372b8cce332b`. Native business SHA: `04ac0aeb4dbc30130a5b188320159fe2a02b5a8adcf57ea8afbc94f92f14a23c`. Independent cloud/local hashes match, with stable before/after stats. Preserve the large qualification JSON locally/cloud; publish the compact disposition and RCA.

See review_2026-12-07_tensor_parallel_qualification_content.md for all37 checks, exact commands and content limits. See test_report_2026-12-07_qwen_tensor_parallel_qualification_failure_rca.md for the application timeline and platform query coverage. The existing diagnostic adapter can bind this fresh report directly while preserving the original successful owner provenance and fresh release=false. Automatic admission, strict execution and formal gates still apply; the ordinary formal planner has not passed. No predicted/actual simulation pair exists, so absolute/relative error is not applicable.
