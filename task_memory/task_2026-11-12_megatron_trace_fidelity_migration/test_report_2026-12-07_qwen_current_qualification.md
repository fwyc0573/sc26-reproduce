# Current-source Qwen operand CPU qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Launched two current-source CPU qualifications of unchanged original Qwen operands; recorded preflight, exact input hashes, resource/mount identity and live-state limits. |

## Result and scope

Two new CPU-only qualification jobs are submitted. At 2026-12-07 13:30:55–56 HKT, expert_replicas is Running and tensor_parallel is Starting with a node assigned. Neither has a final qualification verdict yet. The B.4 GPU job remains Starting and unbound. No GPU was allocated for this qualification work.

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
