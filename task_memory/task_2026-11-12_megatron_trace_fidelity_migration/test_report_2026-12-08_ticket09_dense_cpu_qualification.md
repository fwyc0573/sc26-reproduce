# Ticket09 prepared Dense CPU qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Recorded exact input preflight and ongoing standard SDK admission; actual CPU execution remains pending. |

## Scope and environment

Existing isolated worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-dense-inputs`; branch `trace-fidelity-dense-inputs`; starting HEAD `032ce96`. Only task evidence/documentation is changed. The supplied native files and1855-pin qualification plan remain immutable. This continuation requests one0GPU/16CPU/64GB codesign worker through local personal `i-fengyicheng` StepMind Python RJobBackend. It performs no GPU/native recapture, production edit or cc-review.

Project interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13. SDK interpreter: `/data/ycfeng/tmp/stepmind-env/bin/python`; actual SDK version is recorded in the serialized-resource evidence. No conda activation. Current local date: December8,2026, Asia/Hong_Kong. Local raw logs: `/data/ycfeng/tmp/ticket09-dense-cpu-qualification-20261208/`.

Required skill/runbook read before platform operations: `/data/ycfeng/codex-home/skills/stepmind-gpu-worker/SKILL.md` and `/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md`. Existing personal setup is sourced, with credentials neither printed nor archived.

## Exact inputs and passing conditions

Frozen plan: `target_dense_operand_qualification_plan_20261207flags1.json`; SHA256 `7c6a1facdb0a3098cf3b389cd4806d47f30fcdd3614da50893f71712a36ebcd7`. Case `dense`, full15-step native/operand marker `20261207flags1`. The existing `--recording-marker` option selects two-step CP recording and is intentionally not supplied to this full Dense plan.

Native business digest: `95452154bef2a63ca04cd16cee672bcc88c8bbfc76578ad9b8a93ac8e02b12e9`. CPU argument report digest: `993bfc990afbc78f35a15b3cee55d8d483c08803b0ec14ede1cd61adcf8e4c96`. Actual cloud source: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_20261207flags1`; read-only metadata inspection through `ssh shai-ycfeng` uses the corresponding `/mnt/ws-jfs/ycfeng/...` directory. No remote submission or remote mount source is used.

| Check | Expected / passing condition | Observed | Result |
| --- | --- | --- | --- |
| Frozen qualification inputs | All1855 original pins current | 1855/1855 MATCH | PASS |
| Native sources | All1848 original pins current | 1848/1848 MATCH | PASS |
| CPU argv sources | All1661 original pins current | 1661/1661 MATCH | PASS |
| Native business and argument identity | Exact frozen SHA256s and original native release binding | Local/cloud business digest and verified/native release evidence agree | PASS |
| Actual rank audit digests | Four published report hashes equal actual raw bytes | 4/4 MATCH | PASS |
| Actual dataloader flags | Valid source send and identical receive on all ranks | Sent/received `[1,1,1]` on4 ranks, checked by unchanged `qualify_dataloader_flags` | PASS |
| Actual native work window |4ranks x15 iterations0–14; each4F/4B/1finalization/1optimizer |60rank-steps; full work counters match | PASS |
| Output uniqueness before submission | Qualification report/submission/cloud directory absent | All three absent | PASS |
| Saved native release | Exact owner, UID, Succeeded/exit0/released | Original owner exp-1207-155550-430928 and UIDbb2da58e-6abb-4283-b80c-812020219f8c retained | PASS |
| New exact native API observation | Record exact returned status separately from historical absence | At02:32:57Z API200, same UID, Succeeded, creatori-fengyicheng | PASS |
| SDK resource/mount serialization and admission |0GPU/16CPU/64000Mi/1replica, expected company image, codesign personal cloud mount, unchanged admission | In progress | PENDING |
| Actual CPU qualification |4 initial states,60rank-steps; all input-only reductions/pipeline operands exact | Not yet run | PENDING |
| New CPU terminal/source release | Successful worker/platform, exit0/restart0,1855 original pins unchanged | Not yet available | PENDING |

Native summary contains814 rank-level reduction records (106,106,301,301 by rank) and240 pipeline receive operands (60per rank). Reading the original60 reduction manifests and applying the existing minimum-member ownership rule derives572 unique reconstructed collectives, covering814 participant records. These are expected native inventories, not claims that the CPU qualifier has already checked them. The expected qualifier `input_only_reductions` is572.

## Commands and retained evidence

The exact personal initialization and actual SDK dry-run entry are:

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-dense-inputs
set -euo pipefail
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export PYTHONPATH=/data/ycfeng/steptron:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-dense-inputs/tests/integration/megatron_fidelity
```

In the sourced SDK Python process, the unchanged entry called is `execute(plan, True, ResourceConfig, RJob, Task, RJobWorkers, spawn_tasks, get_rjob_client())`, with `plan = json.loads(Path("task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_qualification_plan_20261207flags1.json").read_text())`. It performs actual source/digest verification, the original `account_gpus` across worktrees, and actual SDK serialization. Its output is `sdk_dry_run.log`. Only allowlisted template/resource fields are retained in repository evidence; full secret-bearing API payloads are not archived.

The actual execution command, after that preflight and standard admission pass, is:

```bash
"$STEPMIND_PYTHON" -u tests/integration/megatron_fidelity/submit_target_dense_overlap_qualification.py \
  --case dense \
  --plan task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_qualification_plan_20261207flags1.json
```

No preparation, marker substitution, source resnapshot, admission bypass or duplicate worker is permitted. The existing executor repeats its current-source and admission checks before creating its exclusive receipt and spawning the worker; its launcher must remain alive through terminal/release.

`target_dense_operand_qualification_preflight_20261208flags1.json` retains checked timestamps, exact plan/input digests, actual native rank metadata and interpreter identity. `target_dense_operand_native_owner_query_20261208flags1.json` records the new exact API200 independently. The prior user-reported API404 and original Succeeded release are not overwritten or conflated.

Initial inspection errors are preserved in `inspection_errors.txt`: the shell had no unqualified `python`; two inspection field guesses used `ordinal` then `step`, whereas the actual audit uses `iteration`; an empty intermediate metadata read raised JSONDecodeError. These are inspection errors, not workload failures. The actual schema was inspected, fields corrected and all four real rank checks completed. Existing production validators and frozen inputs were unchanged. The standard SDK dry-run has not been restarted.

## Verification limits

This assignment can establish exact CPU input/reduction/pipeline reconstruction and source/terminal release only. It cannot establish strict GPU replay, fake/native timing,5% compute or10% end-to-end fidelity, Ticket09 completion, MG, or Phase C readiness. No timing comparison is performed; predicted/actual milliseconds and absolute/relative timing errors are not applicable. A current native API read is recorded by exact UID and timestamp, independently of historical query availability.

## Actual SDK serialization checkpoint

The unchanged serializer independently completed at10:36:54HKT with requests and limits exactly `cpu=16,nvidia.com/gpu=0,memory=64000Mi`, one replica and the approved image. Its actual cloud mount annotation is `mount.brainpp.cn/juicefs: s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`. `target_dense_operand_qualification_sdk_serialization_20261208flags1.json` retains the allowlisted original output and log digest.

The inspection script's last assertion failed because it expected the input `juicefs+s3://...` URI verbatim in serialized JSON. The SDK deliberately uses the `s3://...` value under its JuiceFS annotation. The exact existing output was parsed and compared to that actual representation; all resource/mount conditions passed without a second serialization run, production edit, or platform submission. Original `sdk_serialization_only.log` is retained. Standard cross-worktree admission is still pending in its first dry-run; serialization alone grants no admission or execution PASS.

## Standard SDK/admission result and actual launcher

At10:37:50HKT the first unchanged dry-run completed successfully, after its cross-worktree historical-accounting scan. `target_dense_operand_qualification_sdk_preflight_20261208flags1.json` records `blockers=[]`, known active taskGPU0,requestedGPU0,aggregateGPU0,limit8 and actual resources CPU16/GPU0/memory64000Mi. SDKPython3.10.6,brainpp2.8.6. No worker was created by the dry-run.

The exact actual CLI shown above was then started once in persistent session39516; stdout/stderr go to `/data/ycfeng/tmp/ticket09-dense-cpu-qualification-20261208/qualification_launcher.log`. The unchanged executor repeats source/digest/admission checks before its exclusive receipt and job creation. Launcher must remain alive until platform/workload/release completion.

## Actual created CPU job

Unique job `exp-1208-103851-948846`, UID `e5f78874-8af7-4e2a-a6b4-b80bdce8b530`, created02:38:51UTC (10:38:51HKT). Exact personal API02:39:39UTC returned Running, creatori-fengyicheng,queuecodesign-default. Replica `exp-1208-103851-948846-cfcd2084`,UID194cc787-558c-437e-a6c4-573df1d109b3 runs on `cpu-0113.host.platform.basemind.com`,restart0. Requests and limits are CPU16/GPU0/memory64000Mi; actual image digest equals the approved image. NFS `100.96.128.195:/data/ycfeng:/data/ycfeng` equals both receipt and current host DNS. Codesign mount is present in actual JuiceFS annotation; the platform also attached tenant. All workload paths remain under personal codesign storage. Exact fields are in `target_dense_operand_qualification_first_status_20261208flags1.json`.

The first live-status inspector raised AssertionError on whole-string equality for the cloud URI because the actual annotation has two semicolon-separated mounts. The original error is retained in `qualification_first_status.log`; an observation-only read retained the real fields in `qualification_status_observed.log`, then membership/resource/NFS/identity checks passed on those saved fields without another platform call. No source change, workload rerun or admission bypass occurred.

Launcher session39516/PID996595 remains alive. At the first cloud log inspection the actual qualifier had completed initial-state rank0,20641258927bytes. Final report and worker report were still absent. This is an execution progress marker, not completed qualification.


## Resume and native query reconciliation

At02:45:20Z the unique CPU owner and its exact known replica remained Running/restart0 under the same UIDs. Current personal client and launcher both resolve cluster entry `https://platform.shaipower.com`, namespace `shai-core`, API `rjob.brainpp.cn/v1alpha1`. This inspection issued one exact job GET and one exact replica GET with retries0; it did not discover/list jobs or repeat a native-owner query. The saved snapshot is `/data/ycfeng/tmp/ticket09-dense-cpu-qualification-20261208/qualification_resume_status.json`.

The original Phase M observation at02:24:08Z used `/data/ycfeng/tmp/phase-m-platform-readback-20261208.py` and `inspect_job(...,replicas=True)`. Its single exception handler covers the job GET, get_rjob_infos and each replica GET; its500-character exception truncation omits the resource body. The saved404 cannot distinguish those query kinds. The newer02:32:57Z native job-only200 confirms original UID/Succeeded at that later time. Both currently inspected inspect_job implementations are identical and the client factory supplies no cluster/namespace override, but neither historical observation retained its actual route; historical route equality and the404 origin remain UNKNOWN. This is a query-method/evidence-limit reconciliation, not a proven404 root cause or new terminal transition. `target_dense_operand_native_query_reconciliation_20261208flags1.json` retains exact original hashes and current route. No original report was overwritten.

The cloud qualifier has completed4 initial states and rank0 iterations0–1. Expected final572reconstructions/240pipeline/60rank-steps remain pending. Launcher39516/PID996595 is retained.
