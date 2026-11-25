# Native timing reference of dense_te_cp2 (structure only)

Run of `tests/integration/megatron_fidelity/submit_target_native_timing.py --case dense_te_cp2
--marker 20261125cp2formal`, checkout `e7ee79f` of the `trace-fidelity-cp2-simulator` worktree.
No timing value is recorded in this file; the lead keeps timing unread until the simulator inputs
are frozen.

## Job

- name `exp-1126-070655-887443`, uid `d7503232-8dd4-4dba-adca-67bd500f98b4`
- creator `i-fengyicheng`, preemptible `no`, charged group `codesign`
- 4 GPU H800, 32 CPU, 256000Mi, image
  `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`
- created 2026-11-25T23:06:55Z, container started 2026-11-25T23:07:25Z,
  container finished 2026-11-25T23:13:53Z, platform finishTime 2026-11-25T23:14:20Z
- node `gpu-h800-0099.host.platform.shaipower.com`
- terminal phase `Succeeded`, replica `exp-1126-070655-887443-cfcd2084` phase `Succeeded`,
  container exit code 0, reason `Completed`, restart count 0
- stop annotations: none

## Launcher

- started with `setsid nohup`, log `launcher.log`, `LAUNCHER_EXIT 0`
- receipt written to
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_native_timing_submission_20261125cp2formal.json`
- `owner_exit_code 0`, `freeze_released true`, `source_hashes_unchanged true`,
  `terminal.phase Succeeded`, `replica_exit_codes [0]`, `restart_counts [0]`,
  `release_error` absent
- the backend's own `atexit` cleanup logged `Job Stop` at 07:14:24 local (07:14:22 = success
  recorded), after the job was already terminal; platform has no stop annotation and the job
  remains `Succeeded`

## Plan

- dry run exit 0, `blockers []`, GPU 4, `positiveTags ["H800"]`, replicas 1,
  6 commands, protocol 5 warmup / 10 measured / 3 repetitions
- CPU 32, memory 256 GB, 1713 source digests, excluded nodes `[]`,
  `aggregate_task_gpu` 4 of limit 8
- cloud directory
  `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_native_timing_20261125cp2formal`

## Command structure

Every command ran 4 ranks; each rank wrote 15 sample records (5 warm-up + 10 measured);
the report totals 360 rank-steps and 240 measured rank-steps.

| mode | repetition | returncode | ranks | measured steps per rank | profile bytes | qualified_work |
| --- | --- | --- | --- | --- | --- | --- |
| off | 0 | 0 | 4 | 10 | - | true |
| off | 1 | 0 | 4 | 10 | - | true |
| off | 2 | 0 | 4 | 10 | - | true |
| nvtx | 0 | 0 | 4 | 10 | 107000612 | true |
| nvtx | 1 | 0 | 4 | 10 | 107364356 | true |
| nvtx | 2 | 0 | 4 | 10 | 107247630 | true |

## Receipts and hashes

- business report
  `target_dense_te_cp2_native_timing_business_20261125cp2formal.json`,
  SHA-256 `856e0a9de86d45295044a9e08c7d449b61c8211574f4a1b2d12a560f84d7aaa0`
- verified receipt `..._verified_20261125cp2formal.json` has `passed true` and
  `business_sha256 856e0a9de86d45295044a9e08c7d449b61c8211574f4a1b2d12a560f84d7aaa0`
  (equal to the recomputed report hash)

## Platform events

17 events for the job and its replica, reasons `Created`, `FailedScheduling`, `Scheduled`,
`Pulled`, `Start replica`, `Started`. Three distinct `FailedScheduling` messages while queued:
node affinity/selector and insufficient resources, `preemption: not eligible due to a
terminating pod on the nominated node`, and `Waiting for resources to be preempted in node
gpu-h800-0099...`. No event mentions cleanup, low utilization, eviction, reclaim, or a stop of
this job.

## Local files

- `dryrun.json`, `dryrun.err`
- `launcher.log`
- `live_jobs.json`, `live_jobs_presubmit.json`, `live_jobs.err`
- `status_latest.json`, `status_final.json`
- `events.json`, `events.err`
- scripts `live_jobs.py`, `job_status.py`, `job_events.py`, `poll.sh`
