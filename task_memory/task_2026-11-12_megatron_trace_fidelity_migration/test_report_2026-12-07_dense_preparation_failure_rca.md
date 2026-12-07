# Dense preparation first-run failure and recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Preserved the first actual Dense diagnostic failure, exact child traceback, source release and independent mount discrepancy. |

## Result and cause

**FAIL: the first actual Dense preparation did not reach training.** The current strict replay requires an observed native dataloader flag broadcast, while the original native operand capture `1115fk` predates that observation. Its qualifier `1115fo` likewise lacks `dataloader_flags_sent`. The CPU prerequisite previously accepted these released historical operands without testing this current consumer requirement. This is an input-schema admission defect; no compute timing, simulation error or numerical PASS was produced.

The first command `repetition0_rank0_on` returned1 from `target_dense_fake_work.py:376` -> `target_dataloader_flags.replay_dataloader_flags` -> `native_record`. The exact terminal diagnostic is:

```text
ValueError: Dataloader flags rank 0: native recording predates the dataloader flag record; record again
```

`repetition0_rank0_on_nvtx` is `NOT_RUN`. Retain both statuses. Do not infer missing flags from fixed training arguments, fabricate an operand, modify the old reports or retry unchanged inputs. CPU preparation must refuse missing/malformed qualified flags; actual fresh native recording and qualification are required before another Dense strict replay.

## Actual owner and release

| Item | Observation |
| --- | --- |
| RJob / UID | `exp-1207-145004-649655` / `185b1683-6ea3-468f-8cbe-704047d83d7f` |
| Replica / UID | `exp-1207-145004-649655-cfcd2084` / `9531e1c7-4903-49ba-a9b2-29318deedcc7` |
| Node | `gpu-h800-0195.host.platform.shaipower.com` |
| Identity/resources | `i-fengyicheng`, codesign, 1H800/8CPU/128GB, pinned b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4 company image |
| Local mount | `100.96.128.195:/data/ycfeng:/data/ycfeng`, independently release-verified |
| Worker device | NVIDIA H800, GPU-69921c48-9afa-7568-78e8-8e72f2f4a377, driver570.124.06 |
| Timeline (HKT=UTC+8) | Created14:50:04; container14:50:09–14:50:18; child14:50:14.272024–14:50:18.337958; platform Failed14:50:20 |
| Terminal | Platform/replica Failed, container exit1, restart0; owner exit1 |
| Release | `source_hashes_unchanged=true`, `freeze_released=true`, 1752sources, image/source mount verified; no release_error |
| Budget | attempt0/no replacement consumed by this owner; no new attempt, marker or allowance approved by this report |

Frozen actual files retained beside this report:

- `target_dense_preparation_20261207m1denseprep_rank0_plan.json`: b6b87b8ccae2dee34a56591246cacfe07235ce0be3e46a03aa71df127007f454.
- `target_dense_preparation_20261207m1denseprep_rank0_submission.json`: 475f2459a7b2911584efa105e42257981841827b23957366cdbf5eb10d49e633.
- `target_dense_preparation_20261207m1denseprep_rank0_business.json`: f00a2fca49c6a685751885d5c63166316b6b9c66b7a813898e005a3a8fdaa454.
- `target_dense_preparation_20261207m1denseprep_rank0_rca.json`: compact query coverage and raw-evidence identities.

The actual frozen plan file hash above differs from the staged canonical digest by design; do not conflate raw file bytes and canonical serialization. Later source fixes will make its historical source map stale; retain its original execution-time release evidence.

## Queries and coverage

The official collector ran once using Python3.10.6/BrainPP2.8.6, initialized personal auth, exact job/replica/creator and UTC window06:49:55–06:50:35, timeout45s. Command:

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -u -B  /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py  exp-1207-145004-649655 --replica exp-1207-145004-649655-cfcd2084  --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng  --start 2026-12-07T06:49:55Z --end 2026-12-07T06:50:35Z --timeout 45  --output /data/ycfeng/tmp/rca-exp-1207-145004-649655
```

Collector exit1 means two audit queries timed out, not an unknown workload exit. Live/historical Events, incident logs and existing DeepScan queries succeeded. Incident logs contain27entries, has_more=false; no DeepScan flow exists. Both all-operation audit requests hit45-second ReadTimeout and were not retried. A prior ordinary tail query returnedHTTP429 `query admission rejected`; it was not retried. Stop actor/reason/request time remain UNKNOWN; the terminal `Some critical tasks failed.` annotation is subsequent system cleanup, not evidence of a manual stop. Returned object/log evidence shows user exit1; no positive OOM/preemption/eviction evidence was returned. This coverage cannot exclude unreturned events.

Worker-init driver warnings preceded `Ready to go` and the observed GPU identity. The actual application traceback establishes the immediate failure; the warnings are not assigned as its cause.

Exact application log read: personal read-only SSH, `test "$(id -un)" = i-fengyicheng && tail -160 /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_preparation_20261207m1denseprep/rank0/repetition0_rank0_on/fake.log`. Its complete retained traceback is `/data/ycfeng/tmp/dense-preparation-live-20261207/rank0-child-failure.log`. Only this exact personal-cloud file was read. No remote control, recapture, cloud write or job stop occurred.

## Independent actual-submission discrepancy

The frozen plan/budget on disk requests only the approved codesign cloud mount. However, `ResourceConfig.__iter__` in the installed StepTron automatically appends the tenant mount before real `spawn_tasks`. `submit_target_native_timing.execute` passed the original `plan["mounts"]` list directly to this config and validated direct serialization before iteration. The final in-memory receipt and staged reservation therefore contain an added `juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant`, although the actual frozen plan bytes retain one mount.

This is a separate admission/provenance defect; it is not the observed Python exit cause. The existing extra-mount refusal must remain strict. A bounded parallel implementation checks how to make admission inspect the actual iteration/serialization and avoid shared-list mutation. No tenant path was actively read or written by this RCA.

## Recovery state

1. Keep the failed owner, plan, receipt and business immutable. Ranks1/2/3 were not submitted with the same missing inputs.
2. Complete the CPU preflight refusal and focused regression; independent review is in progress. Fresh native recording/qualification remains necessary, not yet done.
3. Resolve actual submission/mount consistency before any further executor submission. Keep staged budget rules and the aggregate8H800 ceiling.
4. Continue independent Ticket10 CPU residual/preparation work and the two existing0GPU Qwen qualification owners. No replacement job was submitted and no active job was stopped.

Prediction/actual timing and absolute/relative simulation errors are undefined because training did not run. Tickets09/10 remain open; Ticket11 remains the independently closed functional smoke only; MG and Phase C formal remain blocked.
