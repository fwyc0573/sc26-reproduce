# Ticket10 Qwen overlap native operand acquisition

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Native acquisition completed120rank-steps and released successfully; prepared the real0GPU CPU qualification from these exact artifacts. |
| 2026-12-07 | Recorded the actual8-H800 owner, current-source admission, worker identity and in-progress native training evidence. |

Scope: `expert_replicas_overlap`, native marker `20261121b3inputsb`, target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. This acquisition records native initialization, RNG, PP/reduction, TP/EP/MoE operands and authoritative DDP bucket layouts. It includes diagnostic copies and waits; it is not timing or fake-replay acceptance.

Command: personal StepMind initialization from `/data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh`, integration+StepTron `PYTHONPATH`, then `/data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/tmp/ticket10-overlap-native-live-20261207/launch.py`. The script invokes the existing `submit_target_native_timing.execute` with `run_target_overlap_operands.py` and `release_operands`; no alternate submission/admission path was introduced. ControllerPython3.10.6/BrainPP2.8.6. Exact plan/budget and actual-SDK16/16preflight are retained in the native submission mount report.

Expected admission: one new owner, task aggregateGPU<=8, exact registered plan/budget/sources/resources/mounts. Actual **PASS for submission**: `exp-1207-152429-354250`, UID`74b5a064-0ba2-413d-ba83-1245c3cd7f5e`, creator`i-fengyicheng`, queue`codesign-default`. Admission recorded0other active taskGPUs plus8requested, no blockers. The existing historical cross-worktree inventory completed before submission; no duplicate was submitted during its silence. New plan/receipt preserve the1848source pins.

Expected worker:8H800, fixed company image, one replica, current-machineNFS source. Actual **PASS for placement/runtime identity**: node`gpu-h800-0346.host.platform.shaipower.com`, replica`exp-1207-152429-354250-cfcd2084`, UID`67bd757f-889d-423d-a11f-8316bf5eedaf`, Running/restart0 at the07:26:35Zplatform readback. Native business records eight distinct H800UUIDs, Python3.12.13 and Torch2.11.0+cu130. NFS annotation is exactly`100.96.128.195:/data/ycfeng:/data/ycfeng`. Image is the approved`hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Requests/limits are8GPU,64CPU,250Gi, matching the SDK serialization of the256GB plan.

Both cloud declarations were explicit before sealing: codesign and mandatory SDK tenant. Actual annotation encodes the same two URIs separated by a semicolon. Workload artifact reads/writes remain confined to `/mnt/codesign-exp/ycfeng`; no tenant content was accessed.

Observed at15:29:32HKT: iteration8/15 completed, lm loss10.05352, grad norm5.215, skipped0, nan0. The native operand capture still had execution_completed=false and qualified_native_operands=false. Per-iteration23–41seconds include diagnostic tensor output and initialization and are **not** baseline timings, formal performance bounds or numerical comparison.

Remaining acceptance: all8ranks×15steps, complete actual bucket/PP/reduction/MoE/parallel evidence, source hashes unchanged, business verification and actual terminal/source release. Keep launcher74583/PID3764387alive and all1848source pins unchanged until release. The staged105-minute/2TiB cap is a resource allowance, not an observed upper bound. No compute/step prediction exists yet, so absolute/relative simulation errors are undefined. WholeTicket10,12/MGandPhaseCremain open.

Durable observed identity is `target_qwen_expert_replicas_overlap_native_inputs_20261207_live_observation.json`. Exact active plan/receipt are `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json` and `target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json`; these are explicitly in-progress snapshots until final release. Raw launch/platform/business/log observations remain under `/data/ycfeng/tmp/ticket10-overlap-native-live-20261207/`. Original full native artifacts remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb/`.


## Final native acquisition result

**PASS — native acquisition and release only.** The same owner finished at15:33:40HKT, containerexit0/restart0; platform/replicaSucceeded, finishTimestamp15:33:42HKT. Original launcher74583returned0, owner_exit_code=0, freeze_released=true, source_hashes_unchanged=true, no release_error. The release verifier checks the approved image and local source mount and retains1848source pins. Container started15:24:54HKT and finished15:33:40HKT,526seconds including initialization and diagnostic I/O; this is not a measured training-step cost.

All8ranks have15complete steps:120rank-steps,960pipeline operands,2,536reduction records and420DDPbucket collectives. Ranks0–3each record5native buckets and75bucket collectives; ranks4–7each record2buckets and30collectives. Native bucket authority remains `native_grad_data_tensor_identity`. The existing Qwen checker also completed applicable MoE/TP/EP/determinism inspections before publication. These producer checks do not replace full CPU reconstruction or strict fake replay.

Cloud business, local business and verified business digest all match `320eb629e462bbe4eff87488dbb471e8cbbc073a72f20bf12404e2316d3c7f82`. Exact cloud SHA readback: `/data/ycfeng/tmp/ticket10-overlap-native-live-20261207/cloud-business-final.sha256`; exact platform readback: `platform-final.json` beside it. Full native business, terminal receipt and verified release are retained in the task and published in Git. The earlier live observation remains an explicitly timestamped snapshot.

Prepared next actual CPU stage using existing `submit_target_dense_overlap_qualification.prepare_plan` with the native recorder's exact `20261207current1` argument qualification and the unchanged fixed ring hypothesis. Plan `target_qwen_expert_replicas_overlap_operand_qualification_plan_20261121b3inputsb.json`, SHA`c82ebe737fe14a5743a1d2adf317e63059d56f1654e4bb389a5fa2adcef6f079`,1858source pins,0GPU/16CPU/64GB. The controller was started as launcher73767; creation/placement has not yet been established at this entry. This stage reconstructs actual operands, not timing. Keep the original consolidation checkout frozen for TP and this qualification; Dense source edits use the separate `trace-fidelity-dense-inputs`worktree.
