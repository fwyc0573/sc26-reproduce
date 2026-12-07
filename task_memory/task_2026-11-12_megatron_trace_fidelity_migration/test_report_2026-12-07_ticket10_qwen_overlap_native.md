# Ticket10 Qwen overlap native operand acquisition

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded the actual8-H800 owner, current-source admission, worker identity and in-progress native training evidence. |

Scope: `expert_replicas_overlap`, native marker `20261121b3inputsb`, target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. This acquisition records native initialization, RNG, PP/reduction, TP/EP/MoE operands and authoritative DDP bucket layouts. It includes diagnostic copies and waits; it is not timing or fake-replay acceptance.

Command: personal StepMind initialization from `/data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh`, integration+StepTron `PYTHONPATH`, then `/data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/tmp/ticket10-overlap-native-live-20261207/launch.py`. The script invokes the existing `submit_target_native_timing.execute` with `run_target_overlap_operands.py` and `release_operands`; no alternate submission/admission path was introduced. ControllerPython3.10.6/BrainPP2.8.6. Exact plan/budget and actual-SDK16/16preflight are retained in the native submission mount report.

Expected admission: one new owner, task aggregateGPU<=8, exact registered plan/budget/sources/resources/mounts. Actual **PASS for submission**: `exp-1207-152429-354250`, UID`74b5a064-0ba2-413d-ba83-1245c3cd7f5e`, creator`i-fengyicheng`, queue`codesign-default`. Admission recorded0other active taskGPUs plus8requested, no blockers. The existing historical cross-worktree inventory completed before submission; no duplicate was submitted during its silence. New plan/receipt preserve the1848source pins.

Expected worker:8H800, fixed company image, one replica, current-machineNFS source. Actual **PASS for placement/runtime identity**: node`gpu-h800-0346.host.platform.shaipower.com`, replica`exp-1207-152429-354250-cfcd2084`, UID`67bd757f-889d-423d-a11f-8316bf5eedaf`, Running/restart0 at the07:26:35Zplatform readback. Native business records eight distinct H800UUIDs, Python3.12.13 and Torch2.11.0+cu130. NFS annotation is exactly`100.96.128.195:/data/ycfeng:/data/ycfeng`. Image is the approved`hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Requests/limits are8GPU,64CPU,250Gi, matching the SDK serialization of the256GB plan.

Both cloud declarations were explicit before sealing: codesign and mandatory SDK tenant. Actual annotation encodes the same two URIs separated by a semicolon. Workload artifact reads/writes remain confined to `/mnt/codesign-exp/ycfeng`; no tenant content was accessed.

Observed at15:29:32HKT: iteration8/15 completed, lm loss10.05352, grad norm5.215, skipped0, nan0. The native operand capture still had execution_completed=false and qualified_native_operands=false. Per-iteration23–41seconds include diagnostic tensor output and initialization and are **not** baseline timings, formal performance bounds or numerical comparison.

Remaining acceptance: all8ranks×15steps, complete actual bucket/PP/reduction/MoE/parallel evidence, source hashes unchanged, business verification and actual terminal/source release. Keep launcher74583/PID3764387alive and all1848source pins unchanged until release. The staged105-minute/2TiB cap is a resource allowance, not an observed upper bound. No compute/step prediction exists yet, so absolute/relative simulation errors are undefined. WholeTicket10,12/MGandPhaseCremain open.

Durable observed identity is `target_qwen_expert_replicas_overlap_native_inputs_20261207_live_observation.json`. Exact active plan/receipt are `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json` and `target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputsb.json`; these are explicitly in-progress snapshots until final release. Raw launch/platform/business/log observations remain under `/data/ycfeng/tmp/ticket10-overlap-native-live-20261207/`. Original full native artifacts remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb/`.
