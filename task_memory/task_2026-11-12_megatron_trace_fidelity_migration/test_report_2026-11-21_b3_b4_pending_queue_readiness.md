# B.3/B.4 Queue and Route Readiness

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | Marked the earlier queue acceptance section as a historical 04:30 HKT snapshot after recording the GPT pilot terminal result. |
| 2026-11-21 | Reconciled the B.4 GPT pilot terminal failure and completed a read-only B.3 overlap-on route inspection; no platform admission or dry-run was run. |
| 2026-11-21 | Recorded the exact B.4 GPT pilot queue state and inspected retained B.3 native/fake plans for overlap-on readiness. |

## Result

The original result below records the earlier 2026-11-21 04:30 HKT queue observation. Its `Pending` status and next actions are historical and are superseded by the dated update at the end of this report.

At that earlier check, the personal StepMind API reported `exp-1121-035916-441410` as `Pending` in `codesign-default`, creator `i-fengyicheng`, with no replica, node, or container. Local launcher session `10332` remained alive. No worker logs or business output had yet been read.

The pilot requests one H800. It is a nonterminal task reservation for the accepted eight-H800 Stage-B accounting, so the task has one GPU committed and zero GPUs physically assigned. An eight-H800 B.3 native run submitted concurrently would exceed the Stage-B ceiling (`1 + 8 > 8`). No B.3 GPU job or Qwen B.4 pilot was submitted.

## B.3 Readiness Finding

The retained Qwen native timing submissions and `20261120qwenformal3` fake timing plans omit `--overlap-grad-reduce`. They are overlap-off B.2 evidence and cannot serve as the B.3 overlap-on pair. `probe_target_gradient_buckets.py` has eight overlap-on CPU transport fixtures among its 16 cases, but its report explicitly excludes physical GPU completion timing, NCCL overlap, and simulator accuracy. No dedicated B.3 native/fake GPU plan or submission receipt is present in the task records inspected.

The active B.4 receipt binds `capture_target_native.py`, `core020_capture.py`, `cmd.py`, `core020_process_groups.py`, and `target_timing_cases.py` among its source set. These files remain untouched while the pilot is live. A separate B.3 source-bound run plan is required; the overlap-off B.2 command plans and CPU fixtures are not sufficient.

## Commands and Evidence

The launcher was polled without sending input; session `10332` remained running and returned no output after the five-second poll. The process check was:

```bash
ps -p 2547671 -o pid,etime,stat,comm,args
```

Observed: PID `2547671` remained alive running `submit_target_full_profile_fake.py --case gpt175b --rank 0 --marker b4pilotgpt`; elapsed time was about 30 minutes at the check.

The read-only platform query used the local personal Python client after loading the approved environment:

```bash
set +x
cd /data/ycfeng/steptron
source task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_JOB=exp-1121-035916-441410
"$STEPMIND_PYTHON" - <<'PY_STATUS'
import json
import os
from steptron.utils.stepmind import get_rjob_client

name = os.environ["STEPMIND_JOB"]
client = get_rjob_client()
job = client.api.get_namespaced_custom_object(
    group=client.group, version=client.version, namespace=client.namespace,
    plural=client.plural, name=name, _request_timeout=25,
)
metadata = job.get("metadata", {})
status = job.get("status", {})
selected_status = {
    key: status[key] for key in (
        "phase", "conditions", "startTime", "completionTime", "taskStatuses",
        "replicaStatuses", "active", "succeeded", "failed", "pending", "running",
    ) if key in status
}
print(json.dumps({
    "name": metadata.get("name"),
    "creator": metadata.get("labels", {}).get("kubebrain.brainpp.cn/creator"),
    "queue": metadata.get("annotations", {}).get("stepmind.com/queue-name"),
    "status": selected_status,
}, ensure_ascii=False))
infos = client.get_rjob_infos(name)
replicas = []
for rows in infos.values() if isinstance(infos, dict) else []:
    if isinstance(rows, dict):
        rows = [rows]
    for row in rows:
        spec = row.get("spec", {})
        pod_status = row.get("status", {})
        containers = []
        for container in pod_status.get("containerStatuses", []):
            state = container.get("state", {})
            terminated = state.get("terminated", {})
            containers.append({
                "name": container.get("name"),
                "ready": container.get("ready"),
                "restartCount": container.get("restartCount"),
                "state": next(iter(state), None),
                "exitCode": terminated.get("exitCode"),
            })
        replicas.append({
            "name": row.get("metadata", {}).get("name"),
            "phase": pod_status.get("phase"),
            "nodeName": spec.get("nodeName"),
            "containers": containers,
        })
print(json.dumps({"replicas": replicas}, ensure_ascii=False))
PY_STATUS
```

Observed: `phase=Pending`, queue `codesign-default`, creator `i-fengyicheng`, task stage `stepmind-task-stage-1`, and an empty replica list. There is no node/container terminal evidence because no replica exists.

The earlier structured local inspection read `target_qwen_expert_replicas_native_timing_submission_20261120qwennativedet.json`, `target_qwen_tensor_parallel_native_timing_submission_20261120qwennativedet.json`, both `20261120qwenformal3` timing plans, the B.3 CPU report and probe, and the then-active B.4 submission receipt. The two native and two fake plan checks all returned `overlap_flag=false`; the B.3 CPU probe retains 16 fixture cases, not GPU execution.

## Historical Acceptance and Limits (2026-11-21 04:30 HKT)

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Keep the B.4 launcher alive while queued | Launcher remains active | PID `2547671` alive; session `10332` produced no new text | PASS |
| Establish exact B.4 platform state | Personal creator, phase, queue, replica/node state | Personal creator; `Pending`; `codesign-default`; no replicas or node | PASS for status only |
| Keep Stage-B GPU request within eight | Active/nonterminal reservations plus new request `<= 8` | One pending H800 reservation; B.3 eight-H800 native request would total nine | BLOCKED for B.3 submission |
| Prepare a real B.3 overlap-on pair from current retained plans | Native and fake plans both enable overlap | Existing native/fake plans are overlap-off; no B.3 GPU plan exists | NOT READY |

No training, model construction, CUDA, NCCL, physical overlap, business artifact, or accuracy acceptance was executed or inferred. The strict Qwen result remains `q6_passed=false`.

## Historical Next Actions

1. Keep session `10332` alive and wait for the job completion notification. On wake, verify the exact RJob terminal state, bound node and container exit before reading its business output or source-release evidence.
2. After the B.4 GPT pilot succeeds and releases its H800, rerun the Qwen rank-0 admission and proceed only if the refreshed blockers are empty and node isolation is recorded.
3. Prepare a separate source-bound B.3 overlap-on native/fake plan. Preserve the currently frozen files; submit the eight-H800 native work only after the B.4 allocation releases and the aggregate admission is at most eight.

## 2026-11-21 Post-Terminal B.3 Route Preparation

### B.4 GPT Pilot Result

The local receipt `target_full_profile_fake_submission_20261121b4pilotgpt_rank0.json` records RJob `exp-1121-035916-441410` as `Failed`, owner exit `1`, container exit `1`, restart count `0`, node `gpu-h800-0019.host.platform.shaipower.com`, `source_hashes_unchanged=true`, and `freeze_released=true`. The previously read worker business artifact at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261121/pilot_gpt175b_rank0/business.json` reports `execution_completed=false`, `passed=false`, error `Pinned pretrain entry returned nonzero`, counts of forward `8`, backward `1`, optimizer `0`, and gradient bucket events `0`. No worker log was used to infer a deeper cause. This is a failed B.4 functional pilot, not a completed full-profile qualification.

### B.3 Workload and Runner Readiness

The suitable existing Qwen workload is `expert_replicas`: its 8-rank geometry is TP1/PP2/EP2/CP1, which leaves DP2 and can exercise DDP gradient all-reduce. `tensor_parallel` is TP2/PP2/EP2/CP1 and leaves DP1, so it cannot qualify DDP gradient-reduction overlap.

The source-bound native plan `target_qwen_expert_replicas_native_timing_plan_20261120qwennative.json` contains six 8-rank commands; the fake plan `target_qwen_expert_replicas_timing_plan_20261120qwenformal3.json` contains 96 one-GPU commands over ranks 0–7. Neither command set contains `--overlap-grad-reduce`. The same is true of the tensor-parallel plans. The fake runner reads training arguments from the existing overlap-off configuration. `target_qwen_work_audit.py` explicitly requires `overlap_grad_reduce=False`, and the base `NativeWorkAudit` rejects overlap. These artifacts therefore cannot be repurposed as the B.3 pair by changing only a submission marker.

The pinned capture can emit bucket events when CMD timing is enabled (`on` or `on_nvtx`). Native capture marks those observations `timing_domain=actual`; the Qwen fake timing path sets scaling mode and marks them `metadata_only`. The event schema already records buffer/bucket IDs, padded and unpadded sizes, DP membership, launch and launch-return times, completion source/time, wait command and wait envelope. The B.3 CPU observer artifact passes 16 fixture cases, including eight overlap-on fixtures with two completed events each, but explicitly does not qualify CUDA/NCCL timing.

### Prepared Route and Limits

1. Build a B.3-specific CPU-qualified `expert_replicas` configuration with `--overlap-grad-reduce`, keeping all other workload arguments fixed and distributed optimizer disabled. Bind the exact configuration, target identity, capture sources, and input evidence in separate native/fake plans. Do not reuse the current overlap-off work-audit profile as proof of the B.3 configuration.
2. Capture native overlap-on timing in an event-producing mode (`on` or `on_nvtx`) and retain an overlap-off timing control with the same workload. Run the 8-H800 native phase first. Check every measured rank-step for the expected DP bucket layout, completed status, launch/completion/wait ordering, and actual timing domain; use the existing DDP slowdown attribution path and compare matched compute and whole-step results under the accepted per-rank `5%` and `10%` limits.
3. After the native reader is terminal and released, run the one-H800 fake rank matrix with overlap still enabled, retaining the declared metadata-only timing domain. Validate bucket metadata, finalization, simulator attribution, and matched rank results. Keep total concurrent Stage-B requests at or below eight H800s.
4. Before any future submission, refresh live task GPU accounting and admission. That refresh was not performed in this read-only continuation, so current available capacity and exclusions are unknown. No B.3 GPU job, StepMind API query, dry-run, or dry-run receipt was created in this continuation.

### Local Read-Only Verification

Command:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -c 'import json; from pathlib import Path; b=Path("task_memory/task_2026-11-12_megatron_trace_fidelity_migration"); checks=[]; pairs=[("expert_replicas",1,2,2),("tensor_parallel",2,2,2)];
for case,tp,pp,ep in pairs:
 n=json.loads((b/f"target_qwen_{case}_native_timing_plan_20261120qwennative.json").read_text()); f=json.loads((b/f"target_qwen_{case}_timing_plan_20261120qwenformal3.json").read_text()); nc=[r["command"] for r in n["commands"]]; fc=[r["command"] for r in f["commands"]]; ranks={int(c[c.index("--rank")+1]) for c in fc}; assert n["gpu"]==8 and len(nc)==6 and all(r["world_size"]==8 for r in n["commands"]); assert len(fc)==96 and ranks==set(range(8)); assert all("--overlap-grad-reduce" not in c for c in nc+fc); assert f["resources"]["gpu"]==1 and f["resources"]["aggregate_gpu_limit"]==8; dp=8//(tp*pp*ep); checks.append({"case":case,"native_gpu":n["gpu"],"native_commands":len(nc),"fake_commands":len(fc),"fake_ranks":len(ranks),"overlap_flags":0,"dp_size":dp});
probe=json.loads((b/"target_gradient_buckets_b3_observer_20261121e.json").read_text()); ov=[r for r in probe["cases"] if r["overlap_grad_reduce"]]; assert probe["execution_completed"] and probe["passed"] and len(probe["cases"])==16 and len(ov)==8 and all(r["captured_overlap_events"]==2 for r in ov); receipt=json.loads((b/"target_full_profile_fake_submission_20261121b4pilotgpt_rank0.json").read_text()); assert receipt["terminal"]["phase"]=="Failed" and receipt["owner_exit_code"]==1 and receipt["freeze_released"] and receipt["source_hashes_unchanged"]; print(json.dumps({"plans":checks,"cpu_overlap_fixture_cases":len(ov),"b4_gpt_terminal":receipt["terminal"]["phase"],"b4_owner_exit":receipt["owner_exit_code"],"b4_freeze_released":receipt["freeze_released"],"current_platform_admission":"not queried"},ensure_ascii=False))'
```

Environment: pinned interpreter Python `3.12.13`, `-B` (no bytecode writes). Result: the native/fake plan inventory, DP geometry, eight overlap-on CPU fixtures, and GPT terminal/freeze fields all passed their assertions. No pytest, GPU work, API call, or output-file write was performed. This is static plan readiness evidence only.
