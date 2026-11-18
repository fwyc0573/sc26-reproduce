# Target Dense native timing reference

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Recorded the placement rejection and correction, the trace-off measurement protocol and the NVTX CPU result. |

## Trace-off placement and workload

The fixed Megatron target is `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The native Dense recipe uses GPT-6.7B, FP16, TP1/PP2/DP2, sequence length 256, microbatch size 1, global batch size 8, initial loss scale 128 and the same prepared mock dataset as the completed original-input capture. All training arguments match that capture. Each of three repetitions has five warmup steps and ten measured steps. Overlap is disabled. The worker uses Python 3.12.13 and Torch 2.11.0+cu130 in the established target environment and company image. The launcher uses personal Python RJob auth as `i-fengyicheng` on `codesign`.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-off-launch-20261118ac.py --dry-run
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-off-launch-20261118ac.py
```

| Check | Actual | Result |
| --- | --- | --- |
| Original request `exp-1118-203120-688866` | `StartReplicaActionFailed`. Kubernetes expects one value for a node field selector using `NotIn`. The replica had no assigned node or container. Exact-name stop dry-run confirmed the creator and `Starting` state. | Placement FAIL |
| Corrected request `exp-1118-203853-649461` | Two single-value `NotIn` requirements in the same selector term exclude both live Dense replay nodes. Rendered spec and admitted spec agree. StepMind created the replica. The latest scheduler event reported a four-GPU shortfall. | Spec PASS, allocation pending |
| Source and arguments | Launcher verified 1,823 source and input hashes and three unique outputs with unchanged training arguments. Four requested timing H800s plus three active single-rank replays fit under the eight-GPU ceiling. The invalid request has zero assigned GPUs. | Preflight PASS |
| Timing reference | Expect 180 rank-steps, 120 measured rank-steps, four forwards, four backwards, one finite successful optimizer update per rank-step and zero CMD records. Use the maximum rank duration for each measured step, then the median within each repetition. | Pending |

The worker writes `business.json`, the rank reports and the three training logs under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_off_20261118ac`. Local launcher logs are `/data/ycfeng/tmp/sc26-target-dense-off-owner-20261118ab.log` and `/data/ycfeng/tmp/sc26-target-dense-off-owner-20261118ac.log`. The original job remains in place pending explicit stop authorization. [Personal API placement evidence](target_dense_native_off_admission_20261118ac.json).

## Independent NVTX observer prerequisite

The current native target wrapper produces per-CMD NVTX labels. The existing Nsight analyzer requires a complete step label to join CUDA launches to each rank-step. The same CPU model/optimizer probe ran with mocked CUDA events and NVTX push/pop on the current wrapper and a temporary candidate.

```bash
SC26_TARGET_PYTHON=/data/ycfeng/envs/megatron-core020-cu130/bin/python
SC26_TARGET_PROBE=/data/ycfeng/tmp/sc26-target-dense-nvtx-step-check-20261118ad.py
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 "$SC26_TARGET_PYTHON" -u "$SC26_TARGET_PROBE" \
  --capture "$PWD/megatron/profiler/core020_capture.py" \
  --output /data/ycfeng/tmp/sc26-target-dense-nvtx-step-current-20261118ad.json
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 "$SC26_TARGET_PYTHON" -u "$SC26_TARGET_PROBE" \
  --capture /data/ycfeng/tmp/sc26-target-dense-nvtx-step-preview-20261118ad.py \
  --output /data/ycfeng/tmp/sc26-target-dense-nvtx-step-preview-20261118ad.json
```

Current source exited 1 because NVTX-only mode began with a `cmd_trace` range and omitted `dense_native_sample|rank=0|sample=0`. The temporary candidate passed all eight combinations of four timing modes and ranks 0 and 2. Both observer modes opened one complete-step range before their CMD ranges and left the NVTX stack empty. Off and trace-on emitted zero NVTX ranges. Forward, backward, optimizer and trace-record counts matched the CPU fixture. Raw stdout/stderr is in `/data/ycfeng/tmp/sc26-target-dense-nvtx-step-{current,preview}-20261118ad.log`. The worktree capture source keeps its frozen hash. Actual Nsight export, CUDA activity attribution, compute error and whole-step accuracy still require measurement.
