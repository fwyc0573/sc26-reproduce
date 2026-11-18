# Target Dense native timing reference

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Independently verified native trace-on at 1.177950% median perturbation, released all readers and consolidated the autograd observer correction. |
| 2026-11-18 | Verified all NVTX publications and measured 29.113896% Nsight perturbation; CPU activity analysis is running. |
| 2026-11-18 | Submitted the three matching native NVTX repetitions on the trace-off node. |
| 2026-11-18 | Verified all native trace-off timing outputs and committed the observer prerequisite in the independent port worktree. |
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
| Corrected request `exp-1118-203853-649461` | Two single-value `NotIn` requirements exclude both live Dense replay nodes. The initial four-GPU scheduling shortfall cleared. The worker ran on `gpu-h800-0246.host.platform.shaipower.com` and reported four H800s. Platform `Succeeded`, worker exit 0, owner exit 0, zero restarts and 1,823 unchanged source hashes. | PASS |
| Source and arguments | Launcher verified 1,823 source and input hashes and three unique outputs with unchanged training arguments. Four requested timing H800s plus three active single-rank replays fit under the eight-GPU ceiling. The invalid request has zero assigned GPUs. | Preflight PASS |
| Timing reference | All 180 rank-steps, including 120 measured rank-steps, had four forwards, four backwards, one finite successful optimizer update and zero CMD records. The three medians of the maximum rank duration per measured step were 369.200800, 361.770470 and 367.852308 ms. The median across repetitions was 367.852308 ms. | PASS |

The worker writes `business.json`, the rank reports and the three training logs under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_off_20261118ac`. Local launcher logs are `/data/ycfeng/tmp/sc26-target-dense-off-owner-20261118ab.log` and `/data/ycfeng/tmp/sc26-target-dense-off-owner-20261118ac.log`. The malformed original job was stopped through the prescribed rjob_stop.sh after the user continued the concrete cleanup proposal. Fresh stop verification confirmed creator i-fengyicheng and phaseStarting; owner52570 subsequently recorded Stopped and exited0. It never had a worker or assigned GPU. A transient HTTP500 from the replica service occurred before the owner observed Stopped. [Personal API placement evidence](target_dense_native_off_admission_20261118ac.json).

Independent 0-GPU RJob `exp-1118-204747-408429` verified the cloud summary against the local bytes, checked all 12 cloud rank-report hashes and reproduced all 30 measured step maxima and repetition medians. The verification used the same target Python and invoked `"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-off-canonical-20261118af.py` after sourcing the same RJob environment. The first launcher attempt ended before submission because its local receipt name referred to an existing Expert verification. The corrected attempt passed. Both successful owners and workers exited 0 and all checked source hashes matched. [Canonical output verification](target_dense_native_off_verified_20261118af.json) · [Platform, source and resource release](target_dense_native_off_release_20261118af.json).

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

Current source exited 1 because NVTX-only mode began with a `cmd_trace` range and omitted `dense_native_sample|rank=0|sample=0`. Both the temporary candidate and the existing-port integration passed all eight combinations of four timing modes and ranks 0 and 2. Both observer modes opened one complete-step range before their CMD ranges and left the NVTX stack empty. Off and trace-on emitted zero NVTX ranges. Forward, backward, optimizer and trace-record counts matched the CPU fixture. Raw stdout/stderr is in `/data/ycfeng/tmp/sc26-target-dense-nvtx-step-{current,preview}-20261118ad.log` and `/data/ycfeng/tmp/sc26-target-dense-nvtx-branch-20261118ad.log`. Commit `4807282` in `trace-fidelity-core020-port` contains the fix and the extended probe. The active reduction worktree retains the source hash required by its CPU reader. Actual Nsight export, CUDA activity attribution, compute error and whole-step accuracy still require measurement.

```bash
# From .worktrees/trace-fidelity-core020-port
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 "$SC26_TARGET_PYTHON" -u \
  tests/integration/megatron_fidelity/probe_target_capture.py \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --output /data/ycfeng/tmp/sc26-target-dense-nvtx-branch-20261118ad.json
```

## Matched native NVTX capture

RJob `exp-1118-205140-642679` requests four H800s on the trace-off node, `gpu-h800-0246.host.platform.shaipower.com`. The three separate Nsight runs use the same training arguments, prepared data, five warmup steps and ten measured steps. CMD timers remain disabled. The request completed Succeeded at21:22 HKT, worker exit0, zero restarts and owner19691 exit0. All1,827 source and input hashes match, and personal API checks confirmed creator, exact image and NFS. This capture overlapped with three strict-replay H800s, within the task ceiling.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-nvtx-launch-20261118ag.py --dry-run
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-nvtx-launch-20261118ag.py
```

Observed all180 rank-steps, including120 measured rank-steps, and three `.nsys-rep` files of36,807,567 /32,865,471 /32,943,371 bytes. The three distributed-step medians were474.948447,473.782059 and480.262162ms. Their median474.948447ms exceeds the uninstrumented367.852308ms by107.096139ms, or29.113896%. These values measure Nsight capture perturbation; they do not qualify fake/native compute accuracy. Files stay under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_nvtx_20261118ag`. CUDA launch export and time attribution require the retained Nsight analyzer on CPU after capture.


Independent canonical reader exp-1118-233159-937026, zeroGPU/1CPU/4GB, reproduced all30 measured distributed step maxima, checked all12 rank-report hashes and confirmed the three profile sizes. Owner99884 exited0. Invoke with the sourced RJob environment and `"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-canonical-20261118ak.py`. [Canonical NVTX verification](target_dense_verified_20261118ak.json).

CPU attribution runs as exp-1118-232931-454202, zeroGPU/4CPU/64GB, under owner40916. Exact invocation is `"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-nvtx-analysis-20261118ah.py`. It exports the three retained profiles and reuses analyze_old_dense_native_controls.py. At23:35 HKT no final native_compute.json has been published. A complete CUDA/kernel/phase attribution is required before qualified compute may be claimed. The captured profiler is NVIDIA Nsight Systems2024.4.2.133-244234382004v0; actual export contents determine its usable coverage for this CUDA13 runtime.

At23:36 HKT analyzer exp-1118-232931-454202 completed Succeeded, owner40916 exit0. It found all180 rank-steps and no orphan CUDA correlations. Qualification is **FAIL**: each measured rank-step has178 unknown activities on ranks0/1 or190 on ranks2/3;146 or158 respectively are kernels. There are22,080 unknown activities over120 measured rank-steps. No timing accuracy pass is claimed from the partial known-operation medians. [Exact per-repetition summary](target_dense_native_nvtx_compute_summary_20261118ao.json).

The next read-only CPU diagnosis uses `/data/ycfeng/tmp/sc26-submit-dense-nvtx-unknown-20261118an.py`, RJob exp-1118-233825-810030, to extract actual unknown kernel names and enclosing NVTX ranges from the original SQLite. It also checks for communication kernels inside already assigned operation ranges. This tests missing operation/communication coverage without repeating GPU captures.

The diagnosis completed with worker/owner exit0. Each first-stage measured step includes128 unlabeled Half addition kernels, four Half fills, one integer fill and native communication among the unassigned launches. Last-stage work also contains loss-side arithmetic. Two actual FP16 all-reduces inside dp_allreduce and two FP32 all-reduces inside optimizer_step are labeled compute by the broad enclosing range. These kernel names identify where to inspect; they do not establish the accepted phase. A kernel-name classification candidate failed two existing provenance regressions and was fully reverted. All23 original launch-oracle/classification tests pass. The missing autograd engine observer context is separately reproduced and corrected by port2ccd72a; see [CPU observer verification](test_report_2026-11-18_target_autograd_nvtx.md). Zeroing, loss-side and communication call scopes still need GPU verification.

## Matched native trace-on control

RJob `exp-1118-234547-030645` completed at00:33 HKT on November19, using the same node0246 and the same four GPU UUIDs as trace-off. Its worker and directly consumed launcher session41847 exited0 without restarts. All1,826 source hashes matched before release. The exact source is c9082f2, after consolidation of whole-step observer4807282 and before the separate engine correction. The three15-step windows retain the native Dense workload and overlap-off setting; no Nsight process runs in this control.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-on-launch-20261118as.py --dry-run
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-on-launch-20261118as.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-on-canonical-20261119a.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-dense-on-20261119b.py
```

| Control | Repetition0 median ms | Repetition1 median ms | Repetition2 median ms | Median across repetitions ms |
| --- | ---: | ---: | ---: | ---: |
| Native off | 369.200800 | 361.770470 | 367.852308 | 367.852308 |
| Native on | 414.208652 | 363.807395 | 372.185424 | 372.185424 |

Observed native trace-on minus trace-off is4.333116ms, or1.177950%. The first trace-on repetition is visibly slower; the other repetitions do not establish that variation's cause. All180 rank-steps per control passed the expected four forwards, four backwards and one finite successful update. Only measured trace-on steps contain CMD records.

Independent zero-GPU canonical reader `exp-1119-005532-271836`, owner86979, exited0. It reread all24 off/on rank reports, checked their hashes and local/cloud parent bytes, reproduced every measured distributed step maximum and median, and confirmed identical GPU UUIDs. A first local submitter generation failed Python syntax checking before submission; its corrected version compiled before this sole RJob was created. Exact live creator/image/NFS/terminal/source checks independently released the native-on, SQLite diagnostic and canonical readers. Only afterward was2ccd72a consolidated into the active branch.

Durable outputs remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_on_20261118as` and `target_dense_on_canonical_20261119a`. [Independent off/on verification](target_dense_on_verified_20261119a.json) · [Live reader release](target_dense_on_reader_release_20261119b.json).

This comparison qualifies the observed native instrumentation perturbation. It does not compare fake and native compute, qualify unknown activities, or establish simulator step error. The29.113896% Nsight perturbation remains separately reported; no correction factor is applied to any result.
