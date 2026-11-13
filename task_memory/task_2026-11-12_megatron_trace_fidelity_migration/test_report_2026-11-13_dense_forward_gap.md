# Dense forward execution gaps

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Compared completed native, fake NVTX-only and fake CMD-on forward launch intervals. |

## Question and scope

The corrected rank0 coarse CMD forward total previously recorded68.14ms against20.643999ms native active compute. This separate diagnostic tests whether forced synchronization within forward explains that difference. It uses existing completed profiles only: rank0/repetition0, ten measured steps, four `forward_step` calls per step. `get_batch`, loss, backward, optimizer and CMD boundary APIs are outside this query. No additional GPU run or workload change was made. These are profiled intervals, not unperturbed phase timing or a full-matrix pass.

## Command and method

Exact command: `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -' < /data/ycfeng/tmp/megatron-dense-forward-gap-query-1113.py`. Retained query source: `tests/integration/megatron_fidelity/inspect_dense_forward_gaps.py`. Remote Python reads each exact personal-cloud SQLite with `mode=ro`, selects40outer forward CMD ranges and matches CUDA activities through their runtime launch and process identity. Kernel/memcpy/memset GPU intervals are not clipped at the host range end. The `(globalPid,correlationId)` key matches the existing analyzer. A first native-only diagnostic incorrectly used bare correlation IDs, which collide across four rank processes; it was discarded before recording results. Corrected process-bound counts agree with the existing qualified forward activity scope. Query output `old_dense_forward_gap_1113a.json` preserves all ten samples, source paths and API counts/durations. The native/fake runtime is the pinned old company environment; the remote read-only analysis uses system Python3.12.3.

## Observed values

Medians of complete four-forward step totals; each column is aggregated separately. GPU span is the sum of each forward command's first-to-last launched activity span. Active is the union of its actual GPU activities.

| Profiled mode | GPU active ms | Sum of GPU execution spans ms | Span minus active ms | Sum of host CMD windows ms | Activities per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native NVTX | 20.6089585 | 90.3115290 | 69.6901745 | 93.4205895 | 1360 |
| Fake NVTX-only, CMD off | 20.6435250 | 92.3550175 | 71.7217280 | 93.0116900 | 1360 |
| Fake original CMD on | 20.6285705 | 97.8290440 | 77.1855545 | 98.5285270 | 1360 |
| Fake replay-corrected CMD on | 20.6723790 | 93.2551675 | 72.6150495 | 93.9468590 | 1360 |

PASS for query coverage: all40ranges per mode and1360GPUactivities per measured step. Every mode has the same interior CUDA launch/API counts:192cuLaunchKernel,256cudaLaunchKernelExC,656cudaLaunchKernel,256cudaMemsetAsync and708cudaStreamIsCapturing calls. There are no `cudaEvent*`, `cudaDeviceSynchronize` or `cudaStreamSynchronize` runtime calls inside these forward CMD windows. CMD boundary synchronization occurs outside the queried range and is not excluded from overall perturbation analysis by this observation.

## Interpretation and limits

Observed: approximately70ms of GPU idle time between forward activities remains in native and in fake CMD-off profiles. Thus forced sub-operation synchronization inside forward does not explain this scoped gap. Similar active compute, activity count and profiled host windows support preserving the original distinction between event elapsed, GPU-active computation and whole-step elapsed. The difference is not evidence of additional fake GPU work or an overlap-slowdown effect in this overlap-off case.

Inference: CPU launch scheduling, Python/PyTorch work and observer overhead contribute to the gaps. The CUDA API measurements cover only about7.6–8.4ms inside roughly93–99ms host windows. Nsight used `--sample=none --cpuctxsw=none`; this evidence cannot divide remaining CPU time among those causes. Across-profile differences also include separate allocations and observer/runtime variance. No scaling factor, post-hoc subtraction of ordinary idle gaps, core format change, or5%/10%acceptance is introduced. Existing full-matrix computation and simulator comparison remain the next acceptance evidence; native profiling perturbation still prevents treating these GPU execution spans as unperturbed phase elapsed.
