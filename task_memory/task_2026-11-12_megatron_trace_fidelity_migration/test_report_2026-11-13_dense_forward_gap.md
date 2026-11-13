# Dense forward execution gaps

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the scoped main-thread runtime query and separate unprofiled raw-duration disagreement; no timer correction follows. |
| 2026-11-13 | Added CPU-range intersection with actual GPU idle intervals; retained every original GPU metric and API count. |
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


## CPU-range intersection with GPU idle intervals

The same query now merges the nested PyTorch `op_id` NVTX intervals before intersecting them with the gaps between launch-attributed GPU activities. It retains the outer CMD thread/process identity and does not clip GPU activities to host windows. Runtime API ranges are merged with PyTorch ranges when reporting idle time outside both; this avoids counting nested CPU intervals twice. These are wall-clock intersections, not measurements of CPU utilization or causal attribution.

Exact collection command: `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 60s python3 -' < tests/integration/megatron_fidelity/inspect_dense_forward_gaps.py`. Remote interpreter remains Python3.12.3. Selected output is `old_dense_forward_gap_1113b.json`; raw local output is `/data/ycfeng/tmp/megatron-dense-forward-gap-cpu-intersection-1113b.json`. The independent CPU-scope query/output are `/data/ycfeng/tmp/megatron-dense-forward-cpu-scopes-1113.py` and `/data/ycfeng/tmp/megatron-dense-forward-cpu-scopes-1113.json`. Their cloud path spelling differs because one uses the authorized remote personal mount; both refer to the same four SQLite files.

Medians of ten complete four-forward steps, in milliseconds. Each column is aggregated independently and therefore should not be added directly to another median column.

| Profiled mode | GPU idle | Idle intersecting PyTorch CPU ranges | Idle outside PyTorch and runtime ranges | PyTorch CPU range union | Host outside PyTorch and runtime ranges |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native NVTX | 69.690175 | 43.393391 | 26.093967 | 59.181560 | 33.912841 |
| Fake NVTX-only, CMD off | 71.721728 | 44.356732 | 27.035855 | 59.002382 | 33.602570 |
| Fake original CMD on | 77.185555 | 48.165951 | 28.843180 | 63.165140 | 35.238081 |
| Fake replay-corrected CMD on | 72.615050 | 45.391070 | 27.045943 | 60.206731 | 33.562092 |

PASS: every measured step has1360GPUactivities and9500PyTorch ranges; all40sample records preserve every existing GPU metric, runtime API count and runtime API duration exactly. Per sample, GPU idle equals span minus active within1e-10ms, idle intersections lie within the idle interval union, and no idle interval lies outside its outer host CMD range. The separate CPU-scope query agrees on PyTorch and uncovered host unions. Local `python3 -` checks extracted `merged`/`intersection` functions via AST and verified nested, adjacent, disjoint and empty interval cases; the same invocation compared all original and extended JSON samples. `git diff --check` passes. No persistent test suite or GPU experiment was added for this read-only analysis.

Observed: native and CMD-off fake both spend substantial time between GPU activities while PyTorch CPU ranges are active. This narrows the investigation away from extra fake GPU work and interior synchronization. Inference remains limited: neither an enclosing PyTorch range nor an uncovered host interval divides normal Python/PyTorch launch cost, `emit_nvtx` cost and Nsight observer cost. The unperturbed phase elapsed comparison and formal compute/step criteria remain pending; no timing correction, scaling factor or acceptance claim follows from these intersections.


## Coarse main-thread CUDA runtime check

This final read-only extension consumes the same corrected rank0/repetition0 SQLite; it allocates no GPU. Command executed with local `/usr/bin/python3`3.10.6: `python3` sends `/data/ycfeng/tmp/megatron-dense-runtime-calls-readonly-1113ap.py` through SSH stdin to `test "$(id -un)" = i-fengyicheng && timeout 60s systemd-run --user --scope -p MemoryMax=30G python3 -`. Remote interpreter and exact query/input hashes are in `dense_cmd_runtime_calls_1113ap.json`; selected ten measured steps qualify. Raw stderr remains `/data/ycfeng/tmp/megatron-dense-runtime-calls-readonly-1113ap.log`.

Two initial query assertions rejected repeated CMD UIDs. Exact NVTX inspection found phase labels and autograd-node labels that reuse the coarse parent UID. Excluding both kinds leaves140distinct outer CMD ranges; no production attribution or timer behavior changed. The scoped query counts only calls on each outer CMD thread and excludes explicitly marked replay ranges.

Observed: forward has the same launch counts as the existing query and no interior synchronizing CUDA APIs. Optimizer main-thread medians include five cudaMemcpyAsync calls with45.102940ms combined API duration and five cudaStreamSynchronize calls with0.0168465ms combined duration. Backward has no counted main-thread runtime calls because its launches are on autograd worker threads; this cannot establish absence of backward synchronization. API durations are host observations and cannot be subtracted from GPU idle intervals.

The same-capture on_nvtx event medians are forward94.140ms, backward162.605ms and optimizer88.440ms. They differ from the non-Nsight `on` medians used by `dense_raw_compute_check_1113ao.json`: forward68.140ms, backward including finalization69.495ms and optimizer86.960ms. These modes must remain separate; observer overhead is a remaining formal comparison. The raw numerical check reruns `/data/ycfeng/tmp/megatron-dense-raw-compute-check-1113ao.py --evidence task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_corrected_rank0_on_nvtx_gpu_1113a.json --relative-tolerance 0.05` and intentionally exits1: total34.249891%, forward230.071708%, backward19.314124%, optimizer1.877710% against native active. This proves numerical disagreement under the stated quantities, not a timer defect.

Outcome: PASS for the ten-step main-thread query, expected FAIL for the raw elapsed-vs-active diagnostic. Existing measured active work remains qualified; formal all-rank/repetition/observer comparisons and simulator errors are pending. Stop extending this scoped query; consume the Dense formal matrix next. No timer, coarse operation, arbitrary scale or acceptance change is made from these observations.
