# Complete Dense Three-Repetition Comparison

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded all formal inputs, ninety corrected simulations, per-operation integrity and separate active/elapsed/step findings. |

All72capture/export commands completed, with48captures and24Nsight exports. All480measured fake samples remain, including240qualified GPU observations. The corrected per-step inputs preserve all6120record payloads outside batch_id across360trace files. Independent checks verify4680get_batch/forward/backward/optimizer durations exactly and every one of90actual/predicted/error calculations. All360rank-step total compute sums differ by at most0.000005798340ms, from the existing loss suboperation's floating-point timestamp subtraction.

The CMD-only median across three run medians is327.230000ms versus native302.472951ms,24.757049ms/8.184880%. Repetition0 remainsFAIL at14.937550%; no formal step PASS is claimed. All GPU-active comparisons are within5%, with the worst individual rank/repetition/phase difference0.537940677%, but those values are independent observations, not the original coarse event durations.

## Existing Coarse Operations and Independent GPU Activity

All quantities below are milliseconds. Each value is the median of the three within-run complete-step medians, for the same rank and workload. `CMD elapsed` is the existing unprofiled fake timer total. `Fake active` comes from the separately profiled CMD+NVTX control; `Native active` is its corresponding real distributed GPU interval union. Backward includes gradient finalization; all-step total is formed independently to avoid double counting.

| Rank | Phase | CMD elapsed | Fake active | Native active | Active absolute error | Active relative error | Elapsed–active absolute difference | Elapsed–active relative difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | total | 219.595000 | 167.424232 | 167.523414 | 0.099181 | 0.059205% | 52.071586 | 31.083169% |
| 0 | forward | 65.555000 | 20.604290 | 20.638433 | 0.034143 | 0.165432% | 44.916567 | 217.635549% |
| 0 | backward | 67.945000 | 58.194224 | 58.245410 | 0.051185 | 0.087879% | 9.699590 | 16.652970% |
| 0 | optimizer | 86.720000 | 88.639006 | 88.633183 | 0.005824 | 0.006571% | 1.913183 | 2.158540% |
| 1 | total | 218.495000 | 167.490679 | 167.627303 | 0.136624 | 0.081505% | 50.867697 | 30.345711% |
| 1 | forward | 64.615000 | 20.602086 | 20.651590 | 0.049504 | 0.239713% | 43.963410 | 212.881478% |
| 1 | backward | 67.485000 | 58.243143 | 58.322692 | 0.079549 | 0.136395% | 9.162309 | 15.709681% |
| 1 | optimizer | 86.585000 | 88.632532 | 88.663959 | 0.031427 | 0.035445% | 2.078959 | 2.344762% |
| 2 | total | 221.000000 | 167.781624 | 167.754436 | 0.027188 | 0.016207% | 53.245564 | 31.740182% |
| 2 | forward | 67.750000 | 22.265781 | 22.309541 | 0.043760 | 0.196149% | 45.440459 | 203.681730% |
| 2 | backward | 65.190000 | 57.392872 | 57.418669 | 0.025796 | 0.044926% | 7.771331 | 13.534503% |
| 2 | optimizer | 86.930000 | 88.113034 | 88.056129 | 0.056905 | 0.064624% | 1.126129 | 1.278876% |
| 3 | total | 217.055000 | 167.798136 | 168.047576 | 0.249441 | 0.148435% | 49.007424 | 29.162827% |
| 3 | forward | 66.395000 | 22.288001 | 22.363202 | 0.075201 | 0.336273% | 44.031798 | 196.893971% |
| 3 | backward | 63.885000 | 57.424854 | 57.600205 | 0.175351 | 0.304427% | 6.284795 | 10.911064% |
| 3 | optimizer | 86.810000 | 88.109571 | 88.072587 | 0.036984 | 0.041992% | 1.262587 | 1.433576% |

The final two columns compare different time quantities. Their large differences do not establish a timer defect. The existing native and trace-off fake forward evidence already observes ordinary launch gaps inside forward. No ordinary launch gap was subtracted or relabeled as communication. The complete three-repetition observer controls preserve the same conclusion: toggling CMD within profiled runs changes GPU-active medians by at most0.150307212%, while the combined Nsight/NVTX observer changes coarse elapsed totals materially. This evidence does not isolate the observer's individual causes or measure unprofiled GPU activities directly.

## Corrected Complete-Step Simulation

Each input uses the unchanged simulator and analytical communication backend, overlap off,4ranks/TP1/PP2/DP2,4microbatches. Native references use the maximum corresponding rank completion in the unperturbed trace-off run. The following table keeps every repetition separate. Sample failures are reported as spread evidence; within-run median is the repeated-window estimate.

| Input | Repetition | Predicted ms | Actual ms | Absolute error ms | Relative error | Median at10% | Samples above10% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| active_on_nvtx | 0 | 257.105000 | 302.472951 | 45.367951 | 14.999011% | FAIL | 10/10 |
| active_on_nvtx | 1 | 257.115000 | 304.567497 | 47.452497 | 15.580289% | FAIL | 10/10 |
| active_on_nvtx | 2 | 257.095000 | 297.405431 | 40.310431 | 13.554033% | FAIL | 10/10 |
| event_on | 0 | 347.655000 | 302.472951 | 45.182049 | 14.937550% | FAIL | 10/10 |
| event_on | 1 | 327.230000 | 304.567497 | 22.662503 | 7.440880% | PASS | 2/10 |
| event_on | 2 | 325.780000 | 297.405431 | 28.374569 | 9.540703% | PASS | 4/10 |
| event_on_nvtx | 0 | 514.010000 | 302.472951 | 211.537049 | 69.935857% | FAIL | 10/10 |
| event_on_nvtx | 1 | 502.525000 | 304.567497 | 197.957503 | 64.996267% | FAIL | 10/10 |
| event_on_nvtx | 2 | 496.315000 | 297.405431 | 198.909569 | 66.881620% | FAIL | 10/10 |

`event_on` retains ordinary CMD event elapsed values; `event_on_nvtx` retains elapsed values from the combined observed run; `active_on_nvtx` retains independent GPU-active intervals in the same coarse operations. Only batch IDs changed. Original automatic90simulation outputs, which used the wrong per-batch lookup, are preserved in the output-shapes worktree and original cloud results; their aggregated5.326774% event_on number is unqualified. The corrected8.184880% aggregate is descriptive and cannot compensate for repetition0FAIL.

All30active-based simulations underestimate native steps, with repeated median errors13.554033–15.580289%. This demonstrates that GPU-active op totals alone do not account for the native step. Existing evidence identifies material launch gaps, but the remaining critical-path difference also includes modeled communication and schedule timing; it cannot be assigned wholly to host gaps from these aggregates. No synthetic delay, ordinary-gap subtraction or scaling factor was applied.

The rank2/repetition0/sample8CMD-only backward durations23.51/71.78/89.55/19.77ms remain intact, total204.61ms. Its prediction467.15ms versus actual299.451984ms gives56.001638% error. This run has no simultaneous Nsight observation: its variation cause remainsUNKNOWN. All samples, including this one, are retained.

## Exact Verification Commands and Environment

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`, code commit6205d38for the batch alignment (native audit path commit58c4ffehas no simulation effect). Local Python3.12.13 is `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`. Capture/analysis used the company pinned image, worker Python3.9.18, H800/codesign, actual creator and localNFS recorded in ended_owner_verification_1114m.json. CPU simulations ran with `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `TMPDIR=/data/ycfeng/tmp` and `prlimit --as=32212254720`.

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-dense-formal-rebase-1114m.py
SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp prlimit --as=32212254720 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -u tests/integration/megatron_fidelity/compare_old_dense_simulation.py --simulation-inputs task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_formal_simulation_inputs_rebased_1114m.json --trace-root /data/ycfeng/tmp/megatron-dense-formal-rebased-1114m/inputs --native-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_1113b.json --schedule-directory /data/ycfeng/tmp/megatron-dense-native-schedule-1113 --output-directory /data/ycfeng/tmp/megatron-dense-formal-rebased-1114m/results --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_formal_step_comparison_rebased_1114m.json --step-relative-tolerance 0.10
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-dense-formal-integrity-1114m.py
```

Expected:360files and6120unchanged payloads;90complete simulations;4680coarse durations exactly retained; all error arithmetic independently exact. Actual: allPASS. Formal compute/step acceptance:NOT COMPLETE, due elapsed/activity semantics, observer uncertainty and failed CMD-only repetition0. Source/result paths and SHA256bindings are in the four1114mJSON reports. Full results and logs remain `/data/ycfeng/tmp/megatron-dense-formal-rebased-1114m`; raw/profiling cloud inputs remain the existing task-owned cloud directories.

## Next Mainline Work

Use the complete native/fake observations to diagnose the step-critical-path gap without repeating the completed forward-gap query. Compare communication operation identity/count/size, actual launch dependencies and analytical durations separately from compute activity/elapsed spans. Any material simulator interface/data format change requires a concrete proposal under the task's approval rules. Actual TP2CPU/state work proceeds independently. Migration, overlap, B full-model fake functionality, A accuracy and final skills remain pending.
