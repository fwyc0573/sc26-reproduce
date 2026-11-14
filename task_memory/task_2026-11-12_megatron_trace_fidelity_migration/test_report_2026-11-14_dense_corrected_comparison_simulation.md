# Complete Corrected Dense CMD Comparison and Simulation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Preserved complete coarse comparisons, failed CPU execution, recovered simulations, and the observed residual forward spike. |

## Scope and expectations

P3/P4, old Megatron source on `trace-fidelity-native-mp-analysis` at `88544ab`. Dense GPT-6.7B, TP1/PP2/DP2, four logical ranks, four microbatches per optimizer step, overlap disabled. Both captures contain three independent repetitions of five warmup and ten measured complete steps. All 120 rank-steps and all 30 distributed steps are retained. Compute total and F/B/optimizer each require <=5%; simulated step requires <=10%. Raw CMD spans include communication/waits and do not establish pure-compute acceptance.

## Execution and environment

Company image: `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Company Python3.9.18/Torch2.1.2; local independent comparison rerun Python3.10.6. Local personal launcher Python3.10.6/brainpp2.8.6, StepMind Python RJobBackend, i-fengyicheng, codesign, current-host NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`.

Exact company command arrays and logs are retained in `dense_corrected_analysis_submission_1114eq.json`, `dense_corrected_simulation_submission_1114er.json`, `dense_corrected_analysis_cpu_1114eq.json`, and `dense_corrected_simulation_cpu_1114er.json`. These commands use `compare_dense_native_cmd.py`, `prepare_old_dense_simulation.py`, and `compare_old_dense_simulation.py` under `tests/integration/megatron_fidelity/`. Simulator hardware is explicitly `SIMULATOR_HARDWARE_TYPE=H800_SXM` in the recovered CPU worker.

Independent local rerun:

```bash
python3 tests/integration/megatron_fidelity/compare_dense_native_cmd.py   --native-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_native_mp_cmd_1114bm.json   --fake-controls /data/ycfeng/tmp/megatron-dense-corrected-small-captures-1114ep/offline_controls.json   --modes on --compute-relative-tolerance 0.05   --output /data/ycfeng/tmp/megatron-dense-coarse-rerun-1114et.json
```

Actual output: `DENSE_NATIVE_FAKE_CMD_COMPLETE 120 120`; all78 operation summaries equal the independently retained report exactly. The offline control only redirects reads to12 hash-qualified small capture files; it does not run or change a workload. Local `dense_corrected_small_capture_sources_1114ep.json` records1878953bytes, original cloud paths and hashes. Full-report equality across local/company runtimes has a maximum8.526512829121202e-14ms total-accumulation difference; no timing tolerance or recorded sample is modified.

## Observed coarse comparison

`dense_corrected_coarse_integrity_1114er.json` independently checks1920 directly recorded CMD durations at all120 measured rank-steps. All120 emitted zero-duration embedding communication records are preserved. Maximum per-rank/per-repetition median operation errors:

| CMD operation | Maximum relative error | Interpretation |
| --- | ---: | --- |
| forward_step | 5.748974833% | FAIL against5%; repetition1/rank3:65.760ms fake vs62.185ms native, absolute3.575ms. |
| backward_step | 2.825941981% | Group medians within5%; individual sample failures remain. |
| optimizer_step | 0.882302059% | Group medians within5%; this remains raw parent CMD elapsed. |

Raw backward phase differs by roughly40–49% because it includes actual native DP and embedding collectives. Repetition0/rank0 `backward_step`61.455ms fake/60.390ms native (absolute1.065ms,1.763537%); `dp_allreduce`4.795/47.340ms; existing `ep_allreduce`0/2.730ms denotes Dense embedding communication. This is not evidence of a missing backward_step command. Detailed totals, each rank/repetition/phase and every sample remain in `dense_corrected_native_cmd_comparison_1114ep.json` and `dense_corrected_native_cmd_1114eq.json`.

## Observed simulation

All30 samples use the same corrected traces, existing schedule and native instrumentation-off reference. Both backend runs complete; `modes.*.within_step_tolerance` is an aggregate-median field and cannot override a failing sample.

| Backend | Repetition | Predicted median ms | Actual median ms | Absolute error ms | Relative error | Max sample error | Samples above10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0 | 322.610000 | 302.472951 | 20.137049 | 6.657471% | 7.966528% | 0 |
| Default | 1 | 323.935000 | 304.567497 | 19.367503 | 6.359018% | 15.589188% | 1 |
| Default | 2 | 322.270000 | 297.405431 | 24.864569 | 8.360496% | 9.665594% | 0 |
| Measured all-reduce | 0 | 298.310000 | 302.472951 | 4.162951 | 1.376305% | 2.529770% | 0 |
| Measured all-reduce | 1 | 299.635000 | 304.567497 | 4.932497 | 1.619509% | 7.728179% | 0 |
| Measured all-reduce | 2 | 297.970000 | 297.405431 | 0.564569 | 0.189831% | 1.568222% | 0 |

Default overall step check: FAIL, one of30 samples exceeds10%. Measured all-reduce step check: PASS, all30 samples <=10%. Neither result proves compute, overlap, migration, B-stage completion, or full task completion. The paired default-minus-measured result is24.300ms at every retained step, to floating precision. This isolates a systematic backend contribution without establishing its physical cause.

## Residual cause investigation

Default failure is repetition1/sample5:357.310ms prediction vs309.120606631ms actual, absolute48.189393369ms,15.589188276%. The measured backend predicts333.010ms for the same input,7.728178859% error.

Corrected fake rank2's first forward CMD at this sample is51.560ms; its other three forwards are15.600,15.510,14.910ms. Full forward total97.580ms vs native65.970ms, absolute31.610ms,47.915719266%. The next nine measured samples retain ordinary first-forward durations16.210–17.810ms. Existing capture has no Nsight activity for this exact CMD, so host launch gap, GPU execution/contention, and replay exclusion remain falsifiable hypotheses, not confirmed causes. See `dense_corrected_residual_rca_1114eu.json`. No sample is discarded or replaced.

## CPU failure and recovery

`exp-1114-225114-933399`/owner25034: Failed/exit1. Native-event prerequisites passed: four subop tests, six exact native argv parses, actual compiled dataset helper and Nsight2024.4.2; complete coarse comparison and120 input traces were prepared. First simulation failed with `OSError: [Errno 8] Exec format error: 'nvidia-smi'` during automatic hardware detection on a zero-GPU worker. The existing explicit hardware environment variable was absent. The original business report remains `execution_completed:false`; passed prerequisites are reused individually.

`exp-1114-225616-364838`/owner25675: Succeeded/exit0. Only the affected60 simulations were rerun with the existing explicit H800_SXM configuration. No core fallback or behavior change was added. Independent personal API verifies both actual terminal states, containers, image, creator, NFS and445/447 unchanged source hashes. Both freezes are released in `ended_owner_verification_1114er.json`/`ended_owner_verification_1114es.json`.

Failure collector completed six classes of reads, while RJob and Replica all-operation audit reads timed out. Their result is unavailable, not empty. Exact original evidence remains `/data/ycfeng/tmp/megatron-rca-exp-1114-225114-933399/`. Large simulation outputs stay in `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_corrected_full_simulation_1114er/`; prepared inputs are in `dense_corrected_full_analysis_1114eq/inputs/` under the same personal cloud root.

## Current next measurement and limits

Native event experiment `exp-1114-230013-718212`/owner91983 has4H800, six on/on_nvtx commands, parent global CMD and event subops, and354 frozen inputs. Latest independent inspection is Starting with all354 hashes unchanged; no business result yet. Preserve the live owner and input freeze. Its purpose is testing whether global scalar wall intervals include already queued optimizer computation. The existing scalar activity helper assumes a following cudaDeviceSynchronize and must not be used as an event-mode failure gate.

The invalid original CPU diagnostic `exp-1114-192446-136320` still requires its separately stated stop approval;443 declared inputs remain frozen. It does not block the independent corrected comparison or native event experiment. Required Qwen formal/default/overlap, fixed-target migration, B full fake, A and experience skill delivery remain unfinished.
