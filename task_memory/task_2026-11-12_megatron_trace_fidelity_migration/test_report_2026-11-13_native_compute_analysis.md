# Native Compute Attribution Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Prepared zero-GPU analysis of completed native Nsight controls; verified aggregation and qualification on CPU. |

## Scope and command

`tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py` exports the three existing Nsight reports after the native job completes, calls the existing launch-correlation analyzer, retains raw launch evidence in personal cloud storage and emits per-rank measured-step compute/communication/phase summaries. It retains unknown activities and refuses compute qualification for missing/duplicate rank-steps, unclassified computation or incomplete launch attribution. Total union is independent of phase totals; phase intervals may overlap. An unqualified attribution result is a diagnostic artifact and is not a timing pass. Analysis uses the same company image with zero GPUs and starts only after the measured workload releases its containers.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_controls_1112a --local-report /data/ycfeng/tmp/megatron-native-compute-proposed.json --dry-run
```

CPU Python3.12.13: three export commands, Python3.9 AST compatibility **PASS**. Direct `summarize_steps(analysis,1,2)` probe uses four ranks with three steps each: forward kernel[0,4]ms, backward kernel[3,5]ms, optimizer memset[6,7]ms. Expected total union6ms versus phase4/2/1ms, actual exact on all ranks: **PASS**. Four injected failures (missing step, duplicate step, unknown activity, unclassified compute) all reject qualification: **4/4 PASS**. Selected check: `native_compute_analysis_cpu_check.json`. GPU-export/schema/attribution results remain pending; no native/fake timing accuracy is claimed.

## Initial native timing observation

Native job `exp-1113-001906-468817` has completed repetitions0/1 off and Nsight with complete successful4F4B optimizer work. Distributed step medians are296.687994 /297.657618ms off versus420.087663 /459.756069ms Nsight+NVTX. The large observation perturbation must be reported and diagnosed before accepting compute or step predictions. The complete native run later finished all three repetitions: off median297.657618ms, Nsight+NVTX420.431020ms, absolute122.773401ms/relative41.246517% perturbation; see test_report_2026-11-13_native_complete_step.md. Native compute attribution remains pending. Profiler wall time is not the unperturbed step denominator.
