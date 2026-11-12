# Native Complete-Step Measurement Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Prepared the accepted native5/10/3 off/Nsight commands and verified complete-step boundaries, work counts and aggregation on CPU. |

## Change and expected behavior

`tests/integration/megatron_fidelity/capture_old_dense_native_controls.py` measures the actual native train_step from gradient reset through scheduler/post-optimizer work. It synchronizes only at complete-step start/end, counts actual schedule forward/backward calls and optimizer outcomes, and writes all rank samples after execution. Off mode adds no step NVTX ranges and requires CMD timing disabled. Nsight observation requires phase-boundary sync mode none. It adds no tensor snapshots or hashes inside measured steps.

`run_old_dense_native_controls.py` reuses `old_dense_fit.py`'s existing approved Dense model/topology/optimizer command. Default accepted configuration: four native ranks, five warmup plus ten measured steps, three independent process repetitions, trace off then Nsight mode per repetition, loss scale128. Each distributed step value is the maximum of corresponding per-rank step times, before within-run/across-run medians; all samples and spread remain in the report. Missing ranks/steps, incorrect4F4B work, missing optimizer, skipped or nonfinite updates fail work qualification. The driver retains Nsight reports for later compute attribution. Native off/Nsight perturbation is reported separately from fake or simulator accuracy.

This preparation addresses P3's missing native unperturbed complete-step denominator. It does not change production modules, the formal protocol, the running strict replay source, or acceptance thresholds. GPU execution follows strict state result inspection and avoids shared measurement resources.

## CPU verification

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13. Exact dry-run:

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/run_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_controls_1112a --local-report /data/ycfeng/tmp/megatron-native-control-proposed.json --dry-run
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-native-controls-hook-check.py
```

- Python3.9-compatible AST and six-command dry-run: **PASS**. All commands use four native processes/PP2/GBS8/train_iters15/warmup5/trace_start6/loss128/CMD off/boundary sync none; exactly three off and three Nsight commands.
- Actual capture function bodies, mocked off and NVTX modes: **2/2 PASS**. Each six-step probe preserves4F4B/one optimizer and the native return value, marks the sixth step measured, uses exactly12 boundary synchronizations, and emits0/6 step NVTX ranges respectively. No per-operation synchronization is added by this wrapper.
- Four-rank synthetic step times135..144ms after warmup aggregate to139.5ms: **PASS**. Six fault injections (missing/wrong rank, missing step, missing backward, skipped/nonfinite optimizer) are all rejected: **6/6 PASS**.

Selected evidence: `native_controls_cpu_check.json` and `native_controls_hook_check.json`. Actual native step times, profiler perturbation, compute attribution and matched fake/simulator bounds remain **pending**. CPU checks do not establish GPU accuracy.
