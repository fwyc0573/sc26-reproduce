# Dense Rank Communication Metadata

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded the rank-specific DP shape defect, regression, and all 90 retained simulations. |

The simulator now applies the matching rank trace's tensor shape and dtype when it overlays a schedule operation. The stage-level profile had populated a nonempty fallback using the stage ID as a rank key; the overlay previously preserved that value. An actual parser/schedule/rank-expansion regression reproduced rank2 receiving rank1's shape before the fix.

Native manifests and fake traces agree: ranks0/1 use DP shape `[3440705536]`, ranks2/3 use `[3432325120]`, all `torch.float16`. Native DP memberships are `[0,1]` and `[2,3]`. Tied-embedding reductions have shape `[51328,4096]`, FP16, membership `[0,2]` for the inspected ranks. This excludes the earlier FP32-gradient hypothesis. Exact native metadata paths are retained in `dense_rank_metadata_integrity_1114r.json`.

## Verification

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`. Python: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, 3.12.13. No GPU allocated and no capture/export repeated.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py -k rank_trace
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py
SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 prlimit --as=32212254720 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -u tests/integration/megatron_fidelity/compare_old_dense_simulation.py --simulation-inputs task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_formal_simulation_inputs_rebased_1114m.json --trace-root /data/ycfeng/tmp/megatron-dense-formal-rebased-1114m/inputs --native-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_1113b.json --schedule-directory /data/ycfeng/tmp/megatron-dense-native-schedule-1113 --output-directory /data/ycfeng/tmp/megatron-dense-rank-metadata-1114r/results --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_formal_step_comparison_rank_metadata_1114r.json --step-relative-tolerance 0.10
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-dense-rank-metadata-integrity-1114r.py
```

Expected: the original regression fails on rank2; corrected trace metadata matches each rank, unchanged coarse durations and complete simulations. Actual: original regression FAIL in0.46s; corrected36checks PASS in0.69s;90simulations/360rank-steps completed;4680coarse durations exact;4320communication records checked. Exactly180rank2/3DP records changed shape. Their predicted duration decreases65.47→65.31ms. Every distributed step prediction and compute total remains unchanged.

The first simulation attempt omitted the previously required `SIMULATOR_HARDWARE_TYPE=H800_SXM` on this CPU host and failed before loading the trace because `nvidia-smi` is absent. Original error is `/data/ycfeng/tmp/megatron-dense-rank-metadata-1114q/results/active_on_nvtx/repetition0_sample5/simulation.log`. The corrected environment uses a new1114routput directory; no simulator behavior was changed to suppress the error.

## Timing Result and Limits

| CMD-only repetition | Predicted ms | Actual ms | Absolute error ms | Relative error | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 347.655 | 302.472950891 | 45.182049109 | 14.937550% | FAIL |
| 1 | 327.230 | 304.567497224 | 22.662502776 | 7.440880% | PASS for this median only |
| 2 | 325.780 | 297.405431047 | 28.374568953 | 9.540703% | PASS for this median only |

Metadata correction passes. Formal task acceptance remains false. Unchanged predictions show this metadata defect cannot explain the retained step error. Complete native communication count/dependencies and backend latency remain under investigation; this check does not establish that every native collective is already represented. CMD-only backward variability remains UNKNOWN. Event elapsed, GPU-active and step elapsed retain their original distinct meanings. All original samples and outputs remain intact.
