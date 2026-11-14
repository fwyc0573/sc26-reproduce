# Dense Rank2 Same-CMD Timing Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Independently qualified thirty same-CMD samples, compared raw/active durations and identified explicit zero-grad attribution. |

## Result

The complete rank2 diagnostic is PASS for execution, strict work and GPU activity coverage. Every measured sample/phase has active compute error below5%; the maximum is0.753816644%. This is one rank's diagnosis, not formal matrix acceptance. Raw event elapsed differs substantially from the native event capture, while actual active compute is closely matched. Keep these distinct metrics; do not infer missing arithmetic from the raw total alone.

## Commands and environment

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-rank-rca-launch-1115hb.py
```

Prepared AST/import and SDK resource checks are recorded in `dense_rank_rca_preflight_1115hb.json`. Launcher `/data/ycfeng/tmp/megatron-dense-rank-rca-launch-1115hb.py` submits worker `/data/ycfeng/tmp/megatron-dense-rank-rca-worker-1115hb.py`. Worker executes `tests/integration/megatron_fidelity/analyze_dense_cmd_rank.py`; exact arguments are in `dense_rank_rca_business_1115hb.json`. Python3.9.18/old company Megatron interpreter, zero GPU/eight CPU/32000Mi/codesign, job exp-1115-055951-521999. Its original producer runs the matched old-source Dense TP1/PP2/DP2/FP16 case on H800. Three repetitions, five warmup plus ten measured steps each. Existing native reference `native_event_activity_1114ez.json` supplies the corresponding rank/repetition/ordinal. This analyzes on_nvtx observations with profiler overhead; the timing-on/off and unperturbed step controls remain separate.

Cloud SQLite and full report stay under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_cmd_diagnostic_1115as/`. Full result: rank2_rca_1115hb/analysis.json. Selected local report: `dense_rank2_rca_1115hb.json`. Authenticated cloud verification independently checks30 qualified samples, all unknown/unclassified activity counts zero, report SHA against business, and selected summaries. Personal API `current_readers_1115hc.json` verifies creator, exact company image/local NFS, Succeeded/container0/restart0 and all11 unchanged frozen files. Owner5863 exits0 and is consumed; only this completed CPU reader is released.

## Phase comparisons

Values below use the median of each run's ten complete-step totals, then the median of the three run medians. Phase medians must not be added to reconstruct the total. Predicted denotes strict fake; actual denotes the matched native capture. Absolute differences are milliseconds, and relative error is abs(predicted-actual)/abs(actual).

| Metric | Phase | Predicted ms | Actual ms | Absolute error ms | Relative error | Observation |
| --- | --- | --- | --- | --- | --- | --- |
| Raw coarse elapsed | total | 355.880000 | 461.830000 | 105.950000 | 22.941342% | Raw span differs; not a compute-only verdict |
| Raw coarse elapsed | forward | 97.055000 | 98.185000 | 1.130000 | 1.150889% | Run1 separately reaches5.744392% |
| Raw coarse elapsed | backward | 167.535000 | 274.745000 | 107.210000 | 39.021638% | Includes gradient-communication CMD spans |
| Raw coarse elapsed | optimizer | 90.680000 | 89.865000 | 0.815000 | 0.906916% | Native standalone zero-grad has no timed event span |
| Active compute | total | 168.161743 | 168.2622325 | 0.1004895 | 0.059722% | All samples/phases below5% |
| Active compute | forward | 22.4068625 | 22.423836 | 0.0169735 | 0.075694% | All samples/phases below5% |
| Active compute | backward | 57.6576695 | 57.725366 | 0.0676965 | 0.117273% | All samples/phases below5% |
| Active compute | optimizer | 88.140613 | 88.057115 | 0.083498 | 0.094823% | Includes native explicit zero-grad compute |

All three repetitions and all per-operation raw differences are retained in selected JSON reports. No repetition failure is averaged into a formal PASS.

## Causal evidence

1. The raw backward phase groups backward_step, dp_allreduce and ep_allreduce. In repetition1, native/fake dp_allreduce event medians are47.48/4.91ms, while active compute within those commands is4.664/4.663ms. Native/fake ep_allreduce event medians are42.45/0ms, with zero compute on both sides. Thus a substantial part of the raw backward difference comes from actual communication and its event span. Treating the whole native elapsed phase as compute would count communication that fake intentionally bypasses. The remaining backward_step spans differ while active compute is matched; ordinary gaps remain reported rather than deducted.
2. Native/fake backward_step event medians in repetition1 are173.625/162.630ms, while active medians are52.991/52.994ms. A coarse event includes gaps between kernels. The observed numerical difference alone does not establish capture bias or permit multiplying durations by a factor. The independently qualified work and active compute supply evidence against missing arithmetic for this rank.
3. A native optimizer event's command active total excludes a separate gradient reset region. Targeted readonly SQLite inspection of rank2/repetition1/sample5 confirms the other4.036784ms are four zero-fill kernels launched under `optimizer_step|phase=compute|optimizer_phase=zero_grad`. This is the explicit existing native zero_grad_cmd at `megatron/training/training.py:1173`, not an unknown activity or a new op. The phase total correctly includes it; a per-timed-CMD sum alone would omit it. Evidence: `native_rank2_optimizer_cmd_uids_1115hd.json` and `native_rank2_zero_grad_identity_1115he.json`.
4. Strict on/off wall medians are dominated by replay I/O: repetition0 on64017.317ms/off72008.232ms (-11.097225%); repetition1 on64722.078ms/off64660.037ms (+0.095949%); repetition2 on64988.501ms/off68133.855ms (-4.616433%). The direction changes and I/O scale prevent using this wall difference alone as instrumentation compute overhead.

## Decision and limits

Do not add a scalar correction or remove ordinary gaps based on this result. Preserve coarse operations and the original event measurements, and continue the required complete controls. This rank supports compute-work agreement under the diagnostic profiler, while communication spans, independent observer perturbation and unperturbed simulator step remain separate conditions. The historical Dense forward7.121255760% and default simulator357.310vs309.120606631ms/15.589188276% failures remain unresolved acceptance evidence. Rank3 is still running; target native input publication, migrated strict state, full B/default/overlap/full-fake and A accuracy are unfinished.
