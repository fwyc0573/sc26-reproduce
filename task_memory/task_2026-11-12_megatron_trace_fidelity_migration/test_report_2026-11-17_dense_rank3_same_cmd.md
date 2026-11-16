# Dense Rank3 Same-CMD Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Independently verified completed results and historical terminal evidence; corrected current status. |

Execution, strict work and GPU activity coverage pass for all 30 measured samples under 3 repetitions of 5 warmup plus 10 measured steps. All 120 sample/phase active-compute comparisons are within 5%, maximum 1.081969449%. Raw coarse elapsed has 73 sample/phase failures above 5%; its maximum is 53.844282896%. Formal compute acceptance remains false. The profiler-observed active agreement is evidence against missing arithmetic; it cannot replace the agreed coarse timing criteria or establish observer overhead.

Values use the median of the three repetition medians. Predicted means strict fake, actual means matched native; phase medians must not be added to obtain total.

| Metric | Phase | Predicted ms | Actual ms | Absolute error ms | Relative error | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| coarse_elapsed | total | 351.445000000 | 460.735000000 | 109.290000000 | 23.720793949% | Raw span only; not compute acceptance |
| compute_active | total | 168.206813500 | 168.419041500 | 0.212228000 | 0.126011880% | PASS for active diagnosis |
| coarse_elapsed | forward | 95.935000000 | 99.900000000 | 3.965000000 | 3.968968969% | Raw span only; not compute acceptance |
| compute_active | forward | 22.419645000 | 22.509011500 | 0.089366500 | 0.397025431% | PASS for active diagnosis |
| coarse_elapsed | backward | 164.520000000 | 256.540000000 | 92.020000000 | 35.869649957% | Raw span only; not compute acceptance |
| compute_active | backward | 57.643109000 | 57.854376000 | 0.211267000 | 0.365170303% | PASS for active diagnosis |
| coarse_elapsed | optimizer | 90.705000000 | 89.930000000 | 0.775000000 | 0.861781386% | Raw span only; not compute acceptance |
| compute_active | optimizer | 88.134438000 | 88.063661000 | 0.070777000 | 0.080370268% | PASS for active diagnosis |

In repetition0, native/fake dp_allreduce event medians are 54.03/4.91ms with compute-active 4.664031/4.6633675ms. Native/fake ep_allreduce spans are 42.025/0ms with no compute. Native/fake backward_step spans are 160.355/155.52ms and active 53.1913525/52.9806855ms. These observed same-CMD values show that raw backward totals include real communication intentionally bypassed by fake mode. Loss_func has 14.135/1.685ms event spans with active 0.065871/0.065969ms. Inspected pretrain_gpt.py:loss_func invokes average_losses_across_data_parallel_group; megatron/training/utils.py uses the existing allreduce wrapper with func=loss_func. This confirms a real communication path within the native loss operation. The precise wait/kernel contribution to the remaining loss span is not quantified here. Ordinary launch gaps remain included; no factor, scalar deduction or replacement of coarse ops was applied.

Independent canonical analysis SHA256 f84f713497ec76b58e44fb20aa83e69ce3773383cc5e7e8610aac6fec19f9d9d matches the local business. Controls SHA256 5fea2c99e162016d12eef61f195de22ed070c9f4375ba51ce6f768076dcd6602 matches the final twelve commands and six exports. Each sample's actual reference values independently equal native_event_activity_1114ez.json. Selected evidence: dense_rank3_rca_verified_1117b.json and completed_cloud_verified_1117b.json. The existing analyzer analyze_dense_cmd_rank.py was not changed or rerun.

Exact execution: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-rank-rca-launch-1115jo.py`. CPU analysis exp-1115-085927-690778 used Python3.9.18, 0GPU/8CPU/32GB, the old company image. Original producer exp-1115-020941-715401 ran ranks2/3 sequentially on one H800. Independent checks: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-terminal-history-1117b.py`; `ssh shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 60s python3 -' < /data/ycfeng/tmp/megatron-cloud-verification-1117a.py`; the same read-only SSH command with megatron-rank3-op-read-1117b.py, followed by `python3 /data/ycfeng/tmp/megatron-record-completions-1117b.py`.

Fresh personal RJob histories for producer, CPU analyzer and target strict fake are Succeeded with one successful replica each. Saved terminal receipts verify container exit0/restart0/company image/current-job local NFS; all366/11/1663 source hashes remain unchanged. The historical Pods have been garbage-collected: the first live-Pod inspection returned404 for exp-1115-020941-715401-cfcd2084. Historical RJob and saved container evidence remain available. All local owner processes are absent; the old tool sessions are unavailable, so their tool exit codes are UNKNOWN, not inferred0. Their source freezes are released after complete business and canonical checks. completed_readers_history_1117b.json preserves this boundary.

Full compute/observer/default/overlap matrix, other target Dense ranks, migrated Qwen, full fake and A-stage remain unfinished. Original raw forward7.121256% and default15.589188% failures remain retained; the independently corrected default thirty-step pass is a separate result.
