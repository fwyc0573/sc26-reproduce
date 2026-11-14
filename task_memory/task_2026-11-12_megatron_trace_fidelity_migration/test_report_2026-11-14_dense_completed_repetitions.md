# Completed corrected Dense repetitions

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Completed two-repetition inspection:160 qualified GPU samples and64 active comparisons; maximum error0.465902%; retained raw elapsed differences and incomplete formal status. |

This diagnostic consumes existing corrected Dense captures from `exp-1113-233310-179776`. It does not qualify the unfinished three-repetition matrix. Each selected repetition must contain four logical ranks, four modes, five warmup and ten measured steps; all captures and exports must have completed strict work. Compare GPU active time to the corresponding qualified native GPU active time. Report raw CMD elapsed separately, including absolute and relative differences; their different meanings do not establish a timer defect.

The existing inspector is `tests/integration/megatron_fidelity/inspect_dense_completed_repetition.py`. Its accounting is unchanged; the output description now applies to either original or corrected Dense captures. `dense_formal_completed_controls_1114h.json` is an exact snapshot from the original Dense worktree, with60/72 commands complete and no completion flag added. Repetitions 0/1 each have24 completed commands.

CPU preparation: local Python 3.10.6; existing inspector import/CLI, three negative repetition checks (-1, incomplete2, out-of-range3), Python 3.9 grammar and `git diff --check`: PASS. No new test suite. Exact launch dry-run: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-completed-launch-1114h.py --dry-run > /data/ycfeng/tmp/megatron-dense-completed-dry-run-1114h.json`. Actual SDK payload:0 GPU / 8 CPU / 32 GB / codesign, required nodeAffinity excludes Dense0346, pinned company image, current local `/data/ycfeng` NFS source; PASS. Eleven source/input hashes are retained.

Actual command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-completed-launch-1114h.py`. Worker `/data/ycfeng/tmp/megatron-dense-completed-worker-1114h.py` invokes the existing inspector for repetitions 0/1 with the snapshot and `old_dense_native_scoped_compute_1113b.json`. Expected output:16 captures / 8 exports,160 measured samples and80 qualified GPU samples per repetition;32 individual rank/mode/phase activity comparisons per repetition. Original formal source and the native/analysis waiters remain unchanged.

Business inspection and terminal/source verification are complete; full three-repetition acceptance remains pending. Cloud destination: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_completed_diagnostic_1114h`.

## Verified execution

Job `exp-1114-115331-726300`: Succeeded, container exit 0 / restart 0, owner39278 exit 0. Worker11:53:40–11:55:31HKT on November 14, 2026, node0195, Python 3.9.18, original pinned company image;0 GPU / 8 CPU / 32 GB. Personal API verifies creator `i-fengyicheng`, current local NFS source, image digest and actual placement away from Dense0346. All 11 source/input hashes are unchanged and this reader's freeze is released. Original Dense source freeze remains active.

Both selected repetitions cover16 captures / 8 exports, four ranks × four modes × ten measured samples. Total 320 measured samples and160 qualified GPU samples; unknown/unclassified activity counts are zero. CPU independent recomputation command: `python3 /data/ycfeng/tmp/megatron-dense-completed-summary-check-1114h.py` (Python 3.10.6). It verifies64active and64 raw elapsed comparisons, all medians, actual references, absolute/relative errors and local/cloud business hashes:PASS. The raw reports were read through authenticated SSH from the exact personal-cloud paths, with `timeout 60s tar`, into `/data/ycfeng/tmp/megatron-dense-completed-analysis-1114h`. No capture or Nsight export was repeated.

Selected results: `dense_completed_repetition0_1114h.json`, `dense_completed_repetition1_1114h.json`; independent comparison: `dense_completed_comparison_1114h.json`. Each selected report points to its full cloud report and records input hashes. Native references below are the median of the three qualified native run medians, per rank and component. Totals are computed per complete step before taking medians; independently aggregated phase medians need not sum to the total median.

## Timing observations

Native GPU-active reference, milliseconds:

| Rank | Total | Forward | Backward/finalization | Optimizer |
| --- | ---: | ---: | ---: | ---: |
| 0 | 167.523414 | 20.638433 | 58.245410 | 88.633183 |
| 1 | 167.627303 | 20.651590 | 58.322692 | 88.663959 |
| 2 | 167.754436 | 22.309541 | 57.418669 | 88.056129 |
| 3 | 168.047576 | 22.363202 | 57.600205 | 88.072587 |

CMD-on durations without Nsight/NVTX, milliseconds. The final column is the maximum fake/native active-time relative difference across the four components and both profiled modes for that rank/repetition; it is a different comparison from the CMD elapsed columns.

| Repetition | Rank | CMD total | CMD forward | CMD backward/finalization | CMD optimizer | Maximum active error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 217.680 | 64.400 | 66.810 | 86.680 | 0.237741% |
| 0 | 1 | 217.550 | 64.260 | 67.085 | 86.585 | 0.244097% |
| 0 | 2 | 244.425 | 67.750 | 88.245 | 86.775 | 0.196149% |
| 0 | 3 | 220.320 | 68.530 | 64.835 | 86.860 | 0.388925% |
| 1 | 0 | 220.915 | 65.840 | 68.035 | 86.720 | 0.158762% |
| 1 | 1 | 219.720 | 65.780 | 67.485 | 86.585 | 0.238333% |
| 1 | 2 | 221.000 | 68.610 | 65.190 | 86.930 | 0.130290% |
| 1 | 3 | 217.055 | 66.395 | 63.885 | 86.780 | 0.465902% |

All64 active comparisons are below the numerical 5% bound; maximum 0.465901518%. This is partial diagnostic evidence, not the required formal three-repetition PASS. Raw CMD total217.055–244.425ms remains29.162827–45.704046% above the167.523414–168.047577ms native-active reference. Every absolute and relative component difference remains in the selected JSON; none is hidden by the total.

Adding the combined Nsight/NVTX observation to CMD-on changes the recorded CMD totals by50.494017–68.153141%, forward by44.344848–50.999562%, backward by98.368180–168.373564%, and optimizer by1.730503–4.064011%, across these eight rank/repetition pairs. Within the two profiled modes, toggling CMD changes GPU-active duration by at most0.150307212% across all components. These are separate-run observations; they do not independently quantify Nsight versusNVTX overhead or prove an unperturbed phase elapsed time. Fake whole-step wall time includes extensive experiment replay I/O and is not an observer-overhead or compute oracle.

## RCA result and unresolved measurement

Observed: actual qualified GPU activity agrees closely at every inspected rank/component, while coarse elapsed durations are substantially higher. This supports retaining the previously measured distinction between CUDA-event elapsed, GPU-active work, and whole-step elapsed. Prior exact forward evidence in `test_report_2026-11-13_dense_forward_gap.md` shows substantial gaps in both native and CMD-off fake, with no interior forward synchronization APIs. The current results do not justify subtracting those normal gaps, applying a scale, or replacing coarse F/B/optimizer operations. The already verified explicit replay exclusion remains separate from these normal execution gaps.

New observed variability: rank2 / repetition0 CMD backward/finalization median 88.245 ms versus 65.190 ms in repetition1. Its ten repetition0 samples are 82.33–209.40 ms. The maximum is sample8: `backward_step` 204.61 ms plus `dp_allreduce` 4.79 ms; optimizer is 86.78 ms. Other repetition0 DP-finalization durations remain 4.79–4.84 ms. The excess is localized to backward elapsed, not that finalization boundary. Cause is UNKNOWN: this CMD-only run has no simultaneous Nsight activity record, so neither a CPU scheduling delay nor slow GPU execution can be asserted for that exact sample. Preserve every sample and consume repetition2 before deciding on further measurement. Do not discard the outlier or rerun it silently.

Remaining acceptance: the third corrected repetition, complete strict-work verdict, independent observer limits, all 90 simulator comparisons and the 10% step bound. Qwen TP2 full-state/default work, fixed-target migration, overlap, B/A and final skill delivery remain unfinished.
