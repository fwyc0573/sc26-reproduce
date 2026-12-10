# Ticket 10: controlled main-thread CPU crossover

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-11 | Compare every original rank-7 forward on both CPU placements before a general eight-rank retest. |

**Result.** On the original H800 and replay input, forcing the issuing main thread onto logical CPU 169 during a forward made all 80 measured forwards slower than on CPU 170. Median added elapsed time was **15.910 ms** (mean 16.522, range 0.290–68.860); both assignment directions were positive at all 40 positions. Median gross main-thread CPU also increased, by **16.881 ms** (all 80 positive). Gross time includes original replay I/O and exit; it is not the previous net CPU measure. Applying the identical assignment labels to the two independently run *unpinned* controls gave 40 positive / 40 negative, median **+0.005 ms**, mean −0.264 ms. This isolates the effect of the allowed CPU under these worker conditions. It does not identify which property of those two physical cores caused it, the residency of the original uninstrumented capture, or how often the distributed native workload hit the same condition.

**Experiment.** Same Formal4 expert-overlap workload: PP2, TP1, CP1, EP2, dense DP4, `--overlap-grad-reduce`, eight microbatches, five warmup and ten measured ordinals. One non-preemptible H800/codesign with 8 logical CPUs, allowed `56–59,168–171`, NUMA1, same physical H800 `GPU-d24f54f3-cd4c-571b-727c-0722a96ed279` on `gpu-h800-0235`. CPU 169 shares physical core 1 with 57; 170 shares physical core 2 with 58 (package 1). `exp-1211-015237-611095`, UID `ed1cf2d6-9106-4490-9cfe-d7e1ffb8c4b3`. Four independent processes A1/X/Y/A2. A1/A2 used only the original replay CUDA events. X/Y changed only the issuing thread’s allowed CPU outside the original forward CMD entry/exit; four slots per CPU per ordinal, inverse assignments across X/Y. No added CUDA events, stack collection, NVTX or CUPTI. All comparisons use the original replay-excluded CMD CUDA elapsed; neither the native eight-rank reference nor the simulator was changed. Frozen source/control protocol: `analysis/protocol.md` in the evidence archive.

**Controls and interpretation.** The original CUDA clock counts and output trace survived a CPU fixture (6,650 event creates/records; 82 event synchronizations, 4,406 elapsed calls, per fixture; no H800 in this local check). During the actual captures each of 160 requested windows recorded the correct singleton mask at original entry and exit and restored the original mask. Input identity includes ordered child descriptors, routing, reductions, receives, original operands and replay readiness. Worker thread snapshots give elapsed ticks and last observed CPU before/after a step; they do not measure simultaneous sibling execution, other processes, IRQ time, cache interference or frequency. An equal 8 MiB SHA-256 instruction workload *after* training took median 5.906 vs 5.761 ms CPU in X and 5.884 vs 5.764 ms in Y (169 vs 170). The small ~2–3% post-run effect cannot be extrapolated to training; there are no hardware counters to distinguish instructions, clock speed and stalls.

| Ordinal | Mean elapsed 169 minus 170, ms (8 identical inputs) | Same labels applied to A1/A2, ms |
| ---: | ---: | ---: |
| 5 | +12.52 | +0.04 |
| 6 | +16.78 | −0.19 |
| 7 | +21.86 | +1.58 |
| 8 | +16.41 | −2.69 |
| 9 | +12.02 | −0.79 |
| 10 | +18.07 | +0.16 |
| 11 | +21.09 | +0.39 |
| 12 | +16.42 | +0.45 |
| 13 | +16.82 | +2.14 |
| 14 | +13.23 | −3.73 |

The rank-7 process median across all 80 forwards was 42.720 / 46.005 / 49.070 / 44.600 ms for A1/X/Y/A2. Every ordinal and every position is retained. The signed difference of two graph medians need not equal the median step difference. This is a diagnostic with one hardware allocation and fixed process order. Formal4 remains 721.455 vs 667.745131 ms, +53.710 ms / +8.043468%, with four separate backward or total compute misses; no formal repetition or release was promoted.

**Original complete graph with one new rank.** Network schedules, transport prices and the other seven ranks are unchanged. Each reported median covers all ten original ordinals, relative to the same historical 667.745131 ms. Each synthetic CPU-only graph selects the measured slot by its requested CPU, never by its observed speed. Neither unpinned new process improves over the original.

| Rank-7 input | Replaced commands | Predicted (ms) | Absolute error (ms) | Signed relative error | Steps within 10% |
|---|---|---:|---:|---:|---:|
| A1 | forward-only | 740.635 | 72.890 | +10.916% | 4/10 |
| A1 | all-commands | 738.980 | 71.235 | +10.668% | 4/10 |
| X | forward-only | 768.695 | 100.950 | +15.118% | 2/10 |
| X | all-commands | 766.565 | 98.820 | +14.799% | 2/10 |
| Y | forward-only | 755.195 | 87.450 | +13.096% | 2/10 |
| Y | all-commands | 749.510 | 81.765 | +12.245% | 2/10 |
| A2 | forward-only | 730.550 | 62.805 | +9.406% | 6/10 |
| A2 | all-commands | 731.930 | 64.185 | +9.612% | 6/10 |
| all169 | forward-only | 822.695 | 154.950 | +23.205% | 0/10 |
| all170 | forward-only | 709.470 | 41.725 | +6.249% | 8/10 |

| Ordinal | Original native max (ms) | Original graph (ms) | All 169 (ms) | All 170 (ms) |
|---:|---:|---:|---:|---:|
| 5 | 663.144 | 718.560 | 803.060 | 718.560 |
| 6 | 670.680 | 800.370 | 834.580 | 700.380 |
| 7 | 674.648 | 687.970 | 870.280 | 695.370 |
| 8 | 680.502 | 712.260 | 825.420 | 694.110 |
| 9 | 679.851 | 735.930 | 783.960 | 735.930 |
| 10 | 664.810 | 687.230 | 837.410 | 692.850 |
| 11 | 674.422 | 687.530 | 860.250 | 691.540 |
| 12 | 663.183 | 769.650 | 819.970 | 769.650 |
| 13 | 662.972 | 793.230 | 819.120 | 742.030 |
| 14 | 664.708 | 724.350 | 788.990 | 724.350 |

Changing just those 80 rank-7 inputs from all169 to all170 reduces the diagnostic median by **113.225 ms**. All170 is **11.985 ms** below the original formal prediction (−1.795 percentage points of signed error). This is not a decomposition of the historical discrepancy: the historical CPU residency is unknown and neither synthetic input is an independently captured population of eight ranks. The actual no-new-observer controls are +10.916% and +9.406% under the same forward-only substitution. No production hard-coded affinity, calibration factor or change to backward behavior.

**Reproduction and archive.** Worker Python 3.12.13, torch 2.11.0+cu130, driver 570.124.06. CPU analysis Python 3.10.6; simulator Python 3.12.13. GPU/replica succeeded, container exit 0, 418 seconds, no restarts. Independent full readback verified 19 files / 64,592,871 bytes in `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/t10-rank7-affinity-1211-a0`. The full argv and hashes for the original workloads, the negative controls and each step are in `worker/manifest.json`, `worker/terminal.json`, `analysis/paired-results.json` and `e2e/results/steps.tsv` of the [evidence archive](phase_m_expert_overlap_20261211_rank7_affinity.tar.gz). Archive re-opened and every member verified: 77 members / 128,425 bytes / SHA-256 `4cea01f659f1f596b67ccafd5f223fc490a69c30a43cdae90c5198eecaaf7cea`. [Paired forward and control plot](rank7_affinity_pairs_20261211.png).

```sh
cd /data/ycfeng/tmp/t10-rank7-affinity-1211
systemd-run --user --quiet --scope -p MemoryMax=30G timeout 60s python3 -B analysis/pairs.py
cd e2e
systemd-run --user --quiet --scope -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B affinity_e2e.py
python3 -B finish.py
```

Archive `analysis/cleanup.json` records a parallel cleanup of 63 closed and reconstructible files, releasing 1,717,116,928 allocated bytes. Current raw timing inputs and original retained profiler captures were not selected. The next test uses deterministic, NUMA-local rank masks chosen from the node topology before timing, for both fresh native and replay on a new eight-card node; no old denominator can prove that this new policy was in effect historically.
