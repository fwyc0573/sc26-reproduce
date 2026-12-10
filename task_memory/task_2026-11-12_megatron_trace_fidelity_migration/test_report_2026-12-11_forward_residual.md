# Ticket 10: which forward inputs still stretch the eight-rank training step?

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-11 | Locate the two remaining slow steps after changing rank 7; test the joint rank 0/7 effect independently on the original graph. |

**Result on the original full graph.** Replacing only the 160 forward commands of ranks 0 and 7, using the corresponding measured PAIR8 forward intervals, lowered the ten-step median from 721.455 to **675.255 ms** against the unchanged 667.745131 ms native reference. The signed difference fell from +53.710 ms to **+7.510 ms (+1.125%)**. All ten ordinals were within 10%. No bound CPU 170 input participates in this comparison. The other six ranks' forward inputs, all backward inputs, bucket launch offsets, communication descriptors and service prices stayed fixed. This is a diagnosis of the formal inputs, not a fix or a new official result.

| Forward inputs replaced on the unmodified graph | Predicted median ms | Native median ms | Absolute error ms | Signed error | Steps within 10% |
|---|---:|---:|---:|---:|---:|
| None (original Formal4) | 721.455 | 667.745 | 53.710 | +8.043% | 7/10 |
| Only ranks 0 and 7 | 675.255 | 667.745 | 7.510 | +1.125% | 10/10 |
| Only the other six | 692.810 | 667.745 | 25.065 | +3.754% | 7/10 |
| All eight | 668.770 | 667.745 | 1.025 | +0.153% | 10/10 |

The two ranks alone save 46.200 ms; the other six alone save 28.645 ms; changing both groups saves 52.685 ms. These savings are **not additive**: another rank can determine completion after a change, and different steps can determine the median. The previous single-rank runs from the same original graph saved 6.045 ms (rank 0) and 18.410 ms (rank 7). The new two-rank result is not their sum.

**How we identified rank 0.** First freeze the [previous diagnostic](test_report_2026-12-11_rank7_affinity.md), where rank 7 uses each same-position forward measured on CPU 170. Its full-graph median was 709.470 ms (+6.249%). Using the same independent PAIR8 donor each time, substitute only one other rank's forward intervals, or all seven jointly. Each row below is a separate set of ten complete simulations. Ranks 0 and 4 were the only ranks among 0–6 whose forward replacement changed ordinals 12 or 13; rank 4 changed them by only 3.910/2.670 ms. With rank 0 changed they shortened by **81.020/57.490 ms**, to 688.630/684.540 ms (+3.837%/+3.253%). None of the other eight ordinals changed in that rank-0 intervention. This demonstrates influence on the critical path independently of who finished last.

| Extra forward inputs after fixing rank 7 | Predicted median ms | Absolute error ms | Signed error | Steps within 10% |
|---|---:|---:|---:|---:|
| None | 709.470 | 41.725 | +6.249% | 8/10 |
| rank0 | 694.740 | 26.995 | +4.043% | 10/10 |
| rank1 | 701.640 | 33.895 | +5.076% | 8/10 |
| rank2 | 709.470 | 41.725 | +6.249% | 8/10 |
| rank3 | 709.745 | 42.000 | +6.290% | 8/10 |
| rank4 | 709.470 | 41.725 | +6.249% | 8/10 |
| rank5 | 697.875 | 30.130 | +4.512% | 8/10 |
| rank6 | 698.770 | 31.025 | +4.646% | 8/10 |
| All seven | 692.580 | 24.835 | +3.719% | 10/10 |

**Raw forward measurements and physical limits.** All 16 original rank-0 forwards at ordinals 12 and 13 exceeded their matched PAIR8 inputs. The eight original commands summed to 126.790 and 86.280 ms more than their eight respective donors. Each was also longer than the median of the same slot in its own other nine steps (ordinal 12: +6.940 to +20.120 ms; ordinal 13: +6.420 to +18.750 ms). These are elapsed command times, not GPU-active time. The measured effects on step completion are smaller than those command sums.

The original timed rank-0 and rank-7 replays were on `gpu-h800-0235`, **different GPU UUIDs and disjoint time windows**. Rank 0 used `GPU-1425a4c0-3273-7850-4659-90cbd28e081e` at 19:48:29–19:50:10 HKT on December 10. Rank 7 used `GPU-d24f54f3-cd4c-571b-727c-0722a96ed279` at 20:03:01–20:04:48. The original timed receipts record eight allocated CPUs, not per-forward CPU residency. We cannot transfer rank 7's measured CPU169/170 causal result to rank 0. This exploratory grouping was selected after the conditional rank screen; rank, host, board and capture conditions are confounded. It is not an estimate of a host-wide penalty or a reason to exclude a class of hosts.

**Verification: PASS for the diagnostic; no formal repair.** Reconstructed all ten all170 trace/schedule input sets byte for byte and all eight per-rank finishes per step. The actual per-step maxima and original source hashes came from the existing sealed reports. Before replacement, match rank, ordinal, microbatch, phase, command, ordered collectives and local segment positions. The unchanged simulator finished all ranks with no pending work; every variant verified all 28,600 communication records across the ten steps. Eight conditional variants and two original-graph variants mean 100 new complete eight-rank simulations. Existing none/all-eight controls were not counted as new simulations. No GPU job was created for this analysis. Original rep0 remains +8.043%, 7/10 ordinals within 10%; four of 32 compute comparisons are still outside 5%, 8/24 releases, later repetitions and Ticket 12 remain held.

**Next decision.** Stop replacing more historical rank combinations. The [independent eight-rank experiment](test_report_2026-12-11_eight_rank_cpu_placement.md) was declared before these results and excludes this host. Its owner started on `gpu-h800-0326` and exposed both layouts. Judge the four predeclared fresh comparisons against their native variation. No simulator correction can be inferred by choosing a faster donor.

**Reproduction.** With the original receipt-backed inputs in place, unpack the evidence under `/data/ycfeng/tmp/t10-rank7-conditional-1211`. Original configuration: eight H800, PP2/TP1/CP1/EP2/dense DP4, gradient reduction overlap enabled, eight microbatches, five warmup plus ten measured steps. Simulator Python 3.12.13; table generation Python 3.10.6; no CUDA for these runs. The two families may run independently within the original nonoverlapping ordinal ranges:

```sh
cd /data/ycfeng/tmp/t10-rank7-conditional-1211
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/data/ycfeng/envs/megatron-core020-cu130/bin/python
for n in 5 7 9 11 13; do systemd-run --user --quiet --scope -p MemoryMax=30G timeout 60s "$py" -B conditional.py "$n" "$((n+1))"; done
for n in 5 10; do systemd-run --user --quiet --scope -p MemoryMax=30G timeout 60s "$py" -B host_groups.py "$n" "$((n+1))" "$((n+2))" "$((n+3))" "$((n+4))"; done
python3 -B summarize.py
python3 -B host_summary.py
```

[Code, predeclared controls, ten-step grids (actual/predicted/absolute/relative errors), raw rank-0 slot comparisons, per-rank timing owners and progress checkpoint](phase_m_expert_overlap_20261211_forward_residual.tar.gz): 34 members, 20,585 bytes, SHA-256 `4a0a6bb04f8221fcd0aeeb7618c63c0e210475ba7dd48d3e47974cf41adbe99e`. All archive members were re-opened and verified. The queue-only checkpoint inside the archive refers to the last `Pending` observation at 02:35:37 HKT; the subsequent worker receipt at 02:36:58 showed `Running` with both layouts.
