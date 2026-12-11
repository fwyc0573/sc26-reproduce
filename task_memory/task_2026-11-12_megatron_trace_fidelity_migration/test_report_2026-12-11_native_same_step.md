# Ticket 10: rank 7 in the same real distributed training step

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-11 | Close the native diagnostic after independent median, device-overlap and fixed-slot checks. |
| 2026-12-11 | Record verified terminal native same-step diagnostic and exposure. |
| 2026-12-11 | Freeze a single native diagnostic, with uninstrumented controls, after checking the archived trace coverage. |

**Question.** When wall time changes between two real runs, did rank 7 spend that time on the main CPU thread, runnable but waiting for a core, or outside its forward calls? Which device activity actually overlapped those exact intervals? A peer may delay rank 7; timing on one rank cannot by itself identify the originating rank. Historical Formal4 (+8.043468%), all four compute misses, 8/24 timed releases and the subsequent holds remain unchanged.

**Prior evidence.** The original three `qovref2` native Nsight captures explicitly disabled both sampling and CPU context switches. A read-only query of their 53-table SQLite exports found NVTX/kernel/copy data but no scheduler events. Nine native-off runs had zero command records for all 90 measured rank-7 steps. The original 14 target forwards in profiled rep0 contain 52.591 ms of recorded GPU activity in 833.263 ms of rank-7 host windows; same-slot references contain 55.566 ms in 843.544 ms. The remainder is not thread CPU. The independent PACK pre/post native changed by +93.71155314147472 ms in the difference of E2E medians. The gradient submission/wait host-call union fell 0.035 ms on the steps defining those medians. [Prior hardware run and readback](test_report_2026-12-11_eight_rank_cpu_placement.md).

**Design and interpretation fixed before new hardware data.** One new native-only diagnostic on 8×H800/codesign: the exact 15-step business command, 5 warmup + 10 measured, PP2 TP1 CP1 EP2, dense DP4, eight microbatches, gradient-reduction overlap, one fixed PACK layout, four separate processes per rank in A1/P1/P2/A2 order. A1/A2 run the original native capture. P1/P2 observe only rank 7. No serial fake rank replays, alternate layouts or new formal timing units. One attempt, ≤55 min from running, ≤2 GiB original output. Fixed order cannot separate time drift from observer effects.

- Use every original rank wall; E2E is the median of the ten within-step maxima. Compare P2−P1 and A2−A1 separately; report signs and absolute sizes. A difference of at least 93.71155314147472 ms in absolute E2E medians matches the *magnitude* of prior drift, and its sign must be reported. Smaller variations remain useful for characterizing these occurrences only. Do not require historical ordinals to recur or retry until they do. Preserve every ordinal, including unusual or negative differences.
- Report each P window against both A windows and their pre/post drift. If a P median is outside the range of both controls by more than the absolute A1/A2 median difference, flag it as outside the observed variation. Being inside does not certify observer neutrality. No phase/CPU/GPU deduction from an A-only difference. Keep causal conclusions about the historical drift unresolved unless the observation and intervention actually establish them.
- On P1/P2, use two snapshots around the existing native step timer (which already synchronizes at the end) and each forward. Thread time, runnable wait, and wall minus both are separate host components; the difference can include blocking and measurement error. Do not treat missing/disallowed/disabled scheduler accounting as zero. Keep signed residuals, snapshot span and the kernel's scheduler-accounting status. Within the same step, clip CUPTI kernels and memory activity on all streams to the host windows on `CLOCK_MONOTONIC`; classify NCCL kernels, other kernels and memory, counting overlap once. Uncovered device time is not proof of physical GPU idleness. GPU time is concurrent with host time. Report the whole step, the eight forwards, and the rest. The rank that sets the E2E max may not be rank 7. The largest paired ordinal difference is descriptive, never the acceptance metric.
- Admission: the authentic step/forward wrapper must produce 10 steps × 8 forwards and match the existing timer within 0.001 ms on CPU. Require same-business bindings, GPU UUID, CPU mask, preserved native walls per rank and loss-free device evidence on hardware; missing telemetry does not invalidate otherwise complete native walls. Record `NON_EXPOSURE` if topology cannot reproduce PACK. No new CUDA event or synchronization is added by the probe.

**CPU verification.** Python 3.12.13, original `phase-m-expert-overlap-reference-v2/megatron/profiler/core020_capture.py`. `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/t10-native-same-step-1211/preflight/clock.py`: 10 measured steps, 80 forwards; largest difference from original timer <0.000001 ms. A real CUPTI typed kernel record fed into the native collector across two step windows was kept in both; an interior record was kept once and an outside record was omitted. This tests interval handling, not GPU collection or access. Historical inputs, counts, and both prior workload and admission files are locked by the worker manifest.

**Review boundary.** [CC review prompt](review_prompt_2026-12-11_native_same_step.md). The requested first-party OAuth/VPS route passed authentication, then returned provider category `frontier_llm` on model `claude-opus-5-5`. No reviewer verdict, no retry or route change. Runner budgets: total 1800 s, idle 1500 s. The engineering assessment above is the executing team's, not an endorsed external review.

**Release.** Manifest `7b3c2ef82117934daf92849357b6bfff09ff9c7f0823272756c124722830285a`; Python `RJobBackend` owner `exp-1211-141158-775728`, UID `f940fd72-26aa-4846-9651-cf7f11855900`, created 2026-12-11 14:11:59 HKT. Personal authentication and 24 historical owners verified; zero active task GPUs before this request. The first local service had no workspace identity and stopped before the SDK or an attempt claim; the single actual submission uses the original authenticated local environment and remains under the launcher's watchdog. Destination `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/d11qov3-native-same-step`. This is an 8-GPU diagnostic, not a new formal timing unit.

**Pending checkpoint (14:17 HKT).** The personal SDK reported `QueueWaiting`: 4 H800 available to the queue for the 8-H800 request, no replica or business rows. The runner holds the original allocation; a separate CPU service `t10-native-same-step-1211-report` waits for its original verified terminal readback. The scorer reproduced the historical PACK drift exactly (`93.71155314147472 ms`) before any new measurement; 14 CPU checks passed, including independent interval partitions, missing telemetry and a change in the rank setting the E2E maximum. [Sealed source, admission, archive audit and CPU checks](phase_m_expert_overlap_20261211_native_same_step_preflight.tar.gz), 33 members, 66,697 bytes, SHA-256 `8abad97618170093bbebff288a388fe528dca145cbe454ddc6feabc5a46c8e0b`. The report service cannot create an allocation or change a formal measurement.


**Verified terminal result.** Verified same-step owner `exp-1211-141158-775728` on `gpu-h800-0187.host.platform.shaipower.com`: 71 cloud originals, 23,526,193 bytes. Eight-rank median wall: A1 650.599, P1 693.299, P2 679.469, A2 655.197 ms. P2−P1 -13.830 ms; off A2−A1 +4.599 ms. Matched the prior 93.712 ms magnitude in the observed pair: False; in the off pair: False. Telemetry issues: []. This does not identify the physical cause of the historical 8.043% error. [Sources, original receipts and all scored occurrences](phase_m_expert_overlap_20261211_native_same_step.tar.gz) (SHA-256 `3126fd81c67d684cc01e03dbe1ec705d249e4083c32da667a878994789ea5311`). Native CPU score: `python3 -B score/score.py launch/originals --out score/results` from the temporary work directory; Python 3.10.6.

**Milestone disposition: the historical slowdown was not reproduced.** The platform's terminal observation was 14:48:34 HKT on December 11 (Succeeded, exit 0, no restarts). The production score still compares 721.455 ms predicted to 667.745131 ms actual (+53.709869 ms, +8.043468%); this experiment changes neither value. It tests a different question: whether the earlier +93.711553 ms native-to-native change recurs on this fixed layout and, if so, what rank 7 was doing. It did not recur. Both probed medians exceed the slower control by more than the 4.599 ms between controls; this design cannot separate observer effects from run order.

A separate CPU read of the 71 hashed originals reconstructed every within-step maximum from the 32 business files and all 960 disjoint device-mask entries (20 steps × 3 windows × 16 masks) from the raw rank-7 activities. The latter used interval unions, intersections and inclusion–exclusion, independently of the scorer sweep; agreement was exact in integer nanoseconds. In the four terms defining P2−P1, the device union changed by −2.760240 ms, including −1.438212 ms in forward and −1.322028 ms outside forward. On the host axis, of the −13.781351 ms in rank-7 wall, −9.250710 ms was main-thread CPU and −4.530641 ms remained unclassified. Both kernels reported scheduler statistics disabled. The maximum rank was 5/4 in P1 and 4/6 in P2; rank 7 did not set a maximum in any of the 40 steps. GPU and CPU intervals overlap; this is not a split of the formal +53.710 ms.

**Do the replay's two original groups of slow forwards appear in the observed native work?** Use the [previously frozen replay positions and 6.47 ms rule](test_report_2026-12-11_rank7_forward_rca.md). This is a secondary descriptive comparison on the native host clock, not an equality between native host wall and replay CUDA-event elapsed. For each native forward, pick the actual middle of the other nine ordinals at the same microbatch in the same process, ordered by host wall. Use that same occurrence for all resource differences in the row. A sequence requires at least three consecutive microbatches above the fence. Values below are signed sums of differences, in ms.

| Native arm | Original ordinal / microbatches | Above fence | Wall | Main-thread CPU | Recorded device union |
| --- | --- | ---: | ---: | ---: | ---: |
| P1 | 6 / 0–5 | 0/6 | +0.646 | +0.931 | −0.263 |
| P1 | 13 / 0–7 | 0/8 | −0.955 | −1.511 | +0.230 |
| P2 | 6 / 0–5 | 0/6 | −0.387 | −0.421 | +0.275 |
| P2 | 13 / 0–7 | 0/8 | −5.382 | −5.188 | +0.071 |

Across all positions: one isolated crossing in P1, none in P2; zero sustained sequences in either process. A1/A2 did not collect forward counters. No additional native run, timing adjustment, production fix, or new formal release follows from this negative result. The strongest existing evidence on the [original graph](test_report_2026-12-10_formal4_e2e_components.md) remains its sensitivity to replay forward elapsed inputs; varying transport costs is a separate, much smaller intervention. Reopen a repair only with evidence for a specific controllable cause and verify on the unchanged workload. The formal compute and repetition holds are unchanged.

**Reproduction:** Python 3.10.6, standard library only. From the extracted supplement, with the verified native originals and scored report at `$E=/data/ycfeng/tmp/t10-native-same-step-1211` and `$T` this task directory, run `systemd-run --user --quiet --scope -p MemoryMax=30G timeout 60s python3 -B fixed_slots.py "$E" "$T"`. It checks both timeline hashes against the terminal cloud readback, clips and merges the raw activity intervals, and checks all 160 native forward wall/CPU/union values against the independently scored results. The prior 80 replay slots and fence come from the archived earlier milestone. [Reproduction script, output, progress self-check and disk receipt](phase_m_expert_overlap_20261211_native_fixed_slots.tar.gz), SHA-256 `f7088556271e265a19d3fc6c6b94f6c6a05b0ad05a4b95a7fa6d3135fce04d94`. No additional external reviewer verdict: the AGY quota window is still closed and the authorized CC route returned a provider refusal at design review.

### Detailed CPU results

Originals: `/data/ycfeng/tmp/t10-native-same-step-1211/launch/originals`. Identity evidence: placement receipt: eight rank hashes per arm checked; each retained timeline matched to its hash and rank7 PID. Times are ms unless labeled ns. A1/A2 are unprobed controls; P1/P2 are independent executions with a rank7 observer. Equal ordinals match workload positions, not the same physical execution.

## Drift and observer interpretation

Frozen historical magnitude: **93.71155314147472 ms**, absolute difference of the two independently computed E2E medians. A single extreme pair, the median of signed paired differences, and rank7 wall are different measures.

Observed P2 − P1: **-13.830246 ms** (absolute 13.830246); historical magnitude **not reached** in this comparison.

Unprobed A2 − A1: **+4.598659 ms** (absolute 4.598659); historical magnitude **not reached** in this comparison.

Nonrecurrence in these fresh runs cannot identify the historical cause. A magnitude match alone also does not establish a shared mechanism. No formal fidelity denominator is derived here.

**Observer: observed only.** Both observed medians fall above both control medians, compatible with observer distortion or time effects. The controls surround the observed runs in execution order. They do not measure the uninstrumented counterfactual at either probe time or separate observer cost from temporal drift. Rank7 components describe observed runs only.

Frozen descriptive flag: outside both A medians by strictly more than the absolute off/off drift. Off/off width 4.598659 ms. P1: True (above, outside distance 38.102085 ms); P2: True (above, outside distance 24.271838 ms). This flag does not identify an observer effect.

Same-ordinal positions against both unprobed controls (below / within / above): P1: 0 / 0 / 10; P2: 0 / 0 / 10.

## Medians of eight-rank maxima

| run | median | 5th step @ rank(s) | 6th step @ rank(s) | all tied ordinals (5th; 6th) |
| --- | --- | --- | --- | --- |
| A1 | 650.598622 | 7 @ r5 (650.509628) | 8 @ r5 (650.687616) | [7]; [8] |
| P1 | 693.299366 | 9 @ r5 (693.151073) | 11 @ r4 (693.447660) | [9]; [11] |
| P2 | 679.469120 | 8 @ r4 (679.437366) | 12 @ r6 (679.500873) | [8]; [12] |
| A2 | 655.197281 | 12 @ r5 (655.027723) | 13 @ r5 (655.366840) | [12]; [13] |

Ties use ordinal order to identify two concrete terms; other tied ordinals give the same E2E value but can have different rank7 components.

## All ten same-ordinal pairs and controls

| ordinal | A1 max @ rank(s) | P1 max @ rank(s) | P2 max @ rank(s) | A2 max @ rank(s) | P2−P1 | A2−A1 | Δ rank7 wall | Δ (max−rank7) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 655.556918 @ 6 | 712.920817 @ 4 | 705.552378 @ 4 | 659.229968 @ 4 | -7.368439 | +3.673050 | -7.119686 | -0.248753 |
| 6 | 653.423691 @ 6 | 697.906299 @ 6 | 683.078564 @ 5 | 651.669259 @ 4 | -14.827735 | -1.754432 | -15.016119 | +0.188384 |
| 7 | 650.509628 @ 5 | 694.368974 @ 4 | 682.140500 @ 5 | 653.953065 @ 4 | -12.228474 | +3.443438 | -12.221305 | -0.007169 |
| 8 | 650.687616 @ 5 | 689.148432 @ 5 | 679.437366 @ 4 | 663.276928 @ 4 | -9.711065 | +12.589311 | -9.735745 | +0.024680 |
| 9 | 638.986797 @ 4 | 693.151073 @ 5 | 677.532025 @ 4 | 659.396477 @ 4 | -15.619048 | +20.409680 | -17.648939 | +2.029891 |
| 10 | 657.612758 @ 4 | 692.651364 @ 5 | 678.224539 @ 6 | 657.889536 @ 4 | -14.426825 | +0.276778 | -14.243776 | -0.183049 |
| 11 | 645.934883 @ 5 | 693.447660 @ 4 | 681.259298 @ 4 | 647.936144 @ 5 | -12.188362 | +2.001261 | -12.188939 | +0.000577 |
| 12 | 639.806326 @ 5 | 701.628373 @ 5 | 679.500873 @ 6 | 655.027723 @ 5 | -22.127500 | +15.221396 | -21.840341 | -0.287158 |
| 13 | 640.810261 @ 4 | 682.801619 @ 5 | 669.692605 @ 5 | 655.366840 @ 5 | -13.109014 | +14.556579 | -13.019333 | -0.089682 |
| 14 | 655.503759 @ 6 | 674.247026 @ 4 | 672.369266 @ 5 | 650.505081 @ 4 | -1.877761 | -4.998678 | -2.068819 | +0.191058 |

| ordinal / statistic | P1−A1 | P1−A2 | P2−A1 | P2−A2 | P1 vs controls | P2 vs controls |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | +57.363898 | +53.690849 | +49.995460 | +46.322410 | above | above |
| 6 | +44.482607 | +46.237039 | +29.654873 | +31.409305 | above | above |
| 7 | +43.859347 | +40.415909 | +31.630873 | +28.187435 | above | above |
| 8 | +38.460815 | +25.871504 | +28.749750 | +16.160439 | above | above |
| 9 | +54.164276 | +33.754596 | +38.545228 | +18.135548 | above | above |
| 10 | +35.038606 | +34.761828 | +20.611782 | +20.335004 | above | above |
| 11 | +47.512777 | +45.511516 | +35.324415 | +33.323154 | above | above |
| 12 | +61.822047 | +46.600650 | +39.694547 | +24.473150 | above | above |
| 13 | +41.991359 | +27.434779 | +28.882344 | +14.325765 | above | above |
| 14 | +18.743267 | +23.741946 | +16.865507 | +21.864185 | above | above |
| arm medians | +42.700744 | +38.102085 | +28.870498 | +24.271838 | above | above |

E2E change = rank7 business-wall change + change in (maximum − rank7). This accounting identity gives no causal ownership of another rank’s wall. Each maximum includes all ties.

### Strongest absolute pair: ordinal 12 (P2 faster)

Terms: -1 × P1 ordinal 12 @ r5 (701.628373); +1 × P2 ordinal 12 @ r6 (679.500873).

E2E -22.127500; rank7 wall -21.840341; gap change -0.287158. At least one maximum belongs to another rank. The rank7 components alone cannot explain this E2E change.

| P2−P1 rank7 host | wall | thread_cpu | runnable_wait | unclassified | sched_run |
| --- | --- | --- | --- | --- | --- |
| step | -21.840341 | -17.759483 | unavailable | -4.080858 | -17.759483 |
| forward | -13.078080 | -12.045148 | unavailable | -1.032932 | -12.045148 |
| remainder | -8.762261 | -5.714335 | unavailable | -3.047926 | -5.714335 |

| rank7 device mask (P2−P1) | step | forward | remainder |
| --- | --- | --- | --- |
| uncovered | -9.183232 | -4.655423 | -4.527809 |
| NCCL | -12.702055 | -8.421064 | -4.280991 |
| non-NCCL | +0.034006 | +0.007428 | +0.026578 |
| NCCL+non-NCCL | +0.002976 | +0.000000 | +0.002976 |
| copy/memset | +0.015548 | +0.000195 | +0.015353 |
| NCCL+copy/memset | +0.001632 | +0.000000 | +0.001632 |
| non-NCCL+copy/memset | -0.009216 | -0.009216 | +0.000000 |

### Difference of E2E medians: components on the actual four terms

Terms: -0.5 × P1 ordinal 9 @ r5 (693.151073); -0.5 × P1 ordinal 11 @ r4 (693.447660); +0.5 × P2 ordinal 8 @ r4 (679.437366); +0.5 × P2 ordinal 12 @ r6 (679.500873).

E2E -13.830246; rank7 wall -13.781351; gap change -0.048895. At least one maximum belongs to another rank. The rank7 components alone cannot explain this E2E change.

| P2−P1 rank7 host | wall | thread_cpu | runnable_wait | unclassified | sched_run |
| --- | --- | --- | --- | --- | --- |
| step | -13.781351 | -9.250710 | unavailable | -4.530640 | -9.250710 |
| forward | -5.369280 | -4.905185 | unavailable | -0.464095 | -4.905185 |
| remainder | -8.412071 | -4.345524 | unavailable | -4.066546 | -4.345524 |

| rank7 device mask (P2−P1) | step | forward | remainder |
| --- | --- | --- | --- |
| uncovered | -11.021111 | -3.931068 | -7.090043 |
| NCCL | -1.896789 | -1.192084 | -0.704704 |
| non-NCCL | -0.869201 | -0.244109 | -0.625093 |
| NCCL+non-NCCL | -0.000032 | +0.000000 | -0.000032 |
| copy/memset | +0.005480 | -0.001155 | +0.006635 |
| NCCL+copy/memset | +0.001167 | +0.000000 | +0.001167 |
| non-NCCL+copy/memset | -0.000864 | -0.000864 | +0.000000 |

### Median of signed paired differences: -12.668744 ms at ordinals [13, 7]

Terms: -0.5 × P1 ordinal 13 @ r5 (682.801619); -0.5 × P1 ordinal 7 @ r4 (694.368974); +0.5 × P2 ordinal 13 @ r5 (669.692605); +0.5 × P2 ordinal 7 @ r5 (682.140500).

E2E -12.668744; rank7 wall -12.620319; gap change -0.048426. At least one maximum belongs to another rank. The rank7 components alone cannot explain this E2E change.

| P2−P1 rank7 host | wall | thread_cpu | runnable_wait | unclassified | sched_run |
| --- | --- | --- | --- | --- | --- |
| step | -12.620318 | -8.638300 | unavailable | -3.982019 | -8.638300 |
| forward | -6.662077 | -5.923899 | unavailable | -0.738178 | -5.923899 |
| remainder | -5.958242 | -2.714400 | unavailable | -3.243841 | -2.714400 |

| rank7 device mask (P2−P1) | step | forward | remainder |
| --- | --- | --- | --- |
| uncovered | -14.885635 | -10.286200 | -4.599435 |
| NCCL | +2.175709 | +3.628457 | -1.452748 |
| non-NCCL | +0.069983 | -0.004732 | +0.074715 |
| NCCL+non-NCCL | +0.006591 | +0.000000 | +0.006591 |
| copy/memset | +0.014441 | -0.000737 | +0.015179 |
| NCCL+copy/memset | -0.002544 | +0.000000 | -0.002544 |
| non-NCCL+copy/memset | +0.001136 | +0.001136 | +0.000000 |

## Rank7 physical occurrences

Signed unclassified = wall minus the available CPU and runnable components. If runnable wait is unsupported, this remainder includes any unobserved wait. `sched_run` is the independent schedstat running counter, not an additional component. `read_bound` is the sum of endpoint midpoint uncertainties for the contributing intervals; it bounds counter-read timing, not scheduler accounting lag. Unclassified is not a measurement of blocking. The device columns measure disjoint elapsed intervals on the same wall clock; never add them to host. Uncovered means no recorded classified or unnamed activity on this device in the interval; it does not establish CPU execution or GPU idleness.

P1: runnable distribution unsupported (kernel scheduler statistics disabled); kernel_sched_schedstats='0', producer schedstat_wait_observed=True, positive step wait recomputed=True. Unavailable never means zero.

### P1: pid 2658, tid 2658, CLOCK_MONOTONIC, CUPTI device 7

0 in-step kernel row(s) without a name. Mask bits: 1 NCCL (case-insensitive substring), 2 named non-NCCL kernel, 4 copy/peer/memset, 8 unnamed kernel. Mask 0 is uncovered. Half-open intervals are clipped to the native window. Repeated and overlapping intervals of one kind count once. Absent mask columns have zero duration.

| ordinal | rank7 scope | wall | thread_cpu | runnable_wait | unclassified | sched_run | read_bound |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | step | 712.554074 | 451.703874 | unavailable | 260.850200 | 451.703874 | 0.017563 |
| 5 | forward | 343.442359 | 339.498022 | unavailable | 3.944337 | 339.498022 | 0.124108 |
| 5 | remainder | 369.111715 | 112.205852 | unavailable | 256.905863 | 112.205852 | 0.141671 |
| 6 | step | 697.737579 | 445.464318 | unavailable | 252.273261 | 445.464318 | 0.012634 |
| 6 | forward | 337.454034 | 334.347145 | unavailable | 3.106889 | 334.347145 | 0.115731 |
| 6 | remainder | 360.283545 | 111.117173 | unavailable | 249.166372 | 111.117173 | 0.128369 |
| 7 | step | 694.179289 | 441.706452 | unavailable | 252.472837 | 441.706452 | 0.012305 |
| 7 | forward | 335.392315 | 331.977024 | unavailable | 3.415291 | 331.977024 | 0.111910 |
| 7 | remainder | 358.786974 | 109.729428 | unavailable | 249.057546 | 109.729428 | 0.124215 |
| 8 | step | 688.855012 | 439.995646 | unavailable | 248.859366 | 439.995646 | 0.011895 |
| 8 | forward | 331.492356 | 327.892725 | unavailable | 3.599631 | 327.892725 | 0.101385 |
| 8 | remainder | 357.362656 | 112.102921 | unavailable | 245.259735 | 112.102921 | 0.113283 |
| 9 | step | 692.929951 | 441.341557 | unavailable | 251.588394 | 441.341557 | 0.011015 |
| 9 | forward | 333.991899 | 330.372735 | unavailable | 3.619164 | 330.372735 | 0.110174 |
| 9 | remainder | 358.938052 | 110.968822 | unavailable | 247.969230 | 110.968822 | 0.121189 |
| 10 | step | 692.423622 | 444.994068 | unavailable | 247.429554 | 444.994068 | 0.012188 |
| 10 | forward | 338.142981 | 334.478997 | unavailable | 3.663984 | 334.478997 | 0.106951 |
| 10 | remainder | 354.280641 | 110.515071 | unavailable | 243.765570 | 110.515071 | 0.119142 |
| 11 | step | 693.173435 | 443.448527 | unavailable | 249.724908 | 443.448527 | 0.010933 |
| 11 | forward | 336.169873 | 332.537944 | unavailable | 3.631929 | 332.537944 | 0.108471 |
| 11 | remainder | 357.003562 | 110.910583 | unavailable | 246.092979 | 110.910583 | 0.119405 |
| 12 | step | 701.261760 | 451.746326 | unavailable | 249.515434 | 451.746326 | 0.011324 |
| 12 | forward | 344.593715 | 340.302940 | unavailable | 4.290775 | 340.302940 | 0.106313 |
| 12 | remainder | 356.668045 | 111.443386 | unavailable | 245.224659 | 111.443386 | 0.117637 |
| 13 | step | 682.569993 | 438.526863 | unavailable | 244.043130 | 438.526863 | 0.010959 |
| 13 | forward | 333.575322 | 329.721304 | unavailable | 3.854018 | 329.721304 | 0.104296 |
| 13 | remainder | 348.994671 | 108.805559 | unavailable | 240.189112 | 108.805559 | 0.115255 |
| 14 | step | 673.954637 | 430.911917 | unavailable | 243.042720 | 430.911917 | 0.010520 |
| 14 | forward | 329.744654 | 325.042455 | unavailable | 4.702199 | 325.042455 | 0.094522 |
| 14 | remainder | 344.209983 | 105.869462 | unavailable | 238.340521 | 105.869462 | 0.105042 |

| ordinal | rank7 device scope | uncovered | NCCL | non-NCCL | NCCL+non-NCCL | copy/memset | NCCL+copy/memset | non-NCCL+copy/memset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | step | 561.983002 | 90.869720 | 57.859396 | 0.695705 | 1.130187 | 0.012960 | 0.003104 |
| 5 | forward | 308.996720 | 9.831418 | 23.700735 | 0.000000 | 0.910382 | 0.000000 | 0.003104 |
| 5 | remainder | 252.986282 | 81.038302 | 34.158661 | 0.695705 | 0.219805 | 0.012960 | 0.000000 |
| 6 | step | 555.092529 | 81.101797 | 59.702096 | 0.693079 | 1.133711 | 0.014367 | 0.000000 |
| 6 | forward | 310.128132 | 2.108144 | 24.303600 | 0.000000 | 0.914158 | 0.000000 | 0.000000 |
| 6 | remainder | 244.964397 | 78.993653 | 35.398496 | 0.693079 | 0.219553 | 0.014367 | 0.000000 |
| 7 | step | 551.447088 | 81.906480 | 58.984911 | 0.697881 | 1.128368 | 0.014561 | 0.000000 |
| 7 | forward | 308.298272 | 2.101543 | 24.081123 | 0.000000 | 0.911377 | 0.000000 | 0.000000 |
| 7 | remainder | 243.148816 | 79.804937 | 34.903788 | 0.697881 | 0.216991 | 0.014561 | 0.000000 |
| 8 | step | 541.076095 | 86.649798 | 59.286118 | 0.696984 | 1.133121 | 0.012896 | 0.000000 |
| 8 | forward | 304.282920 | 2.103842 | 24.190512 | 0.000000 | 0.915082 | 0.000000 | 0.000000 |
| 8 | remainder | 236.793175 | 84.545956 | 35.095606 | 0.696984 | 0.218039 | 0.012896 | 0.000000 |
| 9 | step | 547.714819 | 84.109723 | 59.264659 | 0.694905 | 1.131348 | 0.012769 | 0.001728 |
| 9 | forward | 304.191603 | 4.735433 | 24.152015 | 0.000000 | 0.911120 | 0.000000 | 0.001728 |
| 9 | remainder | 243.523216 | 79.374290 | 35.112644 | 0.694905 | 0.220228 | 0.012769 | 0.000000 |
| 10 | step | 550.598520 | 81.769874 | 58.208649 | 0.698393 | 1.133307 | 0.014879 | 0.000000 |
| 10 | forward | 311.325018 | 2.094887 | 23.813159 | 0.000000 | 0.909917 | 0.000000 | 0.000000 |
| 10 | remainder | 239.273502 | 79.674987 | 34.395490 | 0.698393 | 0.223390 | 0.014879 | 0.000000 |
| 11 | step | 549.163844 | 81.730739 | 60.439762 | 0.697049 | 1.129657 | 0.012384 | 0.000000 |
| 11 | forward | 308.638894 | 2.114442 | 24.503457 | 0.000000 | 0.913080 | 0.000000 | 0.000000 |
| 11 | remainder | 240.524950 | 79.616297 | 35.936305 | 0.697049 | 0.216577 | 0.012384 | 0.000000 |
| 12 | step | 551.009293 | 89.737940 | 58.669596 | 0.696600 | 1.126091 | 0.013024 | 0.009216 |
| 12 | forward | 308.989184 | 10.701603 | 23.980199 | 0.000000 | 0.913513 | 0.000000 | 0.009216 |
| 12 | remainder | 242.020109 | 79.036337 | 34.689397 | 0.696600 | 0.212578 | 0.013024 | 0.000000 |
| 13 | step | 542.281841 | 79.969379 | 58.482383 | 0.693049 | 1.128334 | 0.015007 | 0.000000 |
| 13 | forward | 306.320665 | 2.416969 | 23.921156 | 0.000000 | 0.916532 | 0.000000 | 0.000000 |
| 13 | remainder | 235.961176 | 77.552410 | 34.561227 | 0.693049 | 0.211802 | 0.015007 | 0.000000 |
| 14 | step | 534.795996 | 78.735363 | 58.569763 | 0.700088 | 1.140692 | 0.012735 | 0.000000 |
| 14 | forward | 302.832806 | 2.041796 | 23.953582 | 0.000000 | 0.916470 | 0.000000 | 0.000000 |
| 14 | remainder | 231.963190 | 76.693567 | 34.616181 | 0.700088 | 0.224222 | 0.012735 | 0.000000 |

P2: runnable distribution unsupported (kernel scheduler statistics disabled); kernel_sched_schedstats='0', producer schedstat_wait_observed=True, positive step wait recomputed=True. Unavailable never means zero.

### P2: pid 4575, tid 4575, CLOCK_MONOTONIC, CUPTI device 7

0 in-step kernel row(s) without a name. Mask bits: 1 NCCL (case-insensitive substring), 2 named non-NCCL kernel, 4 copy/peer/memset, 8 unnamed kernel. Mask 0 is uncovered. Half-open intervals are clipped to the native window. Repeated and overlapping intervals of one kind count once. Absent mask columns have zero duration.

| ordinal | rank7 scope | wall | thread_cpu | runnable_wait | unclassified | sched_run | read_bound |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | step | 705.434388 | 444.330068 | unavailable | 261.104320 | 444.330068 | 0.017455 |
| 5 | forward | 339.594125 | 335.634616 | unavailable | 3.959509 | 335.634616 | 0.120727 |
| 5 | remainder | 365.840263 | 108.695452 | unavailable | 257.144811 | 108.695452 | 0.138183 |
| 6 | step | 682.721460 | 432.635070 | unavailable | 250.086390 | 432.635070 | 0.012446 |
| 6 | forward | 329.142068 | 326.120156 | unavailable | 3.021912 | 326.120156 | 0.103047 |
| 6 | remainder | 353.579392 | 106.514914 | unavailable | 247.064478 | 106.514914 | 0.115493 |
| 7 | step | 681.957985 | 434.814771 | unavailable | 247.143214 | 434.814771 | 0.012007 |
| 7 | forward | 331.149265 | 328.153858 | unavailable | 2.995407 | 328.153858 | 0.110695 |
| 7 | remainder | 350.808720 | 106.660913 | unavailable | 244.147807 | 106.660913 | 0.122705 |
| 8 | step | 679.119266 | 432.301821 | unavailable | 246.817445 | 432.301821 | 0.011427 |
| 8 | forward | 327.907577 | 324.842516 | unavailable | 3.065061 | 324.842516 | 0.100239 |
| 8 | remainder | 351.211689 | 107.459305 | unavailable | 243.752384 | 107.459305 | 0.111665 |
| 9 | step | 675.281013 | 428.621093 | unavailable | 246.659920 | 428.621093 | 0.010820 |
| 9 | forward | 327.657798 | 324.774478 | unavailable | 2.883320 | 324.774478 | 0.101722 |
| 9 | remainder | 347.623215 | 103.846615 | unavailable | 243.776600 | 103.846615 | 0.112543 |
| 10 | step | 678.179847 | 430.710997 | unavailable | 247.468850 | 430.710997 | 0.011860 |
| 10 | forward | 326.994257 | 323.723899 | unavailable | 3.270358 | 323.723899 | 0.100281 |
| 10 | remainder | 351.185590 | 106.987098 | unavailable | 244.198492 | 106.987098 | 0.112144 |
| 11 | step | 680.984496 | 432.460721 | unavailable | 248.523775 | 432.460721 | 0.011896 |
| 11 | forward | 329.060330 | 326.190620 | unavailable | 2.869710 | 326.190620 | 0.104624 |
| 11 | remainder | 351.924166 | 106.270101 | unavailable | 245.654065 | 106.270101 | 0.116518 |
| 12 | step | 679.421419 | 433.986843 | unavailable | 245.434576 | 433.986843 | 0.010718 |
| 12 | forward | 331.515635 | 328.257792 | unavailable | 3.257843 | 328.257792 | 0.107663 |
| 12 | remainder | 347.905784 | 105.729051 | unavailable | 242.176733 | 105.729051 | 0.118381 |
| 13 | step | 669.550660 | 428.141945 | unavailable | 241.408715 | 428.141945 | 0.011043 |
| 13 | forward | 324.494219 | 321.696672 | unavailable | 2.797547 | 321.696672 | 0.104296 |
| 13 | remainder | 345.056441 | 106.445273 | unavailable | 238.611168 | 106.445273 | 0.115338 |
| 14 | step | 671.885818 | 429.690558 | unavailable | 242.195260 | 429.690558 | 0.010751 |
| 14 | forward | 326.560928 | 323.832286 | unavailable | 2.728642 | 323.832286 | 0.106512 |
| 14 | remainder | 345.324890 | 105.858272 | unavailable | 239.466618 | 105.858272 | 0.117260 |

| ordinal | rank7 device scope | uncovered | NCCL | non-NCCL | NCCL+non-NCCL | copy/memset | NCCL+copy/memset | non-NCCL+copy/memset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | step | 567.627564 | 78.099002 | 57.863073 | 0.696921 | 1.134803 | 0.013025 | 0.000000 |
| 5 | forward | 312.774439 | 2.208099 | 23.700720 | 0.000000 | 0.910867 | 0.000000 | 0.000000 |
| 5 | remainder | 254.853125 | 75.890903 | 34.162353 | 0.696921 | 0.223936 | 0.013025 | 0.000000 |
| 6 | step | 541.230250 | 79.920614 | 59.728218 | 0.692793 | 1.135090 | 0.014495 | 0.000000 |
| 6 | forward | 301.812313 | 2.110313 | 24.306940 | 0.000000 | 0.912502 | 0.000000 | 0.000000 |
| 6 | remainder | 239.417937 | 77.810301 | 35.421278 | 0.692793 | 0.222588 | 0.014495 | 0.000000 |
| 7 | step | 532.460703 | 88.650545 | 58.982545 | 0.705623 | 1.144939 | 0.011359 | 0.002271 |
| 7 | forward | 296.742865 | 9.437406 | 24.053199 | 0.000000 | 0.913524 | 0.000000 | 0.002271 |
| 7 | remainder | 235.717838 | 79.213139 | 34.929346 | 0.705623 | 0.231415 | 0.011359 | 0.000000 |
| 8 | step | 533.010380 | 85.010999 | 59.262417 | 0.692313 | 1.130326 | 0.012831 | 0.000000 |
| 8 | forward | 300.634600 | 2.185167 | 24.179628 | 0.000000 | 0.908182 | 0.000000 | 0.000000 |
| 8 | remainder | 232.375780 | 82.825832 | 35.082789 | 0.692313 | 0.222144 | 0.012831 | 0.000000 |
| 9 | step | 538.792067 | 75.372208 | 59.259517 | 0.698458 | 1.145707 | 0.013056 | 0.000000 |
| 9 | forward | 300.483670 | 2.117473 | 24.139199 | 0.000000 | 0.917456 | 0.000000 | 0.000000 |
| 9 | remainder | 238.308397 | 73.254735 | 35.120318 | 0.698458 | 0.228251 | 0.013056 | 0.000000 |
| 10 | step | 539.205775 | 78.890214 | 58.218988 | 0.708056 | 1.142190 | 0.014624 | 0.000000 |
| 10 | forward | 300.161368 | 2.103330 | 23.813826 | 0.000000 | 0.915733 | 0.000000 | 0.000000 |
| 10 | remainder | 239.044407 | 76.786884 | 34.405162 | 0.708056 | 0.226457 | 0.014624 | 0.000000 |
| 11 | step | 527.732566 | 91.153699 | 60.252329 | 0.693913 | 1.136500 | 0.015489 | 0.000000 |
| 11 | forward | 300.341017 | 3.655574 | 24.154853 | 0.000000 | 0.908886 | 0.000000 | 0.000000 |
| 11 | remainder | 227.391549 | 87.498125 | 36.097476 | 0.693913 | 0.227614 | 0.015489 | 0.000000 |
| 12 | step | 541.826061 | 77.035885 | 58.703602 | 0.699576 | 1.141639 | 0.014656 | 0.000000 |
| 12 | forward | 304.333761 | 2.280539 | 23.987627 | 0.000000 | 0.913708 | 0.000000 | 0.000000 |
| 12 | remainder | 237.492300 | 74.755346 | 34.715975 | 0.699576 | 0.227931 | 0.014656 | 0.000000 |
| 13 | step | 531.496957 | 77.576733 | 58.624715 | 0.698489 | 1.140646 | 0.013120 | 0.000000 |
| 13 | forward | 297.303673 | 2.338020 | 23.939616 | 0.000000 | 0.912910 | 0.000000 | 0.000000 |
| 13 | remainder | 234.193284 | 75.238713 | 34.685099 | 0.698489 | 0.227736 | 0.013120 | 0.000000 |
| 14 | step | 534.243798 | 77.172505 | 58.633123 | 0.692631 | 1.130544 | 0.013217 | 0.000000 |
| 14 | forward | 299.645651 | 2.041255 | 23.958770 | 0.000000 | 0.915252 | 0.000000 | 0.000000 |
| 14 | remainder | 234.598147 | 75.131250 | 34.674353 | 0.692631 | 0.215292 | 0.013217 | 0.000000 |

The companion JSON retains all eight rank walls, tied maxima, actual step/forward/collection bounds (ns), read bounds, all 16 masks including zeros, and signed rank7 component differences for every pair.
