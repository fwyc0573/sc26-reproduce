# Formal Expert overlap, first timed repetition

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Add the independent raw interval reconstruction, AGY milestone verdict and MG decision. |
| 2026-12-10 | Test the four compute misses with event timing disabled; match kernel groups and launch queues in both original profiles. |
| 2026-12-10 | Score eight original four-mode timed replays against their matching native repetition. |

**Rep0: HOLD.** E2E: PASS, simulator 721.455 ms vs native 667.745 ms, absolute error 53.710 ms (+8.043%). 7/10 individual steps were within 10%. GPU-active compute: 28/32 rank/phase medians passed. Bucket identities and simulated serialization: 10/10 ordinals passed. This is one repetition; no three-repetition qualification is claimed.

Published matrix `20261210qovformal4`, SHA `4fbbbf2023173491b378cd20bcff7ddb2cd072871be1b14361e9933cb796b671`; released native `20261210qovref2`, UID `1ea85bef-f681-41c4-a56b-c581c2b82b3d`. Each rank used attempt 0 and its own released strict state. [Original-unit receipts and costs](test_report_2026-12-10_formal4_units.md). [Full per-ordinal and per-phase evidence](phase_m_expert_overlap_20261210_formal4_rep0.tar.gz), SHA `0fc0a40e13120ecccd16b82ff09edcea864aeb68168e2a10aa8888ed0c21cfc9`.

| Measured ordinal | Native ms | Simulated ms | Absolute error ms | Signed difference |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 663.144 | 718.560 | 55.416 | +8.357% |
| 6 | 670.680 | 800.370 | 129.690 | +19.337% |
| 7 | 674.648 | 687.970 | 13.322 | +1.975% |
| 8 | 680.502 | 712.260 | 31.758 | +4.667% |
| 9 | 679.851 | 735.930 | 56.079 | +8.249% |
| 10 | 664.810 | 687.230 | 22.420 | +3.372% |
| 11 | 674.422 | 687.530 | 13.108 | +1.944% |
| 12 | 663.183 | 769.650 | 106.467 | +16.054% |
| 13 | 662.972 | 793.230 | 130.258 | +19.648% |
| 14 | 664.708 | 724.350 | 59.642 | +8.973% |

Each compute row compares the ten-ordinal medians. Relative error is undefined for a zero native denominator. The acceptance limit is 5% for each row; unqualified attribution also prevents a pass.

| Rank | Phase | Native ms | Replay ms | Absolute error ms | Signed difference | Result |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | total | 60.684 | 61.620 | 0.936 | +1.542% | PASS |
| 0 | forward | 23.912 | 24.221 | 0.309 | +1.292% | PASS |
| 0 | backward | 32.086 | 32.730 | 0.644 | +2.007% | PASS |
| 0 | optimizer | 4.694 | 4.684 | 0.011 | -0.227% | PASS |
| 1 | total | 59.948 | 61.213 | 1.265 | +2.110% | PASS |
| 1 | forward | 23.904 | 24.092 | 0.188 | +0.786% | PASS |
| 1 | backward | 31.348 | 32.432 | 1.084 | +3.456% | PASS |
| 1 | optimizer | 4.689 | 4.689 | 0.001 | -0.017% | PASS |
| 2 | total | 58.443 | 61.787 | 3.344 | +5.722% | FAIL |
| 2 | forward | 23.938 | 24.290 | 0.352 | +1.470% | PASS |
| 2 | backward | 29.772 | 32.806 | 3.034 | +10.192% | FAIL |
| 2 | optimizer | 4.686 | 4.692 | 0.006 | +0.130% | PASS |
| 3 | total | 61.048 | 61.339 | 0.291 | +0.477% | PASS |
| 3 | forward | 23.802 | 24.125 | 0.323 | +1.356% | PASS |
| 3 | backward | 32.555 | 32.527 | 0.029 | -0.088% | PASS |
| 3 | optimizer | 4.684 | 4.688 | 0.004 | +0.078% | PASS |
| 4 | total | 60.335 | 60.857 | 0.522 | +0.865% | PASS |
| 4 | forward | 25.299 | 25.480 | 0.181 | +0.715% | PASS |
| 4 | backward | 30.352 | 30.678 | 0.326 | +1.075% | PASS |
| 4 | optimizer | 4.681 | 4.696 | 0.015 | +0.322% | PASS |
| 5 | total | 58.850 | 60.644 | 1.793 | +3.047% | PASS |
| 5 | forward | 24.954 | 25.450 | 0.495 | +1.985% | PASS |
| 5 | backward | 29.276 | 30.499 | 1.223 | +4.177% | PASS |
| 5 | optimizer | 4.688 | 4.692 | 0.005 | +0.100% | PASS |
| 6 | total | 58.185 | 61.530 | 3.345 | +5.749% | FAIL |
| 6 | forward | 24.828 | 25.827 | 0.999 | +4.022% | PASS |
| 6 | backward | 28.662 | 30.998 | 2.335 | +8.147% | FAIL |
| 6 | optimizer | 4.690 | 4.699 | 0.009 | +0.195% | PASS |
| 7 | total | 60.481 | 60.411 | 0.070 | -0.116% | PASS |
| 7 | forward | 25.336 | 25.297 | 0.039 | -0.156% | PASS |
| 7 | backward | 30.471 | 30.410 | 0.062 | -0.203% | PASS |
| 7 | optimizer | 4.684 | 4.705 | 0.021 | +0.443% | PASS |

**Elapsed discrepancy on ordinals 6, 12 and 13.** Preserving the measured compute services and necessary pipeline handoffs, while removing every transport service and other waits, gives lower bounds of 789.800, 754.690 and 782.690 ms. Each already exceeds 110% of its matching native step (737.748, 729.501 and 729.269 ms, respectively; see precise JSON values). The implicated rank pairs are 3↔7, 0↔4 and 3↔7. These are bounds on this simulation, not statements about hardware limits.

Eight forward commands in unprofiled event-on rank 7 at ordinals 6/13 took 107.52/107.41 ms more in total than the median of the other nine ordinals. At rank 0, ordinal 12, the excess was 117.00 ms. The same ranks used identical training arguments, recorded routing and optimizer outcomes in all four modes. On rank 7 the unprofiled off wall clock was also 75.75/247.95 ms above its other-nine median; the spikes are not unique to CUDA event collection. The profiled modes did not consistently reproduce the three spikes. These observations establish sensitivity in measured compute inputs; they do not isolate a driver, host or kernel cause. No empirical correction or transport repricing is supported. Commands: `python -B pipeline-floor.py "$D/formal4-original-rep0-score/simulations"`, `python -B explain_rep0_floor.py`, `python -B compare_rep0_forward.py`, `python -B compare_rep0_wall.py`. The archived scripts and results include hashes and full values.

Each timing certificate matches the original job, replica, four modes and original-file readback. Registered spending limits: 1,020 seconds from first observed Running and 268,435,456 bytes per rank.

| Rank | Job | Container s | Seconds from observed Running | Original files | Original bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | exp-1210-194453-235886 | 480 | 484.872 | 18 | 188,845,836 |
| 1 | exp-1210-194734-918066 | 433 | 434.478 | 18 | 187,588,289 |
| 2 | exp-1210-194846-769378 | 444 | 445.247 | 18 | 188,051,636 |
| 3 | exp-1210-195002-348236 | 433 | 434.737 | 18 | 187,797,923 |
| 4 | exp-1210-195120-522403 | 455 | 455.205 | 18 | 189,888,128 |
| 5 | exp-1210-195656-039829 | 451 | 451.715 | 18 | 189,612,636 |
| 6 | exp-1210-195826-273493 | 450 | 448.769 | 18 | 189,570,850 |
| 7 | exp-1210-200034-492931 | 504 | 501.712 | 18 | 189,889,105 |

Compared ordinal 5–14 in order after five warmups. Elapsed uses the eight unprofiled `on` rank traces and, for each native step, its slowest rank. Compute uses native `nvtx` vs replay `on_nvtx` with their own registered activity policies. No cross-repetition averaging, trimming, rescaling or simulator edits. The comparison identifies which measurements disagree; it does not establish a mechanism.

Actual CPU scorer: `D=/data/ycfeng/tmp/t10-r4-probe-dec10/formal-first`, business Python 3.12.13, host Nsight Systems 2025.5.2. `systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -u "$D/rep0_evaluation.py" --out "$D/formal4-original-rep0-score"`. Exact environment, source/workload binding, and profile export commands are in the archived scorer and accompanying instructions. See `score/selection.json` for absolute consumed paths and hashes.

**Why rep0 is on hold.** All 80 measured native and 80 replay rank-steps qualified, with no orphan correlation. Disabling CUDA command event timing in the two original `nvtx` controls left four misses: rank 2 total/backward +5.757%/+10.167%, rank 6 total/backward +5.695%/+8.145%. At every one of the ten ordinals, in both replay modes and both failed phases, the summed service time was shorter, there was less simultaneous execution, and the resulting interval union was longer than native. Even crediting every unassigned-to-CMD native activity to the failing metric, with no deduction for overlap, leaves errors of at least 5.550%/9.837% on rank 2 and 5.664%/7.973% on rank 6. Rounding and missing marked GPU time cannot explain the four misses.

At the preselected ordinal 5 backward, microbatch 2, the original profiles matched all 24 grouped matrix-multiplication calls and their kernel names/grid/block counts per rank: 316 kernels on rank 2 and 200 on rank 6, each capture. All groups used four physical stream IDs in both native and replay. Native had overlapping compute kernels in 24/24 and 22/24 groups, respectively; replay in 0/24 on either rank. Only the first launch had been issued when replay began executing each group. On native, all launches had been issued by first device execution in 24/24 and 22/24 groups. Median issue span was 154.077 vs 168.366 µs on rank 2 and 100.452 vs 104.394 µs on rank 6 (native vs replay); the median first-launch-to-first-device interval was **5,401.003 vs 8.090 µs** and **5,486.803 vs 7.818 µs**. Native NCCL was the only recorded active work for a majority of that interval in 24/24 and 22/24 groups. This describes queue occupancy and the loss of compute overlap at those anchors; it does not prove a wait dependency, identify a removable synchronization call, or justify adding a fixed delay. One native rank-6 kernel (correlation 1940101) ran after its issuing host command returned. The diagnostic uses PID and launch correlation rather than clipping device work to the host range.

Structural matching covered 280 bucket instances; it verifies membership and simulated serialization, not equality of overlap duration. For example, at rank 0 the median sum of bucket durations was 139.49 ms native vs 6.08 ms simulated. This descriptive mismatch does not change the ten-step structural criterion and cannot explain away the zero-transport bounds.

**Decision:** keep the present input matrix at HOLD, with 8/24 timed units released and no rep1/rep2 admissions. Later repetitions cannot offset a failed rep0 cell. No simulation or replay behavior was changed to fit the data. The next useful change would have to identify an actual dependency that changes when the first grouped kernel can start, while preserving the original verified operands and asynchronous execution; then retest the same source workload and reference, retaining this baseline. A numerical wait, a relaxed threshold, or an unbound replacement repetition is not supported.

[Compute controls, all 48 matching groups, kernel correlations and reproducible CPU scripts](phase_m_expert_overlap_20261210_formal4_rep0_compute_rca.tar.gz), SHA `c80b83486be729afb3f4eeceb6a7e3482c9f38c4a6a40890201f7cb02f5ecb03`. From `$D`, with application Python 3.12.13 and Nsight Systems 2025.5.2: `systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B -u compute_mode_control.py`; same command for `formal_grouped_backward.py`; `python3 -B quantify_compute_rca.py`; `systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B native_issue_intervals.py`. All controls used only the original cloud files, not new GPU allocations. Temporary SQLite exports were removed after inspection.

**Independent verification and gate decision.** The local independent review used the ten original rank-wall windows and simulation results, the 320 compute pairs, and the native and simulated bucket records. It reproduced all 32 compute medians, ten E2E comparisons and 280 matched bucket identities. From raw device activity intervals on rank 2, the same two ordinals (8 and 14) set the backward median on both sides. The replay activities summed to 5.744983 ms less work, but lost 8.779301 ms of overlap (sum of durations minus their union). The resulting +3.034318 ms exactly accounts for the measured backward median error. This is a device-time accounting result; it does not identify a removable wait or establish the same decomposition on rank 6.

The [AGY review and independent tables, interval evidence and commands](phase_m_expert_overlap_20261210_formal4_review.tar.gz) are archived together (SHA-256 `c2a0218334fe7407bbf5ebc1403d6f05385d3da07014c3c6c6ab9d551e64984c`; includes a per-file `SHA256SUMS`). AGY was used only for the numerical milestone, read-only, with a 1,800-second timeout; its exit code was 0. The scorer's exit 1 records a completed numerical HOLD, not an interrupted run. Local verification also compared the selected originals and simulation digests (48 + 10, all matched), the independent CSVs against the official results, and the three archive contents against the reports. The scored source map (1,825 files) and release chain (69 entries) describe this evaluation; they are distinct from the formal matrix's 1,945 pins.

**Disposition:** adopt the independent HOLD and record the Stage 1 failure on [Ticket 12](tickets/12-legacy-gate-and-source-freeze.md). The existing D1 exception is limited to evidenced Stage 0 peer wait; rank 6 cannot use it and rank 2 lacks that causal proof. Do not expand the exception, infer that CPU affinity would cure the three single-step spikes, or run the remaining 16 units. The paired event-timing-off control above already tested the independent reviewer's proposed instrumentation check. The original capture and the independently derived intervals are retained; the disposable rank 2 SQLite export was removed after review, and the command in the archived report regenerates it.
