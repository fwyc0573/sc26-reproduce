# Ticket 10: where the first formal Expert overlap prediction gains 53.710 ms

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Reconcile the formal medians, test explicit transport and forward timing independently, and compare with observed native intervals. |

**Finding.** On the original eight-rank graph the main sensitivity is the elapsed time supplied by the single-rank forward replays. Keeping the original transport costs and replacing only matched forward timing with an independent measurement reduces the median by **52.685 ms**. Making every explicit transfer free while keeping the original forward timing reduces it by **3.075 ms**. These are two separate interventions against the same baseline. Neither identifies a physical resource that consumed that many extra milliseconds in the native run.

**Which workload:** Formal4 `20261210qovformal4`, Expert overlap rep0; native `20261210qovref2`, UID `1ea85bef-f681-41c4-a56b-c581c2b82b3d`. Eight H800s, PP2, TP1, CP1 (no context split), EP2, dense DP4, 32 experts/top-4, all-to-all dispatch, sequence length 256, microbatch size 1, eight microbatches per step. `--overlap-grad-reduce` is enabled. Gradient bucket reduction can overlap backward; this does not guarantee every communication overlaps computation. The donor is an independent eight-GPU single-node diagnostic: its own native and replay share devices; its hosts/devices need not match Formal4. All three results below use the **original native** denominator for the error.

| Ten-step median | Predicted ms | Native off ms | Absolute error ms | Signed relative error | Change in prediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Formal baseline | 721.455 | 667.745 | 53.710 | +8.043% | — |
| All explicit transport costs zero | 718.380 | 667.745 | 50.635 | +7.583% | −3.075 ms |
| Only forward elapsed inputs replaced | 668.770 | 667.745 | 1.025 | +0.153% | −52.685 ms |

The formal score is the difference between medians, not the median of ten paired errors (55.748 ms). For native, take the maximum of the eight synchronized rank walls at each ordinal; all ten maxima belonged to rank 4. The middle ordinals are 10/6 for native, 5/14 for the original and zero-transport predictions, and 8/10 after replacing forward. The new forward result is a diagnostic, not a new official score. The donor's own simulation was 660.300 ms vs **its own** native 647.813 ms ([original comparison](test_report_2026-12-10_colocated_e2e.md)).

| Ordinal | Native off ms | Formal ms | Zero transport ms | Forward replaced ms | Formal error | Forward-replaced error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 663.144 | 718.560 | 715.480 | 687.370 | +8.357% | +3.653% |
| 6 | 670.680 | 800.370 | 798.260 | 674.700 | +19.337% | +0.599% |
| 7 | 674.648 | 687.970 | 685.820 | 671.900 | +1.975% | -0.407% |
| 8 | 680.502 | 712.260 | 710.110 | 668.690 | +4.667% | -1.736% |
| 9 | 679.851 | 735.930 | 733.750 | 661.910 | +8.249% | -2.639% |
| 10 | 664.810 | 687.230 | 685.170 | 668.850 | +3.372% | +0.608% |
| 11 | 674.422 | 687.530 | 684.660 | 666.160 | +1.944% | -1.225% |
| 12 | 663.183 | 769.650 | 766.660 | 662.770 | +16.054% | -0.062% |
| 13 | 662.972 | 793.230 | 791.150 | 662.470 | +19.648% | -0.076% |
| 14 | 664.708 | 724.350 | 721.280 | 674.150 | +8.973% | +1.421% |

**Simulation: additive decomposition of the original 721.455 ms.** Follow the dependencies determining completion, including the latest arriving rank at a handoff. For the median, average the component vectors from its two middle steps. Do not sum independent category medians or aggregate all ranks' GPU times.

| Component on that path | ms | What it measures |
| --- | ---: | --- |
| Forward local command intervals | 421.680 | Elapsed between recorded boundaries within forward; includes intervals without active compute. |
| Backward local command intervals | 260.600 | Same definition, for backward. |
| Optimizer | 8.730 | Optimizer command segments on the path. |
| Input batch | 9.890 | Time assigned to getting the batch. |
| Loss | 0.945 | Local loss segments. |
| Gradient bucket launch offset | 15.900 | Elapsed from command entry to the modeled release of its bucket; not time on a network link. |
| Pipeline transfer | 1.350 | Explicit PP service on the chosen path. |
| DDP bucket reduction | 2.360 | Explicit reduction service on that path. |
| **Total** | **721.455** | Other explicit transfers, local finalize and unidentified time contribute zero on these particular witnesses. EP all-to-all exists off this path. |

All 10 baseline CPU reproductions match the published simulation files byte-for-byte. Both baseline and zero-transfer runs verified 121,026 clock equations apiece. Original explicit transfer on the selected paths totals 3.710 ms. Removing it changes which predecessor determines completion, giving a different end-to-end saving of 3.075 ms (0.461 percentage points relative to native). The remaining 50.635 ms cannot all be booked to pure GPU compute. The earlier necessary-command/PP lower bound was 709.710 ms. Its 11.745 ms gap to the formal score includes the 3.075 ms saving **and** 8.055 ms of optimizer child segments plus 0.615 ms of local finalize cost omitted from the bound.

**Realistic run: additive decomposition only where there are device timestamps.** The formal trace-off run has synchronized elapsed time and host DDP markers, but no physical GPU timeline. The separate native NVTX run of the same workload has CUPTI activities. Cut the GPU intervals to each rank's own step window and take unions across streams. The following four categories are disjoint; compute here means non-NCCL kernels, including layout/memory kernels. NCCL kernels include time waiting on peers. “Neither” includes memory-engine-only time and time with no observed GPU activity; it is not a measurement of CPU work.

| Same rank 4, ms | Off wall | Profile window | Compute only | NCCL only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean of original native middle ordinals 10 and 6 | 667.745 | 1,230.186 | 59.042 | 172.724 | 0.622 | 997.798 |
| Arithmetic mean of all ten ordinals | 669.892 | 1,289.035 | 58.714 | 300.162 | 0.653 | 929.507 |

For the latter row, “neither” includes 1.090 ms of memory-engine-only activity and 928.416 ms with no observed GPU activity. Independently scanning 1,743,792 original intervals matched all 1,280 class-duration values exactly; all 80 windows closed with zero ns residual. All matched profiled rank/step walls exceeded the corresponding off walls (+66.07% to +160.18%). By the native score's own selection rule the profiled median was 1,216.687 ms; the 1,230.186 ms above instead holds the off-selected ordinals/rank fixed. The capture itself records a CUDA 13.0 driver / 12.6 tracing library compatibility warning. No profile-to-off rescaling or subtraction of component clocks is justified.

There are 280/280 matched native-off DDP buckets. Rank 0 ten-step median union from host launch to observed completion: 25.635 ms; host finish-call union: 0.110 ms; simulated bucket service union: 6.080 ms. Rank 4: 0.990, 0.165 and 6.440 ms respectively. Completion is *observed at host return*, not timestamped at physical transport completion. Subtracting these different intervals would not measure network error.

**Which forward inputs move the prediction?** Compare all 640 forward commands by ordinal, rank, microbatch and pipeline phase. Source operands, routing splits, training options, optimizer data, neighboring collectives, tensor shape/dtype and PP handoffs match. Change only the duration of 17,600 already-present forward pieces, retain all 28,600 communication records (prices and descriptors), all backward inputs and original bucket offsets, and reschedule the full graph. Writing Formal4 prices back to themselves reproduces all ten files exactly. All ten steps shorten; individual differences from the original native are now −2.639% to +3.653%. That shows which input drives the result, not which device was slow. The two simulations differ by 61.155 ms before and 8.470 ms after the intervention; this comparison uses the *donor simulation*, not the real baseline.

Backward-only and joint substitutions had matching segment layouts at ordinals 5, 8, 9 and 14 only. On those **four** ordinals the original/forward-only/backward-only/both medians were 721.455/671.420/710.220/664.535 ms. Across the other six steps, nine backward commands had a local segment represented on only one side. We did not invent a price or report a ten-step backward effect. A complementary check of the necessary command+PP lower bound across all 32 combinations of five command classes allocated the **60.560 ms difference between the two modeled bounds** to forward +50.965, backward +8.885, batch +0.592, loss +0.126, optimizer −0.008 ms. These are neither additive components of the 53.710 ms formal error nor hardware timings.

**A concrete location in the original input.** Keeping the original median paths fixed, the matched forward segments were 51.645 ms longer on average than the donor at those positions. The largest single positive difference was in ordinal 14, rank 6, microbatch 0. The full forward command took 105.39 ms in Formal4, 44.31 ms at the same position across its other nine steps (median), and 43.10 ms in the independent colocated replay of ordinal 14. A separate profiled replay on the formal GPU took 58.64 ms here vs 59.67 ms at its other nine steps; it did not reproduce the outlier.

| Between original markers at this position | Formal ms | Colocated replay ms | Difference ms |
| --- | ---: | ---: | ---: |
| Start of forward → first all-gather | 29.50 | 4.81 | +24.69 |
| This all-gather → first 2-D all-to-all | 10.21 | 0.80 | +9.41 |
| First 1-D all-to-all → next 2-D all-to-all | 18.78 | 1.84 | +16.94 |
| **Three intervals** | **58.49** | **7.45** | **+51.04** |

These three intervals account for 51.04 of the 62.29 ms difference **in one forward command**. They are not the collective transfer times or the ten-step error. We selected this example after inspecting the data. Even reducing ordinal 14 alone to zero while holding the other nine steps fixed would move the median only from 721.455 to 715.410 ms (6.045 ms). The ten-step effect therefore cannot be fixed by deleting one outlier.

**Why the label matters.** In `megatron/profiler/cmd.py` (`_record_compute_event`, `_compute_elapsed_to`, `_subop_timestamps`) replay records markers on the compute stream and excludes measured replay I/O blocks when forming elapsed prefixes. `megatron-sim-engine/src/core/simu_engine.py` (`extract_sub_operations`) turns a positive gap into `sub_comp` and prices the explicit collective separately. A long gap can include late host submission, idle gaps on the stream, waits/dependencies or running kernels. It is not a counter of SM busy time. In the separate profiled comparison, all **8/8 forward GPU-active** rank medians were within the existing 5% limit; that evidence does not pinpoint any one trace-off interval.

**Disposition.** The E2E diagnostic is complete at the input/component level. Keep [formal rep0](test_report_2026-12-10_formal4_rep0.md) unchanged: 10% E2E PASS, 28/32 compute medians PASS, four total/backward misses on ranks 2/6, timing releases 8/24, rep1/rep2 held; [Ticket 12](tickets/12-legacy-gate-and-source-freeze.md) remains blocked. No production fix, coefficient adjustment or GPU allocation. To distinguish physical mechanisms, target only those three forward boundaries in a matched replay, and retain a control with the added recording off. Correlate host enqueue/return with device markers, kernel start/end and actual stream-wait edges in the **same occurrence**, without adding per-marker synchronization. If the outlier does not recur or recording changes the window enough to mask it, leave the mechanism unassigned. If a long interval recurs, distinguish late enqueue from queued device work/stream wait before proposing a change; confirm any fix on independently captured input and the original E2E reference.

**Milestone review.** `agy-review` (Gemini 4 Carbon Medium, read-only, `timeout 1800s`, exit 0) audited the formal score, the zero-transport result, lower-bound substitutions and native interval evidence. It recomputed summary arithmetic from the scoped JSONs; it did not regenerate the simulator runs, rescan CUPTI or review the later forward-only substitution. We adopt its priorities and clock/median qualifications. Its broad wording about the upper limit of communication savings applies only to the tested transport service intervention under the existing model; unchanged transfer dependencies and waits embedded in other elapsed inputs can still matter. Lost overlap was measured in specific backward profile anchors, not as the proven underlying cause of all four compute misses or of the +8.043% step error. Raw scope and findings: `review.prompt`, `review.md`, `review.exit` in the bundle.

**Evidence and reproduction (CPU only).** [Scripts, interval summaries, ten critical-path witnesses, per-ordinal interventions and review](phase_m_expert_overlap_20261210_formal4_e2e_components.tar.gz), SHA-256 `981cb27b343c1fb71fbb915e8d093dd135a9f3227a0cbd9db49c18166f28b0e1`. All 38 members were read back and compared; `SHA256SUMS` covers the other 37. No raw profile database, submission payload or model checkpoint is included. Use the referenced original captures for a full rescan. With the original evidence mounted at the paths in the JSONs, the following reproduces the analysis. Unpack the bundle in `E`; `prerequisites/pipeline-floor.py` preserves the exact copy originally read at `/data/ycfeng/tmp/t10-e2e-pAUSqT/pipeline-floor.py`.

```sh
E=/data/ycfeng/tmp/t10-r4-probe-dec10/formal-first/e2e-components
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$E"
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd sim && bash reproduce.sh)
(cd sim && systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B colocated_service.py)
for p in service_comparison forward_markers anchor_control; do
  systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B "$p.py"
done
(cd native && for p in profile_walls device_intervals verify_native report_native; do
  systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B "$p.py"
done)
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B verify_components.py
```

Simulation: Python 3.12.13, `H800_SXM` simulation mode, no visible GPU. Native SQL and cross-check: Python 3.10.6, SQLite 3.37.2. `profile_walls.py` reads eight small original NVTX business reports, with identity tied to the existing receipt. The other native checks read the existing local 4,054,593,536-byte database. **PASS:** original inputs/witnesses/source matched 289 distinct hashes, original score and middle-step identities reproduced, all modeled components closed per step, all 80 native windows closed, 10/10 forward-only swaps eligible, 6/10 backward swaps explicitly unavailable. The original physical cause in unprofiled wall time remains unverified.
