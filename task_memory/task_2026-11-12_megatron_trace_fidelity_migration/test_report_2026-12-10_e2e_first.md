# Ticket 10: full-step replay against original eight-H800 measurements

| Date | Modification History |
| --- | --- |
| 2026-12-10 | Corrected PP handoffs; verified 640 sends, two controls and the resulting 27.35% diagnostic error. |
| 2026-12-10 | Added the completed eight-rank diagnostic: baseline/B/AB by ordinal, single-rank bounds, profiled activity and rank 2 launch evidence. |
| 2026-12-10 | Verified both additional layout representatives and matched their profiled activity. |
| 2026-12-10 | Matched 280 native buckets, proved two-rank lower bounds, and localized the rank-5 forward outlier. |
| 2026-12-10 | Replayed the historical control; exercised the production admission and the target parser. |

**Completed rep0 diagnostic:** [eight-rank comparison and source records](#complete-eight-rank-rep0-diagnostic). The corrected [pipeline retest](#pipeline-handoffs-and-final-same-input-retest) has a median of **850.350 ms vs 667.745 ms native (+27.35%)**; all ten steps fail the 10% tolerance. Baseline, B and AB were 798.635 ms (+19.602%); formal timing remains 0/24. The following original checkpoints describe what was known before the full window was available.

The requested case is `expert_replicas_overlap`, TP1/PP2/EP2/DP4/CP1, 8 H800, BF16, sequence length 256, global batch 32. Compare the median of all ten predicted global step times with the median of the corresponding ten trace-off native rank maxima. Keep every measured ordinal (5–14). Formal limits: compute error ≤5%, step error ≤10%, all three repetitions; no clipping or scaling. The diagnostic and adjacent runs below do not qualify formal positions.

The current engine (`2c157ca`, Python 3.12.13, CPU execution with `H800_SXM`) replayed all 30 historical **non-overlap** steps. Each used eight original rank traces and both original stage schedules. The control passed: all 30 agreed with their original predictions at output precision (maximum difference 0.00 ms). Accuracy versus the historical native measurements failed in repetition 0:

| Repetition | Predicted median (ms) | Native median (ms) | Absolute error (ms) | Relative error | Samples over 10% | Median verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 779.950 | 665.728 | 114.222 | 17.16% | 10/10 | FAIL |
| 1 | 774.120 | 779.612 | 5.492 | 0.70% | 1/10 | PASS |
| 2 | 765.085 | 731.541 | 33.544 | 4.59% | 1/10 | PASS |

The first miss, repetition 0 ordinal 5, was 822.590 ms predicted against 700.166 ms actual. This discrepancy predates the current changes. Between repetitions 0 and 1, native median changed by 113.884 ms versus 5.830 ms predicted. These values alone do not assign the difference to host dispatch, communication or kernels. The two-repair stop for Ticket 09 still holds.

For **overlap**, the native six-window owner `1ea85bef-f681-41c4-a56b-c581c2b82b3d` passed independent input checks. All 1,944 source digests and 51 worker dependencies checked with no drift. The production `prepare_matrix` returned its actual refusal: no registered `rank0/strict` elapsed bound; the case has no bounds for any of the 32 units. Native/fake residual policies also remain undefined for formal compute attribution. The explicit same-native input passed independently; these are distinct checks. All ten measured ordinals from each of the two existing stage representatives passed the real parser. No missing peer was synthesized. Six further diagnostic plans validated against their same-rank strict originals; SDK serialized all six without submission. These facts establish neither a complete overlap step nor an error percentage.

Reproduction and compact evidence: [scripts, original identities, digests, per-step values and review](phase_m_expert_overlap_20261210_e2e_first_cpu.tar.gz). Interpreters: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` for the engine; the existing `env.bash` selects the site StepMind Python for SDK checks. Worktree: `trace-fidelity-cp2-consolidation`. The evidence bundle preserves exact per-step subprocess argv and environment under `historical/runs/*/record.json`. Commands from this run:

```sh
S=/data/ycfeng/tmp/t10-e2e-pAUSqT
E=/data/ycfeng/tmp/qovref2-formal-cpu.dnhIGCCp
P=/data/ycfeng/tmp/d10qov3-rep0-six-cpu.8xcqXR
Q=/data/ycfeng/tmp/d10clk2-readiness/expert-overlap-qov3
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
for batch in first rep0-rest rep1-2; do systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 -B "$S/history/capture_and_replay.py" "$batch"; done
"$PY" -B "$S/history/compare_history.py"
bash "$E/run.sh" prepare matrix operand bindings
bash "$E/detail.sh" closure policies workers
bash "$P/run.bash"
/data/ycfeng/tmp/stepmind-env/bin/python -B "$P/verify.py"
for r in 0 2 3 4 6 7; do bash "$Q/env.bash" "$S/sdk/rank$r/fresh-sdk.py"; done
PYTHONPATH="$PWD/tests/integration/megatron_fidelity" SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES='' "$PY" -B "$S/run_overlap.py" "$S/overlap" --read-ranks 1 5
```

Target RCA before all rank inputs arrive: the two authentic rank traces imply a **lower bound** of 618.050 ms for the first repetition's simulated median with current DDP service, against a native median of 667.745 ms (upper 10% threshold 734.520 ms). There is no finite upper bound from two ranks. Ordinal 11 alone has a lower bound 813.64 ms against 674.422 ms observed, already at least 20.64% high. Rank 5 forward microbatch 5 took 245.10 ms versus 41.60 ms in the other nine ordinals (median). From command start to its first expert all-gather marker: 117.11 vs 4.18 ms; one later interval: 45.61 vs 3.81 ms. Those spans include elapsed time between markers; only the capture that produced them could separate kernels, idle time and host scheduling. None was removed.

Rank 1: the recorded host launch sequence of the five gradient buffers was `0,1,2,3,4` on every measured step; the current engine consumed `4,0,1,2,3`. Rank 5 agreed on all ten. Treat this as a concrete scheduler defect to isolate and retest, separate from the unresolved elapsed spans. Across all eight ranks, 280/280 native trace-off bucket identities matched their NVTX counterparts. Native completion was explicitly recorded at host return (`finish_grad_sync_return`); that span cannot calibrate device-only service. For instance stage-zero expert buckets 1 and 2 each predict 1.01 ms transport, while their two native host launches can be over 25 ms apart and their returns within 0.12 ms. No bandwidth change follows.

[Inputs, per-ordinal bounds, source and commands](phase_m_expert_overlap_20261210_e2e_first_rca.tar.gz): `bash engine-check/run.sh`, run the command in `transport/test_report_2026-12-10_rep0_transport.md`, and `/usr/bin/python3 -B /data/ycfeng/tmp/t10-e2e-pAUSqT/forward-outlier.py`. The route review ran read-only, with a 1,800 s timeout: accepted the formal refusal and the need to check timing semantics; rejected using copies of two ranks as a lower bound. A proof from the original inputs and the scheduler's actual constraints replaces that assumption. No simulator parameters were fitted.

First two new original attempts: rank 0 `7c3896a7-c165-4d28-9606-87bbc733b4b1` (467 container seconds, 188,675,680 B) and rank 4 `72a0b47b-bdd8-4907-9c01-3891089adc39` (578 s, 190,513,686 B). Each released 18 original files, four modes and all 15 ordinals; the real `event_on` reader separately parsed all ten measured ordinals on both. All 1,881 source pins per rank matched. Their `on_nvtx` GPU-active medians within the explicit forward, backward and optimizer commands differed from the corresponding native NVTX medians by at most 2.370% (rank 0) and 1.054% (rank 4); total native/replay = 60.684/61.855 and 60.335/60.750 ms, respectively. There were no orphan correlations. This excludes unassigned activities outside commands. `bash /data/ycfeng/tmp/t10-e2e-pAUSqT/activity/read.bash {rank}` read each terminal profile once under a 60 s / 30 GiB CPU limit. [Remaining four original attempts](phase_m_expert_overlap_20261210_e2e_remaining_wave.json) were admitted after both releases.

## Complete eight-rank rep0 diagnostic

**Result through AB: the real first repetition misses the 10% step limit.** Native is one eight-H800 run; the replay uses eight distinct, same-rank single-H800 captures as inputs to one distributed simulation per ordinal. There are five warmup steps and ten measured steps (5–14), eight microbatches, and no trimming or scaling. The baseline, B, and AB each have a ten-step median of **798.635 ms**, versus **667.745 ms** native: **+130.890 ms (+19.602%)**. Nine of ten ordinals exceed 10% in each variant; only ordinal 13 is within it. These are intermediate diagnostic comparisons. Formal timing positions: **0/24**.

**Timing reference.** The [terminal inventory](phase_m_expert_overlap_20261210_native_reference_v2_terminal.json) records original job `exp-1210-091924-196267`, UID `1ea85bef-f681-41c4-a56b-c581c2b82b3d`, node `gpu-h800-0165`, and every file's byte count and SHA-256. [Production Q6 native steps](phase_m_expert_overlap_20261210_native_reference_v2_q6_steps.json) used 24 trace-off rank reports for 30 distributed steps. For this table, `report-rows.py` checked the eight **rep0 off** files against that inventory and recomputed `max(rank.wall_ms)` at each ordinal; rank 4 set all ten maxima. The NVTX profile from the same allocation is a different invocation, used only for device activity and bucket observations.

The columns compare baseline (`overlap`, source pins in `S/baseline-revisions.json`, `b27d206`), **B** (`overlap-identity`, physical bucket identity matcher, `9b57559`) and **AB** (`overlap-fixed`, B plus analytical same-trigger host launch order, `c59533a`). Each of the 30 simulation outputs completed all eight ranks with no pending work. The eight prepared rank traces plus two stage schedules per ordinal are byte-identical across all three variants: **100/100** input files per comparison. Step errors below are absolute differences and percentages against that ordinal's native maximum; the median row compares the medians of the times, not the median of the pointwise errors.

| Ordinal | Native max ms (rank) | Baseline ms | B ms | AB ms | Baseline/B abs ms (%) | AB abs ms (%) | Single-rank compute floor ms (rank) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 663.144 (4) | 894.310 | 894.310 | 894.310 | 231.166 (34.86%) | 231.166 (34.86%) | 790.389 (4) |
| 6 | 670.680 (4) | 791.180 | 791.180 | 791.180 | 120.500 (17.97%) | 120.500 (17.97%) | 774.580 (4) |
| 7 | 674.648 (4) | 872.670 | 872.670 | 872.670 | 198.022 (29.35%) | 198.022 (29.35%) | 855.110 (4) |
| 8 | 680.502 (4) | 840.100 | 840.100 | 840.100 | 159.598 (23.45%) | 159.598 (23.45%) | 821.700 (4) |
| 9 | 679.851 (4) | 767.300 | 767.300 | 763.580 | 87.449 (12.86%) | 83.729 (12.32%) | 749.830 (2) |
| 10 | 664.810 (4) | 773.570 | 773.570 | 772.340 | 108.760 (16.36%) | 107.530 (16.17%) | 757.570 (2) |
| 11 | 674.422 (4) | 813.640 | 813.640 | 813.640 | 139.218 (20.64%) | 139.218 (20.64%) | 798.430 (5) |
| 12 | 663.183 (4) | 806.090 | 806.090 | 806.090 | 142.907 (21.55%) | 142.907 (21.55%) | 788.179 (4) |
| 13 | 662.972 (4) | 695.610 | 695.610 | 695.610 | 32.638 (4.92%) | 32.638 (4.92%) | 679.340 (4) |
| 14 | 664.708 (4) | 748.620 | 748.620 | 748.620 | 83.912 (12.62%) | 83.912 (12.62%) | 732.090 (4) |
| **Median** | **667.745** | **798.635** | **798.635** | **798.635** | **130.890 (19.60%)** | **130.890 (19.60%)** | **781.3795** |

**What changed.** B matched **280/280** native/simulated buckets across 80 rank-steps, versus **80/280** with the old matcher (200 missing and 200 unexpected). The old `buffer_id` depended on the order in which each capture saw a buffer; B matches verified physical layout and participants and retains the local IDs for inspection. All ten B simulation timelines equal the baseline after excluding output-directory paths. AB reduced replay-to-simulator bucket-order inversions **160 → 0** (affected rank-steps **40 → 0**); native-to-replay had zero. Ordinal 9 fell by **3.72 ms** and ordinal 10 by **1.23 ms**; the other eight and the median did not change. Modeled bucket transport durations were unchanged. `S/identity/overlap{,-fixed}-matcher.json`, `S/buckets-{before,after}.json` and `S/identity-only-timelines.json` retain the two comparisons and per-ordinal evidence.

**What the lower bound proves.** The last column uses only one rank at a time. In the baseline timeline, take the union of that rank's positive sequential compute-service intervals, clipping to recorded service duration and omitting `dp_allreduce` and finalize sub-compute. Then take the **maximum of the eight individual rank bounds** for the ordinal. No rank times are added together. It charges no transport, PP handoff, explicit wait or idle gap. The median of these ten bounds is **781.3795 ms**, already **17.018%** above native and higher than the 10% ceiling of **734.520 ms**; nine single-rank bounds already exceed their own ordinal's ceiling. Holding that compute service and rank serialization fixed, removing transport costs cannot bring the median within tolerance. This is a bound on this model's elapsed input service, not native device work or a PP critical path. The attempted PP bound failed its handoff precondition and supplies **no** number here. `S/explain-before.json` contains all eight rank bounds for every ordinal; `S/explain-window.py` specifies the rule.

**Replay originals.** Each release below binds its own `off`, `on`, `nvtx`, `on_nvtx`, placement, terminal inventory and hashes. The simulator reads the **unprofiled `on`** rank trace and companion `business.json` (16 originals in total). Their local copies under `S/overlap/originals/<release>/capture/repetition0_rank{r}_on/samples/` are compared by size and SHA-256 to `artifacts.on` in the receipts; the exact original paths are in `S/overlap-comparison.json:rank_sources`. For the two older releases, the [original two-layout comparison](phase_m_expert_overlap_20261210_two_layout_comparison.json) supplies their binding to the native UID. The last column is the median per-step sum of unprofiled forward, backward and optimizer command elapsed times. It is neither active GPU time nor the lower bound above.

| Rank | Original rep0 release (UID) | Node | Container s | Retained bytes | Unprofiled `on` command total, median ms |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | [7c3896a7-c165-4d28-9606-87bbc733b4b1](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank0_rep0_verified.json) | gpu-h800-0157 | 467 | 188,675,680 | 577.840 |
| 1 | [4be27567-b78f-4cf7-9c47-8e2ae5e3b9d5](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank1_rep0_verified.json) | gpu-h800-0157 | 441 | 187,895,956 | 585.560 |
| 2 | [070007c8-a8b7-4d63-a754-ee4e461595eb](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank2_rep0_verified.json) | gpu-h800-0040 | 544 | 188,384,028 | 697.045 |
| 3 | [3105dfac-970c-4ea4-ae1d-a4109c286174](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank3_rep0_verified.json) | gpu-h800-0271 | 454 | 187,653,308 | 588.295 |
| 4 | [72a0b47b-bdd8-4907-9c01-3891089adc39](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank4_rep0_verified.json) | gpu-h800-0040 | 578 | 190,513,686 | 776.135 |
| 5 | [16e03843-bedf-4acf-88a8-f2ea158a501b](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank5_rep0_verified.json) | gpu-h800-0271 | 481 | 189,647,464 | 612.355 |
| 6 | [5efe1509-71be-406d-ac4c-41a8429c2cab](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank6_rep0_verified.json) | gpu-h800-0235 | 450 | 189,651,272 | 603.350 |
| 7 | [7557b2ee-ce2f-4eb1-88c1-7abb663b22d0](phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank7_rep0_verified.json) | gpu-h800-0157 | 470 | 189,677,314 | 608.115 |

The six new attempts used 49.38 container GPU-minutes (ceiling 195); 108 retained files, 1,134,555,288 bytes. Ranks 1 and 5 reused their own released originals.

**Device activity.** Each cell is the ten-step median from native `nvtx` / replay `on_nvtx`, in ms, followed by signed replay-minus-native percent. The production reader unions GPU intervals attributed by launch to explicit compute; the total is computed per sample before taking its median. These are separate profiled invocations, not the unprofiled simulation clock. All eight ranks had zero orphan correlations. Out-of-command work remains in the evidence with no approved residual policy. Three of 32 diagnostic rank/phase-or-total comparisons exceed 5%: **rank 2 backward and total; rank 6 backward**.

| Rank | Forward | Backward | Optimizer | Total |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 23.912 / 24.321 (+1.71%) | 32.086 / 32.847 (+2.37%) | 4.694 / 4.694 (-0.01%) | 60.684 / 61.855 (+1.93%) |
| 1 | 23.904 / 24.195 (+1.22%) | 31.348 / 32.524 (+3.75%) | 4.689 / 4.702 (+0.26%) | 59.948 / 61.422 (+2.46%) |
| 2 | 23.938 / 24.069 (+0.54%) | 29.772 / 32.689 (+9.80%) | 4.686 / 4.685 (-0.04%) | 58.443 / 61.443 (+5.13%) |
| 3 | 23.802 / 24.085 (+1.19%) | 32.555 / 32.507 (-0.15%) | 4.684 / 4.692 (+0.17%) | 61.048 / 61.284 (+0.39%) |
| 4 | 25.299 / 25.383 (+0.33%) | 30.352 / 30.671 (+1.05%) | 4.681 / 4.688 (+0.16%) | 60.335 / 60.750 (+0.69%) |
| 5 | 24.954 / 25.353 (+1.60%) | 29.276 / 30.386 (+3.79%) | 4.688 / 4.690 (+0.06%) | 58.850 / 60.426 (+2.68%) |
| 6 | 24.828 / 25.491 (+2.67%) | 28.662 / 30.679 (+7.04%) | 4.690 / 4.711 (+0.43%) | 58.185 / 60.876 (+4.63%) |
| 7 | 25.336 / 25.383 (+0.19%) | 30.471 / 30.503 (+0.10%) | 4.684 / 4.699 (+0.31%) | 60.481 / 60.586 (+0.17%) |

**Rank 2: the longer backward active time is explained arithmetically by less overlap, despite less summed service.** For each ordinal, let `S = sum(kernel + memory durations)`, `A = union of those intervals`, and `O = S − A`. All 10/10 paired steps have lower replay S, lower O, and higher A. The mean paired change is **−5.700023 ms service + 8.424087 ms lost overlap = +2.724064 ms active**. The published **+2.9167275 ms** is the *difference of active medians*: the native middle observations are ordinals 8/14, the replay middle observations 9/8. Using those endpoints gives **−6.0629395 + 8.9796670 = +2.9167275 ms**. The ten rows in [per-ordinal.csv](/data/ycfeng/tmp/t10-e2e-pAUSqT/activity/rca-rank2/per-ordinal.csv) preserve the separate service, overlap and active values in integer ns for both sides.

At rank 2, ordinal 5, stage 0, microbatch 2 (selected for largest native compute overlap within that ordinal), launch correlations and the production compute-interval endpoints identify `_GroupedLinearBackward` TE GEMMs; 17 NCCL kernels in the native window are outside that compute set. Both runs launched 316 GEMMs in 24 groups on four streams (92/80/72/72); their ordered kernel names and grid/block dimensions match. Summed service / union / overlap: native **2.363696 / 1.026906 / 1.336790 ms**, replay **1.518593 / 1.518593 / 0 ms**. In native every group's launches had returned before its first device kernel started. In replay, 290/292 adjacent pairs entered the next launch API only after the previous kernel ended (native 0/292). Both plans set `CUDA_DEVICE_MAX_CONNECTIONS=1`, same TE grouped GEMM and deterministic training step; the observed in-group event record/wait counts match. Fake `on_nvtx` adds a top-level timing sync on CMD exit, after these kernels. The upstream cause of the different launch progress is unproven. This window does not establish a cause for other ordinals, unprofiled step error or rank 6; no clock correction, parameter fit or NCCL repricing follows. [Raw launch pairs and stream times](/data/ycfeng/tmp/t10-e2e-pAUSqT/activity/rca-rank2/paired-gemm.json) · [plans and pins](/data/ycfeng/tmp/t10-e2e-pAUSqT/activity/rca-rank2/plan-evidence.json) · [rank 2 methods and commands](/data/ycfeng/tmp/t10-e2e-pAUSqT/activity/rca-rank2/test_report_2026-12-10_rank2_activity.md).

The rank 5 ordinal 11 outlier also remains in every table. Its 245.10 ms forward is CUDA-event elapsed with explicit replay intervals subtracted; it can retain stream waits and gaps between launches. Its 27 zero-duration markers partition the parent; the observed intervals do not prove double charging. Profiled siblings are separate runs. [Original command, pinned producer and clock analysis](/data/ycfeng/tmp/t10-e2e-pAUSqT/clock-meaning/rank5-ordinal11.md).

**Formal 0/24 means no released formal rank/repetition units**, not 24 measured failures. These eight rep0 quartets are operational diagnostics; the [8/8 strict state releases](phase_m_expert_overlap_20261210_all_rank_strict.json) establish state equivalence only. Rep1/2 lack formal replay results; the native reference does have all three repetitions. The recorded production admission refused `rank0/strict` first: the 32 required `rank × {strict,rep0,rep1,rep2}` keys have no registered evidence-backed startup-to-publication elapsed bounds. A 25/40-minute spending cap or a successful container time is not such a bound. The independent native/fake residual attribution policies have not been accepted; matched bucket IDs and zero orphans cannot qualify explicit active medians. Even before formal eligibility, this diagnostic fails the 10% step criterion and the three 5% device comparisons above. See [admission evidence](phase_m_expert_overlap_20261210_formal_input_gap.json) and [production requirements and refusal](/data/ycfeng/tmp/t10-e2e-pAUSqT/formal-route/test_report_2026-12-10_formal_route.md).

**Exact commands and environment.** The following checks use local originals and retained results only. `report-rows.py` verifies the released raw inputs, the native maxima, the prepared-file hashes and the 30 saved simulation outputs before rendering the tables. The CPU simulator was Python 3.12.13, analytical `H800_SXM`, overlap on and slowdown off. The single-H800 capture runtime recorded Python 3.12.13, Torch 2.11.0, Transformer Engine 2.20.2, driver 570.124.06, OMP/MKL 8. The native/replay plans bind the common worker image `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4` and specify exact capture argv by mode; the native Q6 normalization used Python 3.10.6.

```sh
S=/data/ycfeng/tmp/t10-e2e-pAUSqT
C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
T=$C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$C"
export PYTHONPATH="$C/tests/integration/megatron_fidelity" PYTHONDONTWRITEBYTECODE=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES='' TMPDIR=/data/ycfeng/tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$S/report-rows.py"
/usr/bin/python3 -B "$S/paired-e2e.py" overlap overlap-fixed
/usr/bin/python3 -B "$S/explain-window.py" "$S/overlap/simulation"
/usr/bin/python3 -B "$S/activity/table.py"
# Print, without executing, the archived engine argv and native / replay capture argv.
/usr/bin/python3 -B - "$S" "$T" <<'ARGV'
import json, shlex, sys
from pathlib import Path
s, t = map(Path, sys.argv[1:])
for variant in ("overlap", "overlap-identity", "overlap-fixed"):
    run = json.loads((s / (variant + "-comparison.json")).read_bytes())
    for step in run["comparison"]["rows"][0]["samples"]:
        print(variant, step["ordinal"], shlex.join(step["command"]))
plans = [t / "target_qwen_expert_replicas_overlap_native_timing_plan_20261210qovref2.json"]
plans += sorted(t.glob("phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank?_rep0_plan.json"))
for plan in plans:
    for run in json.loads(plan.read_bytes())["commands"]:
        if run["repetition"] == 0:
            print(plan.name, run["mode"], shlex.join(run["command"]))
ARGV
```

The full CPU runner at each historical code state was `systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B "$S/run_overlap.py" "$S/$v" --read-ranks 0 1 2 3 4 5 6 7 --compare`, with `v=overlap`, `overlap-identity`, `overlap-fixed` respectively. These are the original output directories, not fresh destinations for reruns. The `*-comparison.json` files record each subprocess argv, output path and SHA. The baseline source hashes are in `S/baseline-revisions.json`; the B and A changes are in `S/identity/q6-bucket-identity.patch` and `S/candidate/analytical-only.patch` respectively. The original B/AB orchestration is in `S/identity-only.bash` and `S/retest.bash`.

## Pipeline handoffs and final same-input retest

The change affects the dependency of a pipeline send on its producing forward or backward microbatch. The producer had been expanded into a zero-time entry followed by measured work; the old dependency saw only that entry. Rank pairs are 0→4, 1→5, 2→6 and 3→7 for forward, reversed for backward. In the original captures all 640 sends follow the producing command. In the baseline model 592/640 sends started early, 491/640 were already delivered early and 316 consumers began before the producer finished. The final model has **zero** in each category; sender and receiver agree on all 640 finish times. One example: ordinal 5, rank 0→4, microbatch 0, producer `cmd-03ccb8791ad8`.

| Ordinal | Native ms | Before PP fix ms | After PP fix ms | Abs. error ms | Rel. error % | Model lower bound incl. PP dependencies¹ ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 663.144 | 894.310 | 936.710 | 273.566 | 41.25 | 847.949 |
| 6 | 670.680 | 791.180 | 843.820 | 173.140 | 25.82 | 833.220 |
| 7 | 674.648 | 872.670 | 923.340 | 248.692 | 36.86 | 912.810 |
| 8 | 680.502 | 840.100 | 889.840 | 209.338 | 30.76 | 879.190 |
| 9 | 679.851 | 763.580 | 810.630 | 130.779 | 19.24 | 795.530 |
| 10 | 664.810 | 772.340 | 823.420 | 158.610 | 23.86 | 812.559 |
| 11 | 674.422 | 813.640 | 873.500 | 199.078 | 29.52 | 862.400 |
| 12 | 663.183 | 806.090 | 856.880 | 193.697 | 29.21 | 846.349 |
| 13 | 662.972 | 695.610 | 749.280 | 86.308 | 13.02 | 738.700 |
| 14 | 664.708 | 748.620 | 799.380 | 134.672 | 20.26 | 788.839 |
| **Median** | **667.745** | **798.635** | **850.350** | **182.605** | **27.35** | **839.784** |

¹ Longest necessary sequence of retained compute service on each rank plus the now-verified same-microbatch pipeline handoffs. Omits all transport cost, DDP finalize and other waits; a bound on this model, not on the real hardware. 10/10 individual steps exceed 10%. Correcting a causal dependency exposes more pre-existing timing error. Ten non-overlap control steps reproduced the entire original reported timelines. All 100 input rank/schedule hashes, native UID and eight replay UIDs were identical; all 280 bucket identities still matched, with no launch inversions. The production matcher reported `simulated_serialized=true` on 10/10 steps. This is one complete diagnostic repetition; formal accuracy was not evaluated.

For example, at ordinal 5 the old rank-0 result was delivered at 2.36 ms although the producer's final compute piece ended at 45.01 ms. Commit `c6b472f` gives PP sends the tail of the computed result, including a send paired with a receive, while preserving the original entry for calculating DDP launch offsets. Existing synchronous communications independently constrain the communication lane. From the actual ordinal traces, the verifier matched 26,880 simulated EP child operations in order with their owning rank/parent, by collective, source function, shape and dtype. All 13,440 EP children of the 640 sending parents finished in time: in 89 handoffs the last EP completion is later than the compute tail; the send waited for it. For all 640, send time equaled the later of those two times. This is a simulation invariant; native GPU child completion was not derived from host timestamps. The original refusal in `baseline-analysis.log` is retained; there is no PP-validated lower bound for the broken baseline timeline.

**Clock attribution after the retest.** The retained rank-4 unprofiled `on` command elapsed median is 776.135 ms. In a separate `on_nvtx` capture it is 1,579.620 ms. Among 80 profiled forwards, ordinal 12/batch 63 has event elapsed 89.77 ms (median 89.90). In this same invocation and command, host range / GPU activity union are 94.516 / 4.248 ms. The corresponding native profiled invocation gives 57.525 / 3.356 ms: 36.099 of the 36.991 ms host difference is outside recorded device activity. The replay-only `nvtx` vs `on_nvtx` control uses the same physical GPU and inputs but different invocations. The CPU gaps between kernel launches sum to 54.980 vs 84.319 ms; GPU activity is 4.255 vs 4.248 ms. The median host span over all 80 forwards is 71.807 vs 94.697 ms. Both selected calls have 1,313 launches, but their full ordered kernel signatures differ. The extra gaps cannot be assigned to the unprofiled run or a particular Python function. See `elapsed-rca/{evidence.md,rank4.json,replay_modes.json}`. No correction, penalty or substitution of GPU-active time was inferred.

**Milestone review and disposition.** AGY (Gemini 4 Carbon Medium, read-only, 1,800 s timeout, exit 0) independently reviewed the PP decision on `c59533a`; no runtime troubleshooting was delegated. It endorsed enforcing causal ordering even at a larger error. F1/F2: separate PP completion from the DDP entry and include a send in a fused receive/send pair. The implementation, retained regression and structural inputs cover these. F3: account for collective tails, zero spans, and non-overlap. Actual parent-child checks above cover all 640 sends including the 89 that waited for EP; the trailing-collective and only-collective controls each sent at 1.02 ms; the coarse producer at 12.00 ms. Ten unchanged non-overlap controls reproduced full rank timelines. The reviewer inspected earlier evidence showing four rank receipts; `formal-route/after-releases.json` independently verifies eight, with the same formal 0/24 outcome. Distinct captures have distinct CMD UIDs, so the rank-4 mode comparison joins by rank/ordinal/batch/operation; a UID only identifies a command within its capture. Review scope and exact prompts are archived. No change to the numerical gates.

**Executed (CPU):** `bash "$S/pp-retest.bash"` (all ten steps, paired SHA checks, PP audit, bound, bucket-order and production matcher), `/usr/bin/python3 -B "$S/pp-control.py"`, `/usr/bin/python3 -B "$S/pp-report.py"`, and the parent-EP check below. Main runtime Python 3.12.13, CPU-only H800_SXM analytical backend, slowdown disabled. The real ordinal-5 regression failed before the fix (`45.01 <= 2.21` false) and passed after it; the retained test checks all 64 transfers. On the task branch, 117 PP/overlap/slowdown tests passed in 8.90 s; the final coverage assertion passed in 2.69 s. Existing target regression data stays in `tests/unit_tests/profiler/fixtures/d10qov3_rep0_ordinal5.tar.gz`. Exact inputs/commands for clock comparisons are in `elapsed-rca/evidence.md` in the archive.

```sh
export CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
/usr/bin/python3 -B "$S/pp-diagnosis/check_pp_parent_ep.py" "$S/overlap-pp-fixed" "$S/pp-diagnosis/final.json" "$S/pp-diagnosis"
systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B -m pytest -q --tb=short --basetemp="$S/pp-pytests" tests/unit_tests/profiler/test_pp_handoff.py tests/unit_tests/profiler/test_target_overlap_simulation.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py
```

**Next discriminating measurement:** in a matched diagnostic on the actual timed path, record wall time and training-thread CPU time around `CMD.replay_io_range` and the metadata-only collective `compute_marker` path; align them within the same microbatch with launch gaps, excluding already measured CUDA API time and counting nested spans once. Test whether these intervals actually account for the extra gaps. An unchanged run, another histogram, a kernel multiplier, or clipping the slow steps cannot answer that question. The original `on` capture has no per-call CPU spans; the profiled siblings cannot reconstruct them. Under the existing shared capture stop, this is a new measurement question, not a third edit to the frozen D1 producer. The formal matrix remains unopened.


[Reproduction scripts, measured comparisons and review receipts](phase_m_expert_overlap_20261210_real_rep0_e2e.tar.gz): 151 nonempty members; 837,089 compressed bytes; SHA-256 `c3d87b2019d3a73ae6ff6bf0286a375d17c0d781eef9bc7c7d62649ac6832fd9`. Every archived member was re-read and compared with its local source digest after creation. Raw GPU profiles remain at their original receipt locations.
