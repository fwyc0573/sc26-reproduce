# Ticket 10: complete eight-rank native and replay CPU placement comparison

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-11 | Quantify the native pre/post drift on all ranks and on the steps defining the E2E median. |
| 2026-12-11 | Verify both actual CPU partitions and the two native pre-replay windows on the new node. |
| 2026-12-11 | Predeclare two topology-based layouts, the two native reference windows per layout, and all matched and mismatched comparisons. |

**Question.** Does matching the number and arrangement of physical cores available to a logical replay rank and a real distributed training rank reduce the E2E timing error? On the previous single H800, a controlled rank-7 crossover made the same forward 15.910 ms slower on one logical CPU (median of all 80 positions; both assignment orders). That board and its CPU numbers are excluded from the new allocation. The historical native reference has no per-rank CPU affinity evidence. Changing its recorded value or using a fast CPU from the diagnostic would not establish a correction.

**Predeclared treatment and score.** On a single new 8×H800/codesign node, assign all 64 local logical CPUs to eight ranks with eight per rank, determined solely from PCI/NUMA and physical package, core and sibling IDs. In PACK, all eight ranks receive both logical CPUs of four physical cores each. In SPREAD, each rank sees eight different cores and their sibling threads belong to other ranks. The node must support both partitions; otherwise record non-exposure. Identical rank/GPU binding across all native and replay invocations. Real distributed native-off uses each layout before and after the replay, in order PACK, SPREAD, …, SPREAD, PACK. Serial event-on fake replays, as in the original capture workflow: both layouts for every rank, PACK first on even ranks and SPREAD first on odd ranks. No stack or per-forward affinity observer, no synthetic CPU load, no selected timings or price adjustment. This changes the resources that the OS may schedule a rank onto. It does not prove actual simultaneous execution of particular SMT siblings.

Each of the four independent native references uses the maximum of all eight rank walls for each of the ten measured ordinals. Score two complete eight-rank graphs independently (all eight recorded ranks on each layout). Against each fresh reference report both the matched prediction and the opposite-layout prediction. Retain the two fresh brackets individually. For matching to be supported over mismatch it should improve absolute error in both directions and both reference repeats, beyond observed repeat drift. No systematic improvement means no placement policy promoted based on this test. The different historical 667.745131 ms median may be used only as a secondary sensitivity. Passing this diagnostic does not release formal repetitions or alter the separate backward/total compute failures.

**CPU preflight.** Inputs/target code and source pins from the original PAIR8 and Expert overlap case. PP2/TP1/CP1/EP2/dense DP4, original overlap-grad-reduce flag, eight microbatches, five warmup plus ten measured steps, deterministic backward, OMP/MKL 8. No timing-derived parameters. The placement function and rejection case ran on the old logical sets with *synthetic* topology (the old eight-card receipt contains no physical topology). Independently replaying the held historical PAIR8 inputs with the current E2E evaluator reproduced every ordinal, 660.300 ms predicted vs 647.812536 ms native. These checks establish the CPU path, not exposure or fidelity on the new worker. Independent job ceiling: one attempt, 8 H800/64 CPU/256000 MiB, 55 min from Running, 2 GiB cloud originals. Business validation and original simulator clocks and transport remain intact.

**Allocation.** `exp-1211-021606-506716`, UID `f79bb592-83a3-484d-96d5-d9fbf1e6b1b7`; sealed manifest `2481b8a0c29d28f4df8099b3fb9d71f2bae019ee4df8c388f5dd4c4426cdc669`. Local StepMind Python `RJobBackend`, personal `i-fengyicheng`, one claim at 02:16 HKT on December 11, 2026. The initial admission check saw a 403 for a November job; an exact personal query returned 404. Its archived platform and replica `Succeeded`, container exit 0/no restarts, and original submission were reconciled; no new owner or GPU time was consumed in that pre-create failure. The final admission retains errors for missing unverified current owners.

**Why move to all ranks now.** In the all170 rank-7 diagnostic the graph stays unchanged in predicted step time at ordinals 5, 9, 12 and 14. Ordinals 12 and 13 still exceed the native maxima by 106.467 ms (+16.054%) and 79.058 ms (+11.925%). Rank 0 is the last finisher of both simulated steps; a last finisher by itself does not prove which upstream rank or operation generated the delay. This rules out treating rank-7 service on one favored CPU as a complete fix. [All original-controlled ten-step results](test_report_2026-12-11_rank7_affinity.md).

**Queue receipt.** December 11, 2026 02:21:21 HKT: the named RJob event was `QueueWaiting`, request 8 H800, remaining 5 H800 in `codesign-default`. No replica or native timing was present. Preserve this unique owner; no worker time runs before scheduling.

**Automatic continuation.** The local personal RJob launcher remains alive for the unique owner. The independent user service `t10-placement-1211-f79bb592-report.service` was confirmed active while queued. It waits for this owner’s verified receipt, runs `e2e/await_receipt.sh`, then `analysis/record.py` to verify and archive the raw-byte receipts, append the result to this report and commit the report and evidence locally. It cannot create an RJob. An invalid topology produces no synthetic score.

**Running on the fresh hardware.** The same owner was assigned to `gpu-h800-0326.host.platform.shaipower.com`. Eight GPU UUIDs in the same rank order under PACK and SPREAD; the 64 logical CPUs form four physical cores per rank in PACK and eight in SPREAD for all eight ranks. At 02:44 HKT, an independent read of the sixteen producer-hashed native `rank*.json` originals reproduced all twenty pre-replay maxima. Pre-PACK 637.400 ms, pre-SPREAD 647.083 ms; no fresh replay timing was used in this check. The post-replay repeats and both complete predictions are still required. See `analysis/native_before.py` and `analysis/native-before.json` in the terminal evidence. The same reporting service also synchronizes the decision into Ticket 10, progress and summary after verifying the terminal report and archive.

**Forward cross-checks frozen before fresh replay inspection.** The two real pre-window aggregates were already available. The primary four placement contrasts do not change. Secondary check 1: compare rank 0 at ordinals 12/13 and rank 7 at ordinals 6/13 against each new capture’s other nine steps at the same microbatch; keep all 320 cells and report direction separately from magnitude. SHA-256 of `positions/freeze.json`: `2f25f8df7256604ea44207f37162d49c91c1a8454cf32e292192c1559b81b4e0`. Secondary check 2: transport each new layout’s forward intervals, by the same slot, into the original Formal4 graph for the fixed 0/7 group, its six-rank complement and all eight. Compare to the historical native, keep both layouts and all ten ordinals; report (a) median individual-step absolute errors and (b) absolute error of medians. Missing segments stay incomparable. SHA-256 of `donors/freeze.sha256`: `96b0695572aa2dc33e58c55c942dbbaa0ac3d2c82a8a30a1f109a3b281c23dcb`. Both cross-checks passed on historical data; no new forward times or complete predictions were seen when selecting either protocol. Both are CPU-only consumers of the existing original readback.

**Verified terminal outcome.** Both placements were exposed on `gpu-h800-0326.host.platform.shaipower.com`. The complete original graph predicted 758.535 ms with PACK and 670.635 ms with SPREAD. 3/4 paired median comparisons favored matching; 2/4 also exceeded the corresponding pre/post native median variation. The prespecified cross-direction test does not establish a general improvement from matching the allowed placement. Do not adopt either layout on the basis of the best cell.

| Native reference | Actual median ms | PACK predicted / signed error ms / signed % | SPREAD predicted / signed error ms / signed % |
|---|---:|---:|---:|
| pre-PACK | 637.400 | 758.535 / +121.135 / +19.005% | 670.635 / +33.235 / +5.214% |
| pre-SPREAD | 647.083 | 758.535 / +111.452 / +17.224% | 670.635 / +23.552 / +3.640% |
| post-SPREAD | 639.055 | 758.535 / +119.480 / +18.696% | 670.635 / +31.580 / +4.942% |
| post-PACK | 731.112 | 758.535 / +27.423 / +3.751% | 670.635 / -60.477 / -8.272% |
| ref2 | 667.745 | 758.535 / +90.790 / +13.596% | 670.635 / +2.890 / +0.433% |

All eight rank walls were used in each native maximum. Matched vs mismatched median absolute error gains (positive favors matching): pre-PACK -87.900 ms, pre-SPREAD +87.900 ms, post-SPREAD +87.900 ms, post-PACK +33.053 ms. Historical ref2 is a separate comparison, never a new score for Formal4.

| Ordinal | PACK prediction ms | SPREAD prediction ms | Native pre-PACK | Native pre-SPREAD | Native post-SPREAD | Native post-PACK |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 795.940 | 699.840 | 658.314 | 648.521 | 647.949 | 765.840 |
| 6 | 681.080 | 662.940 | 641.477 | 645.645 | 637.362 | 715.086 |
| 7 | 879.960 | 663.140 | 638.823 | 641.374 | 634.965 | 695.878 |
| 8 | 794.300 | 676.940 | 648.897 | 649.760 | 643.370 | 736.234 |
| 9 | 697.090 | 661.740 | 635.029 | 640.310 | 632.195 | 725.989 |
| 10 | 676.180 | 854.590 | 641.752 | 640.070 | 636.794 | 767.999 |
| 11 | 676.130 | 692.280 | 632.515 | 633.118 | 764.435 | 761.948 |
| 12 | 836.340 | 660.540 | 631.455 | 665.135 | 775.866 | 754.575 |
| 13 | 752.530 | 802.440 | 628.562 | 673.685 | 640.748 | 692.965 |
| 14 | 764.540 | 664.330 | 635.977 | 668.667 | 628.484 | 696.016 |

**Fresh same-position check (secondary).** These four groups were chosen on historical Formal4. The native pre-window aggregates were available at freeze; the new per-forward timings had not been inspected. Each slot is compared with its own other nine ordinals in the same capture. All 320 new parent command durations are retained. MBs from the same step are not independent.

| Rank / ordinal | Historical median excess ms | PACK positive slots / median excess ms | SPREAD positive slots / median excess ms |
|---|---:|---:|---:|
| 0 / 12 | +16.975 | 3/8 / -0.100 | 3/8 / -0.245 |
| 0 / 13 | +8.730 | 8/8 / +1.670 | 3/8 / -0.235 |
| 7 / 6 | +18.190 | 3/6 / +0.105 | 3/6 / -0.150 |
| 7 / 13 | +13.845 | 1/8 / -0.455 | 0/8 / -0.630 |

A group reproduces in direction only if every slot is positive; magnitude is reported separately. Selection on historically slow slots favors regression toward the mean. This is not a new native forward-time or CPU-causality measurement. Reproduction: `python3 -B /data/ycfeng/tmp/t10-rank7-conditional-1211-fresh/same_position.py fresh`.


**Independent donor validation on the original Formal4 graph (secondary).** In this test only, the native denominator is the historical 667.745131 ms. For each fresh layout, substitute the same ranks and all matching forward gaps without selecting times. The eight-rank primary scores above instead use their fresh native brackets.

| Forward inputs replaced | PACK: prediction / signed median error / median step absolute error | SPREAD: prediction / signed median error / median step absolute error |
|---|---:|---:|
| None | 721.455 ms / +8.043% / 55.748 ms | 721.455 ms / +8.043% / 55.748 ms |
| Only ranks 0 and 7 | 701.780 ms / +5.097% / 34.868 ms | 682.215 ms / +2.167% / 12.439 ms |
| Only the six others | 765.305 ms / +14.610% / 101.360 ms | 717.070 ms / +7.387% / 45.247 ms |
| All eight | 760.270 ms / +13.856% / 96.430 ms | 674.710 ms / +1.043% / 6.783 ms |

Under the frozen secondary recurrence rule (median of the ten individual absolute step errors), ranks 0/7 improve over the original in both layouts: **yes**; over the six others in both: **yes**.

Using absolute error of the ten-step medians: improvement over original in both layouts: **yes**; improvement over replacing the six others in both layouts: **yes**. Per-step absolute errors and their separate aggregation, missing cells and original source evidence are archived. This cross-check does not identify the hardware cause of the formal excess or change any production measurement. Reproduction: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/t10-rank07-fresh-validation-1211/validate.py fresh` (unused output directory).


**Originals and reproducibility.** Cloud `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/d11qov3-placement-ab`. Independent inventory: 133 originals, 260,961,689 bytes. All cloud and local hashes and archive members were checked. [Source, per-step results, original argv and receipts](phase_m_expert_overlap_20261211_eight_rank_cpu_placement.tar.gz): 94 members / 293,535 bytes, SHA-256 `659bfa70bf4e7359d07456bb39bf496cb935d4eb5448c4d69953a33b92d00af8`. Diagnostic only. Original benchmark stays 721.455 vs 667.745131 ms (+8.043468%); original 4/32 compute misses, 8/24 releases, rep1/rep2 and Ticket 12 hold stand.

Reproduction: from `/data/ycfeng/tmp/t10-e2e-placement-1211`, the sealed worker launcher is `admission/launch.sh`, historical CPU verification `e2e/pair8.py` and `e2e/check_grid.py`, and the independently released scoring command `bash e2e/await_receipt.sh` (Python 3.12.13, CPU only). Exact per-command target argv and monitored placement are in `admission/terminal.json`.

**Where did the real PACK run lose 93.712 ms?** This post-hoc accounting uses only the four native `off` runs above. All 32 rank reports matched their archived SHA-256; every rank had the same ten measured ordinals. PACK post minus pre was positive for **80/80** matched rank-steps: minimum +53.640, median +88.093, maximum +129.469 ms. The ranks participate in the same distributed steps. This rules out a lone outlier, but one upstream delay can propagate across ranks.

For each rank and ordinal, take the union of the host intervals for `all_reduce` submission (`launch_timestamp_ms` to `launch_return_timestamp_ms`) and `finish_grad_sync` (`wait_start_timestamp_ms` to `wait_end_timestamp_ms`), across all its gradient buckets. The latter includes any callback wait in the wrapper. Subtract the union from that rank's wall. For the E2E columns below, take the **same rank** that sets each step's maximum wall, then average all components on the **same two steps** defining the ten-step wall median. This preserves additivity; it is not a sum over ranks, a median of component medians, or a measure of network transfer duration.

| Layout | Native E2E pre → post (ms) | Change in wall (ms) | Host API union pre → post (ms) | Change inside union (ms) | Change outside union (ms) |
|---|---:|---:|---:|---:|---:|
| PACK | 637.400 → 731.112 | +93.712 | 0.225 → 0.190 | −0.035 | +93.747 |
| SPREAD | 647.083 → 639.055 | −8.028 | 0.195 → 0.200 | +0.005 | −8.033 |

Across all 80 PACK rank-step pairs, the change in the union ranged from −0.060 to +0.140 ms (median 0.000). **Finding:** the measured gradient submission and wait windows did not grow enough to explain the slowdown. Outstanding communication, peer dependencies, computation, CPU scheduling and the final device synchronization may all consume time outside those windows. Every measured native `commands` list is empty and there is no per-forward scheduler/device trace from these runs. Attribution among those causes is **unresolved**; they cannot be estimated by subtracting independent profiled runs. The rank 0/7 forward-input checks above localize sensitivity of the *historical simulation*, not the origin of the *new native drift*. A further causal test would need the host and device timeline of the same real slow occurrence with an observer-off reference. Another CPU-mask comparison alone cannot supply it.

Verification: local Python 3.10.6, CPU only. Read 560 measured bucket records per layout (both windows combined). Expected: reproduce all four published native medians, preserve the wall split on their actual middle steps, report both signs and all pairs. PASS. Reproduce from the inventoried byte copies in `admission/originals` (or restore those relative paths from the cloud directory above) and `admission/terminal.json` in the sealed archive. Run the following from the local run directory `/data/ycfeng/tmp/t10-e2e-placement-1211`:

```sh
python3 -B - <<'PYDATA'
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

root = Path('admission')
receipt = json.loads((root / 'terminal.json').read_bytes())
for layout in ('PACK', 'SPREAD'):
    rows = {}; mid = {}; n = 0
    for phase in ('pre', 'post'):
        for rank in range(8):
            name = f'{phase}-{layout}/samples/rank{rank}.json'
            raw = (root / 'originals' / name).read_bytes()
            assert sha256(raw).hexdigest() == receipt['inventory'][receipt['cloud_directory']+'/'+name]['sha256']
            report = json.loads(raw)
            samples = [s for s in report['samples'] if s['measured']]
            assert report['rank'] == rank and report['timing_mode'] == 'off'
            assert [s['ordinal'] for s in samples] == list(range(5, 15))
            for s in samples:
                intervals = []
                assert not s['commands']
                for b in s['gradient_bucket_events']:
                    assert b['status'] == 'completed' and b['timing_domain'] == 'actual'
                    n += 1
                    for a, z in [('launch_timestamp_ms','launch_return_timestamp_ms'),
                                 ('wait_start_timestamp_ms','wait_end_timestamp_ms')]:
                        intervals.append((round(100*b[a]), round(100*b[z])))
                ticks = end = 0  # producer resolution: 0.01 ms
                for a, z in sorted(intervals):
                    assert 0 < a <= z
                    ticks += max(0, z-max(a,end)); end = max(end,z)
                wall = s['wall_ms']; api = ticks/100
                rows[phase,rank,s['ordinal']] = (wall, api, wall-api)
        winners = [max((rows[phase,r,o] for r in range(8)), key=lambda x:x[0]) for o in range(5,15)]
        middle = sorted(winners, key=lambda x:x[0])[4:6]
        mid[phase] = list(map(median,zip(*middle)))
    print(layout, n, 'pre/post (wall, API, outside):', mid)
    for i in (0,1,2):
        d = [rows['post',r,o][i]-rows['pre',r,o][i] for r in range(8) for o in range(5,15)]
        print('positive pairs, min/median/max change:', sum(x>0 for x in d), min(d), median(d), max(d))
PYDATA
```
