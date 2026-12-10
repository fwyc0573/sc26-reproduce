# Ticket 10: rank 7 on-CPU code in slow forwards

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-11 | Compare frozen forward positions, prepare same-occurrence stack measurements, and distinguish replay-only work from native execution. |

**Comparison.** Original `20261210qovformal4` rep0 full-graph median 721.455 ms versus 667.745131 ms on `20261210qovref2` native off, +53.709869 ms (+8.043468%). Reproduced from all eight ranks' original graph inputs. Cluster: eight H800s, PP2, TP1, CP1, EP2, dense DP4, overlap-grad-reduce, eight microbatches, five warmups and ten measured steps (ordinal 5–14). Current backward overlap shortfall is accepted for this investigation. Original 28/32 compute cells, 8/24 releases, rep1/rep2 and Ticket 12 hold remain recorded. See the [prior same-occurrence host/device report](test_report_2026-12-11_rank7_forward_rca.md).

**New control from retained originals.** Original-mode A1 and A2 from the previous quartet used the same rank-specific steps, routing, reductions, pipeline receives and complete normalized command descriptors. At ordinal 11, slots 0–7 took 135.35 ms longer in A1 than in A2; eight slots crossed the frozen 6.47 ms threshold in A1, none did in A2. At ordinal 12, slots 0–4 took 40.36 ms longer in A1; again none crossed in A2. The same inputs can run slowly or normally. This does not rule out an interaction between work shape and execution conditions.

**Physical alternatives.** Within the previous P2 slow groups at ordinals 5 and 9, after excluding replay I/O, the whole process's memcpy union was 0.758 and 0.759 ms in the eight selected forwards, versus 0.771 ms in each paired set. This is smaller than the corresponding net CUDA elapsed excesses of 155.935 and 114.332 ms. In separate formal replay `on_nvtx` and real eight-rank native `nvtx` traces, there was no recorded main-thread `cudaDeviceSynchronize` in any of the 2,160 inspected rank-7 forward communication intervals on either side. Replay recorded 80 device synchronizations after the forward ended and before loss; native recorded none there. Both recorded six `cudaEventSynchronize` calls per forward. These counts do not rule out user-mode driver execution, host-side memory work or stream dependencies. Native profile and trace-off E2E are distinct observations.

**Measurement contract.** Two independent original controls bracket two independent identical stack-enabled processes. Controls retain original CUDA timing events and no added observer. The frozen same-slot residual must exceed 6.47 ms for at least three consecutive slots within an ordinal; test all 80 slots, plus the two fixed historical groups. For each selected slot, use the actual other ordinal at the median unrounded forward elapsed for all resources; additionally compare identical ordinal/slot across the two instrumented processes. Exclude every original replay-I/O pair. CPU time and runnable wait are direct thread counters. Host GC uses half-open monotonic intervals. Hardware counters, if available, count user-mode retired instructions and cycles in the same group; report scheduling coverage before interpreting them. A native IP is an actual interrupted user instruction; a Python frame is the call context, not evidence the interpreter was executing that function's bytecode. Do not assign missed expirations to any function. Count differences are descriptive, not exact durations or proof of extra calls. Observer costs are reported against both controls. Keep all failed or shifted observations.

**CPU checks.** Native target Python 3.12.13. On the no-GPU CMD fixture all 80 command identities, 6,640 marker/replay enqueues, 2,160 replay pairs and the original CUDA-call counts matched. An initial CPU-only prototype delivered leaf PCs but could not unwind the stack (ENOSYS); the released version read the in-process stack and retained symbolic output only. In the final frozen-CMD check, all 53 delivered samples had a native stack, no reported lost ticks, and one had unknown Python context. In the separate controlled CPU workload all 105 known native busy-loop PCs were inside that loop; the main thread produced zero samples during sleep while a second thread was busy. Deliberately blocking the timer signal exercised its coalescing/loss accounting. These are CPU preflight checks, not a claim about GPU-node PMU availability or runtime perturbation.

**Observed on the original board.** Personal RJob `exp-1211-013017-535008`, UID `74bf7a68-fa5e-457f-8e3f-28168e4a0976`, creator `i-fengyicheng`, `gpu-h800-0235`/`GPU-d24f54f3-cd4c-571b-727c-0722a96ed279`. Source NFS and original company image are in `worker/terminal.json`. One H800, 8 CPU IDs 56–59,168–171 (4 physical cores, NUMA 1), 128000 MiB. RJob and replica Succeeded, container exit 0, no restart, launcher exit 0; 460 seconds, 21 cloud originals (177,801,611 bytes). Full cloud root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/t10-rank7-stacks-1211-a0`. Partial and terminal readbacks for both S arms agree on PID/TID, all original command UIDs and bytes. S1/S2 each supplied 80 forwards, 7,120 event enqueues, 2,400 original replay pairs. S1/S2 delivered 7,804/7,818 interrupted user PCs, including 1,212/1,264 in kept forward pieces, with 372/370 known coalesced expirations respectively. No capacity drops or failed stack copies; 39/47 unknown Python contexts. Node PMU returned EACCES on cycles; instructions, CPI and frequency are **unmeasured**. Use the [placement plot](rank7_oncpu_placement_20261211.png) to see every slot; color is the time residual, the label the logical CPU most often sampled. Not every command was on one CPU for its entire duration.

| Independent stack process | Above 6.47 ms on CPUs 168/169 | Above 6.47 ms on the other sampled CPUs | Sustained slow ordinals |
| --- | ---: | ---: | --- |
| S1, selected CPU groups | 35 / 36 | 0 / 44 | 6, 7, 8, 10, 12 |
| S2, groups held fixed before inspecting this run | 38 / 38 | 1 / 42 | 6, 8, 10, 11, 14 |

The two inspected CPU groups were the same NUMA node. S1's original ordinal-6 MB0–5 hit recurred, with +109.566 ms original CUDA elapsed, +107.569 ms thread CPU, +1.052 ms runnable delay and +0.688 ms GC wall vs its six same-slot reference forwards. Across all ten sustained groups, the additional measured GC wall was only 0.69–1.82 ms per group. Samples spread among PyTorch, CPython, Transformer Engine and other sites rather than consistently accumulating in a single replay/driver function. S1 ordinal 6, for example, had 109 vs 80 retained samples; native PyTorch had 19 vs 9, CPython 53 vs 47; Python calling contexts included Transformer Engine 30 vs 19, PyTorch 26 vs 17, and Megatron core 32 vs 24. The views overlap; do not add native and Python categories. The largest forward, S2 ordinal 11 MB5, 238.04 ms, is retained (234.30 ms net thread CPU; 1.70 ms GC). The marker-binding candidate is small in a CPU stand-in with all 27 real descriptors: preserving output and call count, caching transport signatures saved median 0.657 ms per forward. That is not a GPU speedup estimate. No source correction follows from these counts alone.

**Matched exact inputs.** At the 15 positions where S1 predominantly used 168/169 and S2 used the comparison CPUs, S1 took longer **15/15** times (median +19.82 ms). At the 17 positions where the group assignment was reversed, S2 took longer **17/17** times (median +12.77 ms). Median extra thread CPU was 19.28/12.36 ms. At 27 positions where both saw the comparison group, S1 minus S2 median +0.25 ms; at 21 where both saw 168/169 it was −4.16 ms. The classification uses sampled CPUs; steps and slots are correlated, no p-value or constant correction is claimed. The observed CPU ID could be a proxy for another execution condition. This supports a controlled crossover on 169/170 (same SMT lane, distinct physical cores), not deployment of a preferred CPU number.

**All ten original eight-rank graphs retested per substitution.** Original native median remains 667.745 ms; these are diagnostic substitutions of rank 7 only. Errors are prediction minus actual; all are positive.

| Rank-7 source | Median of 80 forwards ms | Only rank 7 forwards: predicted / absolute error ms / relative error | All rank 7 commands: predicted / absolute error ms / relative error |
|---|---:|---:|---:|
| Original | 43.745 | 721.455 / 53.710 / 8.043% | same |
| A1 original events | 44.860 | 749.345 / 81.600 / 12.220% | 793.550 / 125.805 / 18.840% |
| S1 stacks | 55.855 | 830.400 / 162.655 / 24.359% | 852.530 / 184.785 / 27.673% |
| S2 stacks | 57.765 | 815.240 / 147.495 / 22.088% | 836.530 / 168.785 / 25.277% |
| A2 original events | 45.080 | 775.280 / 107.535 / 16.104% | 771.680 / 103.935 / 15.565% |

Observer perturbation: +10.775 to +12.905 ms per median forward vs bracket controls, depending on the pair. Neither control reduces the formal median error. Keeping the historical pool of rank-7 forward-only durations but artificially reassigning its ten step blocks in all one-to-one permutations gives 703.045–730.140 ms. This synthetic order-sensitivity test keeps target descriptors and prices; a relocated clock can represent a different work shape. It is not a range of achievable true runtimes. No selection, adjustment or promotion of the formal inputs.

**Reproduction.** Working directory `D=/data/ycfeng/tmp/t10-rank7-stacks-1211`. Exact per-command target argv, resource spec, source bindings and readback digests are in `worker/manifest.json` and `worker/terminal.json`. Original frozen CMD runner Python 3.12.13, torch 2.11.0+cu130; analysis Python 3.10.6. Commands executed from `$D` (no job re-submission):

```sh
python3 -B e2e/slow_windows.py identity
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B e2e/replay.py identity
python3 -B analysis/same_input.py /data/ycfeng/tmp/t10-rank7-forward-1211/worker/results A1 P1 P2 A2
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B analysis/probe_fixture.py
python3 -B analysis/cpu_release.py
python3 -B e2e/consume.py
for tag in S1 S2; do systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B analysis/stacks.py "$tag"; done
python3 -B analysis/placement.py S1 S2
python3 -B analysis/cross_stacks.py
python3 -B analysis/core_pairs.py
MPLCONFIGDIR="$D/analysis/mpl" python3 -B analysis/figure.py
```

Independent AGY milestone review was attempted once with timeout 1,800 s; it returned HTTP 429 RESOURCE_EXHAUSTED (70 h 45 min until reset), no verdict. No runtime troubleshooting was delegated to AGY. A temporary 209 MiB SQLite export was removed after the original capture and retained extracted counts were verified. See `comparison/cleanup.json` for exact blocks. CPU attribution, independent S2 prediction and complete-graph controls passed their stated checks; demonstrating an observer-off repair did not pass at this checkpoint. The next experiment directly intervenes on the main thread's CPU.

[Reproducible source, tables and receipts](phase_m_expert_overlap_20261211_rank7_oncpu.tar.gz): 125 members, 591,862 bytes; SHA256 `ecb7c5edbd766450f847e9e72fdcdc8e2fd74a7a80e8909eea2813ef2774d72c`. All 21 original cloud files matched their receipt before packaging; the compact archive was reopened and compared byte for byte. [Placement counts](rank7_oncpu_placement_20261211.png).
