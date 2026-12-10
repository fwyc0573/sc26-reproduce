# Ticket 10: independent eight-rank native/replay comparison

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Verify the successful original UID, all 48 inputs and ten independently reproduced E2E comparisons. |
| 2026-12-10 | Seal all commands, verify on original measurements, and submit one independent eight-H800 job. |

**Result: the single diagnostic window passed the numerical comparison.** Eight matched ranks, 10/10 ordinals within 10%. Median prediction **660.300 ms**; fresh distributed native median **647.813 ms**; absolute error **12.487 ms**, or **+1.93%**. This is one diagnostic repetition. The formal three-repetition verdict is incomplete and the 5% profile-based compute gate is separate. Neither the original +27.35% nor the partial remeasurement +3.63% has been discarded.

**What this tests.** In one new eight-card pod, run normal distributed native training on all eight GPUs; then replay each logical rank on its own corresponding physical card and eight CPU IDs, in fixed 0–7 order, off then on. Keep all five warmup and ten measured steps. The two sides have different concurrency. This can expose whether the earlier discrepancy persists under measured colocated placement, but cannot separate CPU, cache, wrapper and native communication effects. The original one-card qualification and thresholds are unchanged. Keep failed ordinals. No automatic replacement.

**Admission.** Manifest `e874e00714d08c2fa0eb7acae0cad7ed76a205164fe1c1911bf89ca726f74686` pins 1,972 input/source files and 9 controls. Job creator is validated as `i-fengyicheng`, using the actual local StepMind `RJobBackend`. Code source: `100.96.128.195:/data/ycfeng:/data/ycfeng`; approved 1×8 H800/codesign, 64 CPUs, 256000 MiB, non-preemptible, 45 min from Running, 1 GiB retained, attempt 0. Independent SDK interception reported zero jobs created in the preview, 19 successful historical owners, 8 initial state stat checks, 8 audit digests and three qualification files. Fresh cloud directory: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/d10qov3-all-ranks-colocated`.

**CPU verification.** Python 3.12.13, H800 training runtime and validators pinned by the original target plans; launcher uses the StepMind environment. Used 48 actual historical files (hash and length verified), 17 frozen business commands, 420 native bucket events and all 240 rank wall measurements. Across every rank and all 15 ordinals, training counts and optimizer values agree between the historical native and replay. Eight local torchrun processes used disjoint sets of eight CPUs, including their threads and children. A wrong replay mode, SHA or optimizer count was rejected. Historical `event_on` host replay reproduced the original ten predictions exactly: median 850.350 vs 667.745 ms (+182.605 ms, +27.35%); 10/10 outside tolerance. No CPU test measured the new GPU UUIDs or new timings. The new worker captures business data only. Host replays the ten steps only after terminal verification. [Controls, receipts, CPU verification and invocation details](phase_m_expert_overlap_20261210_paired_diagnostic.tar.gz).

Host commands (paths refer to the original mounted checkout). The submission command is recorded for audit; its one attempt has been consumed.

```sh
D=/data/ycfeng/tmp/t10-r4-probe-dec10
T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$D/paired-admission"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s /usr/bin/python3 -B inputs.py
./launch.sh seal
./launch.sh preflight
./launch.sh submit --approved-sha256 e874e00714d08c2fa0eb7acae0cad7ed76a205164fe1c1911bf89ca726f74686 --decision-ref "$T/requirements.md#T10-PAIR8"
```

Independent evaluation after this UID's successful terminal: `systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/paired-e2e/evaluate.py" fresh`. Per-ordinal actual is the maximum wall time across eight native ranks. Predictions use the original simulator with eight fresh event-on traces; the off observations are controls. Do not use a historical measurement to fill a missing input.

**Terminal and readback.** Personal job `exp-1210-183237-642556` / `dcd0b29f-c9d3-42a4-bee5-e2204d93ff38`; replica `59efcf46-4817-4092-b71e-9866008b0e5a`, on `gpu-h800-0618.host.platform.shaipower.com`. Job and replica Succeeded, one container exit 0, restarts 0; container 18:41:03–19:05:38 HKT (1,475 s), 229,842,125 logical bytes in 82 files. The first local verifier exited 1: the remote mount still exposed the in-progress `rank7_on` status. After the final `complete` status became visible, `bash "$D/paired-admission/launch.sh" terminal-read` on the **same UID** passed unchanged. No new attempt or modification of worker files. The original launcher exit is not recorded as a success.

The independent reader rehashed 48 distinct business/trace files, verified the 17 original commands, eight physical GPU UUIDs, the same eight disjoint PCI-local logical CPU IDs per rank (64 unique), live process bindings, ten native maxima from all eight ranks, 80 simulator rank traces and all ten predictions. Five warmup and ten measured steps each; 420 native bucket events. Business-level `off` measurements are retained as controls. Python 3.12.13 evaluator exited 0. Expected diagnostic E2E tolerance: 10% versus the fresh native maximum for each ordinal; all ten pass. Formal stage remains 0/24 at this checkpoint.

| Ordinal | Native max (ms) | Simulated (ms) | Absolute error (ms) | Relative error |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 648.384 | 664.810 | 16.426 | +2.53% |
| 6 | 658.149 | 660.870 | 2.721 | +0.41% |
| 7 | 656.054 | 659.270 | 3.216 | +0.49% |
| 8 | 642.609 | 662.630 | 20.021 | +3.12% |
| 9 | 647.593 | 656.470 | 8.877 | +1.37% |
| 10 | 647.165 | 664.340 | 17.175 | +2.65% |
| 11 | 645.704 | 655.030 | 9.326 | +1.44% |
| 12 | 652.607 | 656.410 | 3.803 | +0.58% |
| 13 | 648.032 | 659.730 | 11.698 | +1.81% |
| 14 | 635.860 | 666.200 | 30.340 | +4.77% |

The unchanged engine overpredicts every step; the largest difference is ordinal 14 (+4.77%). The median compute/PP dependency floor in the observed simulation is 649.150 ms; the full predictions exceed their per-step floors by 10.87–11.63 ms. This floor is a property of those model inputs, not a hardware bound. The fresh 1.93% result, previous partial remeasurement at +3.63% (one ordinal +29.52%), and first full control at +27.35% have different measurements. Keep all three. The new placement does not isolate processor affinity, communication, cache state or wrapper causality, and this unprofiled comparison cannot clear the earlier 5% misses. Do not tune service times to the new sample.

[Terminal, independent reader, ten comparisons, bounds and matched-call RCA](phase_m_expert_overlap_20261210_colocated_terminal.tar.gz); SHA-256 `d7f87d230aba5a3cce336fd8b5ae2b3052f9cbcafa64762250568b31444a03fc`. Production evaluator command is given above; independent result `c74dec92cd2ee273fad5ee419d1345269c8f2af45909373914ee034d0bb050be`, terminal `ef2a99dddf96234b57ed34fc55394eb13ae28c3aa02e950c4e5f778747b51688`. Floor command: `"$PY" -B "$D/paired-e2e/fresh_floor.py" "$D/paired-e2e/fresh-vp2ds5rg/result.json"`. Retained large originals are in the personal cloud directory named above.

**Independent milestone review.** AGY (Gemini 4 Carbon Medium, read-only, 1,800 s timeout, exit 0) audited the original plan, local receipts and evaluator results at `8cb7046`. It recomputed all ten errors and the model floor and checked the 17 placements; it did not rerun the simulator, read the remote originals directly, or analyze runtime errors. We accepted its distinction between zero **E2E prediction** outliers and control replay wall time: rank 3, ordinal 6 took 1,054.304 ms with timing off, versus 657.986 ms native on that rank and 692.087 ms with timing on. The three historical primary compute misses remain: rank 2 backward +9.80%, rank 2 total +5.13%, rank 6 backward +7.04%. Secondary profile backward errors were +9.67% and +6.88%. The evidence establishes neither node health as the cause of the earlier gap nor a particular wait as the cause of the backward misses. The approved next measurement is the original formal matrix, without changing the simulator. Review inputs/output: `paired-e2e/milestone-{prompt.txt,review.md,review.exit}` under the host directory above.
