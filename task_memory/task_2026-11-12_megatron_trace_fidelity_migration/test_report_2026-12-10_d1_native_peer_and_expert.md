# D1 native measurements: Expert wall times and TP communication timing

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Verified both native references and all four rank-one originals; measured query, host and GPU errors after the second D1 repair. |
| 2026-12-10 | Verified all three Expert off windows and measured compute during both TP peer intervals. |

Expert original `exp-1209-235102-112100` / `9bea57a1-fdf5-43d6-9c00-a376b2ef5eaa` ran on `gpu-h800-0165`. `bash "$E/env.bash" "$E/first-native-window.py"` and `bash "$E/env.bash" "$E/off-reference.py" capture` (existing local StepMind environment, Python 3.10.6) read the original files as `i-fengyicheng`. Expected 8 H800 UUIDs, 8 rank files per window, 15 ordered steps per rank, the last ten measured, the executed capture hashes, successful optimizer updates, and agreement with all 30 original cross-rank maxima. PASS for all three unprofiled windows: 24 original reports, 360 rank-steps and 240 measured rank-steps. Repetition medians: **691.681769, 683.301354, 704.088699 ms**; median of the three 691.681769 ms. Rank maxima refer to the same ordinal across the eight ranks. [Eight-GPU first window](phase_m_qwen_expert_replicas_20261209_d1prefix_first_native_window.json) and [all original off results and hashes](phase_m_qwen_expert_replicas_20261209_d1prefix_three_off_windows.json). This is half of the six-window protocol; no Expert terminal reference or current rank-one replay is claimed here.

TP original `exp-1209-230225-064293`, native repetition 0, ordinal 11: [communicator and kernel matches](phase_m_qwen_tensor_parallel_20261209_d1prefix_rank1_peer_step11.json). To test whether the previously observed peer intervals actually overlapped compute, the existing production Nsight reader was run separately for each of the two ranks. Its active union and its aggregate activity duration had to exactly reproduce the archived rank sample at integer-nanosecond precision before taking any intersections. Expected bounds: the intersection cannot exceed the kernel, the interval before the peer called NCCL, or the union of explicit compute. Both readers exited 0.

| Rank | Compute activities | Compute sum (ms) | Compute union (ms) | Single receive kernel before peer entered NCCL (ms) | Explicit compute overlapping that interval (ms) | Explicit compute overlapping the entire receive kernel (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 22,055 | 54.665617 | 53.842071 | 58.844544 | 0.000000 | 0.000000 |
| 5 | 21,679 | 53.509929 | 51.444702 | 70.651377 | 0.000000 | 0.000000 |

In both cases the measured intersection was exactly zero nanoseconds. The two documented early receive intervals cannot directly lengthen these compute activities by concurrent execution; this does not rule out indirect scheduling effects or interference from different operations. Neither a GPU stall duration nor an overall replay error was measured. The arrival order relies on direction, communicator member, size, and directional posting order. No new profiler mode or GPU was required. [Per-rank evidence and interval endpoints](phase_m_qwen_tensor_parallel_20261209_d1prefix_peer11_compute.json); [exact source and extracted results](phase_m_qwen_tensor_parallel_20261209_d1prefix_peer11_compute_sources.tar.gz).

Local CPU command (Python 3.12.13), repeated for `rank=1` and `rank=5`:

```sh
F=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-budget/tp-fake-rank2
E=${F%/*}/d1prefix-native-expert
W=${F%/*}/d1prefix-native-tp/peer-nvtx
U=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-d1-native-consumer
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
PYTHONPATH=$U/tests/integration/megatron_fidelity TMPDIR=$W SQLITE_TMPDIR=$W systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$F/d1-peer11-compute.py" "$rank"
python3 -B "$F/d1-dec10-checkpoint.py"
```

The archive check confirmed both exits, both original UIDs and digests, 24 rank-report hashes, 30 maxima, exact intersections, no rank-one registration, and all five archive members. The single-card CPU summary reader in the archive waits for actual native and replay publications; it has produced no current comparison at this checkpoint. Compute 5%, simulated step 10%, Tickets 09/10, MG and Phase C remain unpassed.

## D1 after the second repair: measured rank-one replay and escalation

All four original single-card jobs succeeded, passed their own verifier and released the source freeze, with one H800 each, no restart and no replacement. Strict captured all 15 steps; each rep0 ran four independent modes, each with 5 warmups and all 10 measured steps. Registration, start, owner, watcher, verification and all applicable profile-export exits were zero. Node suffixes refer to `gpu-h800-….host.platform.shaipower.com`. The locked numbers below were checked against the corresponding submission; the per-task cap was eight GPUs.

| Case | Unit | Original UID | Node suffix | Active + requested | Container (s) | Final directory (bytes) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| tensor_parallel | strict | `33431001-1251-4091-b542-9ac5a3e0a6ee` | 0157 | 0 + 1 | 342 | 43,098,856 |
| tensor_parallel | rep0 | `822c3a41-ef6b-4ad4-8375-2bea7985e828` | 0271 | 1 + 1 | 545 | 305,728,013 |
| expert_replicas | strict | `8ee81a81-333c-4af3-ae2c-363a13d5ec89` | 0235 | 1 + 1 | 343 | 24,163,470 |
| expert_replicas | rep0 | `d1dc986c-3266-48f9-95c7-dd9c368d9101` | 0157 | 1 + 1 | 437 | 186,283,770 |

[Actual admission and original receipt identities](phase_m_qwen_20261210_d1prefix_rank1_admissions.json); [exact consumer scripts, registrations, journal, exit receipts and profile export hashes](phase_m_qwen_20261210_d1prefix_rank1_evidence.tar.gz). The four budget documents and full original host plans, business, verification and submission files are archived next to this report. The large original profiles remain at the cloud paths in the native inventories or single-card verifications.

The Expert native original completed all six windows on `gpu-h800-0165`: 48 reports, 720 recorded rank-steps, 480 measured, 154 final files (4,538,011,285 bytes), 2,009 s in the container. All three profile hashes agree with the terminal inventory. The 240 profiled rank-steps matched the 18 expected activity groups, all 96 total/phase medians were reproduced, and Q6 reproduced all 30 off-mode cross-rank maxima. The TP original had already passed the same checks. Each rank-one replay profile also matched its 18 expected activity groups on all ten ordinals, without an unassigned activity or unclassified compute. This qualifies the comparison inputs; it does not confer formal accuracy.

The pre-run prediction concerned only the consecutive `cudaEventQuery` calls following CMD synchronization. Across all ten measured ordinals, each case had 28 commands per ordinal: **560/560** observed counts equalled their forecast (absolute and relative count error zero per step; every command had signed error zero). TP: prior 57,048, forecast and measured 3,848 per step. Expert: prior 8,344, forecast and measured 1,472. No wall-time or GPU speedup was forecast. The original forecast SHA-256 is `a6066e7e2135715ce8bb44e748317efb14c61388da20dc7c0f5ceeb31c2eefc8`.

Host wall medians in ms (same rank, repetition 0, all ten ordinals; separate runs per mode):

| Case | Mode | Previous capture | Current capture |
| --- | --- | ---: | ---: |
| tensor_parallel | on | 990.747 | 997.505 |
| tensor_parallel | off | 665.265 | 683.795 |
| tensor_parallel | nvtx | 1094.196 | 1123.332 |
| tensor_parallel | on_nvtx | 1411.756 | 1325.803 |
| expert_replicas | on | 755.317 | 749.642 |
| expert_replicas | off | 605.377 | 600.049 |
| expert_replicas | nvtx | 975.205 | 941.029 |
| expert_replicas | on_nvtx | 1096.837 | 1054.243 |

Paired wall differences below are the median of differences for the same ordinal, not the difference of two medians. “Outside runtime” is the measured main-thread step range less the recorded CUDA runtime calls on that thread; it includes unclassified time, not just capture code. It is available only for the two profiled modes. No time is imputed for `on` or `off`.

| Case | on − off wall, prior → current (ms) | on_nvtx − nvtx wall, prior → current (ms) | Current outside runtime, nvtx / on_nvtx (ms) | Paired outside-runtime difference, prior → current (ms) |
| --- | ---: | ---: | ---: | ---: |
| tensor_parallel | 323.590 → 314.490 | 315.687 → 202.016 | 1030.941 / 1217.246 | 224.366 → 185.674 |
| expert_replicas | 145.478 → 152.164 | 108.200 → 109.210 | 838.498 / 944.015 | 93.552 → 101.468 |

GPU compute: native and replay explicit-command active intervals, same case, rank 1, repetition 0, ordinals 5–14. Actual and replay are medians of their ten samples. Absolute error = |replay − native|; relative error divides by native (all denominators nonzero). The rule for each diagnostic median is ≤5%. These are comparisons with measured replay, not simulated full-step predictions.

| Case | Replay mode | Phase | Native (ms) | Replay (ms) | Abs. error (ms) | Rel. error | ≤5% |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| tensor_parallel | nvtx | total | 53.7679 | 54.3552 | 0.5874 | 1.092% | PASS |
| tensor_parallel | nvtx | forward | 24.4259 | 24.5693 | 0.1433 | 0.587% | PASS |
| tensor_parallel | nvtx | backward | 26.7598 | 27.2479 | 0.4881 | 1.824% | PASS |
| tensor_parallel | nvtx | optimizer | 2.5333 | 2.5369 | 0.0036 | 0.144% | PASS |
| tensor_parallel | on_nvtx | total | 53.7679 | 54.3570 | 0.5891 | 1.096% | PASS |
| tensor_parallel | on_nvtx | forward | 24.4259 | 24.5761 | 0.1502 | 0.615% | PASS |
| tensor_parallel | on_nvtx | backward | 26.7598 | 27.2524 | 0.4925 | 1.841% | PASS |
| tensor_parallel | on_nvtx | optimizer | 2.5333 | 2.5374 | 0.0041 | 0.160% | PASS |
| expert_replicas | nvtx | total | 58.9460 | 61.4265 | 2.4805 | 4.208% | PASS |
| expert_replicas | nvtx | forward | 23.6823 | 24.1716 | 0.4893 | 2.066% | PASS |
| expert_replicas | nvtx | backward | 30.5562 | 32.5611 | 2.0048 | 6.561% | FAIL |
| expert_replicas | nvtx | optimizer | 4.6836 | 4.6957 | 0.0121 | 0.259% | PASS |
| expert_replicas | on_nvtx | total | 58.9460 | 61.2063 | 2.2603 | 3.834% | PASS |
| expert_replicas | on_nvtx | forward | 23.6823 | 24.0602 | 0.3779 | 1.596% | PASS |
| expert_replicas | on_nvtx | backward | 30.5562 | 32.4457 | 1.8895 | 6.184% | FAIL |
| expert_replicas | on_nvtx | optimizer | 4.6836 | 4.6961 | 0.0125 | 0.266% | PASS |

Expert backward exceeded 5% on 6/10 ordinals in `nvtx` and 5/10 in `on_nvtx`; both full-ten medians failed. TP backward exceeded 5% on ordinals 5, 7 and 8 in both modes despite passing the median. With native total-compute sum minus union below 1 ms (TP 11, 13, 14; Expert 11), all four per-ordinal measures passed in both profiles. Those samples remain in the ten-step medians. They do not establish the absence of peer waiting.

For every out-of-tolerance Expert backward sample the replay's GPU activities summed to less time, yet overlapped less. On ordinal 6 in `nvtx` the summed time fell 5.215 ms while overlap fell 8.379 ms, increasing active time by roughly 3.16 ms. For the two profiles, every per-ordinal identity `change in active time = change in sum + loss of overlap` was checked in integer ns, against the existing published per-ordinal active times. This locates the measured discrepancy in the stream intervals; it does not identify why scheduling differed or establish a remote wait. The two full ten-row files are in the evidence archive.

**Decision:** close the two-round D1 repair investigation with the failure visible and escalate the evidence under requirements D1. No further production capture changes or replacement attempts. Formal compute ≤5% and simulated full step ≤10% remain unpassed; there is no simulated step in this measurement. Tickets 09/10, MG and Phase C remain open.

Original datasets and numerical publications:

- tensor_parallel: [terminal inventory](phase_m_qwen_tensor_parallel_20261209_d1prefix_native_originals.json), [native reference](phase_m_qwen_tensor_parallel_20261209_d1prefix_native_reference.json), [three profile checks](phase_m_qwen_tensor_parallel_20261209_d1prefix_native_compute_check.json), [Q6](phase_m_qwen_tensor_parallel_20261209_d1prefix_q6_off_reference.json), [all 280 commands and host times](phase_m_qwen_tensor_parallel_20261209_d1prefix_rank1_comparison.json.gz), [GPU samples](phase_m_qwen_tensor_parallel_20261209_d1prefix_rank1_command_compute.json.gz), [error and wall summary](phase_m_qwen_tensor_parallel_20261209_d1prefix_rank1_results.json).
- expert_replicas: [terminal inventory](phase_m_qwen_expert_replicas_20261209_d1prefix_native_originals.json), [native reference](phase_m_qwen_expert_replicas_20261209_d1prefix_native_reference.json), [three profile checks](phase_m_qwen_expert_replicas_20261209_d1prefix_native_compute_check.json), [Q6](phase_m_qwen_expert_replicas_20261209_d1prefix_q6_off_reference.json), [all 280 commands and host times](phase_m_qwen_expert_replicas_20261209_d1prefix_rank1_comparison.json.gz), [GPU samples](phase_m_qwen_expert_replicas_20261209_d1prefix_rank1_command_compute.json.gz), [error and wall summary](phase_m_qwen_expert_replicas_20261209_d1prefix_rank1_results.json).

CPU verification: original Python 3.10.6 coordinator exited 1 for both cases when it looked for the archived `cmd.py` path in an operand **report**, which records four reconstruction scripts. The source-bound qualification **owner** has the archived profiler path and hash. The independent consumer now checks the owner digest against the frozen plan, the qualification UID/report digest, the separate live `cmd.py` digest and the native capture pin. The old failures are retained; neither the frozen command forecast nor any hardware capture was edited. The integrated reader returned exactly the same two decoded JSON documents on a second independent read. `python3 -B "$F/archive-d1-rank1.py"` checked four original admissions and terminations, both rereads, six native profiles and 58 evidence-archive members. PASS for measurements and identity; FAIL for the two Expert backward diagnostic medians.

Executed CPU commands (original outputs were created exclusively; use a fresh destination to reproduce a reader). `C` and `U` are the `trace-fidelity-cp2-consolidation` and `phase-m-d1-native-consumer` worktrees under `/data/ycfeng/sc26-reproduce/.worktrees`. `$R` is this task directory in `C`. `PY` is the existing `megatron-core020-cu130` environment (Python 3.12.13). No CUDA device was requested.

```sh
Q=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-budget
F=$Q/tp-fake-rank2
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
D=tests/integration/megatron_fidelity
python3 -B "$F/consume-released-d1.py" tp tensor_parallel
python3 -B "$F/consume-released-d1.py" expert expert_replicas
# For (ab,case)=(tp,tensor_parallel),(expert,expert_replicas):
TMPDIR=/data/ycfeng/tmp CUDA_VISIBLE_DEVICES='' systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$C/$D/report_qwen_prefix_replay.py" "$Q/d1prefix-$ab-rank1-rep0" "$R/phase_m_qwen_20261209_d1prefix_rank1_predictions.json" "$R/phase_m_qwen_${case}_20261209_d1prefix_native_reference.json" > "$F/d1-reproduce-$ab.json"
# For mode=nvtx,on_nvtx:
PYTHONPATH="$U/$D" TMPDIR=/data/ycfeng/tmp SQLITE_TMPDIR=/data/ycfeng/tmp systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$F/d1-expert-backward.py" "$mode" > "$F/d1-expert-backward-$mode.json"
python3 -B "$F/archive-d1-rank1.py"
```

**Milestone review:** [AGY request and actual exit](phase_m_qwen_20261210_d1prefix_rank1_milestone_review.json). AGY was asked only to review the evidence and the two-round stop decision. The single 300-second call exited 124 without a report. No independent findings or approval are claimed; no resubmission.
