# D1 native measurements: Expert wall times and TP communication timing

## Modification History

| Date | Change |
| --- | --- |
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
