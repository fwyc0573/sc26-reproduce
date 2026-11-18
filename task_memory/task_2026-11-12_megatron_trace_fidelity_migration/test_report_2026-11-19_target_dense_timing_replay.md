# Target Dense timing replay prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified native initialization, exact reduction replay, receive preservation and replay ranges without the full work audit. |

The existing target Dense entry now accepts `--timing-mode off|on|nvtx|on_nvtx` and `--warmup-steps`. Without a timing mode it executes the existing full state audit. Timing mode uses the same pinned target, native checkpoint and qualified pipeline/reduction operands, with the existing `CoarseCapture` and CMD trace format. It restores initialization before the first observed step and keeps replay transfers/arithmetic inside `CMD.replay_io_range`. Full per-parameter state hashing is performed by the separate accepted state audit, rather than inside the timing controls.

The new `replay_dense_steps` context reuses `restore_initial_state`, `restore_rng_state` and `DenseReductionReplay`. Every collective still checks the actual local input and reconstructed output against the original native operands. The fake transport retains its native return/work handle. Each step must consume its complete native reduction sequence, and the run must consume every recorded step. Pipeline receive copies reuse the existing in-place replay with an optional range supplied by the timing caller. No native output replaces a model result.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -u \
  tests/integration/megatron_fidelity/probe_target_dense_replay.py \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --directory /data/ycfeng/tmp/sc26-target-dense-timing-replay-20261119h \
  --output /data/ycfeng/tmp/sc26-target-dense-timing-replay-20261119h.json \
  > /data/ycfeng/tmp/sc26-target-dense-timing-replay-20261119h.log 2>&1
```

Observed exit0 and `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2`, under Python3.12.13 and Torch2.11.0+cu130. Both pipeline stages pass the existing two-step initialization/optimizer/scheduler/RNG and in-place receive checks, followed by two timing-replay steps each. The timing path restores the exact original weights, optimizer, scheduler and Torch RNG before its first native step. Across both stages it executes16 timing forward/backward pairs, preserves16 received tensors, verifies four exact collective results, preserves the fake handle and balances36 replay intervals. Native functions are restored afterward. Existing invalid receive/checkpoint refusals still pass. AST parsing and the real entry's `--help` also accept all four timing modes.

[Selected CPU result](target_dense_timing_replay_cpu_20261119h.json) retains per-stage counts, refusals, runtime versions and source hashes. CUDA RNG and collective transport use CPU fixtures; this test does not verify H800 FusedAdam, real asynchronous/coalesced handles, Nsight output, coarse timing accuracy or simulator accuracy. The first one-H800 timing capture must exercise the exact prepared Dense workload before scheduling the repeated timing matrix. Previously accepted Dense4 state evidence remains retained.
