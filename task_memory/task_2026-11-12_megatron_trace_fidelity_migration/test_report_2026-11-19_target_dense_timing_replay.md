# Target Dense timing replay prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Submitted first one-H800 capture and zero-GPU canonical reader; prepared the unchanged repetition matrix. |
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

GPU protocol validation is in progress as `exp-1119-011808-363952`, launcher owner91199. The actual SDK dry run passed1 H800/8CPU/128000MiB, company image, local NFS and a single `NotIn0246` node-affinity value. The worker runs the existing entry with `--rank 0 --timing-mode on_nvtx --warmup-steps 5` under `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none`. It consumes the original `target_dense_operands_1115fk` and `target_dense_qualification_1115fo/qualification.json`, with exact publication hashes checked before model startup. All1,667 workload hashes were checked unchanged; worker isRunning on gpu-h800-0301/container restart0. A partial log shows4 completed training iterations, no skipped/NaN iterations and66,068.70MB allocated memory. This is partial runtime evidence, not a completed fit or accuracy pass.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-20261119i.py --dry-run
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-20261119i.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-canonical-20261119j.py
```

Independent CPU reader `exp-1119-012134-758560` / owner47874 uses0GPU/2CPU/16GB on cpu-0121. It reads the exact cloud log while the capture runs, then verifies cloud/local parent business, rank business hash,15 steps/60 receives/every strict collective,4F/4B/1optimizer per step,100 measured CMD records and a nonempty Nsight profile. It exports SQLite and reuses `analyze_nsys_launches.py` plus `summarize_steps`; unknown work prevents attribution acceptance even if the process exits0. Its five source files are frozen. The direct SSH cloud-log read failed DNS resolution in this tool namespace; the Python CPU reader is the working read path. No workload change was made for that read failure.

The [prepared timing matrix](target_dense_timing_plan_20261119k.json) contains48 unique repetition/rank/mode commands:3 repetitions x4 logical ranks x4 observation modes,720 total steps and2,880 expected CMD records. Each command retains15 native steps and5 warmup steps; on modes expect100 records on ranks0/1 and140 on ranks2/3. The matrix is not submitted. Its source hashes, exact native-publication references and explicit GPU fit/resource/provenance prerequisites are retained. JSON structure, unique command identities, output separation and arithmetic passed CPU checks. It grants no timing, simulator or overlap acceptance.
