# Target Dense timing replay prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Closed same-GPU off/on CPU canonical/release and linked port PP metadata commit. |
| 2026-11-19 | Verified complete first fit/canonical/release and diagnosed unknown activities/same-CMD gaps; launched no-Nsight same-GPU controls. |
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

GPU protocol validation completed as exp-1119-011808-363952 / owner91199, Succeeded/worker0/restart0/owner0 on gpu-h800-0301. SDK dry run verified1H800/8CPU/128000MiB, company image and local NFS. The existing entry ran --rank0 --timing-mode on_nvtx --warmup-steps5 under Nsight with original target_dense_operands_1115fk and target_dense_qualification_1115fo. Exact publication hashes were checked before startup. Actual environment: Python3.12.13, Torch2.11.0+cu130, TE2.20.2, CUDA13.0, NCCL2.28.9; local launcher Python3.10.6/brainpp2.8.6. Image: hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4; local NFS100.96.128.195:/data/ycfeng:/data/ycfeng. Worker allocation66,068.70MB; no skipped/NaN iterations.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-20261119i.py --dry-run
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-20261119i.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-canonical-20261119j.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-cmd-20261119m.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-release-dense-timing-20261119n.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-timing-unknown-20261119o.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-release-dense-timing-unknown-20261119q.py
```

Independent CPU canonical exp-1119-012134-758560 / owner47874 and same-CMD reader exp-1119-013637-686888 / owner12344 both exited0. Canonical verifies cloud/local parent hash, rank business hash, all15 steps/60 receives/106 exact collectives,4F/4B/1optimizer per step,100 measured CMD records and19,003,872 profile bytes. Same-CMD reader checks all15 optimizer decisions/grad_norm/num_zeros exactly against original native audit. These conditions PASS; all1,667 GPU,5 canonical and9 same-CMD source hashes are unchanged and independently released. [Canonical](target_dense_timing_verified_20261119j.json), [same-CMD diagnostics](target_dense_timing_cmd_20261119m.json), [release](target_dense_timing_reader_release_20261119n.json).

Full attribution FAIL: complete_steps=True, qualified_compute=False, zero orphan correlations,370 unknown activities over10 measured steps (5 kernels and32 memcpy per step),530 activities correctly retained as replay I/O. Known partial active median151.8163225ms (F15.822323/B53.5339035/optimizer82.474182); this excludes unknown work and cannot establish total compute error. Fake wall time near60 seconds/step includes full original replay loads/hashes and is neither compute nor simulator time.

| Same-CMD operation | Measured calls | Event median ms | Active median ms | Median of event minus active ms |
| --- | ---: | ---: | ---: | ---: |
| forward_step | 40 | 34.645 | 3.9564745 | 30.7042395 |
| backward_step | 40 | 45.320 | 12.2537545 | 33.0572095 |
| dp_allreduce | 10 | 6.760 | 4.5276485 | 2.2307360 |
| optimizer_step | 10 | 85.395 | 80.3912200 | 5.0124165 |

All100 CMD records contain zero recorded suboperations. Thus GPU protocol PASS does not establish simulator admission. The event/activity gap is observed under Nsight plus engine NVTX; it does not yet prove a timer defect, native/fake bias, or a specific profiler cause.

Read-only unknown diagnosis exp-1119-013858-168986 / owner18830 exited0. Exact sample5 actual enclosing ranges show one aten::zeros/zero_/fill_ and four aten::add_ outside phase ranges; target schedules.py:2357 initializes total_num_tokens,2397/2444 accumulate num_tokens. This supports missing token bookkeeping scopes, pending explicit caller coverage.32 memcpy remain unknown; first three examples are aten::to/_to_copy/copy_. No kernel-name classification was introduced. [Selected diagnosis](target_dense_timing_unknown_20261119o.json) and [independent3-source release](target_dense_timing_unknown_release_20261119q.json) retain evidence. CPU jobs use0GPU/2CPU/16GB. Historical direct SSH log read failed DNS; exact Python RJob CPU reads work.

Same-GPU off then on controls completed as exp-1119-014032-143980 / owner19810 exit0, Succeeded/container0/restart0 on node0240. Exact GPU `GPU-8db1f922-e759-103b-ce15-62c62104a2a3`, driver570.124.06. Each mode has15 steps/10 measured,60 PP receives,106 exact collectives and15 native-exact optimizer scalar decisions; off has0 CMD and on100. [Canonical](target_dense_controls_verified_20261119zq.json) passes; [GPU/original CPU release](target_dense_controls_reader_release_20261119zp.json) checks1669+3 sources and [corrected CPU release](target_dense_controls_canonical_release_20261119zr.json) checks3 sources. Both controls use no Nsight. Replay-inclusive wall medians off60295.742516406ms/on57737.778589129ms are not compute or simulated step durations.

| Operation | Earlier profiled event median ms | Unprofiled on event median ms |
| --- | ---: | ---: |
| forward_step | 34.645 | 26.735 |
| backward_step | 45.320 | 19.815 |
| dp_allreduce | 6.760 | 6.640 |
| optimizer_step | 85.395 | 84.125 |

The earlier profiled capture used a different physical GPU. These observations do not isolate profiler causality or establish native/fake accuracy. Complete native compute attribution remains unqualified.

Original CPU canonical exp-1119-014604-982729 / owner80055 failed container1 at trace line counting. Exact entry target_dense_fake_work.py:246 always appends a newline; off-mode raw text is exactly one newline, representing zero records. Before rerun, the recorded hypothesis required that exact off text and unchanged100 on records. Successor exp-1119-021742-943287 / owner97355 exits0 and passes every other unchanged assertion. Only CPU analysis was repeated; no GPU workload was repeated. Original failure pod log: `/data/ycfeng/tmp/sc26-dense-controls-canonical-failure-20261119zo.txt`; source release19zp preserves the exact failed job identity.

```bash
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-controls-20261119p.py --dry-run
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-controls-20261119p.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-controls-canonical-20261119s.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-release-dense-controls-20261119zp.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-dense-controls-canonical-20261119zq.py
"$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-release-dense-controls-20261119zr.py
```

Cloud evidence is confined to /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_fit_20261119i_rank0 (business.json,rank0/business.json,rank0/rank0.txt,rank0.nsys-rep,rank0.sqlite,rank0_launches.json) and target_dense_timing_controls_20261119p_rank0 (off.log,on.log,off/business.json,on/business.json,business.json). Selected results are retained locally; raw profiles and launches remain in cloud storage.

The [prepared timing matrix](target_dense_timing_plan_20261119k.json) contains48 unique repetition/rank/mode commands:3 repetitions x4 logical ranks x4 observation modes,720 total steps and2,880 expected CMD records. Each command retains15 native steps and5 warmup steps; on modes expect100 records on ranks0/1 and140 on ranks2/3. The matrix is not submitted. Its source hashes, exact native-publication references and explicit GPU fit/resource/provenance prerequisites are retained. JSON structure, unique command identities, output separation and arithmetic passed CPU checks. It grants no timing, simulator or overlap acceptance.

Source inspection identifies a further P5b prerequisite before the prepared formal matrix. `CoarseCapture.command()` supplies coarse names/states without `group_kind`, `input__shape` or `input__dtype`; `observed()` emits only an NVTX phase range. It does not append PP send/receive commands or actual collective tensor/group metadata. `simu_engine.py::_get_comm_data_size()` consumes tensor shape/dtype, and the existing full-model functional contract explicitly includes capture -> communication metadata -> simulator -> overlap. Thus this first timing fit verifies the strict-input timing path and its GPU/Nsight protocol, while full simulator trace admission remains unverified. Complete that integration with the existing CMD schema and actual native groups before the expensive formal repetitions. This is a source finding, not a measured simulator failure. The active native and off/on control sources remain frozen.


Port PP integration commit `7d52b78` now adds actual native PP metadata using the existing CMD schema, validates PP2/PP8 schedules (256 PP messages) and admits them through the actual simulator parser. Its full report is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-19_target_pipeline_metadata.md`. This closes only the PP metadata slice. DP/MP metadata and complete simulator admission remain required. Do not merge that capture source into the active frozen worktree while exp-1119-010223-262756 is queued/reading it. Last fresh personal API19zo: Starting, assigned0,4H800 requested; direct launcher90802 remains alive. Current aggregate reservation4/8, assigned0. The prepared48-command matrix retains its old source/count binding; refresh after final integration and reader release, before any formal submission.
