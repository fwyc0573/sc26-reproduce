# Formal Dense capture progress

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Qualified the first trace-on capture and located experimental replay inside the raw finalization event window; retained partial per-phase diagnostics. |
| 2026-11-13 | Qualified the first complete 5-warmup/10-measured trace-off capture and preserved all 15 strict replay checks. |

## Run and inputs

Job `exp-1113-093713-924416`, creator i-fengyicheng, one H800/codesign, source mounted from the current local worktree. The approved company image and Python3.9.18/Torch2.1.2+cu121 runtime are unchanged. The local launcher63909 remains alive. Its complete command is recorded under `repetition0_rank0_off` in `old_dense_formal_fake_1113a.json` and in the submission receipt `old_dense_fidelity_continuation_1113c.json`.

At10:14HKT that subprocess completed with exit0. The parent job remains Running and has proceeded to the next capture. One of48captures is complete; zero of24Nsight exports are complete. This is not the full experiment's terminal result.

Exact raw evidence reads:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_off/samples.json' > /data/ycfeng/tmp/megatron-formal-rank0-off-samples-1113.json
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_off/reduction_replay.json' > /data/ycfeng/tmp/megatron-formal-rank0-off-reductions-1113.json
```

The local check used `/usr/bin/python3`3.10.6 to compare every sample with rank0 in the already qualified `old_dense_matched_inputs_1113a.json`. Selected per-step results, source hashes and exact cloud paths are retained in `old_dense_formal_rank0_off_1113a.json`.

## Results

| Check | Required | Actual | Result |
| --- | --- | --- | --- |
| Complete window | 5warmup +10measured | 15samples with exact ordinal and measurement flags | PASS |
| Schedule work | 4F/4B/1finalization/1optimizer per step | All15steps match | PASS |
| Optimizer outcome | Every update successful and finite | All15updates match | PASS |
| Native operand replay | 4collectives/step, exact local inputs and reduced outputs | All60collectives exact | PASS |
| Native optimizer norm | Exact corresponding step | All15equal; maximum absolute and relative differences0 | PASS |
| Instrumentation off | No recorded CMDs or trace lines | Both empty in all15samples | PASS |

Measured fake wall time including replay: median121172.958780ms, minimum106283.590443ms, maximum258764.171715ms. The sample wrapper encloses native replay file reads, transfers and equality/hash checks as well as model execution. These wall times cannot serve as compute measurements, and their difference from native step time cannot be attributed to the original timer. No breakdown of these long wall intervals has yet been measured.

## First trace-on capture

The next subprocess, `repetition0_rank0_on`, also completed with exit0. Personal Python inspection at approximately10:41HKT confirmed the original job Running, creator `i-fengyicheng`, the same local worktree NFS source, node `gpu-h800-0301.host.platform.shaipower.com`, and restart count0. The next NVTX-only capture was still running: at least five warmup and two measured steps were visible in its buffered log. Two of48captures and zero of24exports were complete. Both original launchers remained alive; no duplicate capture was submitted.

Exact raw evidence reads:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_on/samples.json' > /data/ycfeng/tmp/megatron-formal-rank0-on-samples-1113.json
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_on/reduction_replay.json' > /data/ycfeng/tmp/megatron-formal-rank0-on-reductions-1113.json
```

Analysis used `/usr/bin/python3`3.10.6, the existing `run_old_dense_controls.summarize_strict_samples` and `analyze_old_dense_controls.trace_totals` functions, and the corresponding native repetition0/rank0 samples. Selected evidence is `old_dense_formal_rank0_on_1113a.json`; it retains every sample, operation total, norm and collective result. All15steps again passed 4F/4B/1finalization/1optimizer, finite successful updates, exact native norms and all60local/reduced collective equalities. The four recorded capture-source hashes match the trace-off capture.

The following numbers are **raw event-versus-active diagnostics for one rank and repetition**, not matched measurement quantities or acceptance verdicts. Each median is formed independently from ten complete measured steps.

| Quantity | Fake raw event median, ms | Native GPU active median, ms | Absolute difference, ms | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Total | 59235.250000 | 167.523414 | 59067.726587 | 35259.39% |
| Forward | 65.715000 | 20.643999 | 45.071001 | 218.32% |
| Backward, including finalization | 59080.860000 | 58.245410 | 59022.614591 | 101334.36% |
| Optimizer | 89.495000 | 88.624104 | 0.870896 | 0.98% |

The dominant recorded operation is `dp_allreduce`: median59012.22ms, range57958.46–60182.45ms. Its fraction of each sample's raw compute total has median99.6234%. `forward_step` alone has median64.20ms; `backward_step` alone68.98ms. These operation medians do not replace phase or total medians.

### Causal evidence and remaining tests

- **Observed:** `megatron/training/training.py:698-701` encloses `finish_grad_sync()` inside the existing `dp_allreduce` CMD. The experiment's `replay_old_dense_reductions.py:63` then invokes strict reduction replay inside that call. `dense_reduction_replay.py::DenseReductionReplay.all_reduce` onward loads both native operands, copies the local gradient to CPU for exact comparison, transfers/adds the remote operand and hashes the output. `CMD.replay_io_range` labels this work for independent analysis but does not suspend the event timer.
- **Conclusion supported by this call path and the recorded duration:** the raw finalization event contains experimental replay. Its approximately59-second duration cannot establish an error in the original hijack timer. It is also unsuitable as a compute input for an accuracy claim.
- **Unresolved:** the share of that interval spent in cloud reads, CPU checks, transfers, reduction and other waits. The matching Nsight export is not yet complete. Forward's event/active difference also remains unexplained; GPU work, launch gaps and observation effects must be separated before changing production capture behavior.
- **Observed wall comparison:** on median63239.309369ms versus off121172.958780ms, signed difference−57933.649411ms (absolute relative difference47.8107%). Both include large replay costs with different observed spread. This does not demonstrate that enabling instrumentation makes computation faster.

**Still pending:** remaining46captures/24exports, qualified independent fake GPU activity, observer/replay RCA, per-rank total/F/B/optimizer5%comparison, simulator10%comparison and causal optimization. The optimizer's small partial numerical difference is not a full-matrix pass.
