# Complete-step simulator execution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified the all-rank scheduler and analytical communication backend using the previously qualified saved trace conversion. |

## Purpose and change

`tests/integration/megatron_fidelity/simulate_trace_step.py` executes one complete step through the existing `SimulatorEngine`, generated 1F1B schedule, and analytical communication backend. It disables representative-rank reduction through the existing engine attribute so every requested rank is simulated. It checks complete F/B/optimizer occurrence counts and drained queues, validates actual timeline timestamps, and retains computation and communication records with their shapes and groups. It uses `nccl_comm.set_gpus_per_machine` to match the supplied local topology. No core simulator interface or prediction formula changes.

This prepares the step comparison required after the pending formal capture. The input here is the previously saved one-warmup/one-measured trace conversion, not the new strict formal capture. Its source and conversion provenance are in `test_report_2026-11-12_active_compute_trace.md` and `old_dense_active_compute_trace_result.json`. No timing acceptance against native training is claimed.

## Exact execution

Python 3.12.13: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`. Source root is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`. Temporary logs and outputs use `/data/ycfeng/tmp`; the simulator run working directory was that temporary directory.

```bash
TMPDIR=/data/ycfeng/tmp SIMULATOR_HARDWARE_TYPE=H800 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python megatron-sim-engine/src/scheduler/mg_scheduling/mg_test.py --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 --expert-model-parallel-size 1 --num-experts 1 --world-size 4 --local-size 4 --micro-batch-size 1 --global-batch-size 8 --seq-length 256 --hidden-size 4096 --model-size 6.7 --fp16 --train-iters 1 --trace-start 0 --output-dir /data/ycfeng/tmp/megatron-dense-native-schedule-1113
TMPDIR=/data/ycfeng/tmp SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/tests/integration/megatron_fidelity/simulate_trace_step.py --trace-directory /data/ycfeng/tmp/megatron-active-compute-validation --schedule-directory /data/ycfeng/tmp/megatron-dense-native-schedule-1113 --world-size 4 --local-size 4 --pp-size 2 --tp-size 1 --exp-size 1 --microbatches 4 --report /data/ycfeng/tmp/megatron-dense-simulator-entry-1113.json
```

The initial simulator CLI probe rejected local_size4 against the backend's default8. The existing setter resolves that configuration mismatch. A second probe rejected the unsupported hardware token `H800`; the documented code identifier is `H800_SXM`. The scheduler itself does not consume that environment value. A subsequent actual CLI run succeeded but selected only dense representative ranks0/2 by default. The final integration entry uses the existing all-rank mode and verifies all four ranks. No error-suppressing fallback was added.

## Results

Expected: all four timelines contain 4F/4B/1optimizer, their waiting queues are empty, and compute durations retain the input trace values while communication is predicted by the actual analytical backend.

| Rank | Input active compute ms | Simulator compute ms | Absolute error ms | Relative error | Finish ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 167.660090000 | 167.660090000 | 0 | 0% | 257.52 |
| 1 | 167.576802000 | 167.576802000 | <0.000000001 | <0.000000001% | 257.41 |
| 2 | 168.090485000 | 168.090484518 | 0.000000482 | 0.000000287% | 256.81 |
| 3 | 168.157808000 | 168.157805036 | 0.000002964 | 0.000001763% | 256.86 |

**PASS:** expected counts, empty queues and finite chronology on every rank. Distributed simulated step: **257.52 ms**. Existing parent/sub-operation conversion precision is retained. Python3.9 AST parsing passes. Exact timeline evidence is retained in `dense_simulator_step_entry_1113.json`; logs are `/data/ycfeng/tmp/megatron-dense-simulator-entry-1113.log` and `/data/ycfeng/tmp/megatron-dense-native-schedule-1113.log`.

This verifies integration, not communication latency accuracy or the 10% matched step criterion. The source capture precedes strict formal replay. Formal CMD and active-duration inputs must be compared independently against the matched unperturbed native reference. The native profile currently has substantial observer wall-time perturbation, which also remains an explicit verification limit.
