# Dense Native Communication Inspection

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded complete three-repetition native NCCL coverage and the existing backend latency mismatch. |

The retained native profiles contain120measured rank-steps,40per repetition, and440NCCL kernels per repetition. All1320kernels are attributed to existing communication phases; none is classified as coarse compute. Per repetition:40DP reductions,40tied-embedding reductions,80optimizer scalar kernels,80loss_func kernels,200SendRecv kernels. SendRecv kernels can batch logical operations; kernel count does not establish logical send/receive coverage. Native optimizer executes2scalar collectives per rank-step, which currently have no explicit simulator communication operation. This gap is distinct from overlap slowdown.

Inspection used the existing exported SQLite and launch-attribution JSON; no capture or export was repeated. Exact input paths and all samples are in `dense_native_communication_1114y.json`.

| Observed communication | Native kernel duration median by rank/repetition (ms) | Existing backend (ms) |
| --- | --- | --- |
| DP rank0 | 50.627183 /45.037034 /43.384685 | 65.47 |
| DP rank1 | 42.233480 /42.683519 /42.221579 | 65.47 |
| DP rank2 | 50.609264 /46.552172 /44.247555 | 65.31 |
| DP rank3 | 42.001016 /43.237972 /43.213762 | 65.31 |
| embedding rank0/1 | about2.64 | 3.78 |
| embedding rank2/3 | about42 | 3.78 |
| optimizer scalar | individual kernels0.006144–0.967416 | no explicit op |

Kernel durations contain arrival waits. Embedding asymmetry on the same paired ranks proves a global median is not pure collective latency. DP values likewise cannot be substituted directly as calibrated backend costs.

The analytical backend passes the correctly computed FP16 byte size to `comm_sim/nccl_comm.py`. Its two-rank intra-node large all-reduce prediction extrapolates the existing table points268435456bytes→2390.6us and6509404160bytes→61920.5us. This explains the source of approximately65ms; the FP32/doubled-dtype hypothesis is rejected. It does not yet isolate hardware/runtime cost from arrival waits. The existing profiling backend supports exact `<collective_kind>|<domain_dim>|<group_size>|<data_size_bytes>` keys and can consume independent matched H800 measurements without changing its interface.

## Verification

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-comm-launch-1114y.py
```

Business command: `/opt/conda/envs/megatron_env/bin/python -u tests/integration/megatron_fidelity/inspect_dense_native_communication.py --native-compute task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_compute_1113b.json --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_native_communication_1114y.json`, with absolute paths in the submission receipt. Runtime Python3.9.18 in the pinned company image. Personal local Python backend, codesign,0GPU/8CPU/30GB, local NFS and personal cloud volume. Job `exp-1114-160309-622034` Succeeded, container exit0/restart0, owner62949exit0. Independent inspection checked3source hashes and released the freeze in `ended_owner_verification_1114z.json`.

Expected: exactly every measured native rank-step, all NCCL kernels independently named from CUPTI, communication attribution inspected. Actual:120rank-steps/1320NCCL kernels,0outside communication phases; PASS for inspection completeness. Python3.9 grammar PASS.

| CMD-only repetition | Predicted ms | Actual ms | Absolute error ms | Relative error | Timing result |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 347.655 | 302.472950891 | 45.182049109 | 14.937550% | FAIL |
| 1 | 327.230 | 304.567497224 | 22.662502776 | 7.440880% | PASS for median only |
| 2 | 325.780 | 297.405431047 | 28.374568953 | 9.540703% | PASS for median only |

Formal acceptance remains false and predictions are unchanged. Next isolate matched communication cost using an independent benchmark, verify logical collective dependencies, then rerun affected simulations. No coefficients, timer scaling or ordinary launch-gap subtraction were applied.
