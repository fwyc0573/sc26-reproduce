# Active Compute Trace Conversion

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Verified all four saved Dense captures through the existing profile parser, rank initialization and simulator timeline. |

## Change and acceptance

Qualified launch-correlated activity records now retain their actual `cmd_uid`. The analyzer also retains actual compute/communication NVTX ranges, including communication calls with no physical GPU activity. `tests/integration/megatron_fidelity/build_active_compute_trace.py` reads the complete profiler trace and writes the existing trace format. It replaces compute durations with GPU active unions and projects each communication sub-operation timestamp onto cumulative compute launched before the observed communication scope. It retains communication participants, shapes, dtypes, operation order and metadata-only records. Normal finalization uses the same active duration in the existing `finalize_base_duration_ms`.

Optimizer compute includes post-CMD zeroing through the original optimizer command identity. Replay IO stays separate. Raw event durations and original profiler files remain evidence; they are not rewritten. Unknown activities, missing command identities, mismatched communication scopes, concurrent compute commands, mixed steps and DDP overlap offsets are rejected rather than filled by guesses.

The existing simulator rounded generated compute sub-operations to 0.01 ms and also charged an expanded parent an additional 0.01 ms. The first actual timeline run showed the loss total 0.066113/0.066146 ms becoming 0.080 ms. After retaining sub-operation precision, the duplicate parent became visible: 0.106113/0.106143 ms. The parent now keeps its identity and hidden duration with zero additional compute; children carry the compute duration. These are existing fields and operation kinds, not a new simulator interface or format.

Expected: the actual simulator input/timeline retains the captured active compute and complete communication metadata. This is a same-capture conversion check, not independent native timing acceptance.

## Commands and environment

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_active_compute_trace.py tests/unit_tests/performance/test_nsys_launch_oracle.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_profile_parser_legacy_free.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-active-compute-validate.py
```

CPU Python 3.12.13 / Torch 2.11.0+cu130 / pytest 9.1.1. Final affected suite: **86/86 PASS, 2.54 s**. Red-capable regressions recorded missing UID/scope fields (2 FAIL/8 PASS), an uncovered timed step (1 FAIL/5 PASS), sub-millisecond loss rounding (1 FAIL/6 PASS) and duplicate parent compute (1 FAIL/7 PASS). Logs: `/data/ycfeng/tmp/megatron-active-uid-red.log`, `megatron-active-step-red.log`, `megatron-active-loss-red.log`, `megatron-active-parent-red.log`, and `megatron-active-compute-green.log`. The first tiny parser test unpacked the three-field parser result into two variables; that fixture error was corrected. The first whole-timeline experiment omitted the PP stage-kind dependency dictionaries; it was corrected without changing production behavior.

No new GPU job was submitted. All evidence reuses the completed `exp-1112-222228-752127` (1 H800/codesign, company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, Python 3.9.18/Torch 2.1.2+cu121). Exact original commands, creator, NFS source and terminal status are already retained in `old_dense_timer_nvtx_1112d.json`, `old_dense_timer_nvtx_1112d_submission.json` and `old_dense_timer_nvtx_1112d_status.json`.

Read-only retrieval used `/data/ycfeng/tmp/megatron-active-compute-fetch-with-uids.py`, containing the current analyzer functions and the actual existing breakdown implementation, under remote `systemd-run --user --scope -p MemoryMax=30G timeout 55s` through `timeout 60s ssh shai-ycfeng`. No function behavior was patched for analysis. The earlier transport update accidentally replaced text inside the embedded source string and raised SyntaxError; the script was regenerated from the exact source, with no remote writes. Raw transient JSON is `/data/ycfeng/tmp/megatron-active-compute-raw-with-uids.json`; retained complete Nsight/profiler traces remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_timer_nvtx_1112d/`.

## Observations

| Rank | Captured compute active ms | Simulator compute total ms | Absolute error ms | Relative error |
| --- | ---: | ---: | ---: | ---: |
| 0 | 167.660090000 | 167.660090000 | 0.000000000 | 0.000000000% |
| 1 | 167.576802000 | 167.576802000 | 0.000000000 | 0.000000000% |
| 2 | 168.090485000 | 168.090484518 | 0.000000482 | 0.000000287% |
| 3 | 168.157808000 | 168.157805036 | 0.000002964 | 0.000001763% |

All four measured steps are qualified: unknown=0, orphan=0. Each complete trace retains all 15/15/19/19 records. The one `ep_allreduce` per rank comes from `CMD.no_trace_update` and is absent from the older `samples[].commands` exit-hook list; it is preserved exactly. All four DP-finalization and shared-gradient communications appear in the actual timeline; ranks 2/3 additionally retain four loss all-reduces each. The deterministic backend receives eight requests and supplies 3.25 ms per request. This backend input tests metadata plumbing, not actual H800 communication latency.

Forward/backward/optimizer active durations are preserved on every rank. Loss's remaining absolute conversion errors are 0.000000482/0.000002964 ms (0.000729%/0.004481%) on ranks 2/3, caused by subtracting small offsets from the existing large host timestamp. No arbitrary coefficient or tolerance change is used. Per-command original event/active values, corrected full trace lines and per-phase errors are retained in `old_dense_active_compute_trace_result.json`.

## Limits and next work

This verifies the saved one-warmup/one-measured fake captures, not the formal 5/10/3 protocol. The validation schedule uses the captured compute/collective order and does not establish pipeline schedule or whole-step accuracy. The active compute came from the same capture used to construct the input; a zero conversion error is not evidence that fake compute matches native distributed compute. Complete native/fake optimizer state and remote DP/shared reductions still need qualification. Qwen sub-operations, DDP overlap offsets, slowdown, pinned-target model migration, full fake functionality and A-stage accuracy remain unfinished.
