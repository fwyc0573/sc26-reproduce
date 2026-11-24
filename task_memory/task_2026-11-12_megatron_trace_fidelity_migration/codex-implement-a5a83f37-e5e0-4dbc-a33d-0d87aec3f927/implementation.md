# Assignment and Outcome

**Outcome: implemented; final review and acceptance remain with Claude.**

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.

The assignment was to price captured TP2 `get_batch` broadcasts through the existing analytical NCCL table and simulator routing, using the supplied H800 measurement. Broadcast configurations without an exact measured row must fail rather than adapt another group size or collective. Existing interpolation and millisecond rounding remain unchanged.

Project edits are confined to the permitted communication implementation and new simulator unit tests. Scratch outputs are under `/data/ycfeng/tmp/codex-implement/a5a83f37-e5e0-4dbc-a33d-0d87aec3f927/verification`. Requirements, plan, relevant progress, measurement business result, submission receipt, capture serialization, analytical backend, and related simulator code were inspected. No applicable `AGENTS.md` or `CLAUDE.md` was found in the checked parent/scoped directories.

No GPU/platform operations, dependency installation, delegation, Git operations, commits, or task-record updates were performed.

# Changes

## Modified implementation

`megatron-sim-engine/src/core/comm_sim/nccl_comm.py:242`

Added `NCCL_COMM_DB[INTRA_COMM]['broadcast'][2]` with these exact microsecond values, computed by multiplying the business file's milliseconds by 1000 without additional rounding:

| Bytes | Business measurement, ms | Inserted table value, µs | Public lookup, ms |
| --- | --- | --- | --- |
| 1024 | 0.0390079990029335 | 39.0079990029335 | 0.04 |
| 2048 | 0.041152000427246094 | 41.152000427246094 | 0.04 |
| 65536 | 0.03956799954175949 | 39.56799954175949 | 0.04 |

Source: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tp_broadcast_business_20261119ds.json:45`, from job `exp-1119-183117-874688`. The evidence comment identifies H800, Torch 2.11, NCCL 2.28.9, one node, source rank 0, synchronized slower-rank medians, and 3 × (5 warmup + 10 measured).

The business artifact records raw measurements at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_broadcast_20261119ds/measurements.json`, SHA-256 `dd04a1743dc95c4417adc16b98a1e8b2abe4f7a4992b2bf07f8a47e2931fe86e`. The assigned business aggregation was used; the cloud measurements file was not reopened.

Additional changes in that file:

- `_find_best_matching_config`, at `megatron-sim-engine/src/core/comm_sim/nccl_comm.py:531`, rejects broadcasts lacking a nonempty exact group-size row, including missing communication-type tables. Example: `No measured broadcast profile for mixed_comm, group size 2; broadcast requires an exact measured configuration`.
- `get_across_comm_type_and_comm_func`, at `megatron-sim-engine/src/core/comm_sim/nccl_comm.py:676`, admits the canonical `broadcast` name without mapping it to another collective.
- `get_comm_op_exc_time`, at `megatron-sim-engine/src/core/comm_sim/nccl_comm.py::get_comm_op_exc_time`, excludes broadcast from the existing singleton shortcut. Missing broadcast tables reach the measured-configuration validation at `megatron-sim-engine/src/core/comm_sim/nccl_comm.py:735`.

No second pricing path was added. Existing all-reduce, send/recv, reduce-scatter, interpolation, and cache behavior remain intact. A executed comparison against the saved pre-edit module confirmed that every pre-existing table is identical; only the intra-node broadcast entry was added.

## New regression files

- `megatron-sim-engine/tests/unit/test_nccl_comm_broadcast.py:32`: verifies exact table values against the business artifact, rounded public lookups, reversed-member cache lookup, interpolation, refusal of unmeasured group sizes and cross-node broadcasts, direct configuration-adaptation refusal, and seven unchanged all-reduce/send-recv/reduce-scatter predictions.
- `megatron-sim-engine/tests/unit/test_simu_engine_batch_broadcast_profile.py:23`: builds a two-rank, two-microbatch trace using the actual `CMD.add_sub_operation` and `CMD.__str__` serialization used by `CoarseCapture`. Payload shapes, dtypes, byte counts, and source rank come from the frozen broadcast case file. At `megatron-sim-engine/tests/unit/test_simu_engine_batch_broadcast_profile.py:68`, it runs the real analytical backend through `SimulatorEngine` dataset initialization and `start_running`, observing requests without substituting pricing.

The CPU fixture uses synthetic parent compute durations and metadata-only sub-operation durations, not new timing measurements. It explicitly supplies a `SingleStage` dependency fixture while using the same `1F1B-none_interleaved` scheduler entry as `simulate_trace_step.py`. This avoids broadening production scope to fix existing PP1 entry behavior: the script's dependency builder does not admit PP1 with its fixed strategy, while the separate `no-pipelining` scheduler branch is a no-op for this fixture. Neither production behavior was changed.

Pre-existing measured Dense all-reduce rows, reduce-scatter handling, and `get_batch` splitting/source-rank propagation were retained. Git was deliberately not inspected, so pre-existing tracked/untracked status was not characterized.

# Verification

All pytest runs used `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, Torch 2.11.0+cu130, pytest 8.4.1), `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and `PYTHONPATH=$PWD/megatron-sim-engine`. Post-edit CPU runs also set `CUDA_VISIBLE_DEVICES=''`. Caching was disabled and test outputs were directed to unique scratch directories.

In the commands below, `PYTHON=/data/ycfeng/envs/megatron-core020-cu130/bin/python` and `VERIFY=/data/ycfeng/tmp/codex-implement/a5a83f37-e5e0-4dbc-a33d-0d87aec3f927/verification`; commands ran from the working root with the environment described above.

## PASS — Pre-edit baseline

```sh
$PYTHON -B -m pytest -q -p no:cacheprovider --basetemp=$VERIFY/baseline-pytest megatron-sim-engine/tests/unit/test_nccl_comm_placement.py megatron-sim-engine/tests/unit/test_nccl_comm_reduce_scatter.py megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py
```

Observed: **6 passed**. Log: `$VERIFY/baseline.log`. Seven baseline numerical predictions were also recorded before modification and are asserted by the new regression.

## PASS — Broadcast lookup and CPU replay

```sh
$PYTHON -B -m pytest -q -p no:cacheprovider --basetemp=$VERIFY/cpu-replay3-pytest megatron-sim-engine/tests/unit/test_nccl_comm_broadcast.py megatron-sim-engine/tests/unit/test_simu_engine_batch_broadcast_profile.py
```

Observed: **23 passed**, one pre-existing syntax warning. Log: `$VERIFY/cpu-replay3.log`.

Both ranks retain two `get_batch`, two forward, two backward, and one optimizer operation, plus eight generated compute fragments. Each rank has six `tp_broadcast` timeline entries, all **0.04 ms**. Analytical requests carry group `(0, 1)`, source rank 0, and byte sequence `[2048, 65536, 1024]` twice. Each rank has **26.0 ms compute + 0.24 ms get_batch communication = 26.24 ms finish**, with no pending queue or communication block.

Initial development checks caught and corrected test-only assumptions: uppercase constant names versus lowercase constant values in error matching, the existing no-op non-overlap `no-pipelining` branch, and omission of generated `sub_comp` entries from expected counts.

## PASS — Required and related analytical regressions

```sh
$PYTHON -B -m pytest -q -p no:cacheprovider --basetemp=$VERIFY/acceptance-pytest tests/unit_tests/profiler/test_dense_collective_measurement.py tests/unit_tests/profiler/test_scaling_tp_batch.py megatron-sim-engine/tests/unit/test_nccl_comm_*.py megatron-sim-engine/tests/unit/test_simu_engine_*.py megatron-sim-engine/tests/unit/test_cc_backend_profiling.py megatron-sim-engine/tests/unit/test_cc_backend_registry.py megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py -k 'not test_default_config_uses_collective_sim_backend'
```

Observed: **177 passed, 1 deselected, 1 warning**, in 13.67 seconds. Log: `$VERIFY/acceptance.log`. Both explicitly required profiler regressions and every selected communication/simulator regression pass.

The warning is the existing invalid `\i` escape in `megatron-sim-engine/src/core/static_graphs/sim_parallel_state.py:29`; that file was not changed.

## FAIL — Additional optional-backend sweep

```sh
$PYTHON -B -m pytest -q -p no:cacheprovider --basetemp=$VERIFY/related-pytest tests/unit_tests/profiler/test_dense_collective_measurement.py tests/unit_tests/profiler/test_scaling_tp_batch.py megatron-sim-engine/tests/unit/test_nccl_comm_*.py megatron-sim-engine/tests/unit/test_simu_engine_*.py megatron-sim-engine/tests/unit/test_cc_backend_*.py megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py
```

Observed: **182 passed, 2 failed**, one warning. Log: `$VERIFY/related.log`.

- `test_collective_sim_backend_fail_fast_on_nonzero_zero_duration`: `FileNotFoundError` for absent `megatron-sim-engine/data/h800_dgx_roce_sendrecv`.
- `test_default_config_uses_collective_sim_backend`: `FileNotFoundError` for absent `megatron-sim-engine/src/core/cc_backend/collective-sim`.

Both missing paths were confirmed locally. The alternative backend is unchanged and is not used by the assigned analytical path; its broadcast `NotImplementedError` remains. These are observed optional-backend prerequisite failures, not failures of the required analytical checks.

## PASS — Preservation

```sh
sha256sum -c /data/ycfeng/tmp/codex-implement/a5a83f37-e5e0-4dbc-a33d-0d87aec3f927/verification/frozen.before.sha256
```

Observed: all eight checked local frozen paths are unchanged: the two capture/CMD sources, three frozen integration entry/probe files, measurement script, and both broadcast case files. No writes were made to `/data/ycfeng/tmp/megatron-target-685fb8b`. The separate pre-edit/current module comparison also passed for every pre-existing communication table and demonstrated explicit refusal of singleton, four-rank intra-node, and two-rank cross-node broadcasts.

# Remaining Work and Decisions for Claude

- No assigned analytical implementation blocker remains. Only intra-node group size 2 is measured; other broadcast configurations deliberately fail.
- The CPU check exercises the permitted underlying simulator entry, not a direct PP1 invocation of `simulate_trace_step.py`. PP1 CLI support would require a separate strategy/dependency decision and was intentionally left unchanged.
- The synthetic CPU trace proves serialization, routing, synchronization, compute preservation, and measured pricing. It does not establish full Qwen step-time, compute, or overlap accuracy.
- If broader alternative-backend validation is desired, Claude must supply its missing repository/profile assets and rerun the two failed tests. No installation or Git workaround was attempted.
- Review, acceptance, commits, and task-record updates remain with Claude.

# Review Handoff

Inspect the exact table values, the broadcast-only guard before generic configuration adaptation, the routing allowlist, and singleton handling. Review that the CPU fixture uses actual CMD serialization and the real analytical predictor, with only synthetic compute timings and explicit single-stage dependencies.

Rerun the acceptance command above. The final trace inputs, schedule, and observed numerical output are preserved under:

`/data/ycfeng/tmp/codex-implement/a5a83f37-e5e0-4dbc-a33d-0d87aec3f927/verification/acceptance-pytest/test_tp2_get_batch_broadcasts_0`

That directory contains `traces/rank0.txt`, `traces/rank1.txt`, `schedule/stage0_scheduling_plan.txt`, and `simulation.json`. The saved pre-edit implementation is `$VERIFY/nccl_comm.before.py`.
