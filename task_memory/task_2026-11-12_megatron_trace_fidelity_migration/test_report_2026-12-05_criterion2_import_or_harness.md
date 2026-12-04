# Criterion2 CP import seam and native I/O/replay baseline — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Recorded CP primitive fresh-import verification and the matching native I/O/replay baseline limitation. |

## Result and scope

The CP replay boundary was separated from the native capture module. [megatron/profiler/cp_primitives.py](../../megatron/profiler/cp_primitives.py) now contains `ExchangeParent` and `intercept_cp` and imports only `torch` plus Python standard-library modules. `core020_capture.py` loads those primitives dynamically. `context_operand_runtime.py` exposes the primitives immediately and loads the full native capture module only when a native capture attribute is requested. The capture, budget, operand and timing source manifests include `cp_primitives.py` so source identity remains complete.

This report verifies the software seam and records the current native I/O/replay harness boundary. It does not close Ticket05 Criterion2: the full native I/O/replay path still fails at existing import/API mismatches.

## Environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Branch: `trace-fidelity-cp2-consolidation`
- HEAD during verification: `fb90c73e14e346ccad70843dbcdce6883d94a494`
- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Verification mode: CPU/import/harness only; no StepMind submission and no GPU allocation.

## Verification commands and outcomes

### CP and preservation suites

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/profiler/test_long_context_cases.py \
  tests/unit_tests/profiler/test_context_exchanges.py
```

Expected: the long-context CP and exchange tests pass, including the fresh-import regression. Observed: **25 passed in 29.55s**. PASS.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/profiler/test_target_timing_cases.py \
  tests/unit_tests/profiler/test_regime_screen.py
```

Expected: the timing-case and regime-screen preservation suites remain green. Observed: **289 passed, 19 warnings in 95.10s**. PASS.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/profiler/test_context_exchanges.py::test_cp_primitives_fresh_import_does_not_load_training
```

Expected: a fresh file import loads the CP seam without `megatron.training` and reports the sentinel. Observed: **1 passed in 2.43s** and `CP_PRIMITIVES_FRESH_IMPORT_PASS`. PASS.

### Static checks

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m py_compile \
  megatron/profiler/cp_primitives.py \
  megatron/profiler/core020_capture.py \
  tests/integration/megatron_fidelity/capture_target_native.py \
  tests/integration/megatron_fidelity/context_budget_diagnostic.py \
  tests/integration/megatron_fidelity/context_operand_runtime.py \
  tests/integration/megatron_fidelity/context_operands.py \
  tests/integration/megatron_fidelity/target_dense_timing_matrix.py \
  tests/unit_tests/profiler/test_context_exchanges.py

git diff --check
```

Expected: all changed Python files compile and the working diff has no whitespace errors. Observed: both commands exited `0`. PASS.

### Native I/O/replay baseline

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/profiler/test_context_io_intervals.py \
  tests/unit_tests/profiler/test_replay_costs.py
```

Observed in the current checkout: **18 failed, 13 passed, 21 warnings in 6.90s**. This is a retained baseline limitation, not a Criterion2 pass. The log is `/data/ycfeng/tmp/cp2-cp-primitives-native-io-replay-20261205.log`.

The same command in the read-only baseline archive `/data/ycfeng/tmp/cp2-baseline-917e628.OaB5mR` produced **18 failed, 13 passed, 21 warnings in 6.71s**. Its log is `/data/ycfeng/tmp/cp2-baseline-917e628-native-io-replay-20261205.log`.

Observed failure classes:

- The 13 `test_context_io_intervals.py` failures reach a partially initialized `megatron.core.pipeline_parallel` and fail to import `get_forward_backward_func`.
- The 5 `test_replay_costs.py` failures fail to import `unwrap_model` from `megatron.core.utils` through `target_work_audit.py`.
- The corresponding native files have identical SHA-256 values in the current checkout and the baseline archive: `megatron/core/pipeline_parallel/__init__.py` is `7bfa8dc88043cb4096fa4ccac4bc28d6e32459d09a5573d5cb5b341841f4c1be`; `megatron/core/utils.py` is `71d856fbdf32bfaafe114c6565b63543b0df62b39b27d5dfa388e9613bacca33`.

The inference supported by these observations is that the native I/O/replay failures are a pre-existing checkout/harness import/API mismatch reproduced in the baseline archive. The CP seam itself is verified independently by the fresh-import and preservation suites. Criterion2 remains open until every harness path used by the selected long deterministic cases resolves with supported native inputs; no fallback, duplicated native implementation or fabricated API symbol was added.

## Status and limits

- Ticket05 remains **5/9 verified**: Criteria 1, 3, 4, 5 and 8 are verified; Criteria 2, 6, 7 and 9 remain open.
- `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty.
- No H800 transport price, formal native acceptance timing, compute/step accuracy result, physical clock certificate or spending approval was produced.
- No GPU/RJob was started.
- The current code commit `fb90c73e14e346ccad70843dbcdce6883d94a494` was already present on `origin/trace-fidelity-cp2-consolidation` before this report; the task-record commit will be pushed separately by the lead.
