# Criterion2 target-first complete harness refresh — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Corrected the later scratch-path state: r2/r3 were validation-time scratch and were removed after the r7 consumers finished; durable source-bound records remain. |
| 2026-12-05 | Re-ran the complete Criterion2 target-first harness after the source-bound refresh; all eight required suites passed and Criterion2 was accepted for the CPU/source/harness contract. |

## Result and scope

The refreshed target-first harness consumed the current source-bound readiness and CPU receipt inputs for the long PP4 cases and passed all eight required Criterion2 suites. This closes **Ticket05 Criterion2** for the CPU/source/harness acceptance path. It does not open native acceptance timing or change the independent gates for H800 transport price, physical clock calibration, or spending approval.

The earlier `553 passed / 11 failed / 17 errors / 117 warnings` result is retained as historical evidence from before the source-bound refresh and is superseded by this complete r7 rerun. The earlier checkout-first `18 failed / 13 passed / 21 warnings` result remains historical evidence and its import/API diagnosis remains superseded by the target-first environment.

## Exact r7 command and environment

Validation-time scratch CWD (removed after the run was recorded):

```text
/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7
```

Exact command record:

```text
/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7/command.txt
```

The command was:

```bash
cd /data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7
PYTHONSAFEPATH=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q \
  -p no:cacheprovider \
  --noconftest \
  --import-mode=importlib \
  --junitxml=/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7/criterion2.xml \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_long_context_cases.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_io_intervals.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_replay_costs.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_fit_screen_inputs.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_fit_screen_route.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_regime_screen.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_timing_matrix.py \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_pp4_operand_qualification.py
```

Environment bindings:

- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Target source: `/data/ycfeng/tmp/megatron-target-685fb8b`
- Target commit: `685fb8bd970185e9ac3283fe32a5d6667bf4b268`
- Target-first `PYTHONPATH`: `/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- `PYTHONSAFEPATH=1`
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`
- `CUDA_VISIBLE_DEVICES=''`
- Pytest isolation: `-p no:cacheprovider`, `--noconftest`, `--import-mode=importlib`

## Harness result

Observed output:

```text
581 passed, 0 failed, 0 errors, 0 skipped, 117 warnings in 240.62s (0:04:00)
```

The validation-time log and JUnit XML were:

```text
/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7/criterion2.log
/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7/criterion2.xml
```

The JUnit XML records `tests="581"`, `failures="0"`, `errors="0"` and `skipped="0"`.

The focused follow-up fix verification passed **4 tests in 12.16s**. Its validation-time log was:

```text
/data/ycfeng/tmp/cp2-criterion2-focused-20261205-r5/focused.log
```

The earlier focused target-first native I/O/replay verification also remains recorded as **31 passed in 9.05s** in the preceding Criterion2 report. The scratch files named above are historical execution paths and are no longer present.

## Source-bound input validation consumed by r7

The six-case refresh was independently validated before this rerun:

- `12` records read;
- `1722` unique source paths checked;
- target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` bound in every record;
- `megatron/profiler/cp_primitives.py` pinned to SHA-256 `68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b`;
- validator result: `ALL_OK=True`.

During validation, the source validation script and log were under:

```text
/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r3/
```

The earlier refresh scratch was:

```text
/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r2/
```

Both r2/r3 scratch directories were removed after the r7 consumers finished; the durable source-bound records remain. Cleanup evidence is in `test_report_2026-12-05_task_index_cleanup.md`.

## Status after r7

- **Criterion2: PASS.** The complete target-first harness consumed the refreshed source-bound inputs and passed every selected long deterministic path.
- **Ticket05: 6/9 verified.** Verified criteria are `1, 2, 3, 4, 5, 8`.
- **Criterion6: FAILED/open.** The reviewed 32 MiB H800 transport acquisition remains negative; the existing `0.39 ms` value remains an extrapolation.
- **Criterion7: FAILED/open.** Existing calibration does not establish the required physical clock bound.
- **Criterion9: TODO/open.** No spending decision or production approval has been published.
- `CAPTURE_RELEASES` remains empty.
- `BOUNDS_APPROVALS` remains empty.

## Verification limits

This is CPU/source/harness evidence. It does not provide an H800 transport price, formal numerical accuracy, a physical clock certificate, or spending approval. No GPU or RJob was started for r7, and no threshold, fallback, copied native API, or production approval was added.
