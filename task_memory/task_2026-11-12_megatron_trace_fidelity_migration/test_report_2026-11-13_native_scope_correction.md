# Native Scope Correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Applied the source/launch-backed native scopes after input capture release. |

Forward and initial gradient zeroing now emit compute phase; nonfinite MAX reduction emits comm phase. Native engine-frame observation was qualified in96ab0c0. No training operation or reduction parameters change.

CPU Python3.12.13 command:

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/performance/test_active_compute_trace.py
```

```text
......................................................................   [100%]
70 passed in 2.80s

```

Before patch:3 source-scope assertions failed and3 off-mode cases passed. Prepared copy:6/6 passed. Active source validation above is PASS. Fresh GPU attribution and5%/10% timing acceptance remain pending; the continuation submits the decided controls sequentially.
