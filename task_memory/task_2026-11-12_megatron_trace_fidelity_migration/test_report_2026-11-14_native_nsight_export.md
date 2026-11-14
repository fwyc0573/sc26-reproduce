# Native CMD and Nsight Export Mode Regression

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Reproduced the actual on_nvtx selection failure and verified the minimum supported-mode correction locally. |

`run_old_dense_native_controls.py` now supports the actual `on_nvtx` capture used by the completed native MP observation. The existing `export_commands()` only selected `nvtx`, rejecting the complete three-repetition manifest as missing profiles. Accepting both supported observation modes in that existing selector preserves recorded tags, commands and mode identity. Missing/duplicate/failed/unqualified captures and two observation modes for the same repetition remain rejected. This enables consumption of the existing profiles without another GPU capture.

Exact local commands, Python3.12.13 (existing `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`), no conda activation:

```text
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py tests/unit_tests/profiler/test_dense_cmd_comparison.py
```

Expected: three original on_nvtx profiles exported, manifest unchanged, strict completeness rejection retained. Baseline:1FAIL/21PASS in0.28s. Fixed:31PASS in0.50s; both edited files parse underPython3.9grammar, diff clean. Baseline log:`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-baseline-1114cb.log`; fixed log:`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-fixed-1114cc-retry1.log`. The first broader command referenced a nonexistent test path and ran no tests; original output is retained at`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-fixed-1114cc.log`.

Sources are isolated in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis`, branch`trace-fidelity-native-mp-analysis`; active fake343sources in the capture worktree remain unchanged. CompanyCPU/runtime execution, actual profile export and complete activity attribution are next. No formal timing acceptance is established by these tests.
