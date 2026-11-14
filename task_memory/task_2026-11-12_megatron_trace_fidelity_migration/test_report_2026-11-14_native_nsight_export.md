# Native CMD and Nsight Export Mode Regression

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Company31checks and all three real exports/120sample attributions pass; independent94hash/terminal release complete. |
| 2026-11-14 | Reproduced the actual on_nvtx selection failure and verified the minimum supported-mode correction locally. |

`run_old_dense_native_controls.py` now supports the actual `on_nvtx` capture used by the completed native MP observation. The existing `export_commands()` only selected `nvtx`, rejecting the complete three-repetition manifest as missing profiles. Accepting both supported observation modes in that existing selector preserves recorded tags, commands and mode identity. Missing/duplicate/failed/unqualified captures and two observation modes for the same repetition remain rejected. This enables consumption of the existing profiles without another GPU capture.

Exact local commands, Python3.12.13 (existing `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`), no conda activation:

```text
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py tests/unit_tests/profiler/test_dense_cmd_comparison.py
```

Expected: three original on_nvtx profiles exported, manifest unchanged, strict completeness rejection retained. Baseline:1FAIL/21PASS in0.28s. Fixed:31PASS in0.50s; both edited files parse underPython3.9grammar, diff clean. Baseline log:`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-baseline-1114cb.log`; fixed log:`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-fixed-1114cc-retry1.log`. The first broader command referenced a nonexistent test path and ran no tests; original output is retained at`/data/ycfeng/tmp/megatron-native-cmd-nsight-export-fixed-1114cc.log`.

Sources are isolated in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis`, branch`trace-fidelity-native-mp-analysis`; active fake343sources in the capture worktree remain unchanged. CompanyCPU/runtime execution, actual profile export and complete activity attribution are next. No formal timing acceptance is established by these tests.

CompanyCPU execution: `exp-1114-174909-370653`, owner61207 exit0,0GPU/8CPU/32GB, node0180 with the admitted exclusion of fake node0162. WorkerPython3.9.18/Nsight2024.4.2.133/companydigest. Actual31regressions PASS2.28s, actual completed native manifest prepares three original on_nvtx exports. All exports and launch analyses complete:120measured rank-steps, zero unknown activities, zero unclassified compute, zero orphan correlations, qualified_compute=true. This qualifies attribution only; rawCMD/fake/unperturbed timing acceptance remains pending. PersonalAPI verifies creator/localNFS/image, platform/replicaSucceeded, containerexit0/restart0,94unchanged sources and source freeze release. Evidence: `native_mp_profile_analysis_1114cf.json`, `native_mp_cmd_compute_1114cg.json`, `ended_owner_verification_1114cl.json`.

Exact runtime command: `/opt/conda/envs/megatron_env/bin/python -u tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_native_mp_cmd_nsight_1114bx --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/native_mp_cmd_compute_1114cg.json`. Launch wrapper: `/data/ycfeng/tmp/megatron-native-mp-profile-analysis-launch-1114cf.py`; worker: `/data/ycfeng/tmp/megatron-native-mp-profile-analysis-worker-1114cf.py`; independent terminal verifier: `/data/ycfeng/tmp/megatron-native-mp-profile-terminal-1114cl.py`. Raw SQLite and launch JSON remain in the native cloud directory; retainedCPU logs/business are in`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/native_mp_profile_analysis_1114cf/`. No repeated GPU capture or SQLite export was used.
