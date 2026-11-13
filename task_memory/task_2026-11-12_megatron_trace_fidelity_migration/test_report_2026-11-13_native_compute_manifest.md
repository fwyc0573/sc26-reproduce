# Native compute analysis for recorded Dense and Qwen layouts

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Reproduced four-rank hardcoding and verified recorded case/rank/repetition analysis on CPU. |

## Finding and change

`analyze_old_dense_native_controls.py` expected ranks0–3 and constructed only `repetition0_nvtx` through `repetition2_nvtx`. The accepted Qwen native runner records two case-prefixed sets of eight ranks. A CPU reproduction using its actual `summarize_steps` function shows a complete eight-rank synthetic profile returns `qualified_compute=False`, while the same profile restricted to ranks0–3 returns True. This is an analysis coverage defect; it is not evidence of a model or timer error.

The analyzer now receives the actual launcher world size and exports each completed native case/repetition from `native_controls.json`. It keeps the existing launch attribution, coarse forward/backward/optimizer sets and interval-union aggregation. Three repetitions remain required. Missing case/repetition/rank/step identities, duplicate identities, failed or unqualified captures and a world size contradicting the launcher cannot qualify. Existing Dense filenames and summaries remain exact. The CLI dry-run now reads the completed runtime manifest rather than inventing future filenames.

Gain: use the existing analyzer for both required eight-rank cases without losing ranks4–7 or misidentifying case-prefixed artifacts. No core module, trace format, observation hook, communication replacement or threshold changes. This analyzer is not imported by the active native auditor or retained-work comparator.

## Commands and environment

CPU interpreter: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13; pytest9.1.1. These checks use Python data and retained command metadata; they allocate no GPU and execute no CUDA workload.

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py --tb=short
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_manifest.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_dense_capture_steps.py --tb=short
```

Before implementation: **16 failed in0.34s**; log `/data/ycfeng/tmp/megatron-native-compute-manifest-red-1113a.log`. Expected missing world-size/export interface reproduced. The separate direct old-function reproduction established the erroneous eight-rank versus four-rank qualification behavior described above.

After implementation: **43 passed in0.40s**; log `/data/ycfeng/tmp/megatron-native-compute-manifest-green-1113a.log`. Expected all eight ranks and both measured samples retained, per-rank active medians exact, missing/duplicate/unknown samples unqualified, Dense3/Qwen6 profile commands correct, and invalid native manifests rejected. Actual results meet every expectation: PASS. Existing operation-scope and complete-step capture tests pass.

A CPU heredoc imported the current analyzer and `git show HEAD:tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py`, then compared their full four-rank summaries: exact equality, PASS. It read the actual completed `old_dense_native_controls_1112a.json`; all three existing export filenames and four-rank launcher identities remain correct, PASS. It invoked the actual Qwen control builder with five warmup, ten measured steps, three repetitions and both cases. Exact argv is retained in `native_compute_manifest_cpu_1113a.json`:12commands / 6Nsight profiles, eight ranks and eight microbatches each,15train iterations, CMD trace off, boundary synchronization none, overlap off, PASS. That record is CPU preflight only and does not declare a native Qwen execution complete.

`/usr/bin/python3` parsed both changed Python files with `ast.parse(..., feature_version=(3,9))`: PASS. `git diff --check`: PASS. Recomputed the seven native-owner source hashes and the comparator SHA256 `8a69052afd8bb5c23148e4311095ad6c223301f77ac900d3646294e60b097d76`: unchanged, PASS.

## Verification limits

The current native job is a work/value audit, not Nsight timing controls. This change cannot produce native Qwen GPU-active numbers until the separate matched timing runs exist. The retained fake audit still covers only tensor_parallel/ranks0and7; complete native/fake model/state matching, timing impact, corrected/migrated three-repetition5%/10%, simulator step, overlap, full fake B and full-model A remain unfinished. No real measured or predicted simulation times are introduced by these CPU tests.
