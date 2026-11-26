The memory fit ladder now tests 32 layers over four pipeline stages first, then 28 layers over the same four stages. All four PP4 cases resolve through `fit_case`. The four former PP2 cases remain registered and each is refused as a fit rung with `not a registered memory fit rung`.

The [test report](</data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_fit_ladder_pp4.md>) records the exact producer and verification commands, all eight publication paths and digests, the provenance hashes, and the before/after suite counts.

| Case | World | Layers/stage | Strict ranks | Pipeline receives per rank-step, in rank order | CP receive bytes/rank-step | Two-step CP store bytes |
|---|---:|---:|---|---|---:|---:|
| `dense_te_cp1_s4096_pp4` | 4 | 8 | 0, 1, 2, 3 | 4, 8, 8, 4 | 0 | 0 |
| `dense_te_cp2_s4096_pp4` | 8 | 8 | 0, 2, 4, 7 | 4, 4, 8, 8, 8, 8, 4, 4 | 3,221,225,472 | 51,539,607,552 |
| `dense_te_cp1_s4096_pp4_l28` | 4 | 7 | 0, 1, 2, 3 | 4, 8, 8, 4 | 0 | 0 |
| `dense_te_cp2_s4096_pp4_l28` | 8 | 7 | 0, 2, 4, 7 | 4, 4, 8, 8, 8, 8, 4, 4 | 2,818,572,288 | 45,097,156,608 |

Each case schedules **12 measurement children**: two timing-off, two NVTX, and two strict measurements on each of four stages. That is 24 children per paired rung. The CPU replay fixture independently preserved `[8, 16, 16, 8]` pipeline receives per stage over two steps for all four cases.

**Changes.** Work was confined to `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` and authorized private scratch, starting at `3855df1`.

- `tests/integration/megatron_fidelity/target_timing_cases.py`: extended the existing PP4 registration loop, changed `FIT_LADDER` to the two PP4 pairs, and advanced `fit_cpu_paths` from the lead’s `screen-v3` edit to `screen-v4`. The ordinary 15-step window is unchanged.
- Added `frozen_cases/dense_te_cp1_s4096_pp4_l28.json` and `frozen_cases/dense_te_cp2_s4096_pp4_l28.json` under that integration directory. Their PP4 full-depth parent SHA-256s are `f6fcd6834d4a3d14dea8eea40c67b2eb424928e81782ddb6ff992adbd373a29f` and `51510be7b360d0bdc564c5b3148c4da130e3fe81a673480dfdddad54bfed7a9f`, respectively. The resolved argument maps differ from their parents only in `--num-layers` and `--data-cache-path`.
- `report_fit_screen_inputs.py`: `read_shape` now reports the registry-derived pipeline receive count for every global rank. `tests/unit_tests/profiler/test_fit_screen_inputs.py` checks interior-stage parameters, PP counts, CP bytes and all four retired-rung refusals. `test_fit_screen_route.py` checks the strict rank sequence on each repetition and the complete and incomplete receipt child counts. The provenance, disjoint-evidence and source-hash checks remain in force.
- Added `generic_readiness.json` and its bound argument file under `tests/integration/megatron_fidelity/fit_preparation/<case>/screen-v4/` for each case in the table. The linked test report is the only task record added. Pre-existing edits to requirements, progress and ticket 05, the previous executor record and v3 report, and all older publications were left intact.

**Verification.** Python 3.12.13, pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, no GPU. Both suites ran from scratch with the pinned target first on `PYTHONPATH`, using `"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q -rA "$U/test_fit_screen_inputs.py" "$U/test_fit_screen_route.py"`.

| Executed check | Result |
|---|---|
| Before edits | **50 passed**: 18 inputs + 32 route |
| Final, after scratch cleanup | **54 passed**: 22 inputs + 32 route; 19 warnings, no failures, errors or skips |
| Both depth-only and disjoint-evidence guards | **PASS**, including independent comparison of persisted resolved arguments |
| Four persisted v4 manifests | **1,703/1,703 source hashes matched per case; 6,812 checked, zero disagreements.** All eight publication files are `0644` with worker-traversable parents. |
| Earlier publications | **42/42 files unchanged**. Both path-and-hash inventories have SHA-256 `7e24760128d3d2cd4b2b7cd9aa723f568b9d1a5ae504caded41af9a97872315b`. |
| `git diff --check` | **PASS** |

The suggested scratch parent was read-only, so the runs used the executor’s private scratch. The first shallow CP1 producer correctly refused its new `0600` frozen configuration. Both new configs were changed to `0644` without changing their bytes. The incomplete argument publication was moved aside, and the exclusive producer succeeded in a fresh temporary directory. All per-case temporary directories were removed; only 196 KiB of logs remain.

**Review handoff.** No implementation blocker remains. Review the registry loop, the two parent hashes and the rank/byte table; rerun the two suites and the report’s `persisted` verifier without republishing. GPU fit was **not run**. Generic CPU readiness does not satisfy the separate CP2 structural and wire qualification required before measurement. No commit or submission was made.
