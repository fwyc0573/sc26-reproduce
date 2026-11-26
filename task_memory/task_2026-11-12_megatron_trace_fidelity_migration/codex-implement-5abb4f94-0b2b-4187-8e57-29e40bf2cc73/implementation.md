All four `screen-v3` CPU readiness receipts were published on the first attempt. **Both fit suites pass: 50/50.** Each manifest has 1,703 recorded sources and zero hash disagreements. All 34 earlier receipt files are byte-identical to their pre-publication versions.

The [publication report](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_readiness_v3.md) is the ninth new file. It contains the exact commands, independent hash verifier, receipt paths, and before/after test evidence.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch `trace-fidelity-cp2-consolidation`, HEAD `3855df1148290825f36f683f2f986dbf7f58f8b2`. The eight new JSON files are under `tests/integration/megatron_fidelity/fit_preparation/<case>/screen-v3/`. Each directory contains `generic_readiness.json` and its bound argument file:

| Case | Bound argument file | Sources matched |
|---|---|---:|
| `dense_te_cp1_s4096` | `target_dense_te_cp1_s4096_operand_cpu_20261126cp1s4096operands.json` | 1,703/1,703 |
| `dense_te_cp2_s4096` | `target_dense_te_cp2_s4096_exchange_cpu_20261126cp2s4096inputs.json` | 1,703/1,703 |
| `dense_te_cp1_s4096_l28` | `target_dense_te_cp1_s4096_l28_operand_cpu_20261126cp1s4096l28operands.json` | 1,703/1,703 |
| `dense_te_cp2_s4096_l28` | `target_dense_te_cp2_s4096_l28_exchange_cpu_20261126cp2s4096l28inputs.json` | 1,703/1,703 |

**Verification.** The producer ran with Python 3.12.13, `umask 022`, the pinned target, and `--fit-preparation`. All four invocations exited 0. All eight output files are `0644` with world-traversable parents. Independent SHA-256 checks passed for all 6,812 case/source entries both before and after deleting the per-case scratch directories. The probe-log and fixture-report hashes also matched before cleanup. The sorted path-and-hash inventories for all 34 older files compared equal with `cmp`; both have SHA-256 `4826ff26a26a56e4479847bb0f1babad3507fceea4ba46059094476ee5b9cb00`.

The two suites ran together outside the checkout. Before publication, the empty `screen-v3` slots produced **25 passed, 8 failed, 17 errors** in 6.91 s, matching the counts previously recorded for stale `screen-v2`. After publication and cleanup, **18 input tests and 32 route tests passed**, with 0 failures, errors, or skips and 19 warnings in 8.84 s. The post-publication command was:

```bash
PYTHONPATH="$TGT:$H:$U:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" \
  env -C "$R/scratch" "$P" -B -m pytest -c /dev/null --rootdir="$W" \
  --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q -rA \
  "$U/test_fit_screen_inputs.py" "$U/test_fit_screen_route.py"
```

The suggested `/data/ycfeng/tmp/readiness-v3-exec` path refused directory creation with `Read-only file system`, so the run used authorized private scratch. Only [the small logs](/data/ycfeng/tmp/codex-implement/5abb4f94-0b2b-4187-8e57-29e40bf2cc73/tmp/readiness-v3/logs) remain there. The lead’s `fit_cpu_paths` edit and an existing ticket 05 edit were present at entry; `progress.md` also changed concurrently. This executor did not edit those files or any harness source. No GPU submission or commit was made.

**Review handoff:** No CPU publication blocker remains. Claude can rerun the report’s `persisted` verifier and both suites from fresh scratch. The exclusive producer should not be rerun against the occupied slots. These receipts establish generic CPU readiness only; they do not establish measured GPU fit or CP2 operand qualification.
