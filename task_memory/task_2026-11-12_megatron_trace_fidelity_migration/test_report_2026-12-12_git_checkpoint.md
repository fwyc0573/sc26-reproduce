# Delivery checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-12 | Record the CPU checks and publication scope. |

Working directory was /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation. The remote tip was cb51aec and local HEAD was aced38a before the checkpoint. The delivery branch had 15 unpublished commits. The separate AE release and historical worktrees are outside this snapshot.

## Checks

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_{context_owner_release,context_readiness,fit_screen_inputs,fit_screen_route}.py --tb=short
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_context_owner_release.py
git diff --cached --check
```

The expected CPU result was zero failures or errors. Python 3.12, PYTHONPATH unset. FAIL overall with 197 passed, 33 failed, 60 errors and 21 warnings. Local log /data/ycfeng/tmp/sc26-publish-1797058755-1145.log.

- Owner release passed all 103 tests independently.
- Context readiness had 43 setup errors from missing PYTHONPATH. The coarse command count failure in test_price_drives_formal_scheduler_with_acceptance_sealed also occurred with the two test directories extracted from aced38a in /data/ycfeng/tmp/sc26-aced38a-rbjw and remaining dependencies linked locally.
- Fit screen inputs had eight failures. Fit screen route had 24 failures and 17 errors. Observed diagnostics included unwrap_model import failure and frozen readiness source mismatches. No baseline attribution for these results.

All 88 new JSON files parsed. All five new budget SHA-256 entries matched the referenced bytes. Staged whitespace checks passed. No GPU run or formal gate change. Publication requires the remote branch to resolve to the local commit after a normal fast-forward push.
