# A/B/C consolidation verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded conflict-free A integration and 47 targeted CPU passes; B integration and F031 remain pending. |

## Stage A into C

Lead command: `git -C .worktrees/trace-fidelity-cp2-consolidation merge --no-ff --no-commit face20a93e885308d38732a88ef4aa2c6bc3ebe9`, starting from C `0c01084`. Expected no double-modified paths from the inspected merge-base; actual merge is conflict-free. This is an intermediate integration step, not F031 acceptance.

Environment: scratch CWD `/data/ycfeng/tmp`; Q `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6); `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. `PYTHONPATH` is the existing `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages` followed by C's integration, simulator and performance directories.

Exact check:

```bash
WC=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
F=$WC/tests/unit_tests/profiler/test_cp_p2p_benchmark.py
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -q \
  "$F::test_profile_chain" \
  "$F::test_owned_work_activity_order" \
  "$F::test_explicit_work_instance_history" \
  "$F::test_work_api_and_activity_targets"
```

Expected actual A caller and its causal history contracts remain valid after entering C. Actual **PASS: 47 parametrized cases in 30.07 s**. No broad A/B/C suite, GPU allocation or new hypothetical mutation case was run.

Packaging guard found sixteen historical `codex-*` files already tracked in A that Git automatically staged in the merge. They are excluded from the C index as requested, with their working files and original published A ancestry preserved; none is deleted from disk. The spending-evidence module is newly imported into C with exactly the published A bytes, not edited, and both approval sets remain empty.

The only C file pinned by active B successor calibration is the historical structural submission receipt ending `20261126cp2s4096pp4detinputs.json`, SHA-256 `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`; it must remain unchanged through all integration stages. B worktree itself is not edited by this work.

## Remaining acceptance

Merge reviewed B successor `dad3653`, preserve both sides of the eight overlapping helper/replay files and their direct callers, run the bounded checks listed in `integration_f031.md`, then review the combined change. Do not claim F031, Criterion2 or joint acceptance from Stage A alone. C5's historical measurement acceptance, A's genuine negative result and all empty spending approval sets remain unchanged.
