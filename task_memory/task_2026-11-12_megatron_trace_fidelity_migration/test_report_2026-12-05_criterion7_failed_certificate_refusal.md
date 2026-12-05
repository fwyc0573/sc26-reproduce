# Criterion7 failed-clock-certificate refusal — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Repeated the focused refusal regression after task resumption; the result remained 1 passed and 70 deselected. |
| 2026-12-05 | Recorded the focused CPU regression proving the empirical contract refuses a failed physical clock certificate. |

## Result and scope

**PASS for the Criterion7 software contract; physical clock evidence remains failed/unknown.** The test binds a method containing the `20261203cal02` certificate with `verdict="FAILED"` and confirms that the empirical reader rejects it. The result supports preserving failed physical evidence while using the user's accepted empirical outcome route. It does not establish a portable physical clock bound, an H800 transport price, or formal numerical accuracy.

Ticket05 is **7/9 verified** for criteria1/2/3/4/5/7/8. Criterion6 remains FAILED/open and Criterion9 remains TODO/open. The physical calibration still refused all `16/16` matched triples at `1000 ns`; `37/96` mixed bounds exceeded the provisional `250000 ns`. Those outcomes remain visible and are not converted to passes.

The existing Slice1, Slice2 and Slice4 reports cover the other software-contract clauses: explicit `ASSUMED` policy treatment, separate host/device time domains, held-out policy freezing and retained unknowns. See `test_report_2026-12-04_empirical_price_contract_slice1.md`, `test_report_2026-12-04_empirical_observation_export_slice2.md`, and `test_report_2026-12-04_prediction_sealing_slice4.md`.

## Environment and exact command

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Scratch directory: `/data/ycfeng/tmp/criterion7_refusal_20261205`
- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13; pytest8.4.1.
- CPU-only execution: plugin autoload disabled, `CUDA_VISIBLE_DEVICES` empty, bytecode writes disabled, and no conftest or cache plugin loaded.

The final command, run from the scratch directory, was:

```bash
env PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py -k empirical_contract_refuses_failed_clock_certificate -q --basetemp=/data/ycfeng/tmp/criterion7_refusal_20261205/pytest-final2
```

**Observed:** `1 passed, 70 deselected in 52.65s`. PASS.

After resumption, the same focused test was rerun from the worktree with a separate pytest temporary directory. Exact command:

```bash
env PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_context_readiness.py -k empirical_contract_refuses_failed_clock_certificate -q --basetemp=/data/ycfeng/tmp/criterion7_refusal_20261205/pytest-resume
```

**Observed:** Python3.12.13 / pytest8.4.1, `1 passed, 70 deselected in 53.10s`. PASS.

An earlier isolated command supplied only the integration directory on `PYTHONPATH` and failed in fixture setup with `ModuleNotFoundError: test_pp4_simulator_intake`; no test body ran. Adding the profiler test directory resolved that import. This was runner-path setup, not a contract-test failure.

## Verification limits

This is a CPU refusal test using synthetic contract fixtures. It verifies rejection of a failed clock certificate only. Physical clock accuracy, transport performance and the accepted 5%/10% numerical outcomes are not measured here. No GPU or RJob was submitted.
