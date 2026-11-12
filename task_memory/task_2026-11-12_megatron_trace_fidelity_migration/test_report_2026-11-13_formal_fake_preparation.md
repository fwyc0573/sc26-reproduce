# Formal Dense Fake Timing Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded accepted-window strict timing preparation and fault-rejection validation. |

The formal fake controls reuse the actual native operand replay. Every captured step must contain4 forward and4 backward microbatches, one finalization, one finite successful optimizer, four locally/output-exact reductions and the exact matched native norm. A missing sample or replay step fails before indexing. Ground-truth NVTX is absent from off mode.

Validation environment: local CPU, `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13. Worker syntax is checked with `ast.parse(..., feature_version=(3,9))`; the selected image uses Python3.9.18/Torch2.1.2+cu121.

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_capture_steps.py
python3 tests/integration/megatron_fidelity/run_old_dense_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a --local-report /data/ycfeng/tmp/megatron-formal-fake-dryrun.json --native-replay-source /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_matched_inputs_1113a --initial-loss-scale 128 --warmup-steps 5 --measured-steps 10 --repetitions 3 --strict-reductions --modes off on nvtx on_nvtx --dry-run
git diff --check
```

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Capture slices/NVTX controls and strict qualification | Complete window accepted; malformed work rejected |19 passed in0.25s | PASS |
| Fault rejection | Missing sample/replay/native/collective; wrong local/output/norm; skipped/nonfinite optimizer; incomplete forward/finalization/replay; wrong ordinal/window refused |14/14 raiseValueError | PASS |
| Measured aggregation | Warmup excluded, all measured values retained |[201,202]ms, median201.5ms | PASS |
| Python3.9 syntax | All3 affected scripts parse |3/3 | PASS |
| Formal dry-run |4logical ranks ×4modes ×3repetitions,15steps each |48captures+24exports=72commands | PASS |
| Diff whitespace | No errors | Clean | PASS |

The preceding affected suite also passed19 tests in2.62s before the final driver qualification extension; the final check above targets that extension and changed capture boundaries. This preparation is not measured timing acceptance. Native input capture exp-1113-003119-326045 is still running. Fake wall includes strict replay reads, copies and hashing; it reports observer behavior, while simulator step accuracy uses the unperturbed actual native denominator. Formal compute/simulator errors have not yet been established.
