# Slice3 staged budget admission: 2026-12-04 verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-04 | Compiled all changed Python sources and tests with Python3.10.6 after the focused CPU suites passed. |
| 2026-12-04 | Re-ran staged budget, submission-plan binding, concurrency, serialization and physical-refusal checks; recorded CPU-only completion. |

## Result and scope

**PASS:** 9 staged-budget checks, 33 submission-plan and regression checks, and 29 physical-approval/negative-result preservation checks passed on `trace-fidelity-cp2-consolidation` at base `1810ac2`. The work binds an explicit staged resource approval to the exact prepared plan, contract, source identities, allocation, resources and personal cloud path. It checks the serialized job before submission, accounts for concurrent reservations, and records an elapsed-time watchdog in the launcher receipt.

The staged admission check is present at the CP transport acquisition, native timing, overlap operand and strict replay submission paths. Each generated plan includes the admission validator's source identity and excludes the mutable approval registry itself. The fixture-backed positive tests temporarily register a task-local approval; production `target_timing_resource_approvals.py` remains empty. No platform submission or GPU work occurred.

## Environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Interpreter: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python 3.10.6, pytest 8.3.5.
- Tests ran with CUDA hidden, bytecode writes disabled, pytest plugin autoload disabled, and cache disabled. Each run used a 30 GiB `systemd-run` memory limit and `/data/ycfeng/tmp` for temporary files.

## Exact commands and outcomes

```bash
timeout 240s systemd-run --user --scope -p MemoryMax=30G env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_target_timing_budget.py -q
```

Expected: every budget identity, plan and resource check passes, while missing or mismatched approval, exhausted limits, duplicate/corrupt reservations, serialized-resource drift and elapsed-cap violations are refused. Observed: **9 passed in 0.22s**. PASS.

```bash
timeout 240s systemd-run --user --scope -p MemoryMax=30G env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_target_timing_cases.py::test_native_mock_dry_run_resources_hashes_mounts_and_admission tests/unit_tests/profiler/test_target_timing_cases.py::test_native_changed_source_is_rejected_before_platform tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_replay_plan_binds_admission_validator_but_not_approval_registry tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_strict_dependency_before_reservation tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_concurrent_submitters_cannot_take_same_slot tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_serialized_unit_matches_plan tests/unit_tests/profiler/test_target_overlap_operands.py::test_plan_and_mocked_serialization_use_cpu_case_and_shared_accounting tests/unit_tests/profiler/test_target_overlap_operands.py::test_cp_plan_refuses_incomplete_cpu_manifests tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_plan_parity_and_schedule -q
```

Expected: all four plan families bind the admission validator, fixture plans serialize only their approved resource shape, concurrent replay ownership remains exclusive, and refusal occurs before platform submission when no approval exists. Observed: **33 passed in 19.96s**. PASS.

```bash
timeout 240s systemd-run --user --scope -p MemoryMax=30G env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_axis_approval_reopens_scoped_producer tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_original_capture_receipt tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_exact_width tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_unknown_width_cli_keeps_authenticated_diagnostics -q
```

Expected: existing physical approval and unknown-width negative evidence retain their prior refusals and authenticated diagnostics. Observed: **29 passed in 1.83s**. PASS.

The production approval table was inspected and is `{}`. The fixture asserts that its starting production registry is empty before registering a temporary test approval. This test does not contact StepMind or create an RJob. A Python3.10.6 syntax compilation then passed for all16 modified or untracked Python files under `tests/integration/megatron_fidelity` and `tests/unit_tests/profiler`, including `target_timing_resource_approvals.py` and `test_target_timing_budget.py`.

## Limits and next work

These results verify CPU software checks and mocked resource serialization only. The code validates the declared artifact-size budget against its allocation inventory; it does not measure actual cloud-volume usage. No real platform submission, H800 execution, elapsed-time observation, or storage-consumption measurement is claimed. Ticket05 remains **5/9** (criteria 1/3/4/5/8); criteria 2/6/7/9 remain open. The next software slice is the CPU empirical observation/export adapter. I007 still prevents changing the registered A acquisition's inherited `NCCL_*` handling without a separate contract decision.


Exact syntax-check invocation (the inline Python code compiled each selected source without writing bytecode):

```bash
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python - <<'PY'
import pathlib, subprocess, sys
root = pathlib.Path('.').resolve()
tracked = subprocess.run(['git', 'diff', '--name-only'], check=True, text=True, capture_output=True).stdout.splitlines()
untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard'], check=True, text=True, capture_output=True).stdout.splitlines()
paths = sorted({(root / name).resolve() for name in tracked + untracked if name.endswith('.py') and (name.startswith('tests/integration/megatron_fidelity/') or name.startswith('tests/unit_tests/profiler/')) and (root / name).is_file()})
print(sys.version)
for path in paths:
    compile(path.read_bytes(), str(path), 'exec')
    print(f'PASS {path.relative_to(root)}')
print(f'Compiled {len(paths)} changed or untracked Python files.')
PY
```
