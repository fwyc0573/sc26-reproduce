# Phase M release and source-closure contract verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded fixture correction, worker artifact sealing, semantic summary binding, and recursive dynamic source-closure verification. |

## Scope

This report covers the current uncommitted Phase M allocation-release and execution-source-closure changes on branch `trace-fidelity-cp2-consolidation`. It is CPU/software verification only. It does not establish a GPU timing, numerical, or formal Phase M PASS.

## Commands and environment

- Repository: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Python: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`
- Pytest: `pytest 8.4.1`
- Python runtime: `3.12.13`
- Commands:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_phase_m_allocation_measurement.py
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_target_dense_timing_matrix.py -k 'source_collector or replay_plan_binds_admission_validator or source_collector_and_drift_ignore'
git diff --check
python3 -m compileall -q \
  tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py \
  tests/integration/megatron_fidelity/run_phase_m_allocation_measurement.py \
  tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py \
  tests/integration/megatron_fidelity/target_dense_timing_matrix.py \
  tests/unit_tests/profiler/test_phase_m_allocation_measurement.py \
  tests/unit_tests/profiler/test_target_dense_timing_matrix.py
```

## Results

### Phase M allocation release contract

**PASS — 61 passed in 116.92s.**

The suite verifies:

- receipt `matrix`, `plan_path`, and matrix byte digest binding;
- plan revalidation through `check_plan`;
- worker artifact set, order, path, SHA256, byte count, and non-empty profile binding;
- strict semantic content and audit-window binding;
- measured/capture semantic counts and trace/profile binding;
- completion journal prefix and final worker event binding;
- refusal of missing, foreign, duplicated, reordered, tampered, or incomplete evidence;
- release after worker-only raw cloud artifacts are deleted, using the shared report, summary, journal, receipt, and validation evidence;
- original `freeze_released=false` state remains on release failure;
- formal status remains `formal_accuracy_passed=false` and `formal_eligible=false`.

Two implementation regressions found during verification were corrected:

1. Worker artifact references lacked `bytes`; successful children were incorrectly downgraded during summary publication. The worker now seals byte counts with each artifact reference.
2. Capture semantic validation uses 15 recorded steps and 10 measured steps. The release check previously required 10 recorded steps and incorrectly rejected valid captures.

The test fixture also now grants execute permission to pytest temporary-path parents so the production traversability check runs against a valid fixture. Production `verify_traversable()` was not weakened.

### Execution source closure

**PASS — 3 targeted closure/approval tests passed; 250 unrelated matrix tests deselected.**

The current closure implementation:

- excludes both mutable approval registries from execution source hashes;
- retains admission/readiness/evidence modules in the execution closure;
- queues path-loaded dynamic modules into the same recursive AST walk;
- includes imports reachable from dynamic modules;
- refuses missing or unsupported local source modules;
- keeps approval-table changes outside the frozen execution digest.

### Full timing-matrix suite limitation

A full run of `test_target_dense_timing_matrix.py` returned **274 passed / 40 failed**. The 40 failures reproduce existing baseline/environment conditions and were not caused by the current release-summary or source-closure changes:

- most fail before the tested behavior at `Serialized cloud mount differs from staged allocation` because the historical staged allocation fixture and current resource mount annotations differ;
- the retained short CP2 content test fails because the historical fixture records a missing or changed `torch.distributed.distributed_c10d.py` source pin in the current environment;
- no new closure test failed, and the new targeted closure tests passed.

These failures remain open evidence and prevent claiming the complete matrix suite as PASS. They do not justify weakening mount or source identity checks.

## Acceptance interpretation

- CPU/software contract verification: PASS for the focused allocation-release and source-closure slices.
- Formal Phase M timing/numerical acceptance: **0 PASS**.
- Ticket09 and Ticket10: still open.
- Ticket11: functional offline simulator smoke only, `formal_timing_fidelity=false`, already done.
- Ticket12/MG: blocked until all Phase M evidence and independent source-freeze review complete.
- Phase C tickets: remain blocked behind MG and their own readiness/admission prerequisites.
