# Empirical CPU observation export and reader report — Slice2

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-04 | Completed CPU raw local/transport export and source-reopening reader verification; recorded the deferred multi-candidate simulator boundary. |

## Result

**PASS for Slice2 CPU software acceptance.** The exported local and transport records are rebuilt from owner-tagged raw CPU observations, preserve separate host/device clock domains, and are re-opened and reproduced by the formal price reader. Positive and refusal paths passed with the existing formal CPU contracts and selected preservation checks.

This evidence is CPU software validation. It establishes no H800/NCCL price, native accuracy, physical clock bound, or Ticket05 criterion beyond the previously accepted software portion of Criterion3. Ticket05 remains **5/9**; Criteria2/6/7/9 remain open.

## Changes and acceptance evidence

- Added owner-tagged raw CPU local and transport formats. The exporter maps each host action and work activity to the registered action inventory, sorts normalized records deterministically, and validates directed transport ownership, extent, completion and ordered issue/service/wait intervals.
- The formal reader opens the raw source referenced by every normalized empirical input, checks its SHA-256, reruns normalization, and requires byte-equivalent values. A rebound normalized-file digest cannot make edited action or service values pass.
- The CPU fixture uses `perf_counter_ns` for host and transport intervals and `thread_time_ns` for work intervals; the clocks remain separately named. It records 312 local rank/action cells, 2,880 parent observations and 720 directed 32 MiB CPU-copy trials.
- Refusal cases cover foreign owners, missing host actions, mixed clocks, absent/failed transport cells, duplicate or unordered wait intervals, grouped completion, changed source values, and normalized local/transport value tampering. Existing policy-set tests confirm that a multi-candidate budget refuses implicit candidate selection.
- One newly added peer-delay simulator check initially failed because it tried to run a multi-candidate budget without selecting a candidate. That behavior belongs to Slice4's candidate-by-candidate formal simulation work. I removed the duplicate cross-slice check from this Slice2 change; no simulator selection interface was changed. The existing single-policy formal scheduler peer-delay regression remained in the full test run and passed. Slice1's earlier empirical peer-delay witness remains recorded in `test_report_2026-12-04_empirical_price_contract_slice1.md`.

## Environment and exact commands

Working tree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
Scratch root: `/data/ycfeng/tmp/empirical_price_contract_20261203`.

- Q interpreter: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python 3.10.6; pytest 8.3.5; Torch 2.1.0+cu121.
- P interpreter used by the target schedule probe: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13; Torch 2.11.0+cu130.
- CPU test runner: `/data/ycfeng/tmp/empirical_price_contract_20261203/run_q.sh`. It disables CUDA devices and pytest plugin autoload, uses explicit target/engine/test paths, and runs under a 30 GiB `systemd-run` memory limit.

Full Slice2 contract module:

```bash
BASE=slice2_full_resume timeout 600s systemd-run --user --scope -p MemoryMax=30G bash /data/ycfeng/tmp/empirical_price_contract_20261203/run_q.sh /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py -q -s > /data/ycfeng/tmp/empirical_price_contract_20261203/slice2_full_resume.log 2>&1
```

Observed: **70 passed, 1 existing DeprecationWarning, 330.24 s**. The eight-rank PP4 target schedule probe printed `TARGET_PIPELINE_SCHEDULE_PASS 8`. The raw contract summary printed `312 cells, 2880 parents, 720 transport trials`.

Selected preservation checks:

```bash
BASE=slice2_preservation timeout 240s systemd-run --user --scope -p MemoryMax=30G bash /data/ycfeng/tmp/empirical_price_contract_20261203/run_q.sh \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py::test_refuse_before_acceptance \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py::test_refuse_at_freeze \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py::test_measurement_run_exclusions_at_all_budget_entries \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_readiness.py::test_interval_budget_needs_both_early_releases \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_cp_numerical_price_gate_precedes_sample_access \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_operand_pilot_bounds.py::test_registered_cold2_allocation \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_operand_pilot_bounds.py::test_historical_cold2_cli_after_policy_replacement \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_operand_pilot_bounds.py::test_op1128a_fresh_producer_freeze \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_operand_pilot_bounds.py::test_required_worker_module \
  /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_operand_pilot_bounds.py::test_cold2_registration_rejects_invalid_report -q > /data/ycfeng/tmp/empirical_price_contract_20261203/slice2_preservation.log 2>&1
```

Observed: **51 passed, 67.40 s**.

Static and preservation checks:

```bash
python3.10 -m py_compile tests/integration/megatron_fidelity/context_readiness.py tests/unit_tests/profiler/test_context_readiness.py
git diff --check
sha256sum task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json tests/integration/megatron_fidelity/t05_spending_evidence.py
python3.10 -c "import sys; sys.path.insert(0, 'tests/integration/megatron_fidelity'); import t05_spending_approvals as a; assert not a.CAPTURE_RELEASES and not a.BOUNDS_APPROVALS; print('APPROVAL_REGISTRIES_EMPTY')"
```

All exited successfully. Protected SHA-256 values matched their recorded values:

- `target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json`: `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`.
- `long_fit_pilot2.json`: `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`.
- `tests/integration/megatron_fidelity/t05_spending_evidence.py`: `6b2e2c44f95d4512a98a7a8b960c8faddb677b744ebbe539322f8906d834d018`.

The initial candidate-selection failure was captured in the command output during this session; no separate log file was retained. It is not counted as passing. The failure confirms that a multi-candidate formal budget needs an explicit candidate before binding the simulator strategy, as already required by the Slice4 route.

## Limits and next step

The raw fixture measures host clocks, Python thread CPU time and CPU byte copies. It is not an NCCL acquisition, a CUDA event observation or a physical clock qualification. Full multi-candidate prediction sealing and formal simulation remain in Slice4. GPU work remains outside this verified software slice and the production spending/approval sets remain empty.

Proceed to Slice4 prediction sealing/opening and the effective remaining Ticket05 criteria. Keep the accepted numerical limits and historical negative evidence unchanged.
