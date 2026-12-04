# Slice1 empirical price contract: 2026-12-04 verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-04 | Re-ran the focused empirical scheduler and historical preservation checks on the resumed worktree; recorded CPU-only Criterion3 evidence. |

## Result and scope

**PASS:** 33 empirical/scheduler checks and 51 preservation checks on the resumed `trace-fidelity-cp2-consolidation` snapshot at `1810ac2`. This verifies Ticket05 Criterion3's revised CPU software contract. It does not establish an H800 price, formal native accuracy, a physical clock bound, or completion of Ticket05.

The empirical CPU artifact reopened all bound inputs and retained312 local price cells,2,880 parent observations,720 independent CPU transport trials,240 median held-out cells and960 per-microbatch diagnostics. Every declared median held-out cell passed. One raw microbatch diagnostic failure remains in the artifact and report. Under a20ms peer delay, rank0 local readiness and the frozen price bytes stayed the same; exposed wait and the PP successor each increased20ms. This is a CPU software scheduler witness under explicitly `ASSUMED` graph composition.

The preservation run passed the old physical refusal checks, the numerical-before-sample gate and historical `cold2` inventory checks. Protected hashes were unchanged:

| Artifact | SHA-256 |
| --- | --- |
| CP2 exchange submission | `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228` |
| Historical long fit pilot | `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3` |
| Protected physical spending evidence code | `6b2e2c44f95d4512a98a7a8b960c8faddb677b744ebbe539322f8906d834d018` |

`CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty. No GPU job, platform operation, authentication, network fetch, source installation or physical approval was performed.

## Environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Scratch/log root: `/data/ycfeng/tmp/empirical_price_contract_20261203/resume_20261204`
- Runner: `/data/ycfeng/tmp/empirical_price_contract_20261203/run_q.sh`
- Test interpreter Q: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6, pytest8.3.5, Torch2.1.0+cu121.
- Target schedule subprocess P: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130.
- Frozen Megatron target: `/data/ycfeng/tmp/megatron-target-685fb8b`.
- `CUDA_VISIBLE_DEVICES=''`; target subprocess uses the existing CPU analytical simulator selector. Commands ran under `systemd-run --user --scope -p MemoryMax=30G` with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, plugin autoload disabled and the recorded runner's isolated cache paths.

## Exact commands and outcomes

Run from `/data/ycfeng/tmp/empirical_price_contract_20261203` with `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, `S=/data/ycfeng/tmp/empirical_price_contract_20261203`, and `U=$C/tests/unit_tests/profiler`:

```bash
cd "$S"
BASE=resume_20261204_empirical timeout 240s systemd-run --user --scope -p MemoryMax=30G bash "$S/run_q.sh" \
  "$U/test_context_readiness.py::test_empirical_contract_reopens_all_rank_measured_inputs" \
  "$U/test_context_readiness.py::test_empirical_peer_delay_changes_wait_not_frozen_price" \
  "$U/test_context_readiness.py::test_empirical_policy_set_is_frozen_before_holdout" \
  "$U/test_context_readiness.py::test_empirical_contract_refuses_relabelled_or_missing_measurements" \
  "$U/test_context_readiness.py::test_price_drives_formal_scheduler_with_acceptance_sealed" \
  -q -s > "$S/resume_20261204/empirical.log" 2>&1
BASE=resume_20261204_preservation timeout 120s systemd-run --user --scope -p MemoryMax=30G bash "$S/run_q.sh" \
  "$U/test_context_readiness.py::test_refuse_before_acceptance" \
  "$U/test_context_readiness.py::test_refuse_at_freeze" \
  "$U/test_context_readiness.py::test_measurement_run_exclusions_at_all_budget_entries" \
  "$U/test_context_readiness.py::test_interval_budget_needs_both_early_releases" \
  "$U/test_target_dense_timing_matrix.py::test_cp_numerical_price_gate_precedes_sample_access" \
  "$U/test_operand_pilot_bounds.py::test_registered_cold2_allocation" \
  "$U/test_operand_pilot_bounds.py::test_historical_cold2_cli_after_policy_replacement" \
  "$U/test_operand_pilot_bounds.py::test_op1128a_fresh_producer_freeze" \
  "$U/test_operand_pilot_bounds.py::test_required_worker_module" \
  "$U/test_operand_pilot_bounds.py::test_cold2_registration_rejects_invalid_report" \
  -q > "$S/resume_20261204/preservation.log" 2>&1
```

| Check | Expected acceptance | Observed | Result |
| --- | --- | --- | --- |
| Empirical reader, scheduler, causal delay, candidate freeze and refusal matrix | All selected nodes pass; all8 PP ranks finish; declared artifact inputs reproduce | `TARGET_PIPELINE_SCHEDULE_PASS 8`;33 passed,1 existing warning,164.78s | PASS |
| Existing refusal and historical preservation gates | All selected nodes pass; protected historical evidence stays unchanged | 51 passed,63.19s | PASS |
| Workspace whitespace check | `git diff --check` exits0 | PASS after task-report, plan and ticket updates | PASS |

The empirical test log is `/data/ycfeng/tmp/empirical_price_contract_20261203/resume_20261204/empirical.log`; preservation log is `/data/ycfeng/tmp/empirical_price_contract_20261203/resume_20261204/preservation.log`. The one warning is the pre-existing target/core Python invalid-escape deprecation warning also seen in the prior final Slice1 verification.

## Limits and next work

This run qualifies software behavior with CPU fixtures and the real target scheduling code under CPU simulation. Its32 MiB trials use CPU byte copies, not NCCL or H800. Its candidate graph policy is declared `ASSUMED`; the unknown physical clock precision, mechanism classifications and sensitivity width remain unknown. Criterion3 is revalidated as software only. Ticket05 remains **5/9**; criteria2/6/7/9 and the actual transport/H800/formal acceptance evidence remain open. The next authorized software slice is staged budget admission; no production budget approval or GPU run is authorized by this report.
