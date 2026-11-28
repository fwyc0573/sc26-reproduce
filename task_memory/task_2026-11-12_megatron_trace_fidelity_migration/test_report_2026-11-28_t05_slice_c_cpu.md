# Test Report: Ticket 05 Slice C CPU Verification & Closure (R7)

| Date | Change |
| --- | --- |
| 2026-11-28 | Initial report recording Lead CPU verification, xhigh `codex-review` (`1f4e3fec`, `no_findings`), commit `5160f00` on `t05-operand-pilot`, and merge `591e674` into `trace-fidelity-cp2-consolidation`. |

## Scope & Revisions
- **Worktree / Branch**: `/data/ycfeng/sc26-reproduce/.worktrees/t05-operand-pilot` (base `89c89eb`, committed `5160f00`), merged into `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`7db1f72` -> `591e674`).
- **Scope**: 39 reviewed candidate files (30 modified, 9 new) implementing the two-step deterministic PP4 operand pilot (`dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det`), disjoint `_pilot2_measurement_<recording>` store/receipt paths (`F007`), five-digest binding across cold single-GPU mode probes and `allocation_v1` bounds, and digest-checked rank-trace CMD verification for attention landmark observer verdicts (`F008`).
- **Environment**:
  - Py3.12: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, Torch 2.11.0+cu130)
  - Py3.10: `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6)
  - Pinned target: `/data/ycfeng/tmp/megatron-target-685fb8b` (`core_v0.20.0` / `685fb8b`, read-only, first on `PYTHONPATH`), clean scratch CWD (`/data/ycfeng/tmp/verify-slice-c-r7`), `CUDA_VISIBLE_DEVICES=''`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONDONTWRITEBYTECODE=1`, `umask 022`.

## Verification Results

| Check | Command / Scope | Expected | Observed | Verdict |
| --- | --- | --- | --- | --- |
| Scope, modes & protected paths | `git status`, `git diff --cached`, `0644` check on 39 candidate files and 62 frozen local pilot sources per case, protected paths (`nccl_comm.py`, `long_fit_pilot2.json`, `test_context_readiness.py`) | Clean index, all `0644`, 0 protected diffs, 0 overlap with `89c89eb..7db1f72` | 39/39 candidate files `0644`, 62/62 hashed local pilot sources readable per case, 0 protected diffs, 0 path overlap | **PASS** |
| Py3.12 full 6-module + overlap suite | `pytest --noconftest --import-mode=importlib -q -p no:cacheprovider` on `test_operand_pilot_bounds.py`, `test_target_dense_timing_matrix.py`, `test_target_overlap_operands.py`, `test_long_context_cases.py`, `test_context_attention_landmarks.py`, `test_target_timing_cases.py`, `test_target_overlap_simulation.py::test_capture_groups_overlay_by_iter_and_keeps_trigger_and_asymmetry` | All pass, 0 failures, 0 skips | **575 passed, 0 failed, 0 skipped** (185.24 s) | **PASS** |
| Py3.10 StepMind-env offline tests | `pytest310.py` on `test_complete_pilot_reader`, `test_offline_plans_match_stepmind`, `test_recording_marker_separates_purposes_and_windows`, `test_pilot_frozen_sources_readable`, `test_archived_short_observer_ledgers`, `test_released_two_step_analysis` | All pass, 0 failures | **9 passed, 0 failed, 0 skipped** (20.34 s) | **PASS** |
| Cross-interpreter report parity | `report_context_io_intervals.py --recording` on Py3.10 vs Py3.12 | Byte-identical stdout | Identical SHA-256 `467d44159e35fa1dd782d1c66c2d8375ad87655c6ad8cd5b124ae82bbe45fc9b` | **PASS** |
| Independent closure review (`codex-review` xhigh) | Request `1f4e3fec-12f7-4683-a9bb-85b8def47f99` (`gpt-6.2-astra-azure-sys-bg`, `xhigh`), report `codex-review-1f4e3fec-12f7-4683-a9bb-85b8def47f99/review.md` | `no_findings` (0 P0/P1), F007 & F008 closed | **`no_findings` — P0: 0, P1: 0, P2: 0, P3: 0**; independently verified 575 Py3.12 + 9 Py3.10 tests, all 16 CP2 structural mirror digests, historical fit & memory readers, F008 negative controls, and runbook bash syntax & previews | **PASS** |
| Source freeze & merge check | StepMind Python `i-fengyicheng` active RJob query + `git merge --no-ff t05-operand-pilot` | 0 active RJobs; clean merge | `Total i-fengyicheng RJobs: 0, active: 0`; clean merge `591e674e819fdab22a84a746ec75124214a41a55` | **PASS** |

## Verification Limits
- CPU verification establishes contract, path isolation, digest binding, observer CMD verification, and runbook readiness only.
- Live H800 execution of the two-step deterministic operand pilot (`op1128a`), measured writer/reader rates, operand store sizes, and admissibility of 15-step `<= 105 min` elapsed bounds will be verified in the subsequent H800 pilot run and reported separately in `test_report_2026-11-28_t05_slice_c_h800.md`.
