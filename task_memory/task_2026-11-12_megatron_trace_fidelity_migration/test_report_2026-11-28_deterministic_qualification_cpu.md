# Test Report: Deterministic Attention Qualification CPU Verification on `cp2-deterministic-qual` (2026-11-28)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-28 | Initial report recording independent CPU verification of `cp2-deterministic-qual` after five `codex-review` rounds (`70a09b6f`, `05da149d`, `3b8de3af`, `061f30fc`, `2e19938e`) and direct lead closure of `2e19938e` findings `F001–F005`. |

## Scope and Environment

- Feature branch: `cp2-deterministic-qual` (branched from `trace-fidelity-cp2-consolidation` at `34f6253`).
- Scope: Registered deterministic-attention long-context cases `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det` (`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`), strict separation from default-kernel cases and marked memory-pilot receipts (zero mutual substitution, zero tolerances, no recorded gradient/weight injection), native/qualification frozen-input binding, `--deterministic-attention` CLI routing, and CPU readiness/wire verification.
- Pinned Megatron-Core v0.20.0 export (read-only): `/data/ycfeng/tmp/megatron-target-685fb8b` (`685fb8bd970185e9ac3283fe32a5d6667bf4b268`).
- Runtime Python (CPU suites & harness): `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:<worktree>/tests/integration/megatron_fidelity`.
- Launcher Python (StepMind): `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6), `PYTHONPATH=/data/ycfeng/steptron:<worktree>/tests/integration/megatron_fidelity`.
- Review & implementation trail archived in this task directory:
  - `codex-implement-26d8ec44-1660-4f89-841e-1f3b65c2d872` (initial implementation; baseline JUnit `before.xml`: `444 passed, 8 failed, 17 errors`)
  - `codex-review-70a09b6f-4cda-4547-88da-53ca8301c7ea` -> `codex-implement-4ed023c9-fb2a-4fd1-a583-6ac691446e38`
  - `codex-review-05da149d-1f64-457f-9508-80f89c5953a5` -> `codex-implement-c7694291-5cde-49df-8aee-ffc696c29924`
  - `codex-review-3b8de3af-d5a2-4b46-94b6-33b1babf5f2f` -> `codex-implement-50bf83cf-a84e-4e2a-86f3-2ff42d15fad8`
  - `codex-review-061f30fc-7f14-49bf-9b1e-f2ba2c9922fa` (0 P0, 0 P1, 3 P2, 2 P3) -> `codex-implement-a0a8997a-fee3-4938-8c50-ad8c0f964f2e`
  - `codex-review-2e19938e-4a66-4289-a5fe-3f73a2d71871` (0 P0, 0 P1, 2 P2, 3 P3: `F001–F005`) -> closed directly by lead in `target_dense_timing_matrix.py`, `report_fit_screen_inputs.py`, `context_operands.py`, `memory_pilot.py`, `submit_fit_screen.py`, plus regressions in `test_fit_screen_inputs.py`, `test_pp4_operand_qualification.py`, and `test_fit_screen_route.py`.

## Exact Commands (Post-`2e19938e` Final Verification)

### 1. Reproducers for `2e19938e` `F001–F005`, fresh BF16 Gloo wire proof, plans, committed releases, extra suites, and hygiene

```bash
export W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-deterministic-qual
export T=/data/ycfeng/tmp/megatron-target-685fb8b
export H="$W/tests/integration/megatron_fidelity"
export U="$W/tests/unit_tests/profiler"
export P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export P310=/data/ycfeng/tmp/stepmind-env/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

# 2e19938e F001–F005 exact reproducers (Py3.12 and Py3.10 for path/CLI checks)
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/archived_readbacks.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/matrix_binding.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/test_release_types.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/path_cli.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/unreadable_release.py
PYTHONPATH="/data/ycfeng/steptron:$T:$H" "$P310" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/path_cli.py
PYTHONPATH="/data/ycfeng/steptron:$T:$H" "$P310" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/unreadable_release.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/scope_label.py

# Fresh 8-process BF16 Gloo wire proof + post-cleanup mutation suite + Py3.12/Py3.10 swap/cost matrix
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/wire_e2e.py
PYTHONPATH="$T:$H" "$P" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/swap_matrix.py
PYTHONPATH="/data/ycfeng/steptron:$T:$H" "$P310" -B /data/ycfeng/tmp/codex-review/2e19938e-4a66-4289-a5fe-3f73a2d71871/verification/swap_matrix.py

# Plan parity (Py3.12 vs Py3.10), committed release readbacks, focus & extra pytest suites, hygiene
PYTHONPATH="$T:$H" "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider \
  "$U/test_fit_screen_inputs.py" "$U/test_pp4_operand_qualification.py" "$U/test_fit_screen_route.py" -k "frozen_native or release_owner or scope or symlink or unreadable"
PYTHONPATH="$T:$H" "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider \
  "$U/test_long_context_cases.py" "$U/test_target_timing_cases.py" "$U/test_context_readiness.py"
```

### 2. Isolated Ten-Suite JUnit Parity vs Pre-Branch Baseline (`26d8ec44/verification/before.xml`)

```bash
export S=/data/ycfeng/tmp/verify-det-final-ten
mkdir -p "$S" && cd "$S"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$T:$H" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --basetemp="$S/pytest" \
  "$U/test_pp4_operand_qualification.py" \
  "$U/test_dense_reduction_replay.py" \
  "$U/test_target_overlap_operands.py" \
  "$U/test_dataloader_flags.py" \
  "$U/test_fit_screen_route.py" \
  "$U/test_fit_screen_inputs.py" \
  "$U/test_context_operand_refusals.py" \
  "$U/test_target_dense_timing_matrix.py" \
  "$U/test_replay_costs.py" \
  "$H/test_native_backward_probe.py" \
  --junitxml="$S/after.xml"
```

## Observed Results vs Expectations

| Check | Expected / Passing Condition | Actual Observed Result | Verdict |
| --- | --- | --- | --- |
| `2e19938e` F001 (`archived_readbacks.py`) | Historical/archived pilot operands without bound verified native owner are refused unconditionally regardless of `'attention_setting' in recorded` | CP1 & CP2 both `REFUSED` (`Unbound verified native business or terminal owner`) | **PASS** |
| `2e19938e` F002 (`matrix_binding.py`) | `target_dense_timing_matrix.py` accepts genuine `dense_te` cases and refuses unbound allowlisted recorder, unfrozen verifier bytes, and rebound business vs frozen owner | All 4 cases (`dense_te_cp1`, `dense_te_cp1_s4096_pp4`, `dense_te_cp2`, `dense_te_cp2_s4096_pp4`) accepted genuine and `REFUSED` all 3 mutations | **PASS** |
| `2e19938e` F003 (`test_release_types.py`) | `context_operands.require_release()` rejects malformed owner types (`'false'`, `1`, `False`, non-dict `terminal`) | CP1 & CP2 returned `unverified` on all malformed owner fields | **PASS** |
| `2e19938e` F004 (`path_cli.py`, `unreadable_release.py`, Py3.12 & Py3.10) | Looping aggregate symlink and `mode 000` argument files surface as per-case `cpu_arguments: null` diagnostics without crashing sibling cases | Both Py3.12.13 & Py3.10.6: looping aggregate -> `child path nonnull False` + diagnostic + intact sibling; `mode 000` -> `ValueError` from `bound_arguments()`, `null True`, intact sibling exact | **PASS** |
| `2e19938e` F005 (`scope_label.py`) | Deterministic fit-screen receipt uses distinct deterministic numerical scope label, never `'Memory fit screen only'` | CP1 & CP2 deterministic scope `'Two-step deterministic numerical fit screen (sampled strict ranks); not formal fifteen-step qualification'`; marked/default stays `'Memory fit screen only'` | **PASS** |
| Fresh 8-process BF16 Gloo wire proof + post-cleanup mutations (`wire_e2e.py`) | Full wire proof succeeds with 11,520 timed block reads, 40 wire refusals, and 82 post-cleanup mutations refused | `blocks=11520, refusals=40, qualification_sha256=67bce4af..., result=5770dbec115fefb032c4bb122cfbd85e73ec0bff573372ed962d799786365d48`; 82/82 post-cleanup mutations refused | **PASS** |
| Cross-Python swap/stage/cost refusal matrix (`swap_matrix.py`, Py3.12 & Py3.10) | All 1,560 swaps + `last_stage=True` + combined 2-slot/1-slot + 10 invalid costs refused; 3 signed deltas accepted | Identical PASS on both Py3.12.13 and Py3.10.6 | **PASS** |
| Plan parity (`plans`, Py3.12 vs Py3.10 + `badplans.py`) | All 6 plan modes byte-identical across Py3.12 & Py3.10; invalid flag combinations refused | 6/6 byte-identical across Py3.12 & Py3.10; `badplans.py` all refused | **PASS** |
| Committed release readbacks (`committed-releases`) | Historical Nov 25 CP1/CP2 formal, Nov 25 CP2 pilot, Nov 26 PP4 CP1/CP2, and `c8026c8` `mp1128a` CP1/CP2 all remain readable and consistent | All committed release readbacks PASS | **PASS** |
| Focus + extra unit suites (`focus` + `extra`) | All new regressions and case/timing/readiness suites pass | `focus`: **9 passed**; `extra`: **245 passed** | **PASS** |
| Isolated ten-suite JUnit parity vs `26d8ec44/verification/before.xml` (`444 / 8 / 17`) | Zero lost/changed/new non-passing tests; all deterministic-qualification tests pass | **510 passed, 8 failed, 17 errors** (`added=66, lost=0, changed=0, new_nonpass=0`, `25/25 screen-v4` legacy baseline identical) | **PASS** (regression parity; see Legacy Note) |
| Repo hygiene & historical freeze (`hygiene`) | All 43 touched files `0644`, `git diff --check` clean, `overlap 0`, `long_fit_pilot2.json` unchanged | `43/43 mode 0644`, `git diff --check` clean, `overlap 0`, `long_fit_pilot2.json` SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3` | **PASS** |

## Observations, Closure Decision, and Verification Limits

1. **Review closure rationale**: Rounds 4 (`061f30fc`) and 5 (`2e19938e`) both reached **0 P0, 0 P1**; the 5 remaining P2/P3 items (`2e19938e` `F001–F005`) were fixed directly and verified against all 5 exact review reproducers, fresh 8-process BF16 Gloo wire proof, cross-Python plan/swap matrices, and full 10-suite JUnit parity. Stopping review iteration here avoids tooling-polish drift and unblocks H800 execution and Ticket 05 Slice A.
2. **Legacy `screen-v4` 25 non-passing nodes**: Identical to `before.xml` (`444 / 8 / 17` -> `510 / 8 / 17`, `lost=0, changed=0, new_nonpass=0`); these 8 failures and 17 setup errors reflect pre-existing frozen `screen-v4` source hashes and a legacy expectation predating the 2026-11-26 rung.
3. **Explicit deferral (`CP1 returned_loss`)**: Unmarked CP1 `returned_loss` formal-qualification enforcement remains explicitly deferred to Ticket 06 (`tickets/06-long-te-control.md:34-38`), confirmed non-finding in `2e19938e/review.md`.
4. **Verification limits (CPU-only)**: All checks above ran with `CUDA_VISIBLE_DEVICES=''` and simulated device properties where applicable. Physical H800 execution of `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det` (`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`), exact bitwise replay across all sampled strict ranks, and Issue I003 closure remain **NOT RUN** here and will be executed on H800 after `mp1128b` completes and `cp2-deterministic-qual` is merged into `trace-fidelity-cp2-consolidation`.
