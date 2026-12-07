# Ticket09 current Dense preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Added native dataloader-flags pre-submission refusal after the actual Dense failure; final stable-source preparation suite passes24/24. |
| 2026-12-07 | Independent review found and fixed F1 artifact lifecycle verification;17 focused checks now pass, and lead resealed the unexecuted plans/budgets. |
| 2026-12-07 | Completed the independent fresh Dense preparation slice: 11 new checks and 479 existing checks passed; all four source/test files frozen for lead integration; nine historical evidence files unchanged. |

## Scope and diagnosis

This is preparation work after the completed D1 capture/comparator slice. D1 remains at repair round 1; its historical Qwen Q6 FAIL is preserved. The lead explicitly assigned the Dense source/prerequisite area of `target_dense_timing_matrix.py`, new preparation producer/worker/tests, and this report. This slice does not call other agents, edit the shared progress record, modify the registry/native submitter/native identity tests, commit, or submit GPU/cloud work.

The old Dense prerequisite hardcoded `target_dense_timing_fit_business_20261119zzdj_rank{rank}.json` and `target_dense_trace_admission_20261119do.json`. Those captures contain 140/180 coarse records, while current full-work capture requires 160/200 after retaining both optimizer resets and the actual update. Before this change, the actual prerequisite call failed with `ValueError: get_batch fit not qualified for rank 0`. It was a dependency on stale preparation, not evidence that the current capture should drop work.

Reproduction (run in the shared consolidation worktree):

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python - <<'PY'
import target_dense_timing_matrix as timing
print(timing.prerequisites(timing.source_paths('dense'), 'dense'))
PY
```

The original failure log is `/data/ycfeng/tmp/ticket09-dense-preparation-20261207/historical_prerequisites_red.log`. Historical input digests were saved before editing in `historical_sha256.json` in the same directory.

## Implementation and consumption

- `tests/integration/megatron_fidelity/target_dense_timing_matrix.py`: extract the existing Dense operand/readiness checks and pre-capture source inventory; replace only Dense's historical fit/admission dependency with the explicit consumed `target_dense_preparation.json` record. Existing original native operands, immutable target checks, and readiness harness-drift reporting remain the basis for preparation. The consumer refuses missing/stale/incomplete preparation and still requires `admission_capture_is_current=True`.
- `tests/integration/megatron_fidelity/prepare_target_dense_timing.py`: derive repetition-0 `on` and `on_nvtx` directly from `rank_commands`, for every rank and the complete 15-step workload. Bind the actual capture/CMD sources, original operand records, imported preparation/analyzer/simulator code, and simulator configuration/profile files. Verify terminal released fit owners, capture artifacts, source identities and all-rank membership before using the existing `analyze_admission` for actual simulator samples 5–14. Publish the marker admission report and consumed preparation record exclusively. The record explicitly keeps `formal_accuracy_passed=False`.
- `tests/integration/megatron_fidelity/run_target_dense_preparation.py`: run the selected commands through the existing `run_commands` and `validate_capture`, retain all original work/count refusals, and return a nonzero status if source identity changes during execution.
- `tests/unit_tests/profiler/test_target_dense_preparation.py`: exercise the real capture validator, real serializer, existing executor dry-run, live-release validation with a synthetic platform reader, and actual analytical simulator subprocesses. Only the GPU child and live platform are replaced with CPU fixtures.

The current-source plan probe observed 1,752 source/input pins, two rank-0 commands with 160 coarse records each, and no old fit/admission pins. Current rank-2/3 plans require 200 coarse records per timed mode. Every measured step retains three `optimizer_step` records and one actual optimizer update.

The producer emits four plan objects without publishing their final plan paths, so the existing exclusive publisher in `submit_target_native_timing.execute` owns that step. Its existing `worker_entry` and `release` arguments select this worker and release callback; no second platform executor or submission flag was introduced. A future authorized execution must pass the existing staged budget, GPU accounting, isolation and release gates. The plan uses the already-supported `operand_diagnostic` stage with rank-specific allocation identifiers; this report does not grant or fabricate a budget approval.

Plan-only interface:

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  tests/integration/megatron_fidelity/prepare_target_dense_timing.py plan \
  --marker CURRENT_MARKER --task CURRENT_TASK
```

After the lead has executed and released each actual rank through the existing executor, run the CPU admission where the cloud capture paths are accessible:

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  tests/integration/megatron_fidelity/prepare_target_dense_timing.py admission \
  --marker CURRENT_MARKER --task CURRENT_TASK --output-directory NEW_ADMISSION_DIRECTORY
```

`CURRENT_TASK/target_dense_preparation.json` is then consumed by actual Dense `source_paths` and `prerequisites`; no historical record is rewritten or silently substituted. Reusing an already-published preparation record is refused to preserve frozen inputs.

## Verification

Environment: shared worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`; `/data/ycfeng/envs/megatron-core020-cu130/bin/python`; Python 3.12.13, pytest 8.4.1, torch 2.11.0+cu130. CUDA is hidden during every verification command. Logs and temporary synthetic inputs are under `/data/ycfeng/tmp/ticket09-dense-preparation-20261207`; the completed lead scratch `/data/ycfeng/tmp/trace-fidelity-q6-20261207` is not used.

The first new-fixture run returned 8 passed / 3 failed in 40.51 s: the fixture supplied `sub_operations` twice to the production formatter. The second returned 7 passed / 4 failed in 40.46 s: after removing that duplicate, the raw PP validator exposed the fixture's nonzero initial PP batch. The fixture now uses the production zero-origin PP sequence. Neither failure justified changing production validation or the simulator. Earlier fault cases already retained missing-reset, optimizer-update-count and truncated-window refusals. The source-drift fixture additionally requires both commands to pass capture validation before the worker refuses its final changed source identity.

The third seam run returned 10 passed / 1 failed in 46.97 s. The remaining fixture used a serial PP order but labelled it `steady`, which invoked fused send/receive semantics and correctly deadlocked in the actual scheduler. Aligning that synthetic serial schedule with warmup/cooldown labels resolved the failure without any engine or production-validator change. A direct rerun of the all-rank admission test passed in 18.90 s.

Final commands:

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
  tests/unit_tests/profiler/test_target_dense_preparation.py \
  --basetemp=/data/ycfeng/tmp/ticket09-dense-preparation-20261207/pytest-final \
  > /data/ycfeng/tmp/ticket09-dense-preparation-20261207/pytest-final.log 2>&1

CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
  tests/unit_tests/profiler/test_target_dense_timing_matrix.py \
  tests/unit_tests/profiler/test_target_timing_cases.py \
  tests/unit_tests/performance/test_target_dense_q6_pipeline.py \
  --basetemp=/data/ycfeng/tmp/ticket09-dense-preparation-20261207/pytest-affected \
  > /data/ycfeng/tmp/ticket09-dense-preparation-20261207/pytest-affected.log 2>&1
```

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| New preparation suite | Plan/CLI/executor/capture/release/consumer and refusal checks pass | 11 passed in 50.59 s | PASS |
| Three affected existing suites | No regressions | 479 passed, 19 existing warnings in 39.00 s | PASS |
| Full capture window and work | All four ranks, both selected modes, 15 steps; 10 measured steps; one actual optimizer update | Validated by real `run_commands`/`validate_capture` and `capture_samples` | PASS |
| Simulator intake | Actual subprocess for every ordinal 5–14, every rank; all three optimizer records retained | 10 completed simulations, no admission failures; every rank has optimizer batches `[0, 1, 2]`, three distinct UIDs and unmodified 1 ms fixture durations | PASS |
| Matrix consumer | Explicit new record consumed; current capture required | Current evidence returns `admission_capture_is_current=True`; stale capture and changed admission bytes refuse | PASS |
| Work/source refusals | Missing reset, update count changed to 3, truncated capture, empty profile, source drift and unreleased/restarted owner refuse | Nonzero worker status / release or consumer exception; no valid preparation published | PASS |
| Historical integrity | Four old business files, four old submission files, old admission retain original bytes | SHA-256 equal for 9/9 files | PASS |
| Source freeze | Four owned code/test files unchanged after stable notification | `source-stable.json` rechecked equal | PASS |
| Syntax/whitespace | Parse all four files; no matrix diff whitespace errors | AST parse and `git diff --check` passed | PASS |

The successful synthetic admission produces 32.36 ms for each sample, with no native actual time (`actual_ms=None`); absolute and relative timing errors are not calculated. This value is a fixture result, not a hardware prediction acceptance claim. The last consumer fault injection deliberately removes one admission sample after validating the successful ten-sample result and verifies the changed digest is refused. Therefore the final test scratch contains an intentionally invalid admission JSON alongside all ten completed simulator outputs; it must not be reused as production preparation.

Intermediate pytest logs are `pytest-first.log`, `pytest-second.log`, `pytest-seam.log`, and `pytest-admission.log` under the same scratch directory. The first and second commands use the new suite with the corresponding `--basetemp=.../pytest-first` and `.../pytest-second`. The seam command additionally used `-k 'actual_all_rank or profile or source_drift or release_requires'`; pytest selected the whole suite through the `profiler` node keyword. The direct admission command selected `test_target_dense_preparation.py::test_actual_all_rank_admission_is_consumed_with_current_capture_gate` with `--basetemp=.../pytest-admission`.

A read-only `check-progress` self-check found D1–D7 clear and no S1–S6 defect for this slice. The only route is to hand the frozen sources and results to the lead; formal Ticket09/GPU/fidelity criteria remain open. No shared progress record was edited.

## Limits and remaining execution

CPU fixtures test the current 15-step/four-rank preparation and actual simulator-consumption contract. Synthetic 1 ms command durations and synthetic profile bytes are not GPU timings, Nsight validation, replay-numerical evidence, or a Q6 fidelity result. Native actual times are intentionally absent from simulator admission; no error percentage or GPU performance conclusion is inferred.

The lead must still freeze the combined sources, obtain staged preparation admission, execute actual rank-0/1/2/3 `on` and `on_nvtx` windows on GPU, verify their live terminal/release and immutable capture artifacts, run the ten actual-capture CPU simulator samples, and consume the resulting current-source preparation record before native/formal timing. Existing original operand qualification is reused; this slice does not claim those future runs completed. No additional D1 performance repair was made.


## Independent review correction

The initial11-test software result did not prove post-release artifact closure. Independent review reproduced acceptance of changed capture and simulator files (F1/P2). The producer now reuses timing.verify_hashes at released_fit, admission publication and preparation consumption; it also checks each sample simulation_sha256. Missing or changed bytes are rejected. The updated suite passed17 tests in162.14s, including the existing actual four-rank, ten-sample analytical simulator path. Full commands, lifecycle fault injections and remaining synthetic/GPU limits are recorded in review_2026-12-07_dense_preparation.md.

Lead subsequently regenerated all four still-unexecuted Dense plans and their exact resource budgets;4/4 current staged admissions and48/48 active B.4 source pins passed. The existing105-minute diagnostic cap is not a measured formal bound. See test_report_2026-12-07_dense_resource_admission.md for final digests. Ticket09 remains open for actual GPU preparation, strict/timing matrices and fidelity.


## Native dataloader flags: CPU refusal and stable-source verification

The actual owner exp-1207-145004-649655 failed before training because native1115fk audit lacks dataloader_flags and qualification1115fo lacks dataloader_flags_sent. Its attempt0 is consumed and its original plan/receipt/business remain unchanged. The original qualification is no longer a valid input for the current strict consumer. The earlier paragraph saying no native regeneration was required is superseded by this actual failure and test_report_2026-12-07_dense_preparation_failure_rca.md.

prepare_target_dense_timing now validates the qualification's actual sent bits using the existing target_dataloader_flags.bits in both prepare_plan and check_plan, before GPU executor entry. It adds no default flags, synthetic production data, old-report rewrite or strict-replay bypass. Seven new regressions cover missing/invalid flags, actual historical-input refusal and existing-plan recheck. Positive fixture flags are explicitly synthetic and are written only into temporary copies of four original JSON files. Fresh native capture, full CPU qualification and binding both planner and child to the same fresh inputs remain required.

The first full24-node run returned23PASS/1FAIL in143.78s because concurrent mount edits changed the source-pinned executor while the admission test ran. Independent review identified the exact one-file mismatch; original evidence remains /data/ycfeng/tmp/dense-native-flags-preflight-20261207.{log,junit.xml}. No error assertion or source gate was weakened.

After all three production slices froze, the same entire file passed **24/24 in159.13s,exit0**. Environment: Python3.12.13,Torch2.11.0+cu130,CUDA hidden,no conda activation; one OMP/MKL/OpenBLAS thread; working directory trace-fidelity-cp2-consolidation. Exact command:

```bash
export TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_preparation.py -q --basetemp=/data/ycfeng/tmp/dense-native-flags-stable-20261207/fixtures --junitxml=/data/ycfeng/tmp/dense-native-flags-stable-20261207/junit.xml > /data/ycfeng/tmp/dense-native-flags-stable-20261207/pytest.log 2>&1
```

This closes the independent review's stable-source verification P2 only. The guard verifies input refusal and synthetic lifecycle behavior, not actual fresh operands, GPU preparation or 5%/10% fidelity. No new timing pair exists; absolute/relative errors are not applicable. Actual non-overlap CPU qualifier closure remains15/15original hashes. The separately maintained drift JSON records broad-manifest changes truthfully.
