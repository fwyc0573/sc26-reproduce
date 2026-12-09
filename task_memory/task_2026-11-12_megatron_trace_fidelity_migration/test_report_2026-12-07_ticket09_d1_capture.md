# Ticket09 D1 capture identity and CPU collective-hook diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-09 | Located repeated event checks in every measured rank-one command completion. |
| 2026-12-07 | Reproduced the lead’s 21 integration failures, corrected only the failing count/call-contract/source-pin fixtures, and added four real capture-to-consumer grouping regressions; 479 tests passed. Corrected internal assignment attribution. |
| 2026-12-07 | Completed the explicitly assigned downstream count/scalar integration: 80 focused tests and a 55-test capture rerun passed; preserved Parfit allocation edits, historical failures and the single D1 production repair round. |
| 2026-12-07 | Completed one production identity repair round, 55 focused tests, 16 pinned-target CPU capture cases and before/after collective-hook measurements; recorded integration and GPU limits. |
| 2026-12-07 | Recorded the assigned scope, regression reproduction, ranked hypotheses and bounded CPU measurement plan before production repair. |

## Scope and acceptance

The original assignment owns `megatron/profiler/core020_capture.py`, directly affected capture tests and this report, in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. The December 7 lead assignment explicitly expands this slice’s write scope to `target_dense_timing_matrix.py:expected_counts`'s optimizer count, corresponding count/serialization fixtures, and the actual-update selection seams in `compare_native_cmd_activity.py` and `compare_native_event_activity.py` with their focused tests. The remainder of the matrix and registry belong to other owners; B.4 simulator, formal Q6 grouping and native markers remain with their respective owners. This slice’s assignment excludes GPU/cloud operations, commits/pushes, other-agent invocation, CLI reviews and shared progress edits. The lead subsequently expanded the write scope to the actual failing integration fixtures in `test_target_timing_cases.py` and `test_target_dense_q6_pipeline.py`, plus a direct `capture_samples` consumer regression. The lead retains ownership of production Q6 grouping and source-manifest freeze. No further production performance repair is included; D1 remains at repair round 1.

Read the current `requirements.md` D1, `plan.md` Wave 1/source ownership, `tickets/09-legacy-non-overlap-simulation.md`, the latest shared progress entry, and the historical `test_report_2026-11-20_target_qwen_formal_q6.md` RCA at lines 679–694. Historical Qwen Q6 remains **FAIL**; historical `active_on_nvtx` remains **240/240 NOT_RUN**. CPU implementation does not revise those results or establish the 5% compute / 10% step criteria.

Local plan: reproduce the missing compute UID at the installed capture → real CMD serialization → real active converter seam; repair its cause in at most two D1 production repair rounds; verify work, mode/window identity and error propagation; measure the existing collective hook on CPU; record integration and GPU verification limits. Dependency: reproduction → repair → regression checks, with CPU overhead diagnosis independent of the identity change. No shared task records will be edited.

Acceptance for this slice: every measured reset's emitted compute UID has a corresponding complete trace record; zeroing and optimizer update still execute once; `on` and `on_nvtx` retain the same work; genuine missing identities still fail conversion; warmup/non-timed modes remain distinct; CPU cost is reported as CPU evidence only.

## Environment and reproduction

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130, pytest 8.4.1. No conda activation is used.
- Host `python` is absent; host `python3` is available. All substantive checks use the explicit interpreter above.
- New regression: `tests/unit_tests/profiler/test_core020_capture_identity.py`. It executes the production `CoarseCapture` class (AST loading avoids importing GPU-dependent native scaffolding), real CMD entry/exit/phase labels/serialization, and the unchanged production `build_active_compute_trace.convert_trace`. Native workload plumbing and CUDA events/NVTX are CPU fixtures; generated kernel intervals are synthetic identity witnesses, not measured GPU durations. Reset uses real CPU tensor `zero_`; optimizer work mutates a real CPU tensor.

Reproduction command, before production changes:

```sh
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache tests/unit_tests/profiler/test_core020_capture_identity.py::test_installed_resets_retain_compute_identity_in_complete_trace
```

Expected before repair: the converter refuses the compute identities emitted by `model.zero_grad_buffer()` and `optimizer.zero_grad()` because only the final update CMD is serialized. Observed: **FAIL**, `1 failed in 1.97s`, exact production exception `ValueError: Compute commands are absent from the complete profiler trace` at `build_active_compute_trace.py:52`. One preceding fixture setup trial failed with missing `layers` binding before reaching the scenario; supplying the required alias scaffolding fixed the fixture without a production change. Only the second trial is the historical-bug reproduction.

## Ranked hypotheses recorded before repair/measurement

1. **Missing CMD lifecycle:** `observed()` creates a fresh `command(name).phase_range(phase)` but never enters/exits that command. Prediction: recording compute observations through the existing `operation()` lifecycle will put every reset UID in the complete trace and allow the real converter to preserve all three optimizer compute records. Installing reset wrappers in both timed modes will retain identical work and command counts across `on` and `on_nvtx`.
2. **Repeated Python reflection/metadata:** `parallel_collective()` binds the native signature for every call, then the CMD decorator reparses the synthetic transport's signature and formats metadata for every sub-op. Prediction: a real-CMD CPU microbenchmark with a no-op transport will show cost increasing with 388/576/909/933 calls, and profiling will expose repeated reflection/binding/formatting.
3. **CUDA instrumentation/synchronization:** historical fake-on inflation may predominantly involve CUDA event allocation/recording, sub-op synchronization and host/device dispatch interaction. Prediction: CPU-only hook time will not establish the historical approximately +280 ms GPU-run delta; any remaining attribution needs matched GPU measurements. CPU results cannot rule this hypothesis in or out.

## Bounded CPU measurement method

Temporary script: `/data/ycfeng/tmp/ticket09-d1-capture-20261207/measure_collective.py`. It executes the real capture `parallel_collective`, real CMD decorator and serialization, with only a two-member group resolver, process-group membership, no-op transport returning the exact original work sentinel, CPU clock (`CMD(use_cuda=False)`) and no-op `cuda.synchronize` fixtures. It asserts one underlying call per hook call and exact retained sub-op counts. Four paths: direct transport, inactive hook, timed hook and scaling-mode metadata-only hook. Each count receives 3 warmup batches and 21 interleaved measured batches. A separate cProfile batch of 933 metadata calls diagnoses Python call costs; profiler-inflated times are kept separate from unprofiled timings. CPU measurements exclude CUDA events, NVTX, distributed execution and replay I/O.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/ticket09-d1-capture-20261207/measure_collective.py --output /data/ycfeng/tmp/ticket09-d1-capture-20261207/collective_before.json
```

## Production repair and changed paths

**D1 production repair rounds: 1 of 2.** The cause is confirmed: phase-only reset observation produced compute UIDs without the lifecycle that serializes them. In `CoarseCapture.installed()`, `model.zero_grad_buffer()` and `optimizer.zero_grad()` now use the existing `timed()` → `operation()` wrapper in every mode. `operation()` already owns current-command restoration, compute NVTX, timing validation, CMD serialization and business-command recording. No new timing path, command category, fallback, error suppression, duration adjustment or extra optimizer update is introduced. `observed()` remains used for phase-only communication observation.

Both reset operations execute in their original order before forward, each with its own real CMD identity. A single supported model chunk therefore emits **3 `optimizer_step` records per measured timed step**, ordered buffer reset, optimizer reset, actual update. Their batch IDs are sequential; reset state is `None` and actual update state is `finalize`. `optimizer_count` remains **1**. `on` and `on_nvtx` retain the same work. Warmup still runs actual work but emits no measured command; `off` and `nvtx` emit no timing records. A reset that launches no GPU compute still has a real measured CMD; the converter can project its duration to zero using its compute scope without omitting the work or identity.

Owned persistent changes:

| Path | Change and purpose |
| --- | --- |
| `megatron/profiler/core020_capture.py` | Reuse existing full CMD lifecycle for both resets in all modes; production diff is confined to reset installation. |
| `tests/unit_tests/profiler/test_core020_capture_identity.py` | Seven regression cases across the actual installed capture → real CMD → unchanged converter seam, mode/window accounting and failure restoration. |
| `tests/integration/megatron_fidelity/probe_target_capture.py` | Update the directly affected CPU capture probe to expect 3 optimizer compute records; select the final update record for its scalar-collective assertion. |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | Only `expected_counts`'s coarse `optimizer_step` literal changes from 1 to 3. |
| `tests/integration/megatron_fidelity/compare_native_cmd_activity.py` | Select the last optimizer command (the actual update) and bind communication phases to its exact UID. |
| `tests/integration/megatron_fidelity/compare_native_event_activity.py` | Select the actual update; retain the existing UID-bound event/synchronization checks. |
| `tests/unit_tests/profiler/test_target_dense_timing_matrix.py` | Focused count/serialization/analysis fixture updates; native-import isolation in the CPU producer fixture; current capture/CMD pins in the native-receipt fixture before plan freeze. Parfit's allocation edits are preserved. |
| `tests/unit_tests/profiler/test_target_timing_cases.py` | Correct the 17 failing Qwen/CP1 count expectations for the two retained reset records per measured step. |
| `tests/unit_tests/performance/test_target_dense_q6_pipeline.py` | Match the explicit Dense `case` call contract and exercise real capture serialization through `capture_samples` for three optimizer records per step. |
| `tests/unit_tests/profiler/test_native_cmd_activity.py` | Single-update and reset-prefixed scalar fixtures; wrong-command UID and existing boundary refusals. |
| `tests/unit_tests/profiler/test_native_event_activity.py` | Exercise both scalar fixture forms and retain missing/ambiguous/wrong-UID refusals. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket09_d1_capture.md` | This independent report, including original FAIL, measurements, scope checkpoint and remaining integration/GPU work. |

Unrelated concurrent source/test changes in the shared worktree were observed and preserved. No shared requirements, plan, progress, summary or ticket was changed.

## Verification commands and observed results

Focused regression command:

```sh
CUDA_VISIBLE_DEVICES='' /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache tests/unit_tests/profiler/test_core020_capture_identity.py tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_native_compute_scopes.py
```

Observed: **PASS, 55 passed in 3.06s**, including 7 new identity/mode/failure cases and 48 existing checks. Expected and observed acceptance evidence:

- Original identity reproducer passes after repair. Three reset/update compute activities retain three distinct matching trace UIDs and three matching business-command trace strings; batch IDs are `[0, 1, 2]`, states are `[None, None, "finalize"]` and actual update count is 1.
- Both CPU tensors are actually zeroed and the update tensor actually changes from 1 to 2. All function return identities, wrapper restoration and active-command cleanup are checked.
- The synthetic activity fixture projects 0.25 ms for each of the three commands, 0.75 ms total, preserving all three records. These values are test inputs, **not measurements**. Removing the first compute command still raises the original absent-compute error, proving strict conversion is unchanged.
- Four mode/window checks execute both warmup and measured steps. `on`/`on_nvtx` produce three measured records; `off`/`nvtx` produce none. Work and update counts are identical. Both reset failure injections propagate `RuntimeError("reset failed")` and restore wrappers, current sample, current command and NVTX stack.
- The first post-repair run had the main identity regression passing but two mode cases failing because the synthetic activity fixture treated the warmup sample NVTX range as a compute range. Restricting synthetic activity emission to an actual active compute range corrected that fixture. No second production repair was made.

Pinned-target CPU capture command:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/ticket09-d1-capture-20261207/native_capture_probe.json > /data/ycfeng/tmp/ticket09-d1-capture-20261207/native_capture_probe.log 2>&1
```

Observed: **PASS**, `TARGET_CAPTURE_CPU_PASS 16`; JSON has `execution_completed=true`, `passed=true`, 16 cases. This runs the pinned native forward/loss/backward and P2P public callers with the probe's CPU workload/transport and CUDA fixtures. Every case records forward=4, backward=4, optimizer update=1, native P2P fixture calls=6. Timed cases have 16 coarse records at stage 0 / 20 at stage 1, including 3 optimizer records, plus 8 PP records. Non-timed cases have no timing records. Both overlap-observation settings pass, including hook restoration. The only log warnings were optional `absl.logging` absence, experimental `MimoModelConfig` and deprecated CUDA graph full scope; no runtime failure was observed.

Post-repair CPU overhead command:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/ticket09-d1-capture-20261207/measure_collective.py --output /data/ycfeng/tmp/ticket09-d1-capture-20261207/collective_after.json > /data/ycfeng/tmp/ticket09-d1-capture-20261207/collective_after.log
```

Both benchmark runs pass the exact transport-call, Work identity and sub-op-count assertions. The identity repair intentionally leaves `parallel_collective()` and CMD instrumentation unchanged; before/after timings test that existing path and **make no performance improvement claim**. Host: `kun-workspace-vgen2`, x86_64, Intel Xeon Gold 6330 at 2.00 GHz; Linux 5.10.25-nvidia-gpu, glibc 2.35. No CPU affinity or frequency isolation was applied, and other agents were active on the host.

| Calls per batch | Path | Before median ms | After median ms | After min..max ms |
| --- | --- | ---: | ---: | ---: |
| 388 | direct | 0.092829 | 0.090195 | 0.086032..0.104311 |
| 388 | inactive | 0.334745 | 0.341561 | 0.327352..0.371406 |
| 388 | timed | 23.090929 | 23.047159 | 22.908834..24.245882 |
| 388 | metadata | 23.914155 | 23.973452 | 23.706238..25.334512 |
| 576 | direct | 0.122460 | 0.123464 | 0.118967..0.144918 |
| 576 | inactive | 0.484877 | 0.494712 | 0.474234..0.534369 |
| 576 | timed | 34.184488 | 34.260804 | 34.021861..36.081422 |
| 576 | metadata | 35.401801 | 35.518926 | 35.294641..36.356831 |
| 909 | direct | 0.173350 | 0.195738 | 0.173158..0.353277 |
| 909 | inactive | 0.746944 | 0.767974 | 0.735805..0.875263 |
| 909 | timed | 53.916394 | 55.105079 | 53.715633..58.073475 |
| 909 | metadata | 55.969104 | 57.020585 | 56.338694..86.050321 |
| 933 | direct | 0.174838 | 0.191323 | 0.173632..0.207305 |
| 933 | inactive | 0.767509 | 0.766823 | 0.753891..0.923171 |
| 933 | timed | 55.175098 | 56.021552 | 54.758120..57.183434 |
| 933 | metadata | 57.307078 | 58.210938 | 57.110151..59.030875 |

**Observed CPU diagnosis:** metadata hook time grows with call count, from 23.914155 ms for 388 calls to 57.307078 ms for 933 calls before repair. A directly measured batch of 576 hooks costs 35.401801 ms versus 0.122460 ms direct transport: 35.279341 ms of host instrumentation above that fixture's direct baseline. At 933 calls the before-repair metadata cost is 61.422377 microseconds per call including batch-level CMD overhead. After repair, 933-call metadata median is 58.210938 ms, within the noisy host measurement regime; this is not evidence of an improvement or a GPU regression.

A separate profiled 933-call metadata batch records **934 `inspect.signature` calls** (933 inside `CMD.get_trace_decorator` plus one wrapper-construction call), **1,866 `Signature.bind` calls**, **1,866 `apply_defaults` calls**, and 933 formatted sub-operations. Before-repair cProfile cumulative times: signature 0.061 s, binding 0.037 s, total batch 0.173 s. After-repair: signature 0.064 s, binding 0.038 s, total batch 0.179 s. Those are **profiler-perturbed CPU times** and must not be added to or substituted for the unprofiled medians. The 934/1,866 counts directly confirm hypothesis 2's repeated reflection and double binding. The native signature is already cached in `parallel_collective()`; the synthetic transport's signature is reconstructed inside CMD on every recorded call.

**Inference and limit:** repeated Python reflection/binding/formatting is a measurable host contributor. The no-op, single-primitive CPU scenario does not reproduce the mixed 909–933 GPU-run sub-ops, fake runtime, replay, CUDA events, synchronization or full Qwen scheduling. It cannot assign a fraction of the historical ~280 ms delta, prove GPU impact or justify subtracting/rescaling any duration. No hook optimization is shipped on this evidence. Any later reflection optimization should be implemented at the existing CMD decorator once, preserve exact metadata/transport/Work semantics, and obtain matched CPU plus GPU evidence within the remaining D1 repair budget.

The raw JSON files retain every one of the 21 measured batches per path/count. The script and raw logs remain under the exact `/data/ycfeng/tmp/ticket09-d1-capture-20261207/` paths above. Selected metrics, profile counts, original failure and commands are retained here.

## Downstream count and scalar integration — December 7 follow-up

The new assignment is complete within the explicitly expanded scope. Both production `compare()` call sites pass the complete `sample["commands"]` list into their scalar attribution function. Selecting the first `optimizer_step` therefore selects the buffer reset, which has no optimizer scalar sub-operations. The installed capture and pinned-target probe establish the native order: buffer reset, optimizer reset, actual update. Both consumers now select the final optimizer command, preserving the prior single-update fixture as well. CMD attribution now uses the selected command's `cmd_uid` for its communication phases, matching event attribution's existing identity rule. No reset is removed from samples, traces or totals, and no duration or synchronization boundary is adjusted.

`expected_counts()` now expects three optimizer records in each measured timed step. The only matrix production edit is this literal. The direct count regression covers all ranks, all four modes and all five supported one-chunk Phase M cases: `dense`, `expert_replicas`, `tensor_parallel`, `dense_overlap`, `expert_replicas_overlap`. Native bucket layouts for the two overlap cases are CPU fixtures. For Dense, the ten measured steps contain 160/200 coarse records and 240/280 raw records at the first/last stage; PP remains 80 per rank/run. Across 48 Dense matrix rows, the coarse total becomes 4,320 and PP remains 1,920. `optimizer_count` remains one in every warmup and measured sample.

The CPU CMD serialization fixture preserves 30 optimizer records with sequential batch IDs and 30 unique UIDs over ten measured steps, in both `on` and `on_nvtx`. Removing the first reset from raw trace still raises `Raw coarse/PP trace counts changed`; removing it from business commands raises `Per-step coarse command counts changed`; changing actual `optimizer_count` to 3 raises `Fake work counts changed`. The unchanged active converter still rejects a genuinely missing compute UID in the original installed-capture regression.

The released-baseline comparison still loads original `d7c1fba` source. It explicitly asserts the historical optimizer count was one, adjusts only the copied in-memory expected counts by the two newly recorded resets, and compares the remaining logical rows exactly. No historical artifact is rewritten. The existing projected-total fixture moves from synthetic 17 ms to 19 ms because it now retains two extra synthetic 1 ms reset records; these are fixture values, not timing measurements.

### Red loop and fixture diagnosis

```sh
CUDA_VISIBLE_DEVICES='' /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py -k 'mode_specific_counts or order_and_separate_outputs or single_chunk_optimizer_record_counts or optimizer_reset_serialization or scalar_wait or scalar_refuses or event_wait' > /data/ycfeng/tmp/ticket09-d1-capture-20261207/downstream_red.log 2>&1
```

Before downstream production edits: **24 failed, 35 passed, 212 deselected in 9.23s**. Of these, 22 are contract failures: 19 count/aggregate assertions, both reset-prefixed scalar success tests, and CMD's wrong-command phase test. Two serialization tests stopped before their assertions because the existing full-module CPU fixture imports local legacy Megatron training and hits `ImportError: cannot import name 'get_forward_backward_func' from partially initialized module 'megatron.core.pipeline_parallel'`. These two failures are fixture/runtime evidence, not additional identity reproductions.

After the three narrowly scoped consumer/count edits, the expanded check had **7 failed, 73 passed, 191 deselected in 6.80s**, all seven in that same native-import fixture. The fixture now executes the real `CoarseCapture` class via AST, as the existing capture identity/provenance tests already do. It still executes real production CMD, operation, PP wrapper, serialization and parser; it does not substitute a fake capture implementation. This removes irrelevant native training imports without changing production code.

The next run had **2 failed, 78 passed, 191 deselected in 3.49s**. Both failures were the new negative test's incorrect expected message. With the first raw reset removed, the existing validator establishes its batch origin from the first remaining batch, then rejects the missing record by total counts. The test now asserts that exact refusal; production validation is unchanged. Logs retain both intermediate results at `downstream_green.log` and `downstream_green_fixture_fixed.log` in the same scratch directory. Neither fixture correction consumes another D1 production repair round.

### Final verification

```sh
CUDA_VISIBLE_DEVICES='' /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py -k 'mode_specific_counts or order_and_separate_outputs or single_chunk_optimizer_record_counts or optimizer_reset_serialization or scalar_wait or scalar_refuses or event_wait or logical_rows_match_released or formal_command_identities or formal_business_matches or formal_cmd_off_projection or strict_command_checks_refuse_bad_capture or overlap_fake_capture_counts or overlap_matrix_uses_published or qwen_overlap_matrix_routes' > /data/ycfeng/tmp/ticket09-d1-capture-20261207/downstream_final.log 2>&1
```

Observed: **PASS, 80 passed, 191 deselected in 3.06s**. This includes 60 focused matrix/count/serialization/projection nodes and the complete 20-node CMD/event scalar suites. Both old single-update and new reset-prefixed scalar observations preserve the original queued-compute and synchronization values; missing phase/sync, wrong thread, duplicate event sync and wrong command UID remain refusals. The 191 unselected tests are outside this focused downstream check; no whole-suite PASS is claimed.

The original five-file capture regression command above was rerun under `CUDA_VISIBLE_DEVICES=''`: **PASS, 55 passed in 2.13s**, retained in `/data/ycfeng/tmp/ticket09-d1-capture-20261207/capture_regression_final.log`. The earlier pinned-target CPU probe JSON was re-inspected: `execution_completed=true`, `passed=true`, 16 cases. It was not rerun after the downstream-only changes. Both retained CPU measurement JSONs still contain 3 warmup batches and 21 measured batches per configuration; the before/after measurements above are unchanged, with no additional performance experiment or optimization in this continuation.

Syntax/whitespace verification: AST parsing passed for all 9 owned Python files; scoped `git diff --check` passed. Pre-continuation snapshots confirm the rest of `target_dense_timing_matrix.py` is byte-identical. Parfit's test suffix beginning at `PHASE_M_CASES` is byte-identical, SHA-256 `33d45377bc0b14bc5c109a715a1fb029b723d3e48132a339f3d187da2bde0268`. The lead's `analyze_target_dense_q6.py:capture_samples` already reads the per-operation width from expected counts; its existing projection test passes with three optimizer records, and this slice did not edit that file.

## Lead integration follow-up — December 7

The lead reported **21 failed, 619 passed, 20 deselected in 55.12s** in `/data/ycfeng/tmp/trace-fidelity-q6-20261207/integrated.log`. A focused run reproduced all 21 failures before this follow-up: **21 failed, 203 deselected in 4.10s**, retained in `/data/ycfeng/tmp/ticket09-d1-capture-20261207/integrated_fixtures_red.log`. The command was the focused command below with the final `or capture_samples_groups_all_three_optimizer_commands` term omitted and `integration-fixtures-red` / `integrated_fixtures_red.log` as its output paths.

The failures were 16 old Qwen coarse/raw-count expectations, one old CP1 coarse-count expectation, three Dense pairing mocks missing the explicit `case` argument, and one synthetic native receipt missing current capture/CMD pins. Qwen timed counts are now coarse 280/360 and raw 440/520 by stage; CP1 coarse counts are 160/200. The pairing mocks explicitly accept and check `case="dense"` for capture, event totals and simulation. The native fixture records real `core020_capture.py` and `cmd.py` SHA-256 pins and includes those files in the matrix sources **before** plan freeze; source validation remains active. The historical v0-to-3 comparison still asserts the original optimizer count was 1. No new production root cause was found or production file changed in this follow-up.

Four new consumer nodes use the real production `CoarseCapture` class and CMD serialization, then call the real `capture_samples`, parser and validator for rank 0 of `dense` / `dense_te_cp1` in `on` / `on_nvtx`. Each verifies ordinals 5–14, exactly three optimizer commands per step, exact business/trace correspondence, sequential optimizer batch IDs 0–29, 30 distinct UIDs and optimizer event totals containing all three records. Actual update accounting remains `optimizer_count=1`; the existing missing-reset and wrong-update-count refusals pass in the full file run. These use CPU timing fixtures and do not measure GPU durations.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=tests/unit_tests/profiler:tests/unit_tests/performance /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache --basetemp=/data/ycfeng/tmp/ticket09-d1-capture-20261207/integration-fixtures-green tests/unit_tests/profiler/test_target_timing_cases.py tests/unit_tests/performance/test_target_dense_q6_pipeline.py -k 'all_rank_commands_counts_order_and_short_socket or dense_te_cp1_uses_only_its_own_inputs_and_full_window or all_rank_sample_pairing_modes_and_failure_preservation or complete_released_attempts_feed_formal_comparison or capture_samples_groups_all_three_optimizer_commands' > /data/ycfeng/tmp/ticket09-d1-capture-20261207/integrated_fixtures_green.log 2>&1
```

Observed: **PASS, 25 passed, 203 deselected in 4.75s**: the original 21 nodes plus four new consumer nodes.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=tests/unit_tests/profiler:tests/unit_tests/performance /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o cache_dir=/data/ycfeng/tmp/ticket09-d1-pytest-cache --basetemp=/data/ycfeng/tmp/ticket09-d1-capture-20261207/integration-files-final tests/unit_tests/profiler/test_target_timing_cases.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py tests/unit_tests/performance/test_target_dense_q6_pipeline.py > /data/ycfeng/tmp/ticket09-d1-capture-20261207/integrated_files_final.log 2>&1
```

Observed: **PASS, 479 passed, 19 warnings in 36.83s**, with no deselection. This covers all tests in the three files, including the legacy helper, producer reset/refusal checks, source-pinned release-to-formal comparison, pairing failure preservation and new consumer grouping. The lead’s entire original integration command was not rerun by this slice; the original 21/619/20 result remains recorded above. Scoped whitespace and AST checks pass. Compared with the pre-follow-up snapshots, `test_target_timing_cases.py` changes only three count assertions; the matrix test file changes only native-fixture source pins and its frozen source list. Its Parfit suffix beginning at `PHASE_M_CASES` is byte-identical to that snapshot (SHA-256 `506857a0f07f79957f735d7c029b41f011d47a6708c590a44adb6ad48b9d0b62`).

The final self-check used the existing checkpoint below: D1–D7 remain clear; S1–S6 show no new defect in this assigned slice. The lead explicitly expanded this slice’s write scope to these fixtures. This slice is complete and stops here; production D1 repair remains round 1, the CPU measurements above are unchanged, and current-source GPU numerical verification remains open.

## Remaining GPU verification

The capture and assigned downstream CPU changes are complete. The whole Ticket09 and formal D1 fidelity gate remain open:

1. **Lead native markers and GPU execution:** refresh source-bound native/fake prerequisites for this producer/consumer change. Run matched native/fake capture with real CUDA events/NVTX and actual Qwen transport/replay. Verify all zero-grad compute activities have exact serialized UIDs, scalar reductions remain attached to the update, all 15 strict replay steps execute, and the full 5-warmup/10-measured/3-repetition matrix is complete. Historical captures retain their original count/source identity and are not current-source evidence.
2. **GPU overhead attribution:** compare matched `off`, `on`, `nvtx`, `on_nvtx` workload/command/sub-op counts and unprofiled host/GPU measurements, retaining real event/synchronization costs. Recheck total/F/B/optimizer <=5% and step <=10%, including no-wait stage 1 and stage-0 `ov<1 ms` cells; retain accepted stage-0 peer-wait failures and same-run physical-boundary evidence. CPU reflection/binding measurements cannot assign or remove the historical ~280 ms inflation.
3. **Historical verdicts:** Qwen Q6 **FAIL**, `tensor_parallel` +12.565%..+19.094% step errors and historical `active_on_nvtx` **240/240 NOT_RUN** remain intact. One of the two allowed D1 production repair rounds has been used; this continuation performs only authorized downstream integration and fixture corrections, with no extra production performance repair.

No GPU/cloud job, external review, other-agent invocation, commit, push or shared progress edit was performed. No debug instrumentation or new fallback was added to production code.

## 1. 规划完成情况

**汇总：** PASS 6｜BLOCKED/FAILED/SKIPPED 0｜TODO 0（仅统计本次授权 slice；Ticket09 和 formal GPU gate 仍未完成）

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 复现并修复 capture identity | PASS | 真实 converter 先出现历史异常，1 轮生产修复后保留全部 3 个 UID。 |
| 原 capture 回归及 pinned-target CPU capture | PASS | 55 tests 重跑通过；此前 16 个 CPU probe 配置及原始 JSON 已核对。 |
| 有边界的 CPU hook 诊断 | PASS | 修复前后各 21 次测量/配置，直接检查 calls、Work 和 sub-op 数量；本轮没有扩展性能工作。 |
| matrix count 与序列化 fixture 集成 | PASS | 5 cases × 4 modes × all ranks；30 个 optimizer UID、实际 update=1、缺失 reset 继续拒绝。 |
| 两个 scalar consumer 集成 | PASS | 完整 20 个 scalar tests 通过；选择实际 update 并核对对应 UID。 |
| 独立报告及交接 | PASS | 80 downstream tests、55 capture tests、fixture 失败和 GPU 边界均已归档。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 原 slice CPU 交付后至本次 downstream 集成完成｜**当前前沿：** 本 slice 已完成；native/source refresh 与 formal GPU 验证归 lead。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | fixture 只覆盖本切片分工的 count/serialization/scalar 边界及 lead 扩展的 integration FAIL；验证完成后停止扩展。 |
| D2 细节反复重试 | CLEAR | 生产 D1 repair 仍为 1；两次 fixture 修正分别解决已观察的 native import 和精确 refusal message。 |
| D3 支线问题修补 | CLEAR | lead 明确扩展本切片写 scope 至 downstream count/scalar 和实际失败的 integration fixtures；未触及其他 owner 的生产逻辑。 |
| D4 可并行任务停滞 | CLEAR | 本切片分工不调用其他 agent；保留已有共享改动，独立 capture 验证与 downstream 检查并行。 |
| D5 超范围镀金 | CLEAR | 未改 capture/hook 生产代码、接口、格式、阈值、性能机制或 lead 的 Q6 grouping。 |
| D6 分析空转 | CLEAR | 实际 call sites 和红灯指向最小修复；完整 80 项验证后交付。 |
| D7 路线违背 | CLEAR | 无 GPU/cloud、commit/push、review 或共享进度修改；历史 FAIL 保留。 |

**文档检查：** S1–S6 均未发现本 slice 的明显文档缺陷；lead 明确扩展本切片写 scope 至 count/scalar 消费点和实际失败的 integration fixtures，报告原有待办已按实际状态更新，未修改共享任务记录。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无；停止扩展 CPU fixture 和性能诊断，本次所需证据已具备。

**接下去的路线：**

1. 交付本 slice 的 capture、count、scalar 修复和精确证据 → 完成标志：55 capture tests、80 downstream tests、既有 16 cases 和 CPU measurements 已归档。
2. lead 刷新 native/source identity 并执行 formal GPU 5/10/3 验证 → 完成标志：全部当前 source 的数值及物理边界要求有真实测量，历史 FAIL 保留。该项不是本次 CPU slice 的完成声明。

## 4. 最值得关注的 3 点

1. 每 measured step 的 3 条 optimizer compute 记录都被保留，实际 optimizer update 仍为 1；缺失 reset 继续拒绝。
2. scalar attribution 已选择真实 update 并绑定相同 UID；共享 matrix 其他代码与 Parfit test suffix 保持原样。
3. CPU 确认 reflection/binding 成本，但没有证明历史 +280 ms GPU-run inflation 的来源或改善；Ticket09 formal gate 仍开放，D1 repair 仍为 1。

Ticket 09 D1: independent NVTX predictions matched all 560 rank-one CMD completion bursts. Repeated segment reads account for 53,200 of 57,048 extra queries per measured TP step and 6,872 of 8,344 for Expert. No corrected hardware timing. [Original comparisons and falsifiable second-round hypothesis](test_report_2026-12-09_rank1_capture_cost.md).
