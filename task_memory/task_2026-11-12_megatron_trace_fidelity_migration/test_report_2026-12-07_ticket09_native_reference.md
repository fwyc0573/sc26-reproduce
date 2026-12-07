# Ticket09 fresh native references and explicit native residual policies

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Separated immutable prerequisite input records from new output task records; verified13 focused and228 integrated tests. |
| 2026-12-07 | Closed the execution-time capture freeze finding with a red/green regression and independent follow-up; integrated consumer verification is recorded below. |
| 2026-12-07 | Implemented fresh Dense producer/reference binding, explicit native policies, stale-capture refusal and CPU verification; formal hardware evidence remains open. |

## Scope and implementation

This is a CPU/source milestone for Ticket09 and the shared interface required by Ticket10. It does not close either ticket. Dense native timing now uses the existing registered native timing producer with the actual ORIGINAL operand arguments; matrix construction and released reference selection accept its fresh native marker. Legacy Dense operand receipts remain in their original checkout and retain their original hashes. Matrix source aliases use the existing NATIVE and QUALIFICATION identities, including the original plural native store name.

Q6 submission and analysis accept --native-residual-policy. The policy file and its independent source digests are bound in the submission manifest. Only the selected explicit policy is checked when it supersedes a registry policy. Native attribution passes the selected policy into case-bound provenance accounting; missing, foreign or mutated evidence cannot qualify unexplained work. Formal Dense analysis no longer mandates the historical 20261118ac/off and 20261119dw/NVTX captures. The existing preview retains its historical scope.

Independent review found that target-only digest checks could admit a native reference whose capture changed. The repair compares every actually pinned profiler file with the corresponding current-checkout file, requires core020_capture.py and cmd.py pins, and includes cp_primitives.py when the producer pinned it. Matrix admission and Q6 source preparation both enforce this identity. The existing Dense admission_capture_is_current observation is now also a hard prerequisite.

## Environment

Worktree: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation.
Base revision: 5b9b3bbe75e6ec7b33e2db3c9f27435168ba080c.
Python: /data/ycfeng/envs/megatron-core020-cu130/bin/python, 3.12.13; Torch2.11.0+cu130; no conda activation. Tests use target-first PYTHONPATH and empty CUDA_VISIBLE_DEVICES. No GPU run or platform mutation occurred.

## Commands and results

All pytest commands run from /data/ycfeng/tmp/trace-fidelity-q6-20261207 with the following environment and invocation prefix:

```bash
env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider
```

Append absolute suite paths under the worktree tests/unit_tests/profiler and the options listed below:

| Check | Suites/options after prefix | Expectation | Observation | Verdict |
| --- | --- | --- | --- | --- |
| Full initial source/provenance scope | test_target_dense_q6_launcher.py, test_target_dense_residuals.py, test_target_overlap_simulation.py; -q --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/focused | All required behavior checked; historical-source failures remain visible | 95 passed,20 failed in4.93s. All20 fail unchanged historical fake policy source pins. | FAIL, attributed below |
| Current interface and scheduling | Same3 suites; -k 'not dense_fake_policy_qualifies_all_nine and not qwen_fake_policies_qualify_all_eighteen' -q --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/current | Supported current-source behavior and policy refusals pass | 97 passed,20 explicitly deselected in4.90s | PASS for selected CPU scope |
| Case behavior | test_target_timing_cases.py; -xq --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/cases; timeout180s | Case routing, fake/native matching and refusals pass | 214 passed,18 warnings in14.34s | PASS |
| Capture identity and fresh Dense producer | Initial3 suites plus test_target_native_reference_identity.py; same explicit -k exclusions; -xq --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/final_lead | Relocated capture identity, missing/changed core/CMD/CP pins, fresh Dense six-window producer and explicit policy pass | 103 passed,20 explicitly deselected in4.86s | PASS for selected CPU scope |

The initial4-suite attempt omitted tests/unit_tests/profiler from PYTHONPATH, so cross-test fixture imports failed, and the combined run reached its60s timeout before a summary. A scoped -x diagnosis identified ModuleNotFoundError for test_target_dense_timing_matrix; the corrected path produced the case result above. Another fixture mutation initially replaced the entire native owner instead of only its image; the test fixture now preserves its release fields when testing image refusal. No production refusal was weakened.

Exact final103-check invocation:

```bash
env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_q6_launcher.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_residuals.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_overlap_simulation.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_native_reference_identity.py -k 'not dense_fake_policy_qualifies_all_nine and not qwen_fake_policies_qualify_all_eighteen' -xq --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/final_lead > /data/ycfeng/tmp/trace-fidelity-q6-20261207/final_lead.log 2>&1
```

## Historical policy failure attribution

The unchanged20 failures comprise4 Dense nine-group fixtures and16 Qwen eighteen-group fixtures. Their policy JSONs bind files in trace-fidelity-target-reductions, where the capture and fake-work source digests no longer match the recorded policy. A separate read-only script compiled target_dense_residuals.py directly from git show HEAD at5b9b3bb and reproduced the same source-changed refusal for all3 policy families. No historical policy was rehashed or promoted.

Exact diagnostic command:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/trace-fidelity-q6-20261207/verify_legacy_policy_failures.py
```

Observed baseline failures:

- dense: Fake residual policy source changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py. Also changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py.

- expert_replicas: Fake residual policy source changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py. Also changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_qwen_fake_work.py.

- tensor_parallel: Fake residual policy source changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py. Also changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_qwen_fake_work.py.

## Verification limits and next dependency

No new predicted/actual hardware values or relative errors exist; formal numerical gates remain compute<=5% and step<=10%. The source candidate also needs the completed D1 downstream3-command grouping and Ticket11 simulator code milestone. Formal legacy submission additionally lacks the case-owned operational bounds and current overlap residual evidence described in test_report_2026-12-07_ticket09_allocation.md. These are concrete missing inputs, not evidence of an unresolvable platform error.

The read-only cross-worktree GPU inventory reached its180s timeout while reading a historical512KiB receipt in trace-fidelity-cp2-observer, before any exact-job query was logged. No active-GPU total is claimed, and no submission/stop followed. The first audit was not retried blindly.


## Execution-time capture freeze follow-up

Independent reviewer Tesla found that `source_files()` checked the current capture pins but discarded the returned paths. A file could therefore change after plan preparation without entering that plan's worker source verification. The minimal correction adds every actually pinned current-checkout profiler path to the analysis source set. No historical source pin is rewritten.

The parameterized regression `test_native_plan_freezes_current_capture_files_until_execution` creates separate temporary producer/current checkouts, prepares a real native analysis plan, checks that core020_capture.py, cmd.py and cp_primitives.py enter its manifest, changes one file, and calls the unchanged production verifier. It never edits a production source file. Using the environment prefix above:

```bash
timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_q6_launcher.py -k native_plan_freezes_current_capture -xq --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/freeze-red
timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_q6_launcher.py -k native_plan_freezes_current_capture -q --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/freeze-green
```

Before correction: 1 failed,21 deselected in0.18s, at the manifest-membership assertion. After correction: 3 passed,21 deselected in0.20s. Logs: freeze-red.log and freeze-green.log in the same scratch directory. Tesla's read-only narrow follow-up confirmed this P1 closed, tracing plan hashes through existing submit/worker verification; the reviewer did not independently rerun tests.

The first integrated 11-suite run then returned 21 failed,619 passed,20 deselected,18 warnings in55.12s. Seventeen failures were stale one-record optimizer count assertions, three were mocks that omitted the now-explicit case argument, and one was a native-release fixture without the newly required capture/CMD pins. These are separate from the20 attributed historical fake-policy failures. The D1 owner is updating the affected fixture contracts; no production refusal or historical policy hash is weakened. Final integration results follow when available.


## Final integrated software verification

After updating only the identified fixture contracts, the same 11-suite integrated command passed **647 tests,20 explicitly deselected,18 warnings in41.48s**, exit0. It includes three additional fresh-marker regressions and four actual capture-to-Q6 grouping cases. Historical policy failures remain excluded by the same explicit expression and retained as FAIL above. The complete current-source software scope passes; this is not a complete repository suite or a formal GPU fidelity result.

Actual five-case native preparation was also invoked in memory, without plan writes or platform calls. Dense stops at its historical get_batch-fit coarse count after the producer changed from one to three optimizer records. Expert/TP/dense_overlap stop at missing locally consolidated qualification/business artifacts. The original expert/TP and Dense overlap artifacts were located in trace-fidelity-target-reductions, unchanged, but were not copied, rehashed or promoted. Expert overlap's selected business artifact is absent in the consolidation checkout. These concrete input and admission gaps belong to09/10.

The preparation check also found that configured legacy overlap cases could not select a fresh native marker. The native producer now retains the registry-marker restriction for dense Transformer Engine controls while permitting fresh legacy overlap references. Two real-plan CPU fixture regressions verify six source-separated off/NVTX windows and actual overlap-event flags; a third preserves the TE marker refusal. The complete native identity suite passed9 tests in0.13s.

The final integrated command uses the environment and target-first PYTHONPATH above, from the same scratch directory:

```bash
timeout 180s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_q6_launcher.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_residuals.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_overlap_simulation.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_native_reference_identity.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_dense_timing_matrix.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_timing_cases.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_core020_capture_identity.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_native_cmd_activity.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_native_event_activity.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/performance/test_target_dense_q6_pipeline.py /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/performance/test_target_dense_q6.py -k 'not dense_fake_policy_qualifies_all_nine and not qwen_fake_policies_qualify_all_eighteen' -q --basetemp=/data/ycfeng/tmp/trace-fidelity-q6-20261207/integrated-final --junitxml=/data/ycfeng/tmp/trace-fidelity-q6-20261207/integrated-final.xml > /data/ycfeng/tmp/trace-fidelity-q6-20261207/integrated-final.log 2>&1
```

- integrated.log: SHA-256 `b493890e25220085a2bac12033d30d8fcce60ccfcea366f3775e015aaca8a864`.
- integrated-final.log: SHA-256 `8f89638f8568e38d5ab394d08847b4b7546bd6253c784e249e4641f2a3e06fb9`.
- integrated-final.xml: SHA-256 `befc4969e4624e3adc9691e5a89d458280abe6285ee30090b0826e8e0aaca1cc`.
- native_prerequisites.jsonl: SHA-256 `77b91d1b481d52704462f6fe8f84ca8142d6da5d350ae50d67bfa2d004c14c6c`.
- overlap_prerequisites.jsonl: SHA-256 `827b3de82fd06ddaca1887aaba41e510be1a9c8fb4761441009a0336f0b7c9a2`.

Selected outcomes and exact commands are retained here; the completed validation-time logs and fixtures are eligible for the user-requested scratch cleanup. No predicted/actual hardware timings or numerical PASS are added.


## Original prerequisite records and current outputs

`submit_target_native_timing.py --prerequisite-records <original-task-directory>` now reads source-bound original operands at their existing paths while writing plan/receipt/business/verified files to the current task. The optional Python keyword has the same name. Default input/output behavior is unchanged. Overlap release uses the all-rank layouts already frozen into its plan instead of reopening assumed input basenames in the output directory; a missing rank or incorrect actual-domain event count refuses release. Input files remain in the source digest and mutation after preparation is rejected.

CPU verification used Python3.12.13, Torch2.11.0+cu130, target-first PYTHONPATH and no CUDA visibility. Exact final command from the worktree:

```bash
env PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_target_native_reference_identity.py tests/unit_tests/profiler/test_target_timing_cases.py -q --basetemp=/data/ycfeng/tmp/phase-m-input-preflight-20261207/tests-final > /data/ycfeng/tmp/phase-m-input-preflight-20261207/native-inputs-final.log 2>&1
```

Expected: source mutation refusal, input/output separation, fresh legacy marker support and frozen overlap release requirements, plus all existing timing-case behavior. Actual: **228 passed,18 warnings in15.87s**, exit0, **PASS**. Focused identity suite independently passed13 in0.15s. Earlier iterations exposed only incomplete new fixtures (directory traversal permissions, missing actual Qwen command schema, omitted receipt name); these were repaired without changing production gates. Ten other transient failures occurred while the parallel Dense preparation module had not yet been written; the final integrated run passes them all.

Actual in-memory command: `PYTHONPATH=<worktree>/tests/integration/megatron_fidelity PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/phase-m-input-preflight-20261207/preflight.py`. This calls `prepare_plan(case, "20261207legacy_native", task=timing.TASK, prerequisite_records=<target-reductions-original-task>)` for expert_replicas/tensor_parallel/dense_overlap. All passed, observing1735/1735/1771 pins and8/8/4GPU metadata respectively; every output path points to the current consolidation task. No plan, receipt or platform allocation was written. Pin counts reflect the concurrent preparation code currently present; this is not a sealed formal candidate.

Independent review reopened all three real original-record preparations and confirmed source identities, output separation and65/65/1/1 Dense overlap bucket layouts. GPU timing, resource-unit upper bounds, current formal captures and numerical5%/10% acceptance remain open.

- `native-inputs-final.log` SHA-256 `ae5bb2b3423096df1cc27c8169d82a91b51f9db83a9141f7f78ad0d266be611e`.

- `native-inputs-r3.log` SHA-256 `9ced990d8fab992bbeefe1ee84883e6d85413bb4afebf59610594a1aa1e15689`.

- `current-output-preflight.jsonl` SHA-256 `2a21899b6c788457dd936a2aa1b876a590ffcb8a99c9a406d555e5e94e9f6bf5`.
