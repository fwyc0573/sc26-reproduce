# Phase M allocation measurement adapter — independent review

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Reviewed the diagnostic preparation/worker/test slice; reproduced two Dense admission defects and notified the lead for Planck. Recorded both author fixes, the independent 11-check verification, final source hashes, and the unchanged 48 B.4 pins. |

Reviewer: independent Codex reviewer. Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. Review base: `d723a8353fc41ca7152bceeac7803fb67bbacdb8`. This report is the reviewer's only repository write. Planck owns implementation and its tests; the lead owns platform operations.

## Current disposition

Two P2 defects were confirmed in the ordinary Dense admission branch and fixed by Planck during review. Both are closed on the final hashes recorded below. **No remaining actionable P0/P1/P2 finding** was identified in the requested slice. Independent focused verification: **11 passed in 10.78s**; all three source hashes were unchanged before/after that run. B.4 remained **48/48 pins unchanged**. This conclusion applies to the recorded source snapshot, not to GPU or formal fidelity acceptance.

## Findings and remediation

### F1 — P2: real ordinary Dense qualification reports cannot pass admission

Initial `prepare_phase_m_allocation_measurement.py:63–69` required every Dense qualification to pin `dense_reduction_replay.py`. However, `qualify_target_dense_operands.py:394–395` publishes only its own source hash for a successful non-overlap qualification. Passing `--submission-plan` does not change that output branch. Initial test fixture `test_phase_m_allocation_measurement.py:98–102` manually added a second pin, hiding the incompatibility.

A local CPU probe admitted the original fixture, replaced only its source inventory with the real producer's single-pin schema, and observed refusal: `Qualification did not observe the current reconstruction source: dense_reduction_replay.py`. Consequently, a newly completed real Dense qualification could not bootstrap a diagnostic allocation. Probe PASS means the defect was reproduced, not that admission was correct.

The lead acknowledged receipt and forwarded this P2 to Planck. The visible fix selects the actual qualifier inventory per case, preserves current hashes for required published entries, and continues to freeze replay imports in the new diagnostic plan. It does not rewrite the supplied qualification. Final `prepare_phase_m_allocation_measurement.py:63–74` selects the producer-shaped source inventory; `test_phase_m_allocation_measurement.py:444–468` covers unchanged single-pin admission and missing/stale-pin refusal. All three corresponding focused nodes passed. **Status: fixed and verified.**

### F2 — P2: ordinary Dense refreezes target files without verifying the native owner's digests

After the schema fix, `prepare_phase_m_allocation_measurement.py:88–90` took target file paths from `native_submission.source_sha256`; the ordinary Dense branch at `:93–107` checked owner release and current readiness but did not compare those original target digests. Plan creation then recorded hashes of the current bytes. The Qwen/configured paths reuse `timing.prerequisites`, which explicitly rejects native target drift (`target_dense_timing_matrix.py:512–513,565–567`).

A paired local mutation probe changed only the native owner's recorded target digest to a mismatching value, retaining a current qualification/readiness and current file bytes. Dense was admitted and the plan silently froze the current target digest. The identical mutation in `expert_replicas` was rejected with `Frozen native target source changed`. This models an old native capture being consumed after the target changed and readiness was refreshed: current readiness is not evidence of the source that produced the native operands. The new Dense bootstrap must preserve that immutable native target comparison while allowing the existing documented harness drift behavior.

This P2 was immediately sent to the lead with the request to forward it to Planck. Final `prepare_phase_m_allocation_measurement.py:99–110` reuses `timing.target_source_drift`, requires a nonempty/all-current native target inventory, and records harness drift separately. Final tests at `test_phase_m_allocation_measurement.py:471–499` check both a changed original pin and changed actual target source for Dense/Qwen, plus the existing observational harness-drift behavior. All five corresponding focused nodes passed. **Status: fixed and verified.**

## Contract review

| Requirement | Inspected behavior and limits |
| --- | --- |
| Bootstrap before formal bounds | `prepare_plan` builds one diagnostic unit without `unit_contract`/`MatrixRelease`, formal units, strict certificates, or elapsed bounds. Ordinary Dense explicitly avoids the later Dense preparation gate; other cases reuse their operand prerequisites. Import/source inventory of formal modules is not a runtime call to their bounds checks. |
| Independent cold allocations, full windows | `strict`, `rep0`, `rep1`, `rep2` have separate plan/receipt/report/journal/cloud/temp paths and resource allocation IDs. Strict is one 15-step child; a repetition selects that repetition's four existing timing modes. The shared runner creates a separate child temp directory and invokes the unchanged full-window validators. No replacement path is introduced. |
| Measured coverage versus bounds | Worker monotonic observations cover import entry, plan/owner checks, input preflight, the full child subprocess call, validation/artifact hashing, source recheck and report publication. Child startup, shutdown and Nsight flush are inside the subprocess span. Shell/container startup and the final journal/exit tail are explicitly delegated to the terminal container window. These are observations, not registered upper bounds. |
| Fresh qualification and inputs | An explicit report path is required and frozen with its actual bytes; native business digest, world/15-step coverage, initial inventory, cloud directory and case identity are checked. Worker cheaply compares cloud/local business bytes and the selected initial checkpoint's size/mtime; existing children validate native rank audits and their actual inputs. A CPU report is bound directly; the historical qualification owner is not falsely represented as releasing that fresh report. F1/F2 below are fixed on the final snapshot. |
| Native executor and staged resources | `execute` passes the worker entry and `release_measurement` to unchanged `submit_target_native_timing.execute`. It retains `operand_diagnostic`, exact-plan staged approval/reservation, serialized resource checks, excluded-node accounting, the wait watchdog, source recheck and terminal release. Missing approval remains a pre-submission refusal. No resource registry was modified by the reviewer. |
| Released owner and artifacts | Release independently checks live job UID, one replica, terminal/exit/restart state, source/plan hashes and image/NFS. It reopens actual child business/audit/trace/profile files, reruns the shared content validators and compares each saved artifact reference to the bytes on disk. Placement and owner/replica names are compared to the live replica. Journal validation binds child commands, cwd/log, ordinals, elapsed arithmetic, validation and final report publication. |
| CPU/GPU distinction and B.4 | The plan/report explicitly remain diagnostic with `formal_eligible=false` and `formal_accuracy_passed=false`. No simulator/fidelity result or operational bound is produced. B.4's 48 frozen source files were independently compared with the saved initial manifest: 48/48 unchanged. |

The native executor initially publishes a reservation receipt without the job name/UID; its wait hook adds those before invoking the original wait. The new worker refuses an unidentified receipt immediately. No live scheduling timing was tested; startup during delayed identity publication would fail closed, and no success-path identity bypass was found. This is a verification limit, not an additional reproduced defect.

## Inspected files and lines

The three requested files were read in full; final counts are 306/132/499 lines. Final source hashes are recorded below. Dependencies below were read only to establish the new adapter's actual call contracts, not as separate review subjects.

| File | Inspected lines / purpose |
| --- | --- |
| `tests/integration/megatron_fidelity/prepare_phase_m_allocation_measurement.py` | Final 1–306, including both remediation diffs; explicit inputs, source admission, commands, plan regeneration, actual artifacts, release and native executor seam |
| `tests/integration/megatron_fidelity/run_phase_m_allocation_measurement.py` | 1–132; owner receipt, observations, preflight, unchanged runner and source/publication checks |
| `tests/unit_tests/profiler/test_phase_m_allocation_measurement.py` | Final 1–499, including both remediation diffs; producer-shaped fixture, worker callbacks, refusal tests, release mutations, executor dry run, runtime identity |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | 104–148,151–245,269–305,346–389,437–621,899–983; routing, local import closure, source drift and full-window validators |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | 66 onward (case fields),223–252,382–388,468–486; explicit evidence override, case lookup, recipe and socket contract |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | 155–240; staged budget, receipt publication, worker entry, wait hook and release callback |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | 284–385; owner publication, staged watchdog and serialized resources |
| `tests/integration/megatron_fidelity/target_timing_release.py` | 14–111; artifact refs, strict command construction, strict content/audit and placement |
| `tests/integration/megatron_fidelity/release_target_dense_timing_matrix.py` | 15–33; terminal owner/source/plan/image/NFS contract |
| `tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py` | 23–142,158–164; actual placement, subprocess, validation/artifact publication and existing owner handshake |
| `tests/integration/megatron_fidelity/run_target_native_timing.py` | 125–145; existing receipt/plan binding and node checks |
| `tests/integration/megatron_fidelity/qualify_target_dense_operands.py` | 1–104,137–151,359–398; real qualification output identity and source schema |
| `tests/integration/megatron_fidelity/qualify_target_qwen_operands.py` | 260–347; real source inventory and full native qualification schema |
| `tests/integration/megatron_fidelity/target_dense_fake_work.py` | 298–425; explicit qualification/native bytes, audit hash, initial identity and target entry |
| `tests/integration/megatron_fidelity/target_qwen_fake_work.py` | 225–275; qualification source/input identity |
| `tests/unit_tests/profiler/test_target_timing_cases.py` | 131–164; local serialization stubs, not platform calls |
| `tests/unit_tests/profiler/test_target_timing_budget.py` | 18–66,228–264; existing isolated budget fixture/watchdog test seam; no additional production review |
| `/data/ycfeng/steptron/steptron/utils/stepmind.py` | 888–922; submit then patched wait lifecycle, read as text only |
| `/data/ycfeng/steptron/steptron/utils/stepmind_control.py` | 333–339,387–416,508–513; worker creation/wait ordering, read as text only |
| Task `requirements.md`, `plan.md`, `tickets/09-legacy-non-overlap-simulation.md` | requirements 69–87,154–175; authoritative plan 152–195; ticket 1–23 |

Excluded from review: pre-existing `context_readiness.py`, other agents' reports, running CPU jobs, GPU/platform/cloud operations and formal numerical fidelity.

## Executed focused checks

All evidence below is local CPU/synthetic fixture evidence. Working directory is the worktree above. Scratch root: `/data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309`.

Environment: `CUDA_VISIBLE_DEVICES=''`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler`; interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, invoked with `-B`. The fixtures set `STEPMIND_BACKEND=rjob` only to exercise local executor contracts; no backend was instantiated. Versions observed locally: Python **3.12.13**, pytest **8.4.1**.

```sh
# F1 reproduction on the initial producer/test hashes below.
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q /data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/test_measurement_review_probes.py -k dense_real_qualifier --basetemp=/data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-contract > /data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-contract.log 2>&1

# F2 paired mutation reproduction after the F1 schema fix.
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q /data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/test_measurement_review_probes.py -k original_native_target --basetemp=/data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-native-target > /data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-native-target.log 2>&1
```

| Check | Expected condition | Observed result |
| --- | --- | --- |
| F1 initial contract probe | Original fixture admits; real successful Dense qualifier schema fails | **Reproduced:** 1 passed in 8.77s. `dense_qualifier_contract_probe.json` records the refusal. |
| F2 original native target probe | Dense silently refreezes stale original pin; Qwen rejects identical mutation | **Reproduced:** 2 passed, 1 deselected in 10.33s. `native_target_contract_dense.json` and `native_target_contract_expert_replicas.json` record both outcomes. |
| Final fix verification | Real schema accepted unchanged; native target drift rejected; focused worker/release contracts pass | **PASS:** 11 passed in 10.78s (`pytest-final-focused.log`); no source changed during the run. |
| B.4 source freeze | Every one of the saved 48 paths has the original SHA-256 | **PASS:** initial and final 48/48 unchanged; `final_identity_check.json` records the comparison |

Final focused invocation (11 nodes, not the author suite):

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_dense_uses_the_real_qualifier_single_pin_without_rewriting_it tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_dense_real_qualifier_pin_remains_required tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_original_native_target_identity_refuses_current_rehash tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_dense_keeps_original_native_harness_drift_observational tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_worker_recipe_and_actual_placement_share_the_runtime_identity tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_unchanged_native_executor_seam_and_staged_refusal 'tests/unit_tests/profiler/test_phase_m_allocation_measurement.py::test_release_refuses_unbound_or_changed_evidence[artifact]' --basetemp=/data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-final-focused > /data/ycfeng/tmp/review-phase-m-allocation-measurement-20261207-134309/pytest-final-focused.log 2>&1

/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -V
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --version
```

The eight regression nodes cover both identified defects, including both real target-byte drift and owner-pin drift, and preservation of harness drift. The remaining three nodes cover actual runtime placement through the unchanged runner, the native executor's worker entry/staged refusal, and release refusal after actual audit mutation. These tests exercise callbacks/serialization locally; they do not execute a real platform lifecycle.

Read-only inspections used `git status --short`, `rg --files`, scoped `rg -n`, `nl -ba FILE | sed -n ...`, `diff -u INITIAL CURRENT`, and Python `Path.read_bytes`/SHA-256 comparisons. A first shell attempt with `python` returned `command not found`; inspection was immediately rerun with `python3`. This did not run a test or change repository files.

## Reviewed source identity

Initial snapshot:

| File | Initial SHA-256 |
| --- | --- |
| `prepare_phase_m_allocation_measurement.py` | `d93de3c4c827efd3cbdfe500a16c11e6e3b89884e1ed86a5ade29b20f877cc1c` |
| `run_phase_m_allocation_measurement.py` | `62dddb11841f451f8e81c4ada06662a35cf08c291a20921520028e1cf2081883` |
| `test_phase_m_allocation_measurement.py` | `8e226fd909eb235c1829e17cdf0e4e8bd405323326994fdb90d63107f2f3db4d` |

F2 reproduction used producer `6161ba7a26494bd6fbd9955dbe763aebe6e437ed55afac2fe5e2c6b5506b0a26`, worker unchanged, and tests `bea9ca8a030f16d155a916041b0078ff6936090614f2b4b0307f7a5ee33d9420`.

Final reviewed snapshot (independently read before and after the focused run):

| File | Final SHA-256 |
| --- | --- |
| `prepare_phase_m_allocation_measurement.py` | `1a5f042bb792729d3a975e8b93fe2bc2f8ee2cd0e96b28daa15cc94da7b30561` |
| `run_phase_m_allocation_measurement.py` | `62dddb11841f451f8e81c4ada06662a35cf08c291a20921520028e1cf2081883` |
| `test_phase_m_allocation_measurement.py` | `1a974754fa06d61ee07ce161c5b18944aef0357768645952ed533ca7b02569b4` |

The reviewed files were untracked during inspection. No commit identity is claimed for this snapshot. The exact pre-run source bytes are retained in scratch as `*.final`, together with `final_test_source_sha256.json`; the final comparison is in `final_identity_check.json`.

## Verification limits

The probes use synthetic local records shaped after the actual qualifier output, with the real admission code; the actual Dense/Qwen qualifier branches were checked statically. No full cloud/native payload scan or GPU child was executed. No real H800 elapsed values, cold-start observations, Nsight profile validity, platform release, operational upper bounds, simulator comparison or fidelity acceptance are established by these CPU checks. Fake placement/profile callbacks in tests are explicitly synthetic. The author suite and historical 479-test suite were not rerun. Source changes after the final recorded hashes require review of the affected diff.
