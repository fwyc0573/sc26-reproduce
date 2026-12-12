# Phase M allocation measurement adapter — independent review

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Added the bounded four-line tenant-mount delta review against the actual SDK preflight; no code or platform action. |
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


## SDK mandatory tenant mount — bounded delta review (2026-12-07)

**P1/P2: none.** Only the four-line delta in `prepare_phase_m_allocation_measurement.py` was reviewed: it defines diagnostic `MOUNTS` as the existing `CLOUD_MOUNTS` plus `juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant`, then uses that list in the prepared plan. `target_timing_cases.py` and all qualifiers remain unchanged. Final reviewed producer SHA256: `039daa20c0d3f502569db9d5abbd3e4d68571718a65c5b01e8835ee95aa3e911`.

The existing SDK mechanism matches the fix: `/data/ycfeng/steptron/steptron/exp/base_exp.py:4383–4388,4453–4461` adds `PUBLIC_MOUNT` before yielding only when absent. BrainPP `/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/brainpp/rjob/struct.py:874–902` serializes both mounts, removing `juicefs+` and joining them in `mount.brainpp.cn/juicefs`. The retained expert1 mismatch evidence records this as the sole resource difference before spawn; its pre-job failure is preserved, with no job creation claimed.

The supplied actual-SDK expert2 preflight (Python3.10.6, `2026-12-07T08:09:42.410558+00:00`) records `check_plan_passed=true`, expanded/serialized config and serialized resources PASS, and refusal when the tenant mount is removed. Independent read-only JSON/hash checks confirmed the exact prepared-plan and budget bytes, canonical plan hash, complete plan/budget source-map equality, and equality of plan/preflight/budget/allocation resource identities: CPU8/GPU1/memory128GB/one replica/H800/pinned image and the same two mounts. No validator was relaxed: `check_plan` still regenerates and compares the whole plan; staged authorization binds the canonical plan and exact resources, and the native executor still rechecks the yielded SDK configuration before any reservation/spawn. Old single-mount plans/budgets must remain old evidence; this approval binds the newly generated expert2 pair below.

| Evidence under the current task directory | Independently confirmed SHA256 |
| --- | --- |
| `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_sdk_preflight.json` | `9d81e49ec0f5440df79ec69ae750e04cbf6db04f73f2fff86f27153520a2f979` |
| `phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict_prepared.json` | `ea8236bc1bd339fd5e9aec21076303d584280df20b8508ff1041e6a855324373` |
| `resource_budget_phase_m_measurement_20261207m1expert2_rank0_strict.json` | `f64160cee257fb74383224084a3bdda86f688479d2022bd52aa5db046013c21f` |

Canonical plan SHA256 is `5dd02f91c914d6f05124f96ccbfe23e79d757c5b290ac2068e95379a7c6602f3`. The supplied preflight identifies the producer as the only source difference from the old plan. Independently confirmed fresh expert qualification SHA256 remains `03ed45751dc2736fb25dc50c6889e2bbf62d0c94ee0d06ae915caf90bad07979`, frozen identically in the plan and prerequisite evidence; all four published qualifier pins match current bytes. `target_timing_cases.py` remains `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9`; Dense/Qwen qualifiers remain `59a31151494844988a4ddde6390b705c39a2281eb95dce6ed8b51ddb724c444e` / `b319d1495a858c0ed467593e0f7b0c7b01c85c2a13ce8c551d80db0eeff93dfb`. `fresh_qualification_release_asserted=false` and `formal_eligible=false` are preserved.

Limits: the actual SDK preflight was supplied evidence, not rerun by this reviewer. This closes the inspected mount mismatch for the recorded expert2 plan; it does not claim live job/strict success or independently validate other case plans. No tests, SDK execution, platform/cloud query, AGY/CC, code edit, progress/checkpoint write or commit. Check-progress self-check found no expansion beyond this delta and its resource/qualification identity contracts. This section and its Modification History row are the only writes in this follow-up.


### Final supplied SDK proofs — 2026-12-07

**Final P1/P2: none; this bounded review is complete and imposes no remaining review blocker on the Lead's already approved diagnostic GPU route.** The producer remains exactly the reviewed four-line delta (3 additions/1 deletion), SHA256 `039daa20c0d3f502569db9d5abbd3e4d68571718a65c5b01e8835ee95aa3e911`.

Read the newly supplied existing logs only: expert `/data/ycfeng/tmp/ticket09-expert-operational-strict-20261207/sdk_mount_corrected_preflight.log` (SHA256 `677ab9c9838920dd2d2b7dc7d66935d26dba1637f861daf36c70e2d918bd3882`) agrees with the previously reviewed task-local expert2 SDK preflight JSON (`9d81e49ec0f5440df79ec69ae750e04cbf6db04f73f2fff86f27153520a2f979`); it confirms actual SDK expanded/serialized resource equality, check_plan/source-pin PASS and missing-tenant refusal. Overlap's own `/data/ycfeng/tmp/ticket10-overlap-operational-strict-20261207/prepare_corrected.log` (SHA256 `8cc0277481131f6a0cbb9adf450c01531c39c865be498dcee10d98a9c61400d3`) independently records actual-SDK PASS for its two-mount plan and missing-tenant refusal, with prepared-plan SHA256 `5ca3fb05a7363c9abd8eb67ad25ba68694f03a95700a4508b933c0171ffbb850`, canonical plan SHA256 `3d6505b7e542d607fc86f59a871a384d7cd923dcd7859a57df080b291020e78f`, and budget SHA256 `48f10204db8c4c89043d4e2f5457e0a8e28eefeb50f17dc0815e27caca823744`.

Qualification/source preservation and freshrelease=false remain as established above. Budget registration and the release of all 1,858 old CPU owners are Lead-provided operational facts, not new platform verification by this reviewer. No duplicate tests, SDK execution, further source analysis, other report edits, platform operations or code/progress/checkpoint/commit changes were performed. This proof confirmation does not claim a live GPU or strict result.

## Final verification addendum — 2026-12-07

The first focused rerun exposed a fixture traversal-permission issue (`Worker source has a non-traversable parent`). The test fixture was corrected to grant execute permission to pytest temporary-path parents; the production safety check was unchanged.

The next rerun exposed a real implementation regression: worker artifact references omitted byte counts, so valid child results could not produce a validation summary. The worker now seals `bytes` beside each artifact digest. A subsequent release assertion exposed that capture evidence has 15 recorded steps and 10 measured steps; the release contract now checks that exact protocol.

Final focused result: `test_phase_m_allocation_measurement.py` — **61 passed**. Targeted source-closure result: **3 passed**. Full timing-matrix result: **274 passed / 40 failed**, with the 40 failures reproducing the known staged-mount fixture and historical CP1 source-pin baseline issues. Formal timing/numerical acceptance remains unclaimed.
