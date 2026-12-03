# Independent review of the F031 A/B/C merge resolution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | A new general-purpose verifier checked only executor ecf72e75's P2 remediation after original reviewer 351c139b expired on resume; appended the narrow resolved disposition and retained-evidence limits without changing the historical finding or freshness-guard failure. |
| 2026-12-03 | Completed one bounded, independent, read-only review of the actual working-file resolutions and their direct dependants. Recorded one integration test-maintenance finding, the sole independent check, preserved contracts, and acceptance limits. |

## Findings

### [P2] Update the four reader-manifest assertions with the changed closure contract — `tests/integration/megatron_fidelity/late_peer_plan.py:45–48`

The resolution correctly replaces the production 51-module assumption with the strict discovered closure, including the newly required `src.core.megatron_trace` origin. However, `tests/unit_tests/profiler/test_late_peer_intervals.py:2239,2387,2622,2740` still require a result length of exactly 51. These assertions reject a valid combined-tree manifest and prevent the relocation and initialized-binding tests from reaching their intended negative checks. This is a direct integration regression in the tests, not a reason to restore the production constant or exclude a required source. Update all four assertions to compare the complete expected manifest/path-and-digest mapping, retaining explicit required-helper membership and the existing refusal checks. Do not replace 51 with another literal. This is small, in-scope maintenance; it does not require rerunning the historical mutation campaign.

Evidence: the reviewed B manifest contains 47 local modules and four external origins; the actual resolution retains the B dependency paths and adds the path-loaded trace parser to `READER_HELPERS`. `report_late_peer._verified_readers` and `reader_sources` return the complete resulting manifest. The four old assertions were inspected directly. The retained transitive-source positive/refusal node passes under the new production contract. The independent attempt below stopped at an earlier reused-marker guard, so it is **not** presented as a runtime reproduction of a 51-count assertion failure.

No additional actionable defect was established in the reviewed resolution. The already-accepted A/B/C closure reviews were not reopened.

## Overall assessment

**Disposition: changes required before final merge/publication, limited to the test-maintenance finding above.** No production rollback, new compatibility shim, historical receipt rewrite, measurement rerun, or broader refactor is recommended. Lead owns the fix authorization, affected verification, staging, merge completion, publication, and acceptance records.

**F031 and the combined CPU contract are established within the verified scope:** the actual A caller uses the unified helper, its API-start boundary remains distinct from B's dependent-device-start boundary, both diagnostic purposes retain their separate guards, and the accepted allocation-v1 consumer still admits the original 16 CP1 / 56 CP2 units. This conclusion rests on source inspection and the retained 71 distinct bounded passing cases plus authentic-input evidence; it is not an assertion that all tests in the affected files pass. The four stale assertions prevent an unconditional clean integration handoff.

Ticket 05 remains **5/9**, with Criterion 5 accepted and Criteria **2/6/7/9 open**. This review does not close full Criterion 2: broader joint-harness requirements and the long case's missing elapsed-observer evidence are not replaced by a helper-level integration result. It authorizes no new bound, registration, capture, or spending.

## Reviewed state and method

- C: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- T: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`.
- `HEAD=45da2edb8868c06a6ac929cb9e81d382834b24ec`: the already-reviewed A merge.
- `MERGE_HEAD=dad365372c5fd7fc6591f9aa89cb11677815aa5c`: reviewed B, including its accepted CUDA-runtime fix.
- Eight index entries remain unmerged intentionally; their working files have been resolved. No conflict markers were found in the twelve scoped files. `git diff --check` was clean.
- Inspected combined, ours, and theirs resolution diffs, index-stage identities, and the relevant base/parent definitions. Accepted B additions were not misclassified as newly written resolution code merely because they differ from HEAD.
- Covered all twelve assigned source/test files: `capture_target_native.py`, `context_budget.py`, `context_budget_protocol.py`, `context_operand_runtime.py`, `late_peer_profile.py`, `target_dense_fake_work.py`, `target_dense_timing_matrix.py`, `cp_p2p_profile.py`, `late_peer_plan.py`, `operand_pilot_bounds.py`, `test_context_attention_landmarks.py`, and `test_late_peer_intervals.py`. Direct dependant reads were limited to the source/receipt and clean-screen call paths needed to assess these changes.
- Read the applicable working instructions, review-agent skill, relevant requirements and plan, ticket 05, `integration_f031.md`, both consolidation/integration test reports, and current progress/issues. Applied check-progress below.
- No delegation, Git mutation, source/test edit, installation, network/authentication/platform operation, GPU work, full suite, synthetic SQLite execution, full analyzer repeat, or runtime-repair retest was performed.

## Contract and implementation-choice assessment

### 1. Shared event ownership and the two first-use boundaries

`late_peer_profile.py` keeps B's `ProcessDependencies` implementation, process/context/stream ownership checks, API table/row identities, four-field synchronization targets, and `interval` wait extents. The resolution adds A's observed API operands and consumption histories to the same implementation. Instance claims are sets; contradictory claims are rejected instead of being overwritten. Producers use full `(correlation, tid, start, end)` tuples, including A's reconciliation and query-owner checks.

The actual A path is `Profile._work_chain -> _owned_record -> check_wait_api_use`, explicitly passing `use['api_start']`. It then invokes the common `EventRecordings.prove_source` owner/generation proof. B retains `check_wait_use`, which bounds the interval by the first dependent device start. There is no restored `prove_source(use_start=...)` compatibility signature. The replacement seam test invokes the actual current A caller and checks an interval ending after API start but before device start: A refuses it while B's device-use check accepts that boundary.

The retained event/history tests and authentic A endpoint comparison support this reconciliation. They do not justify weakening either caller's time boundary or identity checks.

### 2. Exact historical cold2 completeness binding

The change in `operand_pilot_bounds.verify_worker_sources` reuses an existing exact inventory digest. It does not register a new exception or accept arbitrary historical manifests. The alternative to live producer-membership discovery is reachable only when all of the following hold:

- `sealed_only=True`;
- recording marker is `op1128a`;
- worker marker is `cold2`;
- the complete serialized source map hashes to the existing case-specific `COLD2_SOURCE_SHA256` entry.

The retained inventory log reports exact matches for CP1 `c722ed45d0828e582ab67c08a079047ed0d1855de9130d774b235653004f91d9` and CP2 `5e5a5cf50c52c1d377d27b96603bea1182fe91a80177b1ef626704985bd3e5d8`. The only newly discovered reader-era imports absent from those producer maps are `cp_p2p_protocol.py`, `late_peer_profile.py`, and `regime_acquisition.py`.

The exact map digest binds membership and every stored digest. `CheckoutBinding.local_sources` still validates digest syntax, path mapping and alias uniqueness; local source files still pass the strict local-file checks. Shared native target/runtime pins, configuration and input hashes, immutable plan/measurement payload checks, registered recording owner, command identity, and release checks remain in place. New/nonmatching producers still require the live closure. Sealed historical consumption intentionally does not assert that current harness bytes equal the old producer bytes; current reader completeness is checked separately.

This is a narrow historical-producer identity rule, not a general legacy fallback. The retained `test_registered_cold2_allocation` cases recheck all **16 CP1 / 56 CP2** allocation units. No historical receipt, policy, split, 105-minute limit, or formal-eligibility flag is changed.

### 3. Purpose isolation, native Work placement, and the long clean screen

The capture resolution retains C's recording marker/identity and `native_writes`, alongside B's late-peer/calibration and clean-screen entry paths. Clean-screen capture additionally rejects memory/recording markers. The replay CLI keeps a mutually exclusive purpose group. `validate_replay_mode` accepts both existing keyword contracts and explicitly refuses using operand-pilot and clean-screen purposes together. Ordinary timing admission rejects both categories.

B's native one-Work-per-batch inventory, surplus-work retirement, and clean exchange path remain intact. Elapsed controls retire surplus waits after the copy-I/O exclusion, including the marker-free control; clean-screen restoration retains its separate placement. C's attention observer remains case-bound and is read only when `attention is not None`.

The generic positive elapsed-observer fixture now uses the registered short control while explicitly retaining the long-case refusal. It has **not** replaced the long clean-screen positive path. In the actual entry, `run_replay` validates the screen declaration, recorded configuration, native operands, qualification/release, rank audit and target, then supplies `screen_plan`/`screen_capture` with `attention=None`. `regime_acquisition.installed` verifies the loaded qualification/native/audit triple before observation. Consequently the long clean-screen path does not need or borrow short-case elapsed-observer rules.

The retained real-input node passes without skipping: it checks all eight original long pilot2 audit bindings, original wire admission, and refusal of substituting the full window. Its qualification digest is `d50e525406b380a484ccf8dae5d8662663db88722fe4e414cbaf1dd0d3d5bc4e`; native-business digest is `0124e8c4c00d31067610628c0e678aa4af4a77218cd47e083a182c4497788c71`. This supports the CPU entry contract, not a new CUDA replay or genuine full-window clean capture.

### 4. Strict reader closure and allocation-v1

The resolution retains C's strict transitive/path-loaded walker, optional-purpose handling, source-origin validation, and allocation-v1 implementation. `context_budget.py` uses the existing streaming digest and retains C's window provenance binding. The reader's new external trace-parser entry has a named origin, and `_verified_readers` checks the computed manifest, source digests, actual import origins and initialized bindings. A caller-supplied shorter manifest cannot define the expected closure. Missing local imports are refused by the strict walker rather than by a fixed count.

The four stale test assertions are the remaining defect in this contract transition. Their repair should strengthen correspondence to the full expected manifest, not weaken the production source gate.

### 5. Authentic A comparison normalization and CLI limits

Inspected `/data/ycfeng/tmp/f031_integration_20261203/authentic_endpoints.py`, its raw log, and `authentic_endpoint_comparison.json`. The script authenticates the original plan, all 51 inventoried archive members, and published analysis digest `23ff418b41bc6dbb4eca3fb44863dd0874f084f4f0194ebad6472ce5c443ba80`; it opens the eight original databases using `immutable=1&mode=ro` and invokes the current actual `Profile.endpoint`.

The comparison normalizes only:

- `activity_ns` to `interval`, including `[None, None]` to `None`;
- equivalent list/tuple containers;
- newly present API `table`/`rowid` fields when the prior API representation lacked them;
- omission of outer analyzer `host_timing`/`incomplete` annotations, which `Profile.endpoint` does not return.

If both sides contain a field, its value is compared. No timestamp, duration, interval endpoint, causal verdict, or threshold is adjusted. Observed retained result: **2,160 stored endpoint attempts, 2,160 accepted, no changed compared values, no new rejections**. This is equality to prior endpoint output, not a new predicted-versus-measured timing experiment.

The script visits endpoints present in the published analysis; it does not re-execute every previously absent/rejected wave path or the outer whole-acquisition checks. Separately, the retained full CLI log shows the correct `foreign registration or instrument source` refusal under the current sources. No provenance gate was bypassed. The endpoint seam evidence therefore does **not** establish full-CLI admission of the old source-pinned plan.

The original negative result remains unchanged: incomplete warmups 0/30, simultaneity 8/9, probe qualification 7/48, matched skew 14/15, `complete=false`, and spending width unknown. The 0.39 ms term remains an extrapolation.

## Verification evidence and the sole independent check

Retained implementation logs were inspected, not repeated. Scratch root: `/data/ycfeng/tmp/f031_integration_20261203`.

| Evidence | Observed result |
| --- | --- |
| `a_run1.log` | 47 passing parameterized A cases, 29.86 s |
| `b_run3.log` | 15 passing B/purpose/seam cases, 57.74 s |
| `b_source_run2.log` | 1 passing strict transitive/path-loaded source case, 19.03 s |
| `c_run2.log` | 6 passing C/complete-reader cases, 7.62 s |
| `long_real_inputs.log` | 1 passing authentic long-input case, no skip, 0.39 s |
| `p_surplus.log` | 1 passing surplus-wait bytecode-position case, 2.32 s |
| `final_seam.log` | Repeated seam case passes, 1.33 s; not an additional distinct case |
| `authentic_endpoints_run1.log` / comparison JSON | 2,160/2,160 unchanged stored endpoint results |
| `authentic_a_run1.log` | Full CLI refuses historical/current source mismatch; exit 1 |

The distinct passing count is **47 + 15 + 1 + 6 + 1 + 1 = 71**. The earlier Stage-A 47 cases and the final seam rerun are not added to that count. Q is Python **3.10.6**; P is Python **3.12.13**. P is legitimately needed for the existing CALL-position bytecode node; the Q limitation was not repaired or suppressed.

One independent check was attempted to settle the manifest-test concern. Exact command and environment:

```bash
C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/f031_review_20261203
mkdir -p "$S"
cd "$S"
export TMPDIR="$S" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages:$C/tests/integration/megatron_fidelity:$C/megatron-sim-engine:$C/tests/performance"
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -q \
  "$C/tests/unit_tests/profiler/test_late_peer_intervals.py::test_registered_run_freezes_complete_reader_manifest[True-cc26b659885e5b75801a487f89239900]" \
  > "$S/reader_manifest_check.log" 2>&1
```

Expected diagnostic: reach the current reader-manifest assertion and determine whether the fixed 51 matches the combined closure. **Actual: FAIL, 1 failed in 2.35 s**, before that assertion. `submit_late_peer.prepare` correctly refuses `native diagnostic marker already used`, because the tracked `20261202cal01` plan already exists in C. This is an unchanged marker-reuse guard and a limitation of the selected test fixture, not a newly discovered production defect in the resolution. No marker/receipt was changed, no guard was bypassed, and no retry or second independent check was performed. The stale-count finding is source-established; this attempted check must not be cited as observed count-failure evidence.

## Protected-state observations

- Index comparison against the implementation's `index_before.txt` returned equal; HEAD and MERGE_HEAD remained the identities above.
- Protected structural receipt SHA-256 remains `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`.
- `t05_spending_evidence.py` SHA-256 is `6b2e2c44f95d4512a98a7a8b960c8faddb677b744ebbe539322f8906d834d018`, equal to the published A object.
- `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain `frozenset()`.
- This report is the only durable repository file written by the reviewer. The sole independent-check log is in the permitted reviewer scratch directory. No A/B worktree, protected fixture, historical source pin, existing untracked/codex/cold1 artifact, or README was modified.

## 1. Planning completion — bounded review checkpoint

**Summary:** PASS 3 | BLOCKED/FAILED/SKIPPED 1 | TODO 1.

| Subtask | Status | Evidence |
| --- | --- | --- |
| Review all actual resolution changes and direct dependant contracts | PASS | Twelve scoped files compared with index parents and inspected call paths. |
| Inspect retained bounded tests and authentic-input evidence | PASS | 71 distinct cases, cold2 unit admission, long-input admission, and 2,160 endpoint comparisons inspected. |
| Deliver findings while preserving protected state | PASS | One P2 finding; unchanged index/pins/approval sets; this report. |
| Independently reach the stale-count assertion | FAILED | The one attempted node stopped earlier at the occupied historical marker. |
| Lead's test maintenance, final merge and publication acceptance | TODO | Not delegated to this reviewer. |

## 2. Drift detection

**Conclusion:** No drift in this bounded review. Window: receipt of this review assignment through report completion. Frontier: the actual F031 combined resolution, not renewed A/B/C closure campaigns.

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | Reused existing logs; attempted one narrow existing node only. |
| D2 Retry loop | CLEAR | No rerun after the independent node's earlier refusal. |
| D3 Side quest | CLEAR | Reads served the twelve-file integration and expressly requested implementation choices. |
| D4 Stalled frontier | CLEAR | Review did not wait for or operate the independent B calibration analysis. |
| D5 Gold-plating | CLEAR | No source, test, schema, compatibility, or registry implementation was added. |
| D6 Analysis sprawl | CLEAR | One bounded review produced a discrete finding and readiness decision. |
| D7 Off-route | CLEAR | No forbidden delegation, platform work, Git mutation, source fix, broad suite, or historical rewrite. |

**Document check:** No S1–S6 defect requiring a requirements/ticket change was established in this review's scope. The latest integration plan correctly separates CPU compatibility from B's measured calibration. **Attribution:** None.

## 3. Route correction

**Branch A:** Requirements and ticket scope remain sound; leave them unchanged.

**Drift behavior to stop:** None.

1. Lead addresses the four stale assertions using exact closure correspondence and preserves their intended rejection coverage. Completion condition: the changed test contract no longer rejects the valid combined manifest merely for exceeding the obsolete count; choose only affected verification, with the existing occupied-marker fixture limitation explicit.
2. Lead completes staging, the pending normal-history merge, and publication after its acceptance decision. Completion condition: verified resolution files and required records are included, protected pins and empty approvals remain unchanged, and the index conflicts are resolved by the lead.
3. In parallel, continue the already-owned B measured-result work and A prospective protocol decision. Neither is reopened or accepted by this report. Ticket 05 and the `05 -> {06,07} -> 08 -> 04` gates remain unchanged.

## 4. Three points requiring attention

1. The only evidenced resolution finding is small test maintenance; do not restore a fixed production module count or restart the historical test campaigns.
2. The A/B endpoint semantics, exact historical cold2 binding, and supported long clean-screen CPU path are preserved within the inspected and verified scope.
3. The full historical A CLI remains source-refused, the one independent test attempt stopped before its target assertion, and Criteria 2/6/7/9 remain open. No new measurement or spending authority follows.

## Narrow P2 finding verification — 2026-12-03

**New verifier:** `41b44073-3ab2-426`, the `general-purpose` replacement agent assigned to this P2-only verification. Original reviewer **`351c139b` expired on resume**; this is not a continuation by that reviewer or a repeated full integration review. The inspected remediation belongs to executor **`ecf72e75`**. This verifier changed only this review document, including its Modification History.

**Finding disposition: RESOLVED within the requested scope. No new actionable finding in these changes.** The four obsolete `51` assertions have been replaced with exact expected mappings, not another fixed count. This supersedes only the historical P2's outstanding remediation requirement; the original finding, original overall assessment, and original failed independent check above remain historical evidence. Lead retains the finding-acceptance, merge, commit and publication decisions.

### Inspected changes

Compared the complete `diff -u` between `/data/ycfeng/tmp/f031_manifest_fix_20261203/test_late_peer_intervals.before.py` and C's current `tests/unit_tests/profiler/test_late_peer_intervals.py`, with the four changed functions and their immediate reader/output-seam definitions. Read the current requirements/plan, the original review, and the appended P2 section of `test_report_2026-12-03_f031_integration.md`; no standards/spec review rounds were repeated.

- At current lines **2237–2241**, the relocated-reader result must equal the full path/digest map constructed from its declared pins. Local paths are relative to the relocated integration directory; external paths are relative to the relocated repository. The explicit `report_late_peer.py` digest assertion and all existing helper-corruption, wrong-origin and missing-source refusals remain.
- At **2385–2409**, the registered-manifest test independently constructs the module-name/path map from the strict closure and every declared `READER_HELPERS` entry, including `src.core.megatron_trace`. It compares that complete map, the complete receipt path/digest result, and each pinned file's actual digest. Both registered UUID assertions and the missing/aliased-module refusal checks remain.
- At **2631–2638**, the embedded subprocess pairs `reader_sources` with its exact pin-derived manifest and `replay` with `witness['verdicts']`. Each action must match its own expected result; the old count-or-verdict alternative is gone. The mutation modes and exception/refusal checks are unchanged.
- At **2756–2758**, the initialized-binding test's clean reader result must equal the complete pin-derived path/digest map. Its subsequent binding mutations and final replay equality remain unchanged.

The registered test captures `receipt_roots(submit.timing.TASK)` **before** patching. Its scoped `monkeypatch.context()` changes the existing `timing.TASK` output-path seam to `tmp_path` while preserving those original roots for recipe and exclusion inputs. Both patches are restored before `verify_design` and reader binding/receipt validation. `submit_late_peer.prepare` still checks that all three output paths are absent; no production freshness check, marker, UUID, historical plan or receipt is changed by this test fix.

### Retained evidence inspected; no new execution

Scratch root S: `/data/ycfeng/tmp/f031_manifest_fix_20261203`.

| Inspected artifact | Observed evidence and limit |
| --- | --- |
| `S/registered_manifest.log` | Q **Python 3.10.6**, **pytest 8.3.5**; both registered-manifest parameters passed, **2 passed in 8.76 s**. The current test includes the exact manifest comparisons and missing/aliased-module refusals. |
| `S/check_manifest_expressions.py` and `S/manifest_expressions.log` | **4/4 expression checks passed.** The script evaluates the pin-to-map expressions against one real current `reader_sources` result, checks the embedded clean verdict equality, and compares unchanged other-function and refusal ASTs with the supplied snapshot. These are expression checks, not execution of the relocation, stale-code or initialized-binding mutation scenarios. |
| `S/protected_after.log` | Retained executor evidence reports the index, spending modules, structural receipt and persisted `20261202cal01` plan/receipt checks as OK, eight unmerged paths, and empty approval sets. These checks were inspected, not independently rerun by this verifier. |
| `/data/ycfeng/tmp/f031_review_20261203/reader_manifest_check.log` | Original reviewer attempt remains **1 failed in 2.35 s**, at `native diagnostic marker already used`, before the old count assertion. It is neither erased nor reclassified as a manifest-count runtime failure. |

The exact retained test commands and environment remain in the integration report's P2 section. This verifier ran no tests, expression script, historical relocation/mutation loop, broad suite, authentic analyzer, dependency operation, platform/GPU/network operation, delegation, or Git/index/ref mutation. No concrete defect requiring a rerun was found. Runtime coverage for the three unexecuted scenarios is **not** claimed; their changed expressions and preserved refusal paths were inspected statically.

**Milestone self-check:** snapshot comparison and retained-log verification are complete; D1–D7 are clear within this narrow assignment. No scope expansion or further test loop is needed. The remaining next action is the lead's acceptance and packaging decision, not another review round. Ticket 05 remains **5/9**; Criteria **2/6/7/9 remain open**. This note approves no new A control/capture, clock registration, spending, or broader integration criterion.
