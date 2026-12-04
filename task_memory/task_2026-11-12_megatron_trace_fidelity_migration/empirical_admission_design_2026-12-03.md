# Empirical admission implementation design

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-04 | Completed Slice4 prediction sealing/opening on CPU/mock inputs; the remaining Ticket05 criteria stay open under the existing approval boundary. |
| 2026-12-04 | Reconciled the implementation handoff after Slice2 CPU export/reader verification; Slice4 prediction sealing is the next software step. |
| 2026-12-04 | Recorded Slice3 staged admission verification and routed the next software step to Slice2; production approvals remain empty. |
| 2026-12-04 | Recorded Slice1 CPU-only completion and routed the next work to the disjoint Slice2 and Slice3 software slices; acquisition-contract decision remains separate. |
| 2026-12-03 | Lead corrected the A submission call-site: plan/main use spawn_tasks directly, not the native timing executor. |
| 2026-12-03 | Read-only implementation handoff for the user-approved empirical acceptance route; distinguishes software preparation, subsequent measured evidence, and separately approved resources. |

## 1. Decision and scope

Implement an explicit empirical contract through the existing case registry, price reader, simulator, release chain, and submission admission. Do not make the physical contract less strict. The protected physical spending implementation can remain unchanged: there is no demonstrated conflict requiring an edit to `t05_spending_evidence.py`, `CAPTURE_RELEASES`, or `BOUNDS_APPROVALS`.

This design uses the current worktree at `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (assigned baseline `69bb336`). Below, `H` denotes `tests/integration/megatron_fidelity`, `U` denotes `tests/unit_tests`, and `T` denotes `task_memory/task_2026-11-12_megatron_trace_fidelity_migration` under that worktree. Proposed identifiers are explicitly recommendations, not existing implementations.

Authority: the latest two Q&A sections of `requirements.md`, the current execution section of `plan.md`, and the approved `measurement_contract_proposal_2026-12-03.md`. Older physical-clock and spending clauses in tickets are historical where they conflict with that approval. The lead owns their updates.

Retain:

- Target `685fb8b`; deterministic S4096/PP4, CP1 world4/ranks0–3 and CP2 world8/ranks0–7.
- Five real warmup steps, ten measured steps, three repetitions; every rank, phase, repetition, failed cell, and measured sample retained.
- Pricing ordinals5–9; independent diagnostic holdouts10–14; method, prices, policies, assumptions, and predictions frozen before native acceptance values are opened.
- Compute <=5% against the declared launch-attributed GPU-active observable; step <=10% against matched unprofiled native step. These are not physical endpoint or SI-time certificates.
- Qualified operands, exact strict replay, source/owner/release binding, real compute/host-issue/transport measurements, and one charge per matched directed transfer.

Keep the failed1000ns clock result failed. Do not adopt250000ns. Mechanism uncertainty and independently unbounded sensitivity remain unknown. Do not infer serial policy, use the0.39ms extrapolation as a price, trim samples, apply scaling, or choose a winning policy after validation.

**Execution limits of this assignment:** source and test inspection only. No tests, readiness execution, native extraction, SQLite access, GPU/auth/cloud/SSH operations, or Git mutations were performed. The concurrently reviewed warmup implementation and its test change were not reviewed or edited. This document is the sole written deliverable.

## 2. Current paths and actual gates

| Current module / interface | What it actually enforces | Empirical-route disposition |
| --- | --- | --- |
| `H/target_timing_cases.py::TimingCase`, `CASES`, PP4 registration loop | Workload identity, configuration, operand purpose, geometry, deterministic attention and evidence paths. No explicit empirical acceptance contract exists. | Add one explicit optional contract identifier; register it only on the two approved deterministic long cases. Resolve its semantics in one table, not by substring, depth, or `attention_deterministic` alone. Existing cases retain their exact existing behavior. |
| `H/context_readiness.py::released`, `implementation` | Native timing-off operand release, qualification, target/config/argument/backend identity, all-rank initial states and source identity. | Reuse these checks. Add newly executed empirical instrument/reader sources to fresh freezes, not historical producer obligations. |
| `H/context_readiness.py::freeze/evaluate/read` | `qualified-cp-local-readiness-v1`; all-rank local and strict inputs; separate transport/policy evidence; exact evidence re-opening; pool5–9; held-out veto10–14; forbidden run IDs/digests and domain checks. | Retain the public freeze/read seam. Add a separately identified empirical input/price format, selected by the registered contract. Do not relabel a v1 artifact or weaken its invariants. |
| `H/context_readiness.py::observations` | Physically interpreted common local timeline: host enqueue, device eligibility/completion, first use, join; cross-endpoint tests using `clock_error_ns + resolution_ns`. | Not a ready-made empirical producer. Keep v1 semantics. The empirical adapter must consume measured same-domain intervals and explicitly declare graph composition assumptions rather than claim a calibrated common physical timeline. |
| `H/context_readiness.py::interval_policy`, `scheduler_constraints` | Replays typed late-peer evidence; early-release checks use host/GPU error bounds. Unknown host/post holds refuse. A lane alternative only addresses an unknown lane; it does not settle unknown holds. | Keep observation verdicts unchanged. A new empirical declaration supplies explicit model policies, separately labelled assumed, without turning an unknown observation into a certificate. |
| `H/context_readiness.py::evaluate` / `H/analyze_target_dense_q6.py::read_formal_budget` | A `lane_alternative` creates `transferable=False`; formal reader requires transferable ordinary evidence. | Do not change that old meaning. Empirical admission needs its own contract-bound artifact and policy treatment; it cannot be implemented by passing the existing sensitivity alternative through the formal gate. |
| `H/context_budget.py::pool`, `bound_budget` | GPU-active role medians, inferred lane regime and held checks. `bound_budget(..., formal=True)` explicitly refuses GPU-active union budgets. | Leave union-only formal rejection intact. Reuse raw role classification/inventory/statistics, not the old artifact as a substitute for measured host issue or transport. |
| `H/context_budget_protocol.py::budget_windows`, `H/target_dense_timing_matrix.py::replay_protocol` | Fixed window and5%/10% rules. | Reuse; record their exact values in the empirical contract and plan. No new independent defaults. |
| `H/evaluate_t05_transport_sensitivity.py::ScreenInputs/evaluate` | H800 axes require independently registered approvals; deterministic graph requires registered capture release. `spending_width` returns unknown for missing bounds and compares a fully established width with5%. | Keep as the physical sensitivity diagnostic. It is not the new experiment permission function. Unknown output is recorded, not converted to a successful old gate. |
| `H/t05_spending_evidence.py::approved_axes/deterministic_capture` and `H/t05_spending_approvals.py` | Protected independent physical evidence approval, including all five axis producers. | Unchanged. Neither empirical contract declaration nor resource approval is passed into these functions. |
| `H/target_dense_timing_matrix.py::prerequisites`, `released_native_reference`, `prepare_matrix`, `validate_matrix`, `unit_contract` | Qualified ordinary inputs, native release identity, source identity, complete command/protocol/resource matrix, measured allocation bounds. No call to the old spending evaluator was found here. | Preserve these gates. Attach the empirical method declaration and add staged authorization at submission, rather than pretending the planner already implements an old spending prerequisite. |
| `H/target_timing_release.py::MatrixRelease.resolve/matrix/check_unit` | Strict dependency, selected attempts, source/artifact digests, actual owner/device/placement and full release membership. | Preserve. Add an explicit acceptance-opening record using this existing chain; do not create a second release system. |
| `H/analyze_target_dense_q6.py::main`, `formal_budget`, `checked_budget` | CP price validation precedes `native_steps` and `attribute_native`. `analyze_formal` still calculates predictions after native values have already been loaded. CP1 has no corresponding price gate. | Preserve and strengthen ordering for both empirical cases: materialize and seal predictions and replay compute observables before loading native acceptance values. Existing order proves price validation first, not the stronger prediction-freeze requirement. |

**Important distinction:** `target_timing_admission.py` currently accounts for GPU allocation, owner inventory and isolation. It does not presently attest scientific mechanism accuracy or user spending consent. A successful quota audit is not a staged budget approval.

## 3. Small contract addition at the existing seam

### 3.1 Case selection and declaration

Recommended names:

- `TimingCase.acceptance_contract`, default `None`.
- One `ACCEPTANCE_CONTRACTS` entry named `empirical-launch-active-v1` in `target_timing_cases.py`.
- One empirical CP price format, `empirical-cp-readiness-v1`, handled inside `context_readiness.py`.

The table contains the observable definitions and policy treatment, not prices or approvals. Register only the approved CP1/CP2 deterministic long pair. A third case would need a registry entry and its own evidence, not another caller name check.

The method declaration is a content-bound input, created exclusively before acquisition/selection can use acceptance data. It names:

1. Case/configuration/target/arguments and resolved execution environment.
2. The contract identifier, producer/reader/graph source pins, exact clocks and units, estimator and exclusion rules.
3. Which input purpose supplies each measured quantity and the qualified operand release to which it applies.
4. A finite, explicitly ordered policy list using the existing `ForwardLanes` and `PeerHolds` vocabulary; transport-stratum treatment; all composition assumptions.
5. Required rank/phase/repetition/ordinal coverage and the immutable pool/holdout rule.
6. Forbidden native acceptance acquisition IDs and artifact identities. Before native captures exist, bind their predeclared case/marker/purpose; add their released digest inventory before reading prices for final comparison.
7. The multi-policy verdict rule and an explicit statement that no physical-clock or sensitivity-width pass is claimed.

The new reader must reject missing/unknown contracts, wrong case/configuration, forged domains, a physical-v1 artifact with a new header, and any supplied numeric cells not reproduced from the raw empirical sources. No `skip_clock`, `allow_unqualified`, or generic legacy exemption.

### 3.2 Concrete multi-policy recommendation

Use the existing scheduler once per predeclared candidate and retain every candidate result. Recommend a conservative, simple aggregation rule: an overall empirical PASS requires every declared candidate to complete and pass every required cell; report candidate-specific PASS/FAIL/UNQUALIFIED as well. A candidate rejected by diagnostic holdouts remains a recorded rejection and cannot be silently removed to obtain an overall PASS. Any change to the candidate set or estimator creates a new method identity and needs fresh unopened validation evidence.

This avoids a fitted winner, a silent serial default, and a false sensitivity certificate. It is a routine implementation recommendation supported by the approved route, not another request to choose the route. A point policy is allowed only when it is explicitly declared before validation; it must not be described as an observed mechanism merely because its numerical result passes.

Do not add a policy framework to the core engine. `ReadinessBudget.bind_strategy`, `ForwardLanes`, `PeerHolds`, and the existing `p2p_attention` builder already represent the required alternatives. The new format binds an explicit candidate to the same graph interface and records the provenance of that choice.

## 4. Measured inputs versus model assumptions

| Quantity | Existing relevant producer/reader | Required empirical meaning |
| --- | --- | --- |
| GPU work by role | `context_budget_diagnostic.py::causal_pair/installed`; `context_budget_analysis.py::CausalPairInvocation`; `context_budget.py::read_profile/check_samples` | Actual launch-owned activity, with rank/step/phase/microbatch/invocation/role coverage. Reuse raw role samples. A role's GPU-active union is a measured observable; treating it as a wait-free graph service duration is a declared model assumption. It is not the whole elapsed price. |
| Host issue and gaps | `context_attention_landmarks.py::AttentionLandmarks`; `report_attention_landmarks.py::decoded/evidence/conserve` | Actual host `perf_counter_ns` brackets, with issuer and semantic action identity. Every host segment is assigned once to a graph action or a named exclusion. Do not invent zero issue time or substitute device activity for it. |
| Device elapsed landmarks | The same observer's CUDA-event offsets from enclosing CMD start | Measured in that device clock only. Their mapping to eligibility/ready events is declared, not an independently certified host/device physical alignment. Preserve raw observations and unresolved ordering. |
| Directed32MiB transport | `analyze_cp_p2p_benchmark.py::_pair_rows/assemble/analyze`; `context_readiness.py::transport_statistics` | Actual topology/group/direction/primitive/extent and host-issued Work/consumer semantics. Retain isolated and simultaneous four-pair coverage. Reopen original analysis/ownership, not a hand-authored median table. State that exported timestamp-derived durations are the declared instrument observable, not a physical certificate. |
| Lane arbitration and holds | Existing late-peer reports, `interval_policy` | Observation verdicts remain qualified/unknown/failed as actually measured. Explicit policy assumptions populate graph arguments without altering those verdicts. A physically supported falsification cannot be erased by a declaration. |
| Post lag / traffic discrepancy | Actual post/issue/Work and transfer controls | Measure if used numerically. If unbounded, report uncertainty as unknown. Do not smuggle an implicit zero residual or a fabricated residual interval into a spending claim. An intentionally omitted effect is named as a model assumption, not a measured zero. |
| Native compute reference | `analyze_nsys_launches.py`, `analyze_old_dense_native_controls.py::summarize_steps`, `analyze_target_dense_q6.py::attribute_native` | Launch-attributed complete-step GPU-active union, and independently computed forward/backward/optimizer unions. Keep source ownership, orphan, exclusion and residual accounting. Unknown mechanism is distinct from unknown launch ownership; the latter is not waived. |
| Native step reference | `analyze_target_dense_q6.py::native_steps` | Matched timing-off windows, maximum corresponding rank completion for each ordinal, then repetition-local medians. Never use profiled wall time as the reference. |
| Allocation bounds | `operand_pilot_bounds.py`, `operand_pilot_evidence.py`, `target_dense_timing_matrix.py::unit_contract` | Operational measured-component bounds. CP1 16 and CP2 56 registered units are not model-accuracy or budget approvals. |

### Producer work that still exists

A search of the inspected integration code found the exact `qualified-wait-free-replay` ledger schema in the v1 reader, not a production H800 writer. The complete independent producer used by `U/profiler/test_context_readiness.py` is a CPU contract fixture. The long case-bound observer rules/diagnostic input evidence are also still required at `attention_elapsed_plan.py::observer_rules`; the short observer cannot be borrowed.

Consequently, an admission-only edit is not enough to finish this route. Build one empirical normalization/export path inside `context_readiness.py` that produces measured device/host cells from the existing launch ledger and landmark sidecar, with strict run, operand, action and source binding. Do not claim those two existing formats already emit the new price artifact.

For hardware production, keep the existing diagnostic replay entry rather than adding another general runner. The narrow instrument slice belongs to `context_budget_diagnostic.py` and `context_attention_landmarks.py`, with its invocation at `target_dense_fake_work.py` and its allowed mode declaration in `context_budget_protocol.py` only as needed. The existing `--budget-diagnostic` and `--attention-replay` paths are currently mutually exclusive; do not simply combine their CLI flags. Attach only the required host-action observations to the diagnostic purpose, reusing dispatch identities and preserving every underlying Work call, copy-before-use and parent exclusion. Avoid stacking two wrappers that each drain the same completion.

The empirical ledger must represent host intervals and device intervals separately. It must not synthesize the v1 `common_aligned_ns` proof by inserting0 or250000 into `clock_error_ns`. Reuse interval arithmetic within each observed domain, semantic call/dependency ordering and actual qualification; keep cross-domain graph placement as a named assumption. A missing action bracket, missing role, orphan launch, changed backend, mixed operand release or unmeasured host gap refuses before price creation.

Pool only ordinals5–9 using the existing median convention. Validate every held-out ordinal10–14 without re-estimation. Keep all repetitions and raw samples in the empirical artifact; do not silently pool away a failed repetition. Same-domain device, host, and exclusion checks remain executable even when a physical cross-clock bound is unknown. Declare the held-out statistics before collecting the data; do not reuse v1's `deviation + physical_uncertainty` inequality while pretending its physical term became known.

For transport, the current directed report lacks the complete `context_readiness.evaluate` wrapper identity/purpose/instrument/operand lineage. Add a narrow adapter over the authenticated A report, binding the actual independent transport acquisition and its workload/environment, rather than claiming the transport run consumed the later formal operands. The formal price binds both that transport release and its own real qualified operand release. Preserve direct versus grouped accounting, raw failed waves and selected-stratum rules. Fresh transport validity and an accepted empirical adapter are later measured deliverables; the old `h800_1128f` result stays negative.

## 5. Freeze and acceptance opening

Use the current release chain and analysis plan, with two explicit operations rather than a second framework:

1. **Predict with acceptance sealed.** Resolve strict and replay releases through `MatrixRelease`; load method and empirical price artifacts; verify all forbidden identities. Use `prepare_sample`, `bind_context_sample`, `checked_budget`, and `simulate_sample(..., actual_ms=None)` to produce every declared candidate's event-on prediction for all three repetitions and ten ordinals. Produce the replay compute observable using existing attribution code. Seal a prediction manifest containing method/price/input/source hashes, exact candidate and sample inventory, output hashes and failures. This operation must not call `native_steps`, `attribute_native`, or read native rank timing/profile values.
2. **Open and compare once.** `submit_target_dense_q6_analysis.py::prepare_plan` binds that prediction manifest in its existing source-bound plan. `analyze_target_dense_q6.py::main` verifies it before calling the native readers. Write an exclusive acceptance-opening record containing prediction manifest digest, native release/selection digests and the source-bound comparison plan. The comparator reads predictions; it does not recompute or select a different candidate from native values. Any changed price, policy, method, source or prediction refuses against that opening record.

Release metadata and hashes may be checked to establish readiness without consuming acceptance values. `released_native_reference` currently loads a business summary for release checks; ensure empirical preparation does not expose embedded timing values to price-selection functions. The acceptance embargo covers semantic value access, not merely the absence of a file named `acceptance.json`.

Apply the freeze/open discipline to CP1 too. CP1 has no CP price or same-stage transport; it still needs a frozen observable/method/prediction identity and matched native reference. Do not manufacture CP2 policy requirements for CP1.

**Compute endpoint honesty:** current `analyze_formal` calls `compare_compute(native, by_mode['on_nvtx'])`. Its prediction operand is the profiled single-GPU replay GPU-active observable, not the CP scheduler's elapsed attention span. Preserve the registered replay-versus-native compute comparison in the contract and label it explicitly. The empirical route must not quietly claim that this also validates every scheduler node's compute duration. Scheduler event-on step predictions remain the independent step test. Any additional graph-active diagnostic must have a separate label, not replace the existing compute observable unnoticed.

Reuse `target_dense_q6.py::compare_compute/compare_steps/error`: every cell uses its own within-repetition median; per-sample errors remain visible; actual zero yields undefined relative error, not PASS. Report GPU activity sum minus union as overlap only, not a measurement of waiting.

## 6. Staged budget admission without physical approvals

### Existing seam and minimum authority addition

Add one pure validator to `H/target_timing_admission.py`, used before platform authentication/submission and again at reservation. It validates a separately approved, content-bound resource document against the exact prepared plan and requested unit. Reuse `admission_lock`, receipt inventory, `audit_jobs`, exclusive reservation writes and the existing launcher lifecycle.

Use one small approval-only table, recommended `H/target_timing_resource_approvals.py::STAGED_BUDGET_APPROVALS`, initially empty. It contains only lead-registered digests following explicit user approval; it is not a new measurement framework. A caller cannot authorize its own document by supplying its hash. This separate authority is needed because changing approval membership must not change the source hash of an already prepared scientific run. Follow the existing narrow pattern in `submit_cp_p2p_benchmark.py`: freeze the validator and producer code, exclude exactly the approval-only table from the producer closure, and record/reopen the approved document in the submission receipt. Do not exclude arbitrary admission modules or any executing instrument. Do not modify the protected physical approval table.

The approved resource document must bind:

- User decision reference, approval time, stage/purpose, exact case set, fresh run marker(s) and exact prepared plan hash(es).
- Contract/method identity and immutable prepared-input identities; target/configuration/runtime/image and source mount identity already frozen by the plan.
- Hardware type, concurrency ceiling, number of submissions, permitted units/attempts, per-allocation elapsed cap, total GPU-minutes and CPU/storage limits.
- Personal cloud paths, expected artifact volume, retention/stop conditions and whether any replacement is authorized.

An approval for transport acquisition cannot authorize a formal operand store, native timing, replay matrix or repeat run. Existing allocation-v1 replacement capacity does not itself grant a budget for another attempt. Reserve approved slots atomically using existing receipts; count reserved, active and already consumed allocations. Compare the actual serialized job resources with both plan and budget. Enforce the approved wall-time cap using the existing owner lifecycle and authorized stop mechanism; record actual cost and terminal status. Do not alter native training/I/O failure behavior.

### Call sites

- A acquisition: `H/submit_cp_p2p_benchmark.py::plan` produces the frozen plan; its `main` constructs `ResourceConfig` and calls `spawn_tasks` directly. It does **not** call the native timing executor. Put the shared permission check and reservation at this actual A call site before platform use. The lead verified this correction during preparation; resource admission must not assume the native executor already covers A.
- Formal operands: `H/submit_target_overlap_operands.py::prepare_plan` / its execution path through the native executor. Stage identity distinguishes ordinary fifteen-step operands from diagnostics/pilots.
- Native timing: `H/submit_target_native_timing.py::prepare_plan/execute`.
- Replay units: `H/target_dense_timing_matrix.py::prepare_matrix/validate_matrix` bind method identity; `H/submit_target_dense_timing_matrix.py::main/reserve` enforce approval before platform use and under the existing lock.
- Measurement diagnostics using other existing launchers receive the same validator only when that actual stage is implemented; no unrelated launcher refactor.

At design time the proposed full A acquisition is **8 H800 for15 minutes, maximum2 GPU-hours, not approved**. No approval entry or resource document should be fabricated now. The current eight-GPU concurrency limit remains. Future formal-store, timing and replay budgets must be concrete separate proposals.

`evaluate_t05_transport_sensitivity.py` needs no empirical success branch. Retain it as an optional authenticated uncertainty report; the empirical admission report records its old status as unknown/failed/not evaluated as appropriate and separately records the staged authorization. Never rename its unknown width to a budget PASS.

## 7. Ticket05 honesty and dependency order

**Criterion3 software revalidation passed on 2026-12-04.** The checked2026-11-26 result remains the historical v1 contract result; the new effective result is recorded in `test_report_2026-12-04_empirical_price_contract_slice1.md`. Independent CPU observations passed the new producer/reader, scheduler and refusal checks. The effective count is **5/9 verified (1/3/4/5/8)**; criteria2/6/7/9 remain open. This does not establish H800 prices or formal timing acceptance.

Avoid a circular dependency:

| Stage | Can complete without formal06/07 outputs? | Completion evidence |
| --- | --- | --- |
| 05 empirical software preparation (C2/C3/C7 contract) | Yes | Full-size CPU contract fixtures with independent raw sources; producer/readback/scheduler and refusal tests; method/policy treatment implemented; existing allocation/pilot facts preserved. No H800 accuracy claim. |
| 05 actual transport requirement (C6) | Needs separately approved acquisition, not formal06/07 | Real complete topology-bound transport measurements and empirical adapter readback; historical failure retained. |
| 05 staged spending decision (C9) | Yes, for the exact next stage | Concrete prepared plan and approved limited resource scope, or an explicit stop/resize result. No physical width claim. |
| 06/07 | After applicable05 preparation and stage approval | Their own formal operand release, all-rank strict checks, native timing capture/release and required containment. |
| 08 | After06/07 measured foundations | Actual formal price inputs, holdouts, prediction freeze, acceptance opening, complete comparisons and attribution. |

C2 software paths may be exercised with CPU fixtures now, but a fixture does not satisfy the later case-bound hardware observer/ledger slots. C3 must not demand the future formal operand store as its CPU software acceptance input. Conversely, final `context_readiness.read` must still demand genuine released operands for an H800 formal comparison. These are different acceptance stages, not a bypass.

## 8. Minimal ownership slices and targeted verification

No checks listed here were run in this assignment. New node names below are proposed additions, not claims about existing tests.

### Slice1 — empirical declaration and price seam (first implementation)

Owner files: `H/target_timing_cases.py`, `H/context_readiness.py`, the small dispatch change in `H/analyze_target_dense_q6.py::read_formal_budget`, and `U/profiler/test_context_readiness.py`. Add only the necessary registry/format selection and measured-versus-assumed semantics; reuse `ReadinessBudget` and graph strategies. Do not touch core scheduling or old physical readers to make a test pass.

Existing focused nodes to preserve:

- `U/profiler/test_context_readiness.py::test_price_drives_formal_scheduler_with_acceptance_sealed`
- `...::test_refuse_before_acceptance`
- `...::test_refuse_at_freeze`
- `...::test_measurement_run_exclusions_at_all_budget_entries`
- `...::test_interval_budget_needs_both_early_releases`
- `U/profiler/test_target_dense_timing_matrix.py::test_cp_numerical_price_gate_precedes_sample_access`

Add in `test_context_readiness.py`:

- `test_empirical_contract_reopens_all_rank_measured_inputs`: deterministic PP4 CP2/world8, all phases/repetitions/windows; actual independent CPU measurements in a CPU domain, never an H800 pass. Every device/host/transport cell reproduces; explicit unknown physical status remains unknown; assumed policy executes the real scheduler.
- `test_empirical_peer_delay_changes_wait_not_frozen_price`: delay a peer post; local price bytes and local readiness stay fixed, exposed wait and PP successor change; directed transfer has one charge/two endpoint views.
- `test_empirical_contract_refuses_relabelled_or_missing_measurements`: wrong contract/case/domain, v1/v5 relabel, missing host action, absent direction/extent, pilot, foreign qualification, source drift, accepted-data lineage, duplicate/missing rank/repetition/ordinal and changed numeric cell all refuse.
- `test_empirical_policy_set_is_frozen_before_holdout`: changing/deleting a losing candidate or altering held-out evidence cannot produce a new PASS under the same declaration; unknown holds never become measured booleans in the report.

**Done:** the public reader and real scheduler accept a fully bound independent CPU empirical artifact under the new declaration, refuse every missing/foreign/acceptance-derived input above, and preserve all old physical-v1 refusals. This verifies the new effective C3 software contract only. No hardware slot, old clock/spending result or ticket completion is inferred.

### Slice2 — real empirical observation/export adapter

Owner files: the necessary portions of `H/context_budget_diagnostic.py`, `H/context_attention_landmarks.py`, `H/context_budget_protocol.py`, `H/target_dense_fake_work.py`, and empirical normalization in `H/context_readiness.py`. Reuse `context_budget_analysis` classification and the observer's actual boundary inventory. Freeze the final method before requesting the observation allocation. This owner must coordinate the shared `context_readiness.py` edit after Slice1 rather than overlap it.

Add focused collector/adapter nodes in `U/profiler/test_context_readiness.py` (or the existing observer test file where the instrument is exercised): `test_empirical_host_device_domains_remain_separate`, `test_empirical_observer_preserves_work_and_copy_order`, `test_empirical_export_requires_complete_action_inventory`, `test_empirical_transport_adapter_reopens_original_acquisition`. Positive: real raw CPU observations traverse exporter and reader; negative: missing host segment, duplicate wait charge, wrong source owner, mixed clocks presented as certified, fabricated transport median, grouped/direct substitution and failed required transport cells refuse. Device/host observer perturbation is measured and disclosed; it is not corrected by an arbitrary scale.

Hardware completion remains pending until approved runs produce the corresponding authentic H800 artifacts. Do not convert a successful CPU adapter test into measured transport, compute, or issue evidence.

### Slice3 — resource permission at existing submission seams

Owner files: `H/target_timing_admission.py`, the small approval-only table described above, exact native/A/replay call sites in section6, and targeted existing launcher tests. No source/test ownership in the concurrently reviewed warmup change.

Reuse existing nodes:

- `U/profiler/test_target_timing_cases.py::test_native_mock_dry_run_resources_hashes_mounts_and_admission`
- `...::test_native_changed_source_is_rejected_before_platform`
- `U/profiler/test_target_dense_timing_matrix.py::test_strict_dependency_before_reservation`
- `...::test_concurrent_submitters_cannot_take_same_slot`
- `...::test_serialized_unit_matches_plan`

Add a small `U/profiler/test_target_timing_budget.py` if no existing file owns this shared admission seam: `test_staged_budget_matches_exact_plan`, `test_budget_refusal_precedes_platform`, `test_budget_reservation_cannot_exceed_stage`, `test_budget_does_not_register_physical_approval`. Positive: an explicitly test-registered approval authorizes one matching fake submission. Negative: empty approval table, self-nominated digest, changed plan/input/contract, wrong stage/case/marker/image/path, extra GPU/time/unit/attempt, cumulative exhaustion and concurrent over-reservation refuse. Fixture approval never enters a production registry.

### Slice4 — prediction sealing and final comparison

Owner files: `H/analyze_target_dense_q6.py`, `H/submit_target_dense_q6_analysis.py`, a narrow addition to `H/target_timing_release.py` only if needed for the opening record, and Q6 tests. Keep comparison arithmetic unchanged unless a direct test demonstrates a defect.

Reuse:

- `U/performance/test_target_dense_q6_pipeline.py::test_all_rank_sample_pairing_modes_and_failure_preservation`
- `...::test_complete_released_attempts_feed_formal_comparison`
- `U/profiler/test_target_dense_q6_launcher.py::test_image_and_q6_changes_refuse`
- `...::test_mutated_source_is_rejected`
- `U/profiler/test_target_timing_cases.py::test_qwen_q6_no_rank_phase_repetition_cancellation` as an unchanged arithmetic regression, not long-case evidence.

Add `test_empirical_predictions_precede_native_value_access` with native readers replaced by fail-on-call sentinels during prediction; exercise both CP1 and CP2. Add `test_empirical_opening_refuses_changed_prediction_or_method` and `test_empirical_all_candidates_keep_failed_cells`. A deliberately failed rank/phase/repetition and an incomplete candidate must remain failed/unqualified, not disappear into medians or policy selection. Confirm all ten samples are retained and relative error at actual zero is undefined.

### Preservation checks, narrowly selected after relevant source edits

- `U/profiler/test_operand_pilot_bounds.py::test_registered_cold2_allocation`
- `...::test_historical_cold2_cli_after_policy_replacement`
- `...::test_op1128a_fresh_producer_freeze`
- `...::test_required_worker_module`
- `...::test_cold2_registration_rejects_invalid_report`

The existing `operand_pilot_bounds.py::verify_worker_sources` authenticates the exact sealed `op1128a/cold2` source-map digest before using its historical inventory. Keep that code and its source-map/report pins exact. New reader imports cannot expand that historical producer inventory. Fresh producers still require the live transitive closure; no historical marker-only exemption.

Protected physical tests can be run by the lead after the concurrent warmup review settles, without editing that test file: `U/profiler/test_cp_p2p_benchmark.py::test_axis_approval_reopens_scoped_producer`, `::test_original_capture_receipt`, `::test_exact_width`, and `::test_unknown_width_cli_keeps_authenticated_diagnostics`. Their expected physical approval refusals and unknown widths remain unchanged.

## 9. Checkpoint and implementation handoff

Current implementation checkpoint, 2026-12-04: Slice1 price-contract software verification, Slice3 staged admission, Slice2 raw CPU observation export/source reopening, and Slice4 prediction sealing/acceptance opening are complete on CPU/mock inputs. Actual H800 transport and formal timing evidence remain gated on their own approvals. Keep I007 separate and preserve the registered A acquisition contract.

Dependency order for implementation is `Slice1 -> {Slice2, Slice3} -> Slice4`, with serialized ownership for any shared source file. CPU software preparation can proceed now. Actual transport collection and later measured formal evidence depend on their own resource approvals. Subsequent05 closure enables06 and07 without requiring their results in advance;08 still needs both measured foundations.

**Slice1 completion, 2026-12-04:** the empirical declaration, public reader, candidate binding and existing PP4 scheduler passed the specified positive and refusal checks on independent CPU observations, with the selected preservation suite. The lead accepted the effective Criterion3 software revalidation; the exact run and limits are in `test_report_2026-12-04_empirical_price_contract_slice1.md`. This does not supply an H800 price, close Ticket05, or change physical approval registries.

**Slice3 completion, 2026-12-04:** the shared validator is enforced at the CP transport, native timing, operand and replay submission seams. The focused CPU budget, source/plan binding, concurrency/serialization and physical-refusal checks passed; details are in `test_report_2026-12-04_staged_budget_admission_slice3.md`. The production approval registry remains empty; no platform submission occurred.

**Next implementation route:** continue with the remaining Ticket05 criteria 2/6/7/9 through their existing source, input, transport and approval boundaries. Slice4 now predicts every declared candidate and sample before native acceptance values are opened; its manifest is bound into the source-bound comparison plan, changed predictions or methods are rejected, and failed/incomplete cells are retained. Preserve comparison arithmetic and the separate compute/step observables. GPU measurement and budget approval remain separately gated.

**Real unresolved authorization:** the proposed8-H800/15-minute A acquisition, and every later GPU stage, are not yet approved. Missing genuine transport/local-observer/strict/formal artifacts are future work, not discretionary design choices. No additional route-selection question is necessary before this first implementation slice.
