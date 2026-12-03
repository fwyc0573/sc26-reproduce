# F031 and A/B/C consolidation

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded bounded read-only investigation by `5c48027a`, exact compatibility gaps, merge order and minimum checks. No merge performed by the investigator. |

## Scope and ownership

Lead owns Git and integration acceptance. Consolidate into `trace-fidelity-cp2-consolidation`, preserve all published ancestry and protected historical evidence, and never change main. Calibration success is not required for CPU integration: its SQLite readers, Python contracts and purpose/source checks are CPU paths. The actual prerequisite is source release and a stable accepted B repair commit. A fresh B calibration may run concurrently only when the files changed by C integration are absent from its pins. Actual `20261203cal02` pins contain exactly one C file: immutable `target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json` under T, SHA-256 `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`. Preserve that receipt byte-for-byte through the entire merge and calibration.

The existing A/B/C closure reviews remain complete. This is the requested unresolved combined-tree work, not another broad closure review or hypothetical SQLite mutation campaign. No spending registry or measurement threshold may change.

## Exact F031 evidence

B report: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-t05-slice-b-r19/codex-review-081cd91e-f30f-4481-959a-41d1e384635c/review.md:93–101`.
Original reproduction: `/data/ycfeng/tmp/codex-review/081cd91e-f30f-4481-959a-41d1e384635c/tmp/sliceA.py`.
Observed P/Q failures: actual A caller with B helper cannot import `compatible_wait_times`; binding `prove_source(..., use_start=...)` rejects the keyword. This is not the unrelated A review's same-numbered correlation-zero finding.

`H=tests/integration/megatron_fidelity`, `U=tests/unit_tests/profiler` below. Current A `H/cp_p2p_profile.py` also needs `cupti_times`, `known_id`, `known_stream`, `time_columns`; expects five-item `sync_activities`, `activity_ns`, set-valued `instances`/`wait_instances`, correlation-valued producers, and `instance_events`/`consumptions`/`event_consumptions`. B's helper uses four-item targets, `interval`, scalar instance indices and owner-tuple producers, and has stronger `ProcessDependencies`/owner checks. Simply restoring imports/one optional parameter does not reconcile these contracts.

A checks first-use **API start**; B checks first dependent **device start**. Preserve both callers' declared meaning and causal rejection behavior. Do not silently substitute one time boundary for the other or remove owner/source checks. Prefer one coherent shared implementation and updated direct callers; do not create duplicate helper implementations or a compatibility wrapper only to satisfy an obsolete fixture.

## Normal-history merge order

1. Commit the lead's current C task records, preserving all other untracked artifacts.
2. Merge complete A `face20a93e885308d38732a88ef4aa2c6bc3ebe9` into C. Read-only analysis finds no common modified paths since A/C base `89c89eb9219481679c18d89588839c53ef9d6bac`.
3. After I005 repair review and B commit, merge its full successor including `25f53881b8ead418184f0a9810dae91181d2ee9f`. A/B base is `4d31ae697ef4138ebf3da22ed288c767c56b2f55`; B/C base is `89c89eb9`.
4. Resolve the listed contracts, run only affected checks, inspect outputs, then obtain one combined-change review. Commit/push normally. Common modified paths below are not yet an observed Git conflict list.

## Overlaps and direct dependants

| File | Required preserved behavior |
| --- | --- |
| `H/late_peer_profile.py` (A/B) | Unified event/history/owner representation and actual caller contracts above; retain B process dependency validation. |
| `H/capture_target_native.py` (B/C) | B late-peer/clean-screen entry isolation and scratch outputs; C recording marker/identity/native_writes. |
| `H/context_budget.py` (B/C) | C streaming sha256 already supplies B's Python3.10 repair; retain C bind_window provenance, no duplicate hash implementation. |
| `H/context_budget_protocol.py` (B/C) | Both screen_plan and operand_pilot uses and refusal conditions in validate_replay_mode. |
| `H/context_operand_runtime.py` (B/C) | B screen_capture, single native Work/surplus-wait placement/clean exchange; C operand_capture and case-bound observer_rules. |
| `H/target_dense_fake_work.py` (B/C) | Both CLI purposes, validation and replay arguments; C PilotCosts/recording identity and B screen cost exclusions/NVTX. |
| `H/target_dense_timing_matrix.py` (B/C) | B required_paths callers with C strict transitive/path-loaded walker and include_operand_pilot; ordinary_capture refuses both diagnostic purposes; retain allocation-v1. |
| `U/test_context_attention_landmarks.py` (B/C) | B surplus-wait equality checks and C full evidence mock for complete pilot reader. |

Direct dependants not in the overlap list: `H/late_peer_plan.py` assumes 51 reader modules all under H while C's walker admits path-loaded external dependencies; reconcile against actual transitive closure without loosening provenance or replacing a count blindly. `U/test_late_peer_intervals.py` has an r15 old-A import/signature assertion; replace it with an actual combined caller check, not a compatibility shim. `H/operand_pilot_bounds.py` compares live pilot source membership to frozen inventory; preserve cold2 pins and verify the combined consumer, without reclassifying already-accepted historical C5 evidence.

## Bounded existing verification

These nodes were identified, not rerun by the read-only investigation:

- Original `sliceA.py` import/binding behavior, inspecting printed verdicts rather than exit status alone.
- `U/test_cp_p2p_benchmark.py`: `test_profile_chain`, `test_owned_work_activity_order`, `test_explicit_work_instance_history`, `test_work_api_and_activity_targets`.
- `U/test_late_peer_intervals.py`: `test_work_wait_extent_ends_before_first_use`, `test_unavailable_wait_time_retains_only_valid_ownership`, `test_modern_event_source_contradictions`, `test_clean_replay_matches_native_handle_inventory_and_wait_placement`, `test_modern_reader_requires_transitive_sources_and_loaded_helpers`.
- `U/test_regime_screen.py::test_clean_history_round_trip_and_formal_separation`.
- `U/test_operand_pilot_bounds.py`: `test_observed_volume_and_separate_timed_pilot_window`, `test_task_module_sources_checks_path_loaded_modules`, `test_registered_cold2_allocation`.
- `U/test_context_attention_landmarks.py`: `test_elapsed_pair_has_no_surplus_wait_cmd_delta`, `test_complete_pilot_reader`.

Acceptance: both actual callers work with unchanged causal meaning; both diagnostic purposes stay separate from formal evidence; native Work/marker-free timing checks remain intact; complete source closure is bound; the combined C consumer still admits historical 16 CP1/56 CP2 units <=105 minutes. No fresh measured price, clock bound, formal eligibility or spending approval follows from these CPU passes. Add only regressions required by a concrete combined-tree defect.
