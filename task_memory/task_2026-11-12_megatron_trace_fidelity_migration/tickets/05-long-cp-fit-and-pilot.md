# 05: Long-sequence fit screen and spending decision

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Split the active work into 05a fit/readiness and CPU admission, 05b one bounded H800 transport measurement, and 05c static staged budget admission; 05b is a direct dependency of Ticket08 only. |
| 2026-12-06 | Repaired the relocated-checkout `TRACE_PARSER` fixture and passed the focused CPU source/approval/budget checks; this does not add H800 transport, runtime/storage or spending evidence. |
| 2026-12-06 | Recorded the read-only remote native-input visibility audit and confirmed that retained `op1128a` pilot stores do not provide current formal inputs or Criterion6 evidence. |
| 2026-12-06 | Recorded current-source Criterion6 plan parity and guarded cleanup of three validation outputs; the transport/runtime/storage evidence gap and Criterion9 TODO remain open. |
| 2026-12-05 | Recorded guarded removal of 37 completed empirical and transport scratch targets; Criterion6/9 and the no-new-capture boundary remain unchanged. |
| 2026-12-05 | Removed five completed Criterion2 validation logs after ownership, process, `/proc/*/fd`, and `lsof` checks; released 151,552 allocated bytes and preserved durable reports. |
| 2026-12-05 | Removed completed Criterion2 r7 harness/focused scratch after process, `/proc/*/fd` and `lsof` checks; released 106,496 allocated bytes and recorded the bounded Criterion6/9 CPU route. |
| 2026-12-05 | Removed two completed task-created index files after process, `/proc/*/fd`, and `lsof` checks; released 233,369,600 allocated bytes and corrected stale Criterion2 scratch-path records. |
| 2026-12-05 | Removed 27 inactive historical review scratch directories; exact cleanup and disk-space evidence is retained in the dated task report. |
| 2026-12-05 | Refreshed the current-source Criterion6 plan-only check (75/75 pins); historical scratch cleanup is complete and the no-new-Track-A-capture decision remains in force. |
| 2026-12-05 | Criterion7 software contract passed: assumptions and clock domains are explicit, held-out policy is frozen, and a failed clock certificate is refused; physical clock evidence remains failed/unknown. Ticket05 is 7/9. |
| 2026-12-05 | Completed r7 target-first Criterion2 harness refresh: 581 passed with 0 failures, errors or skips; Criterion2 is PASS and Ticket05 is 6/9 verified. |
| 2026-12-05 | CP replay primitive import seam passed CPU verification; native I/O/replay import/API mismatch reproduced in the checkout and baseline archive, so Criterion2 remains open. |
| 2026-12-05 | Corrected that diagnosis: checkout-first ordering caused the apparent import/API mismatch; target-first native I/O/replay passed 31 tests, while the complete harness remains open on stale source-bound fixtures and contracts. |
| 2026-12-05 | Refreshed all six PP4 long-case readiness and CPU receipt manifests against target commit `685fb8bd`; source validation passed for 12 records and 1722 unique paths. |
| 2026-12-04 | Slice4 prediction sealing/opening passed CPU/mock verification; Ticket05 remains 5/9 and no native acceptance values or approvals were added. |
| 2026-12-04 | Slice2 CPU observation export passed; Slice4 prediction sealing is the next software step, while Ticket05 remains5/9 and production approvals are empty. |
| 2026-12-04 | Completed Slice2 CPU observation export and source-reopening reader checks; Ticket05 remains5/9, with production approvals empty. |
| 2026-12-04 | Verified Slice3 staged admission on CPU; production approvals remain empty and Slice2 is next. |
| 2026-12-04 | Revalidated the effective empirical Criterion3 software contract on CPU; effective count is5/9, with2/6/7/9 still open. |
| 2026-12-03 | Adopted the user-approved empirical contract; reopened Criterion3 for explicit contract revalidation. Four unchanged criteria carry forward;2/3/6/7/9 remain pending. |
| 2026-12-03 | User reopened A CPU measurement preparation; criteria remain 5/9 and new GPU experiments/contract changes still need concrete decisions. |
| 2026-12-03 | Completed bounded CPU diagnosis without passing additional criteria; clarified that recording case selection and allocation-v1 are already implemented, while measured/formal evidence remains absent. |
| 2026-12-03 | Preserved Criterion 5 acceptance (5/9); recorded reviewed negative B precision, bounded F031/P2 closure, and the user's deferral of further A capture/control preparation. |

**What to build:** the evidence that decides whether the long-sequence context-parallel case can be
run at all, and at what shape — before any terabyte-scale recording is authorized. At the end of this
ticket the project either proceeds to tickets 06 to 08 at a named shape, proceeds at a reduced shape,
or stops with the specific missing bound named.

The user decided that sequence length 256 does not represent real training and that context
parallelism is to be calibrated at no less than 2048 tokens per context-parallel rank. The first
target is therefore total sequence 4096 at two context-parallel ranks. Nothing about that shape is
measured yet: not whether it fits in device memory, not whether single-GPU replay of it fits, not
what a 32 MiB peer transfer costs, and not whether the two attention lanes of one rank still fail to
overlap. Four separate mechanisms in the harness also refuse a new case name today, so "register a
case and run it" is not yet true.

The order matters because the expensive thing is the operand store, estimated at about 1.35 TB for
the long two-rank case against 0.98 TB at 256. A short native run can disqualify a shape for a few
GPU-minutes. It cannot establish that replay of that shape fits, that a price can be produced and
consumed, or that the predicted step is insensitive to what is still unknown. Those are the three
things that must be true before the store is written.

**Active decomposition and dependency contract (2026-12-07):**

- **05a — fit/readiness and CPU admission:** retain the existing long-case fit screen, deterministic
  qualification, source-bound readiness, replay allocation bounds and CPU contract checks. This work
  establishes whether the named long cases are technically ready; it does not produce a formal H800
  transport price.
- **05b — bounded empirical CP2 P2P measurement:** run one `32 MiB` CP2 transport measurement on
  `8 H800` GPUs, with a hard `20 minute` wall-clock limit, at most `3 H800-hours`, at most `20 GiB`
  of retained storage, and at most one replacement when the platform itself fails. A business or data
  failure does not trigger a blind retry. The result must preserve structured strict-probe, simultaneity
  and uncertainty observations, including a truthful negative result when a gate is not met.
- **05c — staged budget ledger and resource admission:** keep the static resource ledger, per-stage
  limits, stop conditions and admission checks separate from the empirical transport result.

The active graph is `MG -> {05a, 05c, 06, 07}`, then `05a + 05c + MG -> 05b`, and
`{05b, 06, 07} -> 08`. Therefore 05b is a dependency of Ticket08 only; Ticket06 and Ticket07 do
not wait for the 05b transport price. Across 05b, 06 and 07, active GPU use must remain at or below
`TASK_GPU_LIMIT = 8`.

**Three facts that make this ticket necessary, each verified on review `d682dd8d`:**

- Single-GPU replay stages every receive for a step on device before compute. At 4096 that is
  192 transfers of 32 MiB, about 6 GiB per rank, against 0.375 GiB at 256. (Those are the two-stage
  figures this ticket was written with. At the four-stage geometry chosen later it is 96 transfers
  and 3 GiB per rank-step.) At 256 the second strict
  iteration had already reserved about 74 GiB on an 80 GiB H800. So native memory is the wrong
  admission test for replay: a short native success can authorize a store for a replay that cannot
  run.
- The analytical point-to-point cost table for two ranks on one node holds 2 KiB and 10 MiB. A
  32 MiB transfer is past its last point, so the 0.39 ms it returns is an extrapolation, not a
  measurement. The 32 MiB row that exists nearby belongs to the all-reduce table. Every placement
  would agree around the same wrong number, in an unknown direction.
- The budget producer emits GPU-active unions and its own reader refuses that format for exactly
  the reason the price rule was revised. So there is currently no producible price that formal
  acceptance can consume, independently of how busy the device turns out to be. Renaming the
  header passes the first guard and fails the second.

**Active dependencies:** `MG` is required before formal Phase C resource execution. CPU/source
  work in 05a and 05c may proceed within their own scope; 05b additionally requires 05a, 05c and
  `MG`. Ticket06 and Ticket07 do not depend on 05b.

**Status:** in-progress — 05a and 05c are active CPU/source work; 05b remains a separately bounded
H800 measurement; the parent ticket is not complete until its applicable sub-ticket criteria are met.

**Current contract, updated 2026-12-05:** the user selected **“按独立实测验收”** after explicit discussion. Compute<=5% and step<=10%, actual qualified measurements, all-rank/untrimmed protocol and freeze-before-held-out rules remain. Independent physical clock precision, complete mechanism classification and independently justified sensitivity width<=5% are not hard prerequisites for this empirical route; unknowns remain unknown and each GPU stage still needs explicit scope/resource approval. See `measurement_contract_proposal_2026-12-03.md`. **Current accounting is7/9 verified criteria (1/2/3/4/5/7/8), with Criterion6 FAILED/open and Criterion9 TODO/open.** Criterion3's empirical price software contract was revalidated on 2026-12-04. Criterion7's software contract passed on 2026-12-05: policy assumptions remain `ASSUMED`, host/device domains stay separate, policies are frozen before held-out validation, and failed clock certificates are refused. The physical calibration remains failed/unknown and is retained as evidence; this Criterion7 software pass does not claim a portable physical clock bound, H800 transport price or formal accuracy result. The requested cleanup on 2026-12-05 also removed 27 inactive historical review scratch directories; the measured `/data` available-space increase was 3,199,098,880 bytes (see `test_report_2026-12-05_historical_review_scratch_cleanup.md`). The earlier rationale and dated evidence below are historical where they describe superseded prerequisites. The fresh 2026-12-05 Criterion6 plan-only audit matches across Python3.10.6 and3.12.13, validates75/75 current source pins, and creates no registered plan or receipt; its output hash is `843c0d92d0ae6de650705ec0e5dab5137c7ee937c4c03e4d964713946e42b413`. This establishes source identity only. Runtime/storage caps remain unsupported by measurement, and the user’s2026-12-03 decision against further Track A capture/control preparation remains effective.

The r7 command, log and JUnit paths were validation-time scratch. They were removed after the complete harness and focused follow-up finished and after their results were copied into durable task reports. The cleanup released `106,496` allocated bytes; no source-bound readiness, registered plan/result, provenance or approval record was removed. The bounded CPU-only Criterion6/9 route is recorded in `criterion6_criterion9_cpu_route_proposal_2026-12-05.md`.

**Initial checkout-first record, 2026-12-05 (historical; superseded below):** the CP replay primitives now import without `megatron.training`, and the source manifests pin the extracted primitive module. The first focused native I/O/replay run still failed with `get_forward_backward_func` and `unwrap_model` import/API errors in both the current checkout and a read-only baseline archive. This directly motivated the Criterion2 seam check, but the checkout-first import order made the API conclusion invalid. See `test_report_2026-12-05_criterion2_import_or_harness.md`.

**Correction, 2026-12-05 target-first environment:** the preceding import/API conclusion came from checkout-first imports and is superseded. With the fixed target `/data/ycfeng/tmp/megatron-target-685fb8b` first on `PYTHONPATH`, scratch CWD, `PYTHONSAFEPATH=1`, plugin autoload disabled, empty `CUDA_VISIBLE_DEVICES`, `--import-mode=importlib` and `--noconftest`, the focused native I/O/replay suite passed **31 tests in 9.05s**. The complete target-first harness then produced **553 passed / 11 failed / 17 errors** on the current branch and **548 passed / 15 failed / 17 errors / 1 skipped** in the baseline archive. All current failures reproduce in the baseline; the remaining failures are stale source-bound CPU fixtures, archive/path artifacts and stale test contracts. Criterion2 stays open because all required long deterministic harness paths do not yet consume fresh, source-bound, consumable inputs.


**Source-bound refresh, 2026-12-05:** the six active PP4 cases (`dense_te_cp1_s4096_pp4`, `dense_te_cp1_s4096_pp4_l28`, `dense_te_cp2_s4096_pp4`, `dense_te_cp2_s4096_pp4_l28`, `dense_te_cp1_s4096_pp4_det`, `dense_te_cp2_s4096_pp4_det`) have refreshed `generic_readiness.json` and CPU receipt inputs. Every record is `passed=true`, binds target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, and pins `cp_primitives.py` at `68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b`. Generic records contain `1712` source pins; CP1 CPU records contain `1661`; CP2 CPU records contain `1662`. Independent validation read all 12 records, 1722 unique source paths and every recorded SHA-256 with `ALL_OK=True`. The dated evidence is `test_report_2026-12-05_criterion2_source_bound_refresh.md`. The source-validation scratch was `/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r3/` during validation; r2/r3 were removed after the r7 target-first harness consumed them, while the 12 durable source-bound records remain. The r7 target-first harness consumed these inputs and passed, as recorded in the next entry; this paragraph is the pre-r7 refresh state.

**Previous state before the contract decision, 2026-12-03:** **5/9 verified. Criterion 5 is accepted.** Track C r12 full verification and the single general-purpose review (`a18486a8`, configured high, `no_findings`) admit all genuine allocation-v1 units: CP1 16/16, maximum 78.938625 minutes; CP2 56/56, maximum 101.032910 minutes, below the 105-minute cap. These are measured-component allocation projections, not formal timing results. Track A's authentic `h800_1128f` analysis remains a Criterion 6 failure: two incomplete warmups, simultaneity 8/9 cells, probe qualification 7/48 and matched skew 14/15; spending width is unknown. Its reviewed negative result is published at `face20a93e885308d38732a88ef4aa2c6bc3ebe9`. Track B r20 CPU/source closure and exact train32 inputs were accepted by the same bounded general-purpose review (`90d8dc62`, high, `no_findings`) and published at `25f53881b8ead418184f0a9810dae91181d2ee9f`; the unique serial 8-H800 calibration `20261202cal01` ran on H800 but Failed at 18:29:52 HKT. The first error is the calibration CUDA runtime lookup (I005); no rank completed or produced calibration blocks. Terminal status and all 1,845 unchanged source hashes are independently verified and released. The bounded CPU repair and independent review passed and were published as B `dad3653`. Fresh `20261203cal02` is independently verified Succeeded (`exp-1203-190149-672917`), with all8 reports complete, all42 archive files authenticated and all1,845 source pins unchanged/released. CPU extraction/recompute and independent measured-result review `678df65d` are complete (`no_findings` for truthful negative publication), published as B `a40e63d`:48/48 slots,96/96 endpoints, but16/16 triples refuse1000ns and37/96 mixed bounds exceed even the provisional250000ns. No clock-v2 or Criterion7 pass follows. Criteria **2, 6, 7 and 9** remain open. **Updated user decision2026-12-03: continuous ticket completion is required, and A CPU preparation is reopened through “恢复必要准备”; new GPU experiments need a concrete scale/budget decision. C6/spending remain unpassed.** The complete fresh B calibration has an independently reviewed mixed-clock insufficiency (I006). A/B/C integration establishes the bounded F031 CPU contract (71 targeted cases,2160 authentic A endpoints unchanged,16/56 historical allocation units admitted). The sole P2 manifest assertion finding was fixed and verified narrowly by `41b44073` after two registered-manifest cases passed; lead accepted its closure. Full joint Criterion2 acceptance is not inferred: the historical A CLI still correctly refuses current-source mismatch. Normal merge/publication and final status are recorded in progress. Preserve published WIP ancestry; append normal development-branch commits without force, leaving the main branch unchanged. See the two dated closure reviews, `check_progress_2026-12-03_resume.md` and latest `progress.md`.

**Previous state, 2026-11-29** (historical details retained):

- Done: registration of both long cases; the CPU contract for the price basis, with its producer and
  reader built and tested end to end on independent inputs (not yet an H800 price); memory-pilot
  implementation and all review corrections merged into `trace-fidelity-cp2-consolidation` (`34f6253`)
  after closure review `81f8cb36` (`no_findings`) and post-merge CPU verification (`test_report_2026-11-28_memory_pilot_cpu_verification.md`).
- Measured on H800 (`mp1128a` + `mp1128b`, `test_report_2026-11-28_memory_pilot_h800_rung.md`): **both cases 12/12 `fit` RELEASED** (default-kernel memory pilot only, `qualified_native_operands=False`, zero restarts). CP1 (`dense_te_cp1_s4096_pp4`, `mp1128a`) worst single-GPU replay board peak `52,399.0` MiB against `81,559.0` MiB capacity (`28.48 GiB` headroom; `off`/`nvtx` `54,197.0` MiB). CP2 (`dense_te_cp2_s4096_pp4`, `mp1128b`, SHA-256 `52f51fd7...`) worst single-GPU replay board peak `51,301.0` MiB (`29.55 GiB` headroom; `off`/`nvtx` `44,365.0` MiB), identical across both repetitions. Issue I003 Cause A (`348c552`) is verified fixed on H800 across CP1 (`rank1/rank2`) and CP2 (`rank2/rank4`) interior stages.
- **Closed on H800 (`test_report_2026-11-28_deterministic_qualification_h800.md`, `long_fit_pilot2_det_rung.json`)**: deterministic numerical qualification (`dense_te_cp{1,2}_s4096_pp4_det`, `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`) **released `verdict="fit"` for both cases** (29/29 RJobs `Succeeded`, zero restarts). All 16/16 exact zero-tolerance strict single-GPU replays (CP1 ranks `0,1,2,3`, worst board peak `52,243.0` MiB / `28.63 GiB` headroom; CP2 ranks `0,2,4,7`, worst board peak `51,555.0` MiB / `29.30 GiB` headroom, identical across both repetitions) passed bit-for-bit, **closing Issue I003** and producing the 15-step deterministic structural capture (`exp-1128-163014-810934`, `passed=True`).
- **Slice C short deterministic operand pilot complete on H800 (`op1128a`, `cold2`, `test_report_2026-11-29_operand_pilot_bounds_cp1_cp2.md`)**: native recordings (`exp-1128-235350-035259` CP1, `exp-1128-234131-228920` CP2), CPU qualification (`exp-1129-000003-624024`, `exp-1128-235350-705010`), `20` CP1 + `40` CP2 `cold2` singleton workers, and `operand_pilot_bounds.py` finished cleanly (`blockers={}`, `formal_eligible=False`): CP1 `16/16` unsplit units `<= 78.939 min` (`slowest_reader=411.236 MB/s`, `writer=818.044 MB/s`, `projected=457.61 GiB`); CP2 `24` rep units exceeding `105 min` unsplit (`<= 198.785 min` under `slowest_reader=144.500 MB/s`, `writer=717.435 MB/s`, `projected=1,263.97 GiB`) split on measured reader rates into `[['off', 'on'], ['on_nvtx', 'on_nsys']]`, yielding `56/56` `allocation_v1` units `<= 101.033 min` (`8` unsplit `strict` `<= 74.704 min` + `48` split `rep` parts). Durable bounds files written on `trace-fidelity-cp2-consolidation`.
- In progress (parallel worktrees):
  - **Slice A (`t05-p2p-32mib`, commit `5e6a79d1`)**: live 8×H800 acquisition `h800_1128e` (`exp-1129-055504-721295`) passed completeness and `9/9` simultaneity (`A/B` profile medians `0.2316–0.2409 ms`, `C/D` `0.2572–0.2597 ms`), but `xhigh` spending-gate review `ae43a342` returned `changes_required` (`F001` minimal-mode single early `is_completed()` poll leaving `lower=0` on `7/8` directed keys in A and B and `2/58` B, `0/28` D concurrency resolved; `F002` `C rep=2 pair=[4,5]` at `7/10` matched skew plus `14` uncovered wave-pair entries across `8` grouped waves; `F003` acquisition report overclaim). Erratum published in `t05-p2p-32mib/.../test_report_2026-11-29_p2p_32mib_h800_1128e_erratum.md`; `h800_1128e` artifacts preserved byte-for-byte; final merge held pending `F001`/`F002` fix and fresh `h800_1128f` recapture.
  - **Slice B (`t05-late-peer`, `HEAD=4d31ae69` + R8 tree)**: R8 closure review `2b951f41` returned `changes_required` (`0 P0 / 1 P1 / 8 P2 / 3 P3`: `F001–F012`, commit packaging gap, pre-existing `test_complete_pilot_reader` mock key error, and finding that `clock_error_ns: 1000` is physically impossible on H800 with `250,000 ns` a provisional target only until independent R8 private-stream `cuda._sleep(1)` H800 calibration). Bounded R9 remediation (`F001–F012` + `test_complete_pilot_reader`), full commit, single `xhigh` closure review, and 8×H800 R8 clock calibration queued.
  - **Slice C (`trace-fidelity-cp2-consolidation`)**: `op1128a` `cold2` bounds measured cleanly (`blockers={}`); formal `allocation-v1` registration in `target_timing_cases.py` queued immediately.
- Measured (historical, untouched): the 2026-11-26 full-depth rung's 8 distributed children fit on real hardware;
  `long_fit_pilot2.json` stays `unverified` (SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`) and is not relabelled or reused.
- Remaining before spending gate: (1) Slice C formal `allocation-v1` unit-contract registration (`CP1` 16 unsplit + `CP2` 56 split units); (2) Slice A `F001`/`F002` fix and fresh 8×H800 recapture `h800_1128f` closing `Q1` and `Q2`; (3) Slice B R9 closure, independent 8×H800 R8 clock calibration (`20261129cal01`), versioned S4096 `clock_error_ns` registration, and formal H800 late-peer + clean-regime-screen captures; (4) branch consolidation into `trace-fidelity-cp2-consolidation`, registration of `CAPTURE_RELEASES` (binding passed `exp-1128-163014-810934`) and `BOUNDS_APPROVALS` (all five axis producers) in `t05_spending_evidence.py`, and final `evaluate_t05_transport_sensitivity.py` gate decision.

Coverage for the items below follows the real geometry: the context-parallel-2 case has **four**
context-parallel pairs, `[0, 1] [2, 3] [4, 5] [6, 7]`, one per pipeline stage, and the control has
logical ranks 0 to 3. Where an item below says "both pairs", read "all four pairs", or name the
evidence that lets one pair stand for another and the contention that shortcut cannot cover.

*Historical paragraph, written 2026-11-26 before the price contract and the first rung were done:*
Two of this ticket's criteria were CPU-only and not finished, so this ticket was not waiting on a
GPU allocation; it had independently executable work on the critical path to the numerical result.

The earlier wording here claimed "everything that can be done on CPU is done", which was wrong and is
retracted on review `b84469c3` finding F001. What is actually true as of 2026-11-26 (commits
`3501e48`, `d86f4ce`, `321e3d8`; 531 tests verified by the lead plus the 15 Gloo exchange tests on
the host): the first criterion passes; the second passes for every path that can resolve today; the
price basis for the third is **chosen but its producer and reader are not built**, which is the only
positive path into the numerical simulator and is pure CPU work; and the fit screen route for the
fifth is built and demonstrably refused by every formal consumer, but no rung has been measured, so
there is no fit verdict. The per-rank elapsed allocation bound the replay matrix needs also has no
owner and no evidence, and the fit route cannot supply it. The first fit rung needs about 27 GPU
workers and 84 GPU allocations at a peak of eight H800 cards and roughly 8.5 GPU-hours, resized on
2026-11-26 when the ladder moved onto four pipeline stages.

**The lead's pre-measurement estimate of the fit, 2026-11-26.** This is arithmetic on the observed
short-case figures, not a measurement, and the screen below is what decides. It is recorded here
because it predicts that the model must shrink and so shapes what the screen should try first.

**Units, corrected 2026-11-26 on review `b84469c3` finding F003.** The pinned target's memory
reporter at `megatron/training/utils/common_utils.py:405-420` divides by `1024.0 * 1024.0` while
labelling its output `memory (MB)`. Every figure this project has quoted in "MB" is therefore a
**MiB**, and an 80 GiB card is **81,920** of those units, not the 85,899 used in the first version of
this table. That single error made the first estimate about 3,979 MiB too optimistic in exactly the
direction that would have let an infeasible shape through. The table below is rebuilt in MiB against
81,920.

Observed at sequence 256, single-GPU strict replay, rank 0 after the second optimizer iteration:
59,471 MiB allocated, 72,596 MiB maximum allocated, 73,962 MiB maximum reserved — 72.23 GiB of an
80 GiB card, leaving 7,958 MiB free. Two separate increments at that second iteration must not be
conflated: maximum allocated rose 13,125 MiB and reserved rose 13,772 MiB. The 13,125 MiB figure is
close to one fp32 gradient copy for this stage's 3,448,569,856 parameters, which is what each
single-GPU replay needs in order to rebuild the two-member reduction from its own live gradient and
the peer's stored one; that consistency supports the explanation but does not prove it. Subtracting
this run's own staging (384 MiB) and activations (about 543 MiB) from the reserved peak leaves about
**73,035 MiB** of parameter, optimizer and reduction state, which does not change with sequence
length.

At sequence 4096 two terms grow. Staged receives go from 384 MiB to 6,144 MiB per rank per step,
because the block payload is 2 MiB at 256 and 32 MiB at 4096 across 192 transfers — the same payload
model reproduces the review's 386.5 GB context-parallel send total exactly. Activations go from about
543 MiB to about 8,704 MiB for sixteen layers and two live microbatches, with the attention score
matrix excluded because fused attention does not materialize it.

| layers (total) | stage-0 parameters | estimated reserved | margin against 81,920 MiB |
| --- | --- | --- | --- |
| 32 | 3,448,569,856 | ~87,883 MiB | **−5,963 MiB over** |
| 30 | 3,247,190,016 | ~83,616 MiB | **−1,696 MiB over** |
| 28 | 3,045,810,176 | ~79,350 MiB | 2,570 MiB |
| 26 | 2,844,430,336 | ~75,083 MiB | 6,837 MiB |

Each layer removed from each stage frees about 2,133 MiB of state. So in the corrected units the
32-layer model is expected to exceed the card by about 6 GiB rather than 3, **30 layers is also
expected to fail**, and 28 layers is the first depth expected to fit — with only about 2.5 GiB of
margin, not the 7 GiB first claimed. The estimate still does not model fragmentation, communication
buffers, kernel workspace or the extra cost of the profiled modes, all of which push the wrong way,
and the activation coefficient remains a heuristic, so even the 28-layer margin is thin enough that
the measurement genuinely decides.

**This is also why depth is no longer the preferred lever.** The user's authorization of 2026-11-26
to change the parallel configuration permits a four-stage pipeline, which cuts the dominant state
term roughly in half and is estimated to leave about 30 GiB of headroom at the **full 32-layer**
depth. That geometry, recorded in `requirements.md` as option B, is the proposed shape for this
screen's first rung; the 32-to-28 depth ladder registered here is retained as the named fallback.
Where depth is reduced, it is reduced symmetrically on both stages in both cases, under new names,
and nothing else about the workload changes.

**The four-stage route was qualified on CPU the same day** (`effb6aa`,
`test_report_2026-11-26_pp4_qualification.md`), so the fallback is not needed. Both four-stage cases
are registered and all four stations accept them on fixtures. The two four-stage names still refuse
as memory fit rungs, which is correct: this screen's ladder is a pair protocol and admitting them is
a separate decision taken once the first rung's shape is settled. The screen's own expectation
changes accordingly — at four stages the estimated reserved peak is about 50,704 MiB against 81,920,
so the first rung is expected to **fit** at full depth rather than to fail, and the screen's job
becomes confirming that rather than walking down the ladder.

The decision thresholds are declared here, before the data exists, and may not be revised after
seeing it:

- **Fit:** two complete optimizer iterations in every mode that will actually be run — native
  timing-off, native profiled, and single-GPU strict replay with real preload and checking — on
  stage 0 and on the last-stage odd rank, reporting allocated, reserved and board memory at the
  second iteration's peak. **Specified further on 2026-11-26: each mode is run twice and every
  repetition must fit.** The original wording asked for "a stated allowance for mode variation", and
  there is no honest source for such a number: an allowance exists only to extrapolate from a
  measured mode to an unmeasured one, and the screen measures every mode. The real residual concern
  is run-to-run variation within one mode, from fragmentation and allocator nondeterminism, and
  replication measures that directly instead of guessing it. Two repetitions of a mode that straddle
  the card is an indeterminate result for that rung, which advances the ladder; it is not a pass.
  This is stricter than the original wording, and no measurement existed when it was written.
- **Regime screen:** per rank and phase, owned compute union clipped to the same parent's elapsed
  duration on an aligned clock, measured separately for native and replay. At or above 95% admits a
  device-service price model as a candidate; below it, the elapsed-boundary price stands. This is a
  screen, not proof, and the clipping must be on one clock from one run.
- **Spending gate, revised by user decision2026-12-03:** publish uncertainty and any defensible
  sensitivity interval without replacing missing bounds by zero. A width<=5% is no longer the hard
  entry requirement for empirical validation. Instead bind the next stage to its exact prepared
  inputs, approved resources, elapsed/storage limits, retained outputs and stop conditions. Formal
  accuracy is decided later against the unchanged5%/10% targets, not inferred from budget approval.

- [x] Both long cases are registered through the existing registry with their own frozen arguments,
      evidence identities and cache paths: `dense_te_cp2_s4096` (world 4, TP1/PP2/CP2) and
      `dense_te_cp1_s4096` (world 2), same model, dtype, mask, transport, optimizer, microbatch
      schedule and four-microbatch global batch as the short cases, with sequence and maximum
      positions both 4096. A CPU check shows the derived exchange count and payload size follow from
      the arguments, and that the short cases' receipts refuse the new names.
- [x] Every harness path a run actually traverses resolves for both selected long deterministic
      cases under the approved empirical contract, not just the exchange geometry: per-rank allocation
      bounds, the required measurement observer, residual attribution, input/output interval report,
      per-command worker cost and structural readiness probe. Shape-dependent evidence sits behind
      registered capabilities, not name parsing; short cases retain their behavior/evidence. Verify
      the contract on independently sourced CPU inputs now and preserve refusals for absent/foreign
      actual measurements; do not require Ticket06/07's future formal outputs to test this software
      path or claim fixtures are measured formal evidence.

      Partially satisfied 2026-11-26. Every path that can resolve from the registered case now does:
      per-command worker cost, the structural readiness probe, residual attribution, the input/output
      interval report and the matrix prerequisites all read the case's own attributes, and the
      diagnostic bookkeeping witness sits on its own registry field instead of inside the residual
      policy mapping. Three interfaces still refuse, correctly, and are listed here so they are not
      mistaken for defects: the elapsed observer has no measured rules file for a long case and will
      not borrow the short case's; the public recording report takes no case selector and will gain
      one when long recordings exist; and the replay matrix has no measured per-rank elapsed
      allocation bound.

      **The case set this criterion covers changed on 2026-11-26.** The fit ladder moved onto four
      pipeline stages, so the names a run actually traverses are now
      `dense_te_cp{1,2}_s4096_pp4` at 32 layers and `dense_te_cp{1,2}_s4096_pp4_l28` at 28. The
      two-stage pairs stay registered cases and keep their receipts, but `fit_case` refuses them, so
      they are no longer part of this criterion. The reasoning is in `requirements.md` under "the fit
      ladder moves onto four stages". Every figure the four-stage cases report was checked against
      independently derived rules and agreed: 24 and 48 pipeline receives per rank-step over lanes
      4,8,8,4; 96 and 84 context-parallel transfers of 32 MiB, so exactly 3 GiB and 2,688 MiB per
      rank-step; 48 GiB and 42 GiB over the two-step window. The three interfaces listed above still
      refuse for the same three reasons, which are unchanged by the move.

      **Corrected 2026-11-26 on review `b84469c3` finding F004.** The third of those refusals was
      attributed here to the fit screen route, which cannot satisfy it. The fit route's children are
      two-step distributed native runs, timing-off and profiled, plus selected-rank singleton strict
      replays. The formal planner asks for something different in kind: an elapsed bound for **every**
      rank's strict unit and for three repetition units, where each repetition encloses four cold
      singleton modes including profile flush and publication, all inside the 105-minute cap. A rung
      can fit in memory and the planner will still refuse, which was reproduced on the missing
      `rank0/strict` bound. That bound now has its own criterion below.

      **Current-path correction, 2026-12-03:** the earlier three-refusal description is historical.
      `report_context_io_intervals.report_recording(case_name)` and `--recording --case` already
      exist; its remaining refusal concerns ordinary released recording/qualification inputs, not
      a missing selector. Criterion5's all-rank allocation-v1 registration is also accepted. The
      long case-bound elapsed observer, measured diagnostic bookkeeping/residual attribution and
      later formal input/ledger evidence remain missing at their actual consumers. The bounded
      CPU diagnosis found no new unresolved interface defect and did not execute these absent
      formal inputs. See `measurement_method_diagnosis.md` for exact paths and evidence classes.
      This was the pre-refresh status; the r7 target-first harness result below supersedes it.

      **Satisfied 2026-12-05 by the r7 target-first complete harness:** from scratch CWD, the fixed target `/data/ycfeng/tmp/megatron-target-685fb8b` was first on `PYTHONPATH`, with `PYTHONSAFEPATH=1`, plugin autoload disabled, empty `CUDA_VISIBLE_DEVICES`, `--noconftest` and `--import-mode=importlib`. The eight required long-context/timing suites consumed the refreshed source-bound inputs and returned `581 passed, 0 failed, 0 errors, 0 skipped, 117 warnings in 240.62s`. The JUnit XML reports zero failures and errors. The focused follow-up fix passed 4 tests in 12.16s. The earlier 553/11/17 complete result and checkout-first 18/13 result remain historical and superseded. This closes Criterion2 for the CPU/source/harness contract; it does not close Criteria6/7/9 or authorize H800 transport pricing, formal accuracy, physical clock certification or spending approval.
- [x] One producer and one reader implement the declared empirical price basis, bound to case,
      operands, sources, actual observables, roles, measured host issue/transport and explicitly
      declared policy assumptions. Exercise the path into the formal simulator with independent
      CPU inputs; bind pooling5–9 and held-out10–14 and freeze before native acceptance is opened.
      Bare GPU-active unions without required host/issue evidence, relabelled headers, pilots in
      formal slots, foreign operands, missing held-out evidence and acceptance-derived prices
      still refuse. Unknown mechanisms are not physical policy certificates; no post hoc winner
      is selected from candidate assumptions. **Effective software revalidation passed on 2026-12-04.** The registered empirical declaration, source-bound producer/reader and actual PP4 scheduler were exercised with independent CPU measurements; 33 empirical/scheduler checks and51 preservation checks passed. The peer-delay witness preserved the frozen price/local readiness and moved exposed wait plus the PP successor by20ms. The retained CPU artifact contains312 local cells,2,880 parents,720 CPU transport trials and240 passing median holdout cells; one raw microbatch diagnostic failure remains visible. This closes Criterion3 software only. It supplies no H800 price, native accuracy result, physical clock certificate or Ticket05 completion.

      **Historical CPU price-contract acceptance follows; it is not yet a validation of the revised
      admission contract.**

      **The basis was chosen on 2026-11-26** and is recorded in `requirements.md` under "the price
      basis is chosen": each rank's local readiness for a named action, measured as elapsed
      increments between qualified local boundaries in wait-free replay, plus a separately measured
      transport service time, with the exposed delay at a wait left as an output of the graph rather
      than frozen as a price. Both earlier candidates were rejected: a GPU-active union loses the
      host time between launches, and an inclusive elapsed span already contains the wait the
      simulator must predict. The existing placement fixture witnesses the non-identifiability — the
      same 6 ms of local work placed before the first post or after attention is indistinguishable
      under an early peer (16 ms either way) and moves the pair maximum from 22 to 25 ms under a peer
      arriving at 12 ms.

      Six things must be bound, per the review: the workload, environment and transport, down to the
      depth rung, the resolved Transformer Engine backend, the transport primitive, group membership
      and direction; the operands and matched work, including proof that restore preceded use and
      that preload, validation and recording did not become local work; run identity and purpose,
      keeping the native operand release while excluding native acceptance timing from selection,
      fitting and validation; what the clock measures, naming each endpoint as host enqueue, device
      eligibility, completion, consumer first use or join, and preserving the difference between
      readiness before a wait and a timestamp already censored by it; composition, including which
      host or stream a wait holds and the rule that a matched directed transfer is priced once rather
      than once per endpoint; and the estimation and refusal rule, with pooling on ordinals 5 to 9,
      held-out 10 to 14, and held-out evidence used to reject a selection rather than retune it.
      Redundant representations are dropped: a path, a case nickname or a raw stream number is not
      independent proof once the input bytes and the stream's role in that run are bound.

      This criterion is exercised **on CPU with independently sourced inputs**, which is a contract
      exercise and not a long-case admission. Demanding a genuine long-case receipt before collecting
      that case's own inputs would be another circular dependency; ticket 07 supplies the operand
      release and strict evidence, and ticket 08 supplies the formal price window.

      **Satisfied on 2026-11-26**, recorded in `test_report_2026-11-26_price_contract.md` and
      committed as `3855df1`. The producer and reader are
      `tests/integration/megatron_fidelity/context_readiness.py` (`freeze`, `evaluate`, `read`) over
      the format `qualified-cp-local-readiness-v1`. The causal witness is positive rather than
      definitional: delaying rank 1's post by 20 ms raised rank 0's exposed wait from 3.058193 to
      23.058193 ms and moved its pipeline successor's start from 112.258193 to 132.258193 ms, while
      the frozen price file stayed byte-identical and rank 0's own local readiness stayed at 0.2 ms.
      So the delay really is an output of the graph. One execution charges all 156 local price cells,
      160 held-out parent comparisons and 768 uniquely charged directed transfers, each with exactly
      two endpoint views. 25 contract tests cover the two four-rank scheduler runs and 24 refusal
      cases, which include the GPU-active union, a relabelled header, a pilot artifact, foreign
      operands, held-out content, acceptance-derived local, policy and transport evidence, a missing
      directed service, an inclusive exchange span, a censored timestamp, a wait inside first use, a
      late restore, preload counted as local work, a backend mismatch and a host gap. Formal
      admission through the old v5 union reader is closed; its writer stays because the diagnostic
      window and the launch ledger still read those cells.

      The transport term came from actual 2 MiB POSIX pipe transfers timed on one clock, not from an
      extrapolation to 32 MiB, so this exercise carries no H800 price and no long-sequence
      measurement. Those remain with tickets 07 and 08.
- [x] The fit screen above is measured and published for both cases. On failure the model is
      reduced symmetrically on both pipeline stages, in both cases, under new names, preserving the
      token floor, the width, head and feed-forward geometry, dtype, mask, transport, optimizer and
      schedule. Recomputation, optimizer sharding and sequence parallelism are not touched, because
      changing them defines a different workload.

      In progress 2026-11-26, and the reduction branch now looks unnecessary. The rung's structural
      capture ran the four-stage context-parallel-2 case on eight H800 and reached `Succeeded` with
      exit code 0, all 15 iterations completed and **a binding peak of 41,618 MiB against 81,920,
      which is 50.8% of the card**, with no out-of-memory error anywhere in the worker log. Four
      fewer layers would not change a margin that size, so the shallow rung is not expected to be
      reached. This criterion stays open because the screen's own measurement children are what
      publish the verdict: strict replay preloads operands and the profiled mode adds
      instrumentation, and neither mode has been measured at this geometry.
      Evidence: `test_report_2026-11-26_pp4_structural_fit.md`.

      **Measured 2026-11-26; memory is answered, the formal verdict is not.** The full-depth rung ran
      to the end for both cases. All eight distributed children report `fit`: the context-parallel-2
      experiment peaks at 44,965 MiB of board memory against a measured card capacity of 81,559 MiB
      (55.1%), the control at 54,197 MiB (66.5%), identical across repetitions. The reduction branch
      is not needed and the 28-layer rung was not prepared. The published receipt
      `long_fit_pilot2.json` nevertheless reads `unverified`, because the declared threshold requires
      every mode to fit and all sixteen strict single-GPU replay children stopped before measuring
      anything. That is not a memory result. It has two causes, both in the accuracy path and recorded
      as I003 in `issues.md`: interior pipeline stages never start training under single-rank replay,
      and native gradients are not bitwise repeatable at 4,096 tokens, so the replay's bitwise
      gradient check cannot pass. This box stays open until the strict children rerun and the rung
      reads `fit`; the threshold is not relaxed to close it.

      **Satisfied 2026-11-28 under the 2026-11-27 judging rule (`requirements.md`).** Both legs of
      the split fit-and-qualification screen are now measured and released `verdict="fit"` on H800
      with zero restarts and zero tolerance relaxation:
      1. Default-kernel memory evidence (`test_report_2026-11-28_memory_pilot_h800_rung.md`):
         `dense_te_cp1_s4096_pp4` (`mp1128a`, `12/12` `fit`, worst single-GPU replay board peak
         `52,399.0 MiB` vs `81,559.0 MiB` cap) and `dense_te_cp2_s4096_pp4` (`mp1128b`, `12/12`
         `fit`, worst single-GPU replay board peak `51,301.0 MiB` vs `81,559.0 MiB` cap).
      2. Deterministic strict numerical qualification (`test_report_2026-11-28_deterministic_qualification_h800.md`,
         `long_fit_pilot2_det_rung.json`, `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`): 29/29 RJobs
         `Succeeded` with zero restarts; both `dense_te_cp1_s4096_pp4_det` (worst replay board peak
         `52,243.0 MiB`, `28.63 GiB` headroom) and `dense_te_cp2_s4096_pp4_det` (worst replay board
         peak `51,555.0 MiB`, `29.30 GiB` headroom) released `verdict="fit"` with all 16/16 exact
         zero-tolerance strict single-GPU replays passing bit-for-bit across both repetitions,
         closing Issue I003.
      Historical `long_fit_pilot2.json` remains `unverified` and byte-identical
      (SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`); default-kernel
      and deterministic receipts do not substitute for one another.
- [x] The per-rank, per-unit elapsed allocation bound the formal planner requires is produced by a
      named owner with its own evidence, separate from the memory screen. It covers every rank and
      every unit the long case will actually schedule, including the cold profiled replay and the
      publication step, either from measured components or from a stated and justified equivalence
      between roles, and it stays inside the 105-minute cap. Where a unit exceeds the cap it is split
      on the evidence rather than by assertion. The long case's unit contract accepts every unit
      without borrowing the short one-rank case's numbers. Added 2026-11-26 on review finding F004.

      **Accepted 2026-12-03:** the full r12 verification and independent P/Q relocated consumers
      reproduce genuine `op1128a/cold2` report bytes and admit all 16 CP1 / 56 CP2 units through
      `unit_contract`. Maximum bounds are 78.93862502301843 / 101.0329101965063 minutes; CP2's 24
      over-cap whole repetitions use the measured two-part split. All ranks, publication costs,
      206 candidate hashes and 19 traces were checked. The 25 known legacy failures/errors match
      the baseline exactly; they are not relabelled as passing tests. Both reports remain
      `formal_eligible=false`. Evidence: `test_report_2026-12-03_track_c_r12_allocation_v1.md` and
      `review_track_c_r12_2026-12-03.md` (`no_findings`). This supersedes the registration-pending
      statement in the historical November 29 entry below.

      **Progress 2026-11-29 (`op1128a`, `cold2`):** `operand_pilot_bounds.py` computed clean
      deterministic bounds with `blockers={}` (`test_report_2026-11-29_operand_pilot_bounds_cp1_cp2.md`):
      CP1 `16/16` unsplit units `<= 78.939 min` (`slowest_reader_MBps=411.236`); CP2 `24` rep units
      exceeding `105 min` unsplit (`<= 198.785 min` under `slowest_reader_MBps=144.500`) split on
      measured reader rates into `[['off', 'on'], ['on_nvtx', 'on_nsys']]`, giving `56/56`
      `allocation_v1` units `<= 101.033 min` (`8` unsplit `strict` `<= 74.704 min` + `48` split `rep`
      parts). Formal registration into `TARGET_TIMING_CASES` / `unit_contract` remains pending.

      **Owner and method, decided by the lead 2026-11-26.** The owner is the short, separately
      identified operand recording two criteria below — the one that measures cloud capacity, writer
      rate and reader rate — extended to report elapsed evidence per rank and per unit. The memory
      screen stays what it is and is not asked for this.

      The method is a component split, because strict replay's elapsed time is dominated by reading
      recorded values from the cloud volume and only one of those components grows with sequence
      length. The registered store estimate for the short two-rank case decomposes as 825 GB of dense
      reduction inputs, 50 GB of embedding reduction inputs, 82 GB of initial states and 24 GB of
      context-parallel sends. The first three are parameter-sized and **sequence-independent**; only
      the sends scale, by sixteen, to about 384 GB. That reproduces the recorded 1.35 TB long-case
      estimate from the 0.98 TB short one, and it makes the read volume per rank-step grow by about
      **1.37 times**, not by sixteen.

      So the expectation the owner must test, stated before the data exists: a long-case strict unit
      should land near 1.37 times the corresponding short-case unit. Against the registered 55-minute
      one-rank bound that is about 75 minutes, and against the 62 to 66 minutes the two-rank pilot
      forecast for a fifteen-step strict replay on the faster hashing code it is about 85 to 90
      minutes. Both are inside the 105-minute cap and neither has much room, and the pilot's own
      forecast already exceeds the registered one-rank bound, which is reason enough not to reuse
      these numbers by analogy. If a measured unit exceeds the cap, the unit is split and the split is
      justified by the measured reader rate rather than chosen to fit.
- [ ] The 32 MiB peer transfer is measured on the actual topology, isolated and with all four real
      stage pairs posting simultaneously, and the measured cost replaces the extrapolation. The
      effect of the correction on predicted peer release and on the critical path is reported.
      A formal transport receipt cannot be satisfied by the engine's extrapolated figure: the
      point-to-point table ends at 10 MiB and the 32 MiB row nearby belongs to the all-reduce table,
      so the 0.39 ms it returns has an unknown error in an unknown direction. Checked 2026-11-26 on
      finding F007: no record currently claims that price was measured, and that must stay true.
- [x] The empirical measurement/model contract names the device/host observables and applicable
      limitations for all four context-parallel pairs. Candidate lane/post/issue policies are
      explicit model assumptions, with their treatment fixed before held-out validation. Existing
      late-peer/sham and regime evidence is retained as diagnostic evidence; unresolved predicates
      stay unknown and zero observed overlap never proves serial issue. CPU tests reject attempts
      to label assumptions as physically qualified policy or to enroll the failed clock certificate.
      Independent clock-v2/complete causal classification is not a prerequisite for this route.
      **Software contract PASS, 2026-12-05:** Slice1/Slice2/Slice4 records establish the policy,
      separate clock domains and freeze-before-held-out clauses; the targeted failed-certificate
      regression passed `1` test (`70` deselected). The physical result is still negative:
      `20261203cal02` refused all `16/16` matched triples at `1000 ns`, with `37/96` mixed bounds
      above the provisional `250000 ns`. Preserve that physical-clock failure/unknown; it is not an
      acceptance prerequisite under the current empirical route.
- [x] A short, separately identified operand recording measures cloud capacity, writer rate and
      reader rate, and is CPU-qualified. It is never promoted to a formal receipt and no pilot hash
      may satisfy a formal slot. (**Verified 2026-11-29 (`op1128a`, `cold2`)**: native H800 2-step
      recordings `exp-1128-235350-035259` CP1 / `exp-1128-234131-228920` CP2, CPU qualifications
      `exp-1129-000003-624024` / `exp-1128-235350-705010`, and `20`+`40` `cold2` H800 workers all
      passed with `formal_eligible=False`, measuring `41,910.47` / `42,004.87 GiB` cloud available,
      `818.044` / `717.435 MB/s` writer, and `411.236` / `144.500 MB/s` slowest reader rates in
      `test_report_2026-11-29_operand_pilot_bounds_cp1_cp2.md`.)
- [ ] The empirical spending decision is published as go, resize or stop for a specifically named
      next stage, with prepared inputs, projected resource/storage costs, explicit user approval,
      retained outcomes and stop conditions. Report sensitivity bounds when justified and unknown
      when not; do not claim the old<=5% gate passed or populate its physical approval sets. Opening
      native acceptance cells is not part of this ticket, and no stage approval authorizes all later
      allocations or automatic retries.


## Empirical and transport scratch cleanup — 2026-12-05

The user-requested cleanup removed 37 exact completed transport and empirical-contract scratch targets after current-user ownership, direct-parent containment, non-symlink, process-command-line, readable `/proc/*/fd` and `lsof` checks. The selected paths are absent after deletion. The operation removed `2,453,944,094` logical bytes and `2,462,998,528` allocated bytes, with an observed `/data` available-space increase of `2,464,272,384` bytes.

This filesystem-only step preserved the task reports, source-bound readiness and provenance JSONs, registered inputs/results, retained failed-clock evidence, final empirical/preservation evidence and `run_q.sh`. No test suite, GPU/RJob, approval entry or new capture/control was added. Criterion6 remains FAILED/open because the qualified 32 MiB H800 transport measurement and current worker-runtime/output-storage upper bounds are absent; Criterion9 remains TODO/open because no reviewed go/resize/stop decision or explicit approval exists. Evidence and the route checkpoint are `test_report_2026-12-05_empirical_transport_scratch_cleanup.md` and `check_progress_2026-12-05_empirical_transport_scratch_cleanup.md`.

### Criterion6 current-source plan audit and cleanup — 2026-12-06

- Host Python 3.10.6 and fixed-target Python 3.12.13 produced byte-identical plan-only output for marker `c6_cpu_resume_20261206`: 179,431 bytes, SHA-256 `036a61371aaf14bcddd87f672963398eaa0ec64073ea8490279261cc27aa617b`, with 75/75 source pins matching.
- The candidate schedule remains 675 waves per mode plus 30 initialization waves per mode, 1,410 loops total, for candidate metadata of 8 H800 / 64 CPU / 256 GiB / `codesign`. No plan or receipt was created.
- Three temporary outputs were removed after exact ownership, containment and active-use checks; 900,120 logical bytes and 905,216 allocated bytes were released.
- This audit does not satisfy Criterion6 full acceptance. Qualified 32 MiB transport evidence and current worker-runtime/output-storage upper bounds remain absent, so Criterion6 is FAILED/open and Criterion9 is TODO/open. Evidence: `test_report_2026-12-06_criterion6_plan_audit_and_cleanup.md`.

### Remote native-input visibility audit — 2026-12-06

- The local cloud mount is absent, so the read-only personal-user inspection used `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112`.
- The two expected CP1 formal native-input stores are absent from that task root. The retained CP1 and CP2 `op1128a` stores are visible pilot artifacts only: 144 / 101,295,196,575 logical bytes and 1,822 / 252,522,766,167 logical bytes respectively, with two pilot steps and `formal_eligible=false` in both business records.
- The current-source audit found 26 changed repository pins among 1,892 unique pilot pins. Pilot data remains preserved but cannot be used as formal current-source input.
- Criterion6 remains FAILED/open because the plan-only parity result does not supply qualified 32 MiB transport, worker-runtime or current output-storage upper bounds. Criterion9 remains TODO/open; no GPU/RJob, cloud write/delete or approval entry was added. Evidence: `test_report_2026-12-06_remote_native_input_visibility_audit.md`.


### CPU gate fixture repair and verification — 2026-12-06

The relocated-checkout approval fixture was repaired after the red loop showed that `TRACE_PARSER` still pointed to the original worktree while `ROOT` had moved to the temporary checkout. The parser is now copied into the temporary checkout and rebound before the real recursive source walk runs. The production containment logic and approval/source-drift contract are unchanged.

The repaired approval regression passed `2` nodes; selected P2P source/reopen checks passed `9` nodes; and staged-budget checks passed `9` nodes. The validation scratch was removed after exact ownership, containment, symlink, process-command-line, `/proc/*/fd` and `lsof` checks, releasing `18,907,136` allocated bytes. This does not establish the missing H800 transport, worker-runtime or output-storage evidence, so Criterion6 remains FAILED/open and Criterion9 remains TODO/open. Evidence: `test_report_2026-12-06_cpu_gate_and_fixture_repair.md`.
