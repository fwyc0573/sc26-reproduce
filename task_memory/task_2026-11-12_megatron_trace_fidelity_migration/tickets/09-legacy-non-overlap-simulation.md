# 09: Legacy non-overlap simulation on core_v0.20.0 (M1)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-09 | Measured which exact native kernel names account for the overlapping backward work. |
| 2026-12-09 | Registered the single tensor_parallel rank-four strict replay with exclusive node admission. |
| 2026-12-09 | Resolved the TP rank-one backward time differences into per-operation activity sums and unions. |
| 2026-12-09 | Verified the original TP rank-one four-mode capture and compared both profiles with the frozen forecast and native times. |
| 2026-12-09 | Registered the single expert_replicas rank-four strict replay with exclusive node admission. |
| 2026-12-09 | Froze the rank-four repetition-zero profile readers before either timing acquisition. |
| 2026-12-09 | Compared original host API calls with consecutive cross-stream backward kernel starts. |
| 2026-12-09 | Registered only TP rank 1 rep0, after verified strict state and fresh locked admission. |
| 2026-12-09 | Verified the original rank-four inputs for both second-stage Qwen diagnostics. |
| 2026-12-09 | Verified the single TP rank-one strict replay and reopened its three original files. |
| 2026-12-09 | Measured the missing cross-stream overlap in the three Expert backward outliers. |
| 2026-12-09 | Located the three observed Expert backward discrepancies in the explicit backward compute operation. |
| 2026-12-09 | Bound the original TP rank-one strict UID and verified its separate unregistered rep0 CPU plan. |
| 2026-12-09 | Registered the single TP rank-one strict unit after source, SDK and locked capacity checks. |
| 2026-12-09 | Checked the current TP rank-one strict inputs against the original rank business and native owner. |
| 2026-12-09 | Closed the Expert rank-one count diagnostic and Dense single-use fit; full timing criteria remain open. |
| 2026-12-09 | Connected one exact Dense owner after fresh admission and checked the original queued Expert. |
| 2026-12-09 | Rechecked live and retained Dense worker identity and the four-rank CPU consumer. |
| 2026-12-09 | Verified the proposed Dense worker device evidence and the live SDK admission refusal. |
| 2026-12-09 | Verified all three TP native compute measurements. |
| 2026-12-09 | Delivered the isolated Dense reader patch and source-bound CPU plan. |
| 2026-12-09 | TP six-window release, Q6 and prospective activity counts |
| 2026-12-09 | Verified all 240 Expert native compute samples and checked separate fake plan admission. |
| 2026-12-09 | Verified all Expert native profiles and preserved original per-activity identities. |
| 2026-12-09 | Verified all six original Expert native windows and both downstream reference readers. |
| 2026-12-09 | Bound the four-rank Dense CPU qualification and priced the four current preparation plans. |
| 2026-12-09 | Verified TP CPU qualification and advanced only its six-window native admission. |
| 2026-12-09 | Verified the running Expert allocation, eight worker devices and first native window. |
| 2026-12-09 | Verified all four original Dense rank reports, same-UID release and whole-directory usage. |
| 2026-12-09 | Verified the independent eight-rank Expert CPU qualification and real plan intake. |
| 2026-12-09 | Verified the generation-specific Dense fit publication and real historical refusal. |
| 2026-12-08 | Verified the four-rank prospective Dense controls and capture-policy source matching. |
| 2026-12-08 | Verified both independent Qwen CPU starts, current replay readiness and archive intake limits. |
| 2026-12-08 | Recorded the three comparable rank-specific Dense control budgets. |
| 2026-12-08 | Verified rank-zero four-mode diagnostic and prospective controls. |
| 2026-12-08 | Recorded matched native observation and scoped profile attribution. |
| 2026-12-08 | Verified all four strict diagnostic ranks. |
| 2026-12-08 | Verified Dense rank 0 strict, recorded peer execution and separated the four-mode spending request. |
| 2026-12-08 | Four Dense fits and the current-source ten-sample simulator preparation passed. |
| 2026-12-08 | Verified the first current-source Dense rank fit. |
| 2026-12-08 | Independent Dense CPU release and real consumer inputs are complete; timing remains open. |
| 2026-12-08 | Registered the confirmed independent Dense CPU release and retained its original owner. |
| 2026-12-08 | Recorded the current CPU checks and separate qualification path; no numerical admission. |
| 2026-12-08 | Verified original Dense CPU operands; formal consumption still requires host-bound output bytes. |
| 2026-12-08 | Recovered historical rank0 strict artifacts on0GPU; actual rank1 prepare remains refused by producer/consumer owner schema mismatch. |
| 2026-12-08 | Reconciled stored strict child PASS with original host-release failures; verified fresh Dense CPU qualification inputs and retained formal criteria as open. |
| 2026-12-07 | Recorded real Expert rank0 strict child PASS with host release pending; actual TP strict owner and Dense fresh-native progress. |
| 2026-12-07 | Fresh Dense producer/consumer verified and pushed on isolated branch; actual4-H800native owner created; TP wrapperFAIL/content audit remain distinct. |
| 2026-12-07 | Replaced stale missing-os status with actual Dense failure, verified CPU flags refusal and fresh-input recovery prerequisites; criteria unchanged. |
| 2026-12-07 | Published independently verified shared CODE candidate atc8738a4; retained Ticket10producer defect, formal inputs/bounds/numerical gates as open. |
| 2026-12-08 | Limited CP pilot receipts to Phase C cases that explicitly consume them; they do not satisfy the Phase M/MG gate. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Run dense, expert_replicas and tensor_parallel from capture through qualified exact replay, matched native/fake execution and simulator comparison with context parallelism disabled on core_v0.20.0 at 685fb8bd970185e9ac3283fe32a5d6667bf4b268.

**Blocked by:** None (can start immediately).

**Status:** in-progress

- [ ] Establish the current-source runtime/capture identity and qualified DP/EP/PP/TP operands for all three cases; fifteen-step strict replay executes the five warmup steps and validates all ranks.
- [ ] Own the shared allocation-v1 case routing for all five Phase M cases. Register evidence-backed operational/measured bounds and leave unknown cases closed. A CP pilot receipt is required only when a later Phase C case explicitly consumes that receipt; it is a case-specific Phase C input, not a Phase M/MG gate and never a substitute for current Phase M native, timing or numerical evidence. Missing overlap residual evidence remains an explicit refusal.
- [ ] Repair the orphan optimizer command identity without dropping its work; record a hypothesis and measured before/after result for high-frequency collective instrumentation overhead. D1 allows at most two root-cause repair rounds.
- [ ] Bind fresh dense native-marker/current-source prerequisites instead of mandatory historical captures. Enforce admission_capture_is_current is True; verify explicit native residual-policy file binding through analysis and its source manifest so Ticket10 can own policy JSON without editing the shared registry.
- [x] Publish a shared source candidate milestone for formal Phase M measurement after shared routing, D1 repairs, the residual-policy/native-marker interface and the verified Ticket11 simulator code milestone pass focused verification. This is not a dependency on Ticket11 full-size smoke completion; later shared changes invalidate affected measurements.
- [ ] Every case, rank and repetition has complete, untrimmed 5-warmup/10-measured/3-repetition evidence. Judge compute total and forward/backward/optimizer at <=5% relative error and simulated step at <=10%; all cells must pass except the separately stated existing D1 gate allowance. Retain predicted/actual values, absolute/relative errors and failures; zero actual values have undefined relative error. A D1-admitted FAIL is never a numerical PASS.
- [ ] Keep Qwen Q6 historical FAIL and the existing D1 distinction between numerical verdict and gate admission. No-wait stage1/stage0 ov<1ms compute must meet 5%; only the already accepted stage0 peer-wait failure can be retained with same-run no-wait and physical-boundary attribution. All other unresolved failures block MG.

CPU implementation is an intermediate milestone. Historical dense timing PASS does not establish current-source completion. Shared routing is owned here; Ticket10 owns its native overlap evidence and scheduling, not duplicate routing edits.


Shared CODE candidate publication: `c8738a4296be5d992ffdc2c4637fa18fb03157aa`, adopted after `review_2026-12-07_phase_m_source_candidate.md` verified19/19changed component hashes and supporting capture/simulator evidence. This is criterion5only; the ticket remainsin-progress. Ticket10's former missing-os-import producer defect was fixed and its three CLI branches verified at aedc45f. The later actual Dense rank0 preparation failed before training on missing native dataloader flags; CPU preflight now refuses those old inputs, with24/24stable-source regressions. Fresh native capture, real qualification and same-input planner/child binding remain open. Native executor mount consistency is independently reviewed separately; no unchanged-input Dense retry is allowed. Neither this milestone nor candidate source identity supplies formal input qualification,bounds,numerical acceptance,wholeB.4completion orMG.


Fresh Dense producer/consumer binding is verified and pushed on isolated branch
`trace-fidelity-dense-inputs` at032ce96. The retained native owner
`exp-1207-155550-430928` has stored Succeeded/exit0/source1848unchanged/release=true and a
passing native verifier. Its fresh CPU qualification plan matches1855/1855current pins;
qualification report and submission were absent at the resume preflight. Earlier exact API
readback returned404 and is retained. A newer02:32:57Z query returned200 with the same UID
and Succeeded native status. At that check CPU qualification exp-1208-103851-948846 was Running
on16CPU/0GPU/64GB. Its terminal result and the missing host digest are recorded below.

Expert and TP qualification contents independently passed37/37checks each; their original
wrapper/platform failures and fresh_qualification_release_asserted=false remain. Both rank0
strict business reports now record passed=true/execution_completed=true/source_hashes_unchanged=true,
but both original receipts retain freeze_released=false after host access to worker-only
cloud artifacts failed. Their successful GPU children are not rerun solely for that host
readback failure. Current software moves artifact validation to the worker and binds its
summary to the host-visible plan/report/journal; affected CPU checks precede publication.
Other ranks, repetitions, allocation bounds and formal numerical criteria remain open.
The2026-12-08 exact personalAPI readback is404for both strict owners; no new terminal or
release assertion follows. The shared source candidate must be refreshed after these fixes.


The shared software fixes are published in ee6271d/758f7a5/df7ce91 with allocation62/62,
source/prerequisite55, full timing cases215, Qwen lifecycle/operand18 and full-profile
focused5 CPU checks passing. This updates the implementation candidate, not the unchecked
formal criteria. AGY timed out without final findings; independent review limitations are
recorded in review_2026-12-08_phase_m_contracts.md.


Actual-input checkpoint (2026-12-08): independent Expert/TP rank1 strict preparation both refuse before allocation because new formal native-release fields are absent from the historical native producer records. The fresh reports contain four provenance pins; qualification execution inventories belong to the owners. This remains an open shared source/evidence-contract issue; fixtures passing does not close it. Historical rank0 Expert/TP artifacts have now been read and validated through one0GPU recovery: six original raw files hash-match and both full15-step strict semantic checks pass. All original records and freeze_released=false are preserved. The recovery is explicitly historical diagnostic and does not satisfy current-source all-rank or formal timing criteria.

Dense `20261207flags1` CPU qualification is complete in `trace-fidelity-dense-inputs@2b62d68`: 4 initial states, 60 rank-steps, 240 pipeline operands, 572 reductions and 814/814 participant ordinals. The original worker hash matches the raw report; its host receipt has no `qualification_sha256`. AGY independently confirmed the distinction. Preserve both originals and do not repeat the old job. A new host-bound qualification would be a separate output; no current-source all-rank or timing cell passed.

Reviewed integration: 110/110 current CPU tests and 7/7 functional probes pass locally. Reopening each of four historical printed plans still refuses the original owner. A separate 16 CPU, 0 GPU, 64 GB qualification plan uses the original native bytes and an unused output (1,901 pins); it was not submitted. Source-bound readiness, all-rank strict, fresh native timing, admissible measured allocation bounds and numerical acceptance remain open. See `../test_report_2026-12-08_phase_m_real_inputs.md`.

December 8 confirmation: independently qualify `20261207flags1` at `20261208host1` on one 16-CPU, zero-GPU worker. Registry paths and all 18 original artifacts verified; formal readiness, new host release and GPU stages are distinct. See `../test_report_2026-12-08_dense_host_qualification.md`.

The new readiness (110 tests, seven probes) is published. The 1,902-source qualification plan started one CPU job at 13:54 HKT (`exp-1208-135407-369017`). Await matching terminal, worker and cloud evidence; no GPU allocation or numerical cell follows from the starts or fixtures.

**Dense CPU prerequisite complete (20261208host1).** `exp-1208-135407-369017` (UID `c3b8bb72-f7b9-4abe-b160-04d73559e100`) Succeeded; exit 0, zero restarts, 2021 s in the container (2026-12-08T05:54:12Z to 2026-12-08T06:27:53Z). The host, worker and personal cloud report all give SHA-256 `ce087c66bb6b0a9e871c128f2b923602b1dd03cb560b006adb331001f30c86e8`. All 1,902 execution inputs and seven reconstruction sources matched. Four initial snapshots, 60 rank-steps, 240 pipeline operands and 572 reduction reconstructions covering 814 distinct native participant ordinals were exact. The original host release `20261207flags1` is byte-identical to `2b62d68` and still has no output digest. Both real plan consumers accepted the new evidence from the frozen producer. Four rank preparations and one rank1 strict diagnostic were inspected only. No formal cell or downstream GPU stage is marked complete.

Dense replacement marker `20261208host1fitb`: rank 0 preparation passed both current capture modes, all seven original file hashes and both resource clocks in `target_dense_fit_verification_20261208host1fitb_rank0.json`. Ranks 1–3 and the actual four-rank ten-sample CPU admission are still needed. Ticket 09 formal criteria remain unchanged and open.

The `20261208host1fitb` Dense preparation completed four real rank fits (eight 5+10 capture modes, 28 original capture digests) and the mounted zero-GPU simulator admission `exp-1208-182355-037540`. Native `source_paths` and `prerequisites` reopened the published preparation. All ten actual-capture ordinals 5–14 were simulated once; no native step reference is present. Formal accuracy, Ticket 09 completion, the Qwen physical probe, MG and Phase C remain open. This closes the Dense capture/simulator-preparation prerequisite only.

Dense strict rank 0 `20261208host1r0` verified 15/15 steps, three native originals, same UID, exit 0. Peers 1–3 were separately registered and each has an actual running job. `20261208host1modes0` (rank 0, repetition 0, four modes) has CPU preparation and a separate one-attempt spending proposal only. The confirmed strict and spent two-mode budgets do not cover it. No formal elapsed bounds, matched-native samples or accuracy cells were accepted.

The four-mode spending decision has since been approved. The frozen plan was rebuilt identically; only rank 0/rep 0, attempt 0, has a registered budget. The separate 16 formal unit bounds remain open.

Dense diagnostic ranks 0–3 each completed 15/15 on their own writer/UID and passed the independent verifier. Twelve originals were reread; container seconds 2156, 2119, 2287 and 2261. These are observed diagnostic durations, not formal bounds. The single rank-0 four-mode job is distinct. No formal comparison is admitted.

Matched Dense native controls passed: 360 rank-steps, 60 measured distributed maxima, 120/120 qualified NVTX rank-steps. The fake matrix, per-unit elapsed bounds and formal comparison remain open. See `test_report_2026-12-08_dense_matched_native.md`.

Four-mode rank 0/rep 0 is verified: 14 originals, all four capture predicates, 20/20 prospective selector checks. 3,504 container seconds is a measurement for this unit; other ranks/repetitions and formal accuracy are open.

Rank 1–3 now have separate four-mode rep0 budgets. Each allows one attempt and 14 originals. The two AGY calls on the rank-zero milestone and these budgets timed out; the executor checked the original receipts, inputs and registered limits independently. No formal timing or later repetitions are implied.

Expert and TP archival input selection passed for all 16 ranks. The shared current CPU suite (110 tests and 7 probes), Gloo (40 boundaries) and metadata (88 native / 80 captured calls) were verified from the current checkout. The two independent 16-CPU / 0-GPU jobs are Running at the 22:55 HKT observation. Their UID-bound gates reject premature timing admission. Historical native timing failed current capture-source checks for both cases. No fresh qualification, performance cell or allocation bound is accepted at this checkpoint.

All four Dense rank/rep0 controls have independently released 14 originals each. All 80 prospective rank/mode/ordinal results matched. Eight of the 16 strict/timed units now have observations only. No upper bound or further repetition is released. The actual runner and observer differ from the integration versions; retain the candidate only for byte-matched captures, enforced by `d746098`. See `test_report_2026-12-08_dense_fake_residual.md`. Both non-overlap Qwen 0-GPU workers remained Running with zero restarts at 23:42 HKT.

Ticket 09: The fit publisher and its downstream readers now select the same immutable file for the registered Dense operand qualification. The real archive `20261208host1fitb` was preserved and refused even when renamed as the new generation. The isolated fit source is `caf421b89`; see `test_report_2026-12-09_dense_fit_publication.md`. No current fit, native timing, budget or formal bound was released.

Expert operand release: 120 rank-steps and eight snapshot digests verified from original owner and cloud. The six-window native and rank-zero strict plans bind that qualification; initial SDK dry-run refused capacity with 4+8/8. Native timing and formal acceptance remain open. [Verification](../test_report_2026-12-09_qwen_native_intake.md).

09 Dense: `exp-1209-001631-307313` released the current operands on its original UID. All four original rank report hashes and 60 steps passed. Snapshot sizes were verified for all four ranks; snapshot contents and replay readiness are separate CPU checks. Total container usage: 2,165 s, 144.33 GPU-min and 1,154.67 CPU-core-min. No timing comparison was made. [Terminal evidence](../phase_m_dense_20261209_operand_capture_terminal.json).

09 Qwen Expert: the actual 8-H800 owner `exp-1209-005844-642168` / `ef31152d-9814-42ba-8e96-316a32fcf87d` is Running on `gpu-h800-0227`. The worker saw eight distinct H800 devices; all eight original rank JSON files passed in the first of six native windows. 120 rank-steps, of which 80 measured, and ten original distributed maxima verified (median 859.969 ms). No final release, timing comparison or accuracy verdict yet. [First native window](../phase_m_qwen_expert_replicas_20261209_first_native_window.json).

TP qualification complete: original 0-GPU owner `exp-1208-225011-939566` verified all 8 initial snapshots, 120 rank-steps, 960 pipeline operands and 3,993 input-only reductions. All eight diagnostic strict plans prepared. The next TP action is single-attempt native timing after Expert releases and live locked 0+8/8; no native time, formal replay or numerical acceptance from these preparations. [Release evidence](../phase_m_qwen_tensor_parallel_20261209_operand_release.json).

09 Dense: the original independent CPU qualification passed on all four ranks (60 rank-steps, 240 pipeline operands, 572 reductions, 814 participant ordinals). All four source-bound fit plans and a separate rank-zero strict plan prepared successfully. The rank-zero SDK rejected 8+1/8. After TP native release, recheck admission and run rank 0 first; its seven original files must pass before ranks 1–3. Formal native still requires a published current-generation four-rank preparation. See [fit report](../test_report_2026-12-09_dense_fit_publication.md).

09: Expert native `exp-1209-005844-642168` / `ef31152d-9814-42ba-8e96-316a32fcf87d` completed all six windows on eight H800s. Original verification, production reference and the Q6 off reader passed: 48 rank JSONs, three profile files, 720 rank-steps (480 measured), 60 distributed matched-ordinal maxima; the Q6 consumer independently matched all 30 unprofiled maxima. Container 2,120 s, 282.67 GPU-min and 2261.33 CPU-core-min; peak observed including terminal 4,547,552,505 B. No formal prediction/accuracy comparison. [Native reference](../phase_m_qwen_expert_replicas_20261209_native_reference.json). Profile/source attribution and matched simulator measurements still gate the accuracy table.

Expert native: [all three profiles](../phase_m_qwen_expert_replicas_20261209_native_profile_coverage.json) passed the frozen selector-count checks across 240 measured rank samples. No inference about fake workloads or simulation error. Original TP eight-GPU owner now exists; wait for actual worker, terminal and native reference evidence.

All three Expert NVTX repetitions passed native GPU compute attribution: 240/240 distinct measured rank-steps; 96/96 recalculated medians for total, forward, backward and optimizer agree. No matched fake timing or simulator error is available. [Per-rank medians](../phase_m_qwen_expert_replicas_20261209_compute_summary.json). The original TP job is submitted. Four prospective fake plans reconstructed; historical fake policy and native-as-fake both refused. All formal criteria remain open except the previously accepted code milestone.

TP original released: six windows and all 18 prospective profile groups passed. Expert strict rank 1 passed 15 exact steps. Dense rank 0 failed post-child validation after `on` returned 0; `on_nvtx` was not run. Dense peers and formal repetitions remain closed. No simulator comparison follows. See [Qwen intake](../test_report_2026-12-09_qwen_native_intake.md) and [Dense failure](../test_report_2026-12-09_dense_fit_publication.md).

09 Dense: the [CPU verification](../phase_m_dense_20261209_fit_reader_verification.json) checks the original `on` data on `6a8d7c4`; the new plan is only proposed. Its two-mode, single-rank fit has no budget or GPU owner. The original seven-file release and peer admission remain closed.

All three original TP profiles for `00c142c3-2a05-495f-877d-a90fdebfde47` passed the native compute reader. Its 240 distinct rank/step samples and all 96 total/forward/backward/optimizer medians agree with the independent reader. No corresponding fake dataset or simulated step accuracy is established. [Per-rank medians](../phase_m_qwen_tensor_parallel_20261209_compute_summary.json). Expert four-mode owner `exp-1209-130207-925968` / `ad94d0d6-df7b-4e81-8d00-2fd279cd9ffb` was Pending at 05:10:27 UTC. Follow only that owner through its 14 original artifacts and compare the two profiles to the committed 18-group predictions. Dense peers, formal timing and Ticket 10 replacements remain closed.

The separate Dense rank-zero worker now publishes its own `nvidia-smi` line and job/replica/node in the business report. Its release checks the terminal identity, expected GPU model and UUID syntax before accepting the seven original digests. Eight CPU checks passed. The failed original remains closed. The prospective two-mode plan has no registered budget and no job: the actual SDK serialized the expected shape but refused the unbound Expert reservation. [Evidence](../phase_m_dense_20261209_fit_device_verification.json).

A successful CPU fixture now binds the worker report to the original name, live RJob UID, replica name and UID, and node, using one platform read. Downstream `released_fit()` rechecks the same identity before reopening the original seven files. Both first release and downstream intake reject a substituted job or replica UID; the fixture also rejects a foreign worker, a wrong model with valid UUID, and the expected model with an invalid UUID. The all-rank synthetic admission and mutated/missing capture tests passed. This does not release the failed original or verify a physical GPU. [Proof](../phase_m_dense_20261209_fit_live_verification.json). Use only the reviewed draft 20261209densefitlive1 (`deaf7689d9e0ad3ec3b6ac890a133fd750107df6ed9324a5cdffb3ddcdec8209`); both earlier budgets are refused. Observe the same Expert UID through scheduling; require fresh locked admission, distinct nodes, and the existing stop/storage caps before registering a new unit. Do not reuse the old Pod lookup.

The existing post-placement SDK is now followed by one exact owner, with locked inventory, Expert node exclusion and a new source-bound registration. Only Dense rank 0, attempt 0, `on` and `on_nvtx` are eligible. The original watcher and native clock enforce 45 running minutes, 45 GPU-min, 360 CPU-core-min and 64 MiB on the exclusive directory; wrong placement or lost tracking triggers the existing stop path. The terminal verifier requires both original process exits, independent job/replica and worker identity, time/storage bounds and all seven original files. A successful capture publishes its verification and can trigger one read-only milestone review; no peer or replacement is started. [phase_m_dense_20261209_fit_live_conditional.json](../phase_m_dense_20261209_fit_live_conditional.json).

09: Expert rank 1 rep0 `ad94d0d6…` finished: independent release, 14 originals, 10/10 measured ordinals in each profile, 18/18 out-of-command groups throughout. The explicit-command time diagnostic against native rank 1 rep0 has total error 1.98% (`on_nvtx`); backward ordinals 5, 7 and 13 exceed 5%. [Measured samples](../phase_m_qwen_expert_replicas_20261209_rank1_fake_command_compute.json). Dense `43cea0d9…` is Stopped after the monitoring read was forbidden. `on` succeeded and its three originals rehashed; only a partial log exists for `on_nvtx`. [Original stop and release refusal](../target_dense_preparation_20261209densefitlive1_rank0_stop.json). The one-shot budget is consumed. No replacement, Dense peers, formal repetitions, Ticket 09/10, MG or Phase C release.

09: Independently prepared TP rank 1 strict plan `4e18a1add5faa6ba82fe7bfd24158d524feb409aaaaca28bf352c49fde4c7abc`, 1,845 sources, against released qualification `3bdc35c2-1500-45de-8394-08069be74fce`. The unchanged strict reader accepted historical steps 0–14; the current input inventory matches all 720 MoE layer/microbatches, 13,215 parallel operations and 120 pipeline receives. Pulled the original rank business and native audit by their two hashes, checked the original initial snapshot size and modification time, training arguments and all qualification code hashes. Historical rank 1 (`ff2746a1-15c6-4ba7-a575-6a2cb1e88ab2`) ran for 625 s, 43,100,205 retained bytes; all eight historical ranks ranged 562–625 s / 43,100,205–43,331,151 bytes. These are source-specific historical checks, not execution on the current source. Candidate only: one H800/codesign, 8 CPU, 128000 MiB, 20 running minutes, 64 MiB, attempt 0; staged-budget reader currently refuses this unregistered plan. The native exact RJob and independently retained replica/container records revalidated. [CPU inputs and proposal](../phase_m_qwen_tensor_parallel_20261209_rank1_strict_cpu_inputs.json).

TP rank 1 (`20261208archstrict`, strict, attempt 0): the SDK round trip serialized H800/codesign, 1 GPU, 8 CPU, 128000 MiB, the local NFS source and the cloud mount. The controller was intercepted before job creation. The original TP native release and vacant directory were rechecked; a fresh locked admission found 0 active GPUs + 1 requested, against the task ceiling of 8, with no blockers. At 2026-12-09T12:26:51.075290+00:00 the exact budget was registered. The resource-only AGY review timed out after 270 s (exit 124, no stdout or verdict); the executor applied the standing comparable-budget decision. [Admission evidence](../phase_m_qwen_tensor_parallel_20261209_rank1_strict_admission.json).

The single TP rank 1 strict job `exp-1209-203909-501467` (`10a1dbec-9f16-4fad-9749-d29c6e0ff324`) bound to the original watcher. Platform phase at 2026-12-09T12:39:35.475101+00:00: Running. Production reservation and watcher agree on the exact plan, creator, 0+1/8 locked admission, H800/codesign, mounts and attempt 0. Binding a UID does not establish a strict result. [Original owner](../phase_m_qwen_tensor_parallel_20261209_rank1_strict_start.json). The independent CPU reconstruction of the candidate TP rank 1 rep0 matches the previously published forecast and strict plan inputs/sources. Historical rep0 ran 665.739253 s, with 322,994,650 retained bytes, and the four modes match its recorded order. Reps 1/2 ran off before on; all three orders are retained. The forecast is 62 kernel and 17 memcpy activities outside explicit commands per measured ordinal for each of two profiles. No current rep0 budget, job or observation. [Rep0 CPU check](../phase_m_qwen_tensor_parallel_20261209_rank1_rep0_cpu.json).

Expert rank 1 rep0: on original ordinals 5, 7 and 13 of both fake profiles, the `backward_step` excess is +1.67149 to +2.27484 ms. The compute activity under `dp_allreduce` differs by at most 0.01089 ms. The per-operation activity counts match in these six comparisons. These are explicit command active times, with no causal or formal all-rank attribution. [All 20 matched rank-step pairs](../phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_operations.json).

Expert rank 1 rep0, ordinals 5, 7 and 13: native and both fake modes each used five CUDA streams in one process, context and device per profile. Each stream individually had no overlapping activity. Native simultaneous execution saved 6.192665 / 4.574763 / 5.680774 ms of backward_step active time versus the sum of its activities; both fake modes had zero overlap. Despite smaller sums of activity durations, both fake time unions were longer. Native and `on_nvtx` have equal kernel launch counts for every exact demangled-name, grid and block signature on all three ordinals. The `nvtx` control does not match every signature. This identifies a measured concurrency difference without identifying the API or hardware setting that caused it. [Streams and time accounting](../phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_streams.json).

TP rank 1 strict: original `exp-1209-203909-501467` / `10a1dbec-9f16-4fad-9749-d29c6e0ff324` Succeeded on `gpu-h800-0271.host.platform.shaipower.com`. Container 863 s, exit 0, no restart; host owner and watcher both exited 0. All 1,845 source digests remained unchanged. The independent verifier reread the original log, rank business and audit by size and SHA. Every ordinal 0–14 passed; 720 MoE layer/microbatch records, 13,215 parallel operations and 120 pipeline receives matched the released rank input. Final exclusive directory: 4 files, 43,098,865 bytes. This verifies state fidelity for rank 1 only. [Terminal and original evidence](../phase_m_qwen_tensor_parallel_20261209_rank1_strict_terminal.json).

On rank 4 of each case the original historical strict business and released input audit agree on ordinals 0–14, all 720 MoE layer/microbatch records and 120 pipeline receives. The qualified parallel operation counts are 5,040 (Expert) and 13,695 (TP). Both second-stage profiles have the frozen forecast of 25 kernels and 9 memory copies outside explicit commands per measured step; rank 1 has a distinct 62/17 forecast. The current rank-four strict and rep0 plans regenerated with matching source identities. Both output directories per case are vacant and the budget reader refused all four allocations. No current rank-four execution or formal accuracy result. [Rank-four input checks](../phase_m_qwen_nonoverlap_20261209_rank4_inputs.json).

TP rank 1 rep0, marker `20261209qfake1`: plan `4fd445ad11103fd60b323da5c27149c19fd0cc9c2a9aa44e1d7714ca73b5def8`, budget `8a9d13a6c22147eee4b76fa26e64e703a47081321742851843c48dec9595dbf5`, attempt 0. Original strict `10a1dbec-9f16-4fad-9749-d29c6e0ff324` completed and released; qualification, empty output, matching 1,845 sources and SDK placement were checked. The registration lock saw 0 active + 1 requested GPU of 8, with no blockers. One H800/codesign, 8 CPU, 128000 MiB; 25 min from first observed Running, 25 GPU-min, 200 CPU-core-min and 512 MiB in the exclusive directory. No replacement or peer. Own-rank historical quartet: 665.739253 s and 322,994,650 retained bytes. The single strict milestone and comparable-budget AGY review timed out at 300 seconds (exit 124, empty stdout); it supplied no verdict and was not resubmitted. [Decision and locked admission](../phase_m_qwen_tensor_parallel_20261209_rank1_rep0_admission.json).

In Expert rank 1 rep0, within individual backward commands, ordinals 5, 7 and 13 had 1,340 / 993 / 1,182 consecutive different-stream kernel pairs that overlapped on native. All of those next launch APIs had already returned before or at the previous kernel end. Both replays had zero overlapping pairs. In `on_nvtx`, the next API entered at or after the previous kernel end for 2,146/2,388, 1,981/2,210 and 1,910/2,152 pairs; in 4, 2 and 2 pairs the API had already returned and the kernels still did not overlap. The comparison describes launch timing; it cannot separate CPU dispatch overhead from GPU execution speed, dependencies, or driver behavior. [Original API/kernel evidence](../phase_m_qwen_expert_replicas_20261209_rank1_fake_backward_launch.json).

Both rank-four rep0 plans reproduced the frozen forecast: 18 groups, 25 kernel and 9 memcpy activities per measured ordinal outside explicit commands. The actual source-bound reader refused the historical policy and accepted the isolated diagnostic selectors in plan mode. Re-reading the original rank-specific owners gives historical quartet wall time / retained bytes of 623.964898 s / 191,647,968 B (Expert) and 645.990911 s / 327,562,669 B (TP). These times cover four child commands, not queue or container overhead; retained bytes are not peak storage. Neither rank-four quartet has a budget or a worker. Each still requires its own verified strict result and fresh admission. [Forecast and actual historical costs](../phase_m_qwen_nonoverlap_20261209_rank4_rep0_cpu.json).

expert_replicas rank 4 strict only, canonical plan `d9c8cb5621b200c5e8a2dec2d630a3abbb1638a365bf6b1d3ac89bdf5e023599`, budget `217389e22351bd58e923984cad912849518f9b079a8255452043fc61693667fc`. Historical original container 665 s and 24,247,221 retained bytes. Rechecked released original native UID `ef31152d-9814-42ba-8e96-316a32fcf87d`, rank business, audit and snapshot metadata. Locked admission: 1 active + 1 requested of 8, no blockers. One H800/codesign, 8 CPU, 128000 MiB, 20 running minutes (20 GPU-min, 160 CPU-core-min), 64 MiB exclusive directory, attempt 0 only and no replacement. Only the identified TP rank 1 rep0 or the other reviewed rank-four strict may run in parallel on distinct nodes. AGY was asked once to review the rank-four scheduling decision; 300 s timeout, exit 124 and no report. The executor applied the standing user decision after independently checking each separate input, historical cost, resource cap, SDK serialization and candidate placement. [Evidence](../phase_m_qwen_expert_replicas_20261209_rank4_strict_admission.json).

The original TP rank 1 rep0 exp-1209-210537-907710 (dc0b5faf-5e6d-4a66-bbaf-215cd7dddf05) succeeded without restart, container 547 s. Four modes had 15 recorded / 10 measured steps each, with 14 authentic files including two distinct Nsight profiles. The entire output directory contained 322,518,928 bytes. The number of measured steps matching all 18 groups of the frozen prediction was on_nvtx: 10/10, nvtx: 10/10. The formal 5%/10% gates remain open. [Counts per step](../phase_m_qwen_tensor_parallel_20261209_rank1_fake_comparison_summary.json); [matched command measurements](../phase_m_qwen_tensor_parallel_20261209_rank1_fake_command_compute.json).

All ten TP rank-one rep0 measured backward commands in native had overlapping GPU activity: sum minus interval union ranged from 3.812463 to 7.271275 ms. Both replay profiles had zero overlap in each step, despite smaller summed activity durations and matching per-operator counts of kernels and memory operations. In `on_nvtx` the backward_step time union exceeded native by 1.430299–2.336427 ms; the largest absolute change in compute activity under dp_allreduce was 0.003778 ms. These measurements localize the observed difference to backward_step and do not identify its cause or qualify a simulated step. [Per-step measurements](../phase_m_qwen_tensor_parallel_20261209_rank1_fake_backward_operations.json).

tensor_parallel rank 4 strict only, canonical plan `d2b1d4931bec79f7f6bdde6dd337d9ab01c1c3c77dcfc8e8c51f65c0e8349c3e`, budget `10cbfc8125edb855cb3a395d238b7471f78ac63dd305227c95e3476558d880e4`. Historical original container 565 s and 43,331,151 retained bytes. Rechecked released original native UID `00c142c3-2a05-495f-877d-a90fdebfde47`, rank business, audit and snapshot metadata. Locked admission: 1 active + 1 requested of 8, no blockers. One H800/codesign, 8 CPU, 128000 MiB, 20 running minutes (20 GPU-min, 160 CPU-core-min), 64 MiB exclusive directory, attempt 0 only and no replacement. Only the identified TP rank 1 rep0 or the other reviewed rank-four strict may run in parallel on distinct nodes. AGY was asked once to review the rank-four scheduling decision; 300 s timeout, exit 124 and no report. The executor applied the standing user decision after independently checking each separate input, historical cost, resource cap, SDK serialization and candidate placement. [Evidence](../phase_m_qwen_tensor_parallel_20261209_rank4_strict_admission.json).

In Expert rank 1, repetition 0, steps 5, 7 and 13, disjoint intervals containing only kernels with names starting `nvjet_` accounted for 86.703%, 88.207% and 82.704% of native backward overlap (sum of activity durations minus their union). All overlap was within a single backward command at a time. Both replay profiles had zero overlap at these ordinals. These exact names narrow the records to compare; they do not identify which host or device mechanism caused the timing difference. [Exact-name intervals and accounting](../phase_m_qwen_expert_replicas_20261209_rank1_backward_overlap_names.json).
