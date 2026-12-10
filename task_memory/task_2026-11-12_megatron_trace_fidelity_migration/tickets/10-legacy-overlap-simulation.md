# 10: Legacy gradient-overlap simulation on core_v0.20.0 (M2)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Check the actual eight-rank simulation and released-matrix input boundary. |
| 2026-12-10 | Record measured native profile coverage across repetitions. |
| 2026-12-10 | Measure recorded command duration before judging overlap simulation. |
| 2026-12-10 | Verify replay launch order, trigger ranges and the identities of unassigned GPU activities. |
| 2026-12-10 | Compare both Expert overlap layouts with the matched native repetition. |
| 2026-12-10 | Verified both single-card Expert overlap diagnostic quartets. |
| 2026-12-10 | Record the independent native milestone review and limit admission to two diagnostics. |
| 2026-12-10 | Verified the second six-window native reference and its production consumers. |
| 2026-12-10 | Match native overlap buckets to the enclosing backward command. |
| 2026-12-10 | Recorded placement of the second native reference and its eight worker GPUs. |
| 2026-12-10 | Authorized one new six-window Expert reference; stopped downstream repricing. |
| 2026-12-10 | Reviewed the two operational layout samples, verified the committed native source, and kept all GPU admissions closed. |
| 2026-12-10 | Diagnosed the failed six-window reference and corrected the check of host launch order. |
| 2026-12-10 | Recorded the original Expert overlap native reference allocation and worker devices. |
| 2026-12-10 | Verified both grouped FC2 calls and priced one consumable six-window native reference. |
| 2026-12-10 | Accepted the reviewed all-rank Expert overlap state milestone and recorded the device limits. |
| 2026-12-10 | Verified the original joint device capture and independent layer verdicts. |
| 2026-12-10 | Bound the dual-layer observation to its original eight-H800 node. |
| 2026-12-10 | Verified actual Expert overlap strict terminal release, state and cloud outputs for 7. |
| 2026-12-10 | Checked the formal overlap timing readers and built the six-window native candidate on CPU. |
| 2026-12-10 | Verified actual Expert overlap strict terminal release, state and cloud outputs for 6. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 7. |
| 2026-12-10 | Reviewed and fixed the source and release bindings for one joint EP318/321 observation. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 6. |
| 2026-12-10 | Verified actual Expert overlap strict terminal release, state and cloud outputs for 4. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 4. |
| 2026-12-10 | Verified two FC2 branches inside one CPU backward and one shared trace fixture. |
| 2026-12-10 | Deferred the EP318 single-target GPU proposal after scope review. |
| 2026-12-10 | Verified actual Expert overlap strict terminal release, state and cloud outputs for 1, 2, 3. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 2, 3. |
| 2026-12-10 | Verified actual Expert overlap strict terminal release, state and cloud outputs for 5. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 1. |
| 2026-12-10 | Verified actual Expert overlap strict admission and node isolation for 5. |
| 2026-12-10 | Verified the layer-five native FC2 slots and two separately selected CPU windows. |
| 2026-12-10 | Selected four independently priced Expert overlap state replays after milestone review. |
| 2026-12-10 | Verified the original rank-zero strict state replay and independent cloud originals. |
| 2026-12-10 | Verified the second FC2 exchange for the same bucket and the remaining ranks’ strict inputs. |
| 2026-12-10 | Verified current native diagnostic inputs and checked the available device-window evidence. |
| 2026-12-10 | Bound the registered rank-zero state replay to its original running worker. |
| 2026-12-10 | Verified the original zero-GPU qualification against the independent cloud publication. |
| 2026-12-10 | Verified both original senders for the selected expert gradient. |
| 2026-12-10 | Priced the conditional rank-zero diagnostic against current and historical operands. |
| 2026-12-10 | Verified the eight-rank timing-off capture and measured its bucket layouts. |
| 2026-12-10 | Recorded the relevant Stage 1 / overlap original allocation and verified placement. |
| 2026-12-10 | Recorded the stopped four-GPU original and blocked its CPU follower. |
| 2026-12-10 | Recorded the new Dense operand route and current-stage admission. |
| 2026-12-08 | Recorded the failed single-use Qwen run and the wrapped-model CPU regression. |
| 2026-12-08 | Verified the H800 recording capability and its limits. |
| 2026-12-08 | Admitted one bounded physical CUDA sample. |
| 2026-12-08 | Verified diagnostic prefix and backend method boundaries; physical event attribution remains open. |
| 2026-12-08 | Distinguished local and remote rows in the two FC2 operands of the same expert bucket. |
| 2026-12-08 | Verified the selected native backward and DDP hook with CPU autograd. |
| 2026-12-08 | Verified the host hook attribution on two CPU arrival orders using the retained 55-member bucket. |
| 2026-12-08 | Identified one real rank-zero expert gradient dependency from retained native operands. |
| 2026-12-08 | User approved the CUDA prefix for new timed captures. |
| 2026-12-08 | Confirmed the missing CMD-relative launch time and preserved the Qwen rank1 owner refusal. |
| 2026-12-08 | Actual retained four-rank capture validation passes, but ordinal5 simulator replay fails on a negative launch offset; timing semantics diagnosis remains open. |
| 2026-12-08 | Recorded Qwen-overlap rank0 strict child PASS and preserved failed host release; current-source/all-rank/formal acceptance remain open. |
| 2026-12-07 | Recorded accepted complete Qwen overlap qualification/readiness, verified SDK fix and source-stable strict plan reseal. |
| 2026-12-07 | CPU qualification completed120rank-steps and released1858unchangedsourcepins; strict replay requires the existing case-specific CPU readiness report. |
| 2026-12-07 | Actual Qwen overlap native acquisition completed120rank-steps, verified cloud/local business identity and terminal/source release; CPU qualification started, criteria remain open. |
| 2026-12-07 | Recorded the verified residual CMD guard and new exact native plan preparation; formal acceptance remains open. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Run dense_overlap and expert_replicas_overlap end to end on the same pinned CP-disabled target, retaining native gradient bucket layout and simulator overlap scheduling.

**Blocked by:** None (can start immediately for disjoint implementation and CPU preparation). Formal GPU measurement requires Ticket09 shared source candidate milestone, not Ticket09 numerical completion.

**Status:** in-progress

- [ ] Capture and qualify each case's own native bucket layout, ordering, operands and source/runtime identity; complete exact fifteen-step strict replay on every rank.
- [ ] Use allocation-v1 per-unit execution across every rank and repetition without cleanpolicy truncation. Define residual policies from observed native evidence when needed; refuse missing evidence instead of inventing costs or bounds.
- [ ] Verify simulator scheduling against native backward triggers, bucket launches, completion and consumer dependencies; retain a focused regression for the supported overlap behavior.
- [ ] Every case, rank and repetition has complete, untrimmed 5-warmup/10-measured/3-repetition evidence. Judge compute total and forward/backward/optimizer at <=5% relative error and simulated step at <=10%; all cells must pass except the separately stated existing D1 gate allowance. Retain predicted/actual values, absolute/relative errors and failures; zero actual values have undefined relative error. A D1-admitted FAIL is never a numerical PASS.
- [ ] Bind formal observations to Ticket09 shared source candidate and record any later source drift; preserve failed cells and apply only the already accepted D1 gate disposition. Own case-specific residual JSON; Ticket09 owns the shared file-policy interface.

Initial edits must be disjoint from Tickets09 and11. Current Phase M has no aggregate GPU ceiling. Each job uses its own approved allocation; platform capacity does not create a ticket dependency.


Current checkpoint: Qwen overlap native acquisition `exp-1207-152429-354250` and CPU qualification `exp-1207-153626-203347` both Succeeded/exit0/restart0 and released their original source pins. All120rank-steps,960pipeline operands,40,320parallel outputs and1,866group reductions expanding to2,536native rank calls are complete. Independent raw-artifact review accepts these prerequisites with no blocking P0/P1/P2. Two P3 metadata descriptions are deferred to avoid changing qualified bytes.

The real case-specific CPU replay readiness passed all8ranks,16capture and16bucket fixtures,40exact timed parallel boundaries and operand/timed overlap fixtures. Diagnostic plans now include the mandatory SDK tenant mount and pass actual SDK resource and missing-mount refusal checks. Original `20261207m2qov2` was refused before RJob creation after budget registration changed its readiness drift disclosure; all source hashes still match. Fresh `20261207m2qov3` preserves the refusal and passed regenerated-plan validation after
registration. Its stored rank0 strict business for `exp-1207-162022-977525` records
passed=true/execution_completed=true/source_hashes_unchanged=true. The original receipt
retains freeze_released=false after host access to worker-only cloud artifacts failed.
Current exact personalAPI readback on2026-12-08returns404; no new live terminal or release
assertion is inferred. This is one rank0 diagnostic child result, not all-rank or formal
completion. Shared host-release/source-manifest fixes are under CPU verification and review.

Dense_overlap prerequisite investigation remains separate. Native residual CMD guard is verified; accepted_policy=false remains explicit. Exact strict replay across every rank, simulator scheduling, measured allocation bounds and all full5/10/3 numerical comparisons remain open. No formal timing PASS or MG admission follows from acquisition/readiness alone.


Actual retained-input diagnostic (2026-12-08): Dense-overlap formal6 repetition0 on captures on all four ranks pass their original plan contract, with bucket counts [65,65,1,1] per measured step. Current analytical replay of ordinal5 fails at rank2 self-launched bucket with launch offset -60788.83ms. The raw capture retains host-clock launch markers and a CMD duration with replay I/O excluded; investigate their time basis before any correction. This is historical scheduling evidence only, with actual_ms=None and formal_eligible=false. Do not run the remaining ordinals or relabel the old optimizer command count to force acceptance.

The retained 1,320 buckets bind to their triggers; none binds to a parent sub-operation recording its launch. Both the raw audit and AGY review rule out recovering the compute-relative launch time from these records. Subsequently approved for new timed traces only: record a parent-CMD-relative launch offset on the compute stream before transport; preserve every original host timestamp. Qwen overlap rank1 also refuses its original CPU owner because the host did not bind the output digest. See `test_report_2026-12-08_phase_m_real_inputs.md`.

CPU milestone (2026-12-08): new timed core_v0.20.0 buckets carry `compute_launch_offset_ms` from the trigger CMD compute stream, excluding completed replay intervals. Analytical and metadata-only PROFILE scheduling use the prefix, including self-launched finalize waits; actual PROFILE retains host observations. See [the clock report](../test_report_2026-12-08_overlap_compute_clock.md) for measured fixture evidence, historical-source refusal and verification limits. The hardware scheduling criterion remains open: lead integration -> separate hardware budget -> new source-bound timed captures and all-rank comparisons. No old sample or formal cell was upgraded.

Expanded expert-parallel backward remains **unqualified**. The CPU counterexample in the clock report has an exchange ending at 43.96 ms but a bucket at 42.30 ms. Before formal Qwen acceptance, establish the bucket dependency on the expanded synchronous exchanges, including ambiguous equal prefixes. No GPU evidence or cost was inferred.

In the retained eight-rank native run, both operand hashes of rank 0, step 5, microbatch 7 identify EP group ordinal 321 as a necessary input to the FC2 weight gradient of expert 15 in layer 4. The parameter belongs to expert bucket 0. No recorded device event or last-ready hook identifies the full wait set. The four-rank synthetic timing counterexample above is a separate experiment. See [the native evidence and proposed single-bucket observation](../test_report_2026-12-08_qwen_ep_bucket_dependency.md). No GPU measurement was made.

The CPU observer now identifies the actual registration that calls `start_grad_sync` for the selected bucket and distinguishes a first-batch launch outside registration. See [the two-order probe](../test_report_2026-12-08_qwen_bucket_ready_hook.md). The FC2 weight requiring EP 321 can be first or last in a fixture; the device dependency and actual launch on hardware remain unverified.

The native backward and DDP post-hook now run through a CPU autograd graph with the 55 names from the selected expert bucket. Only rank 0, iteration 5, last backward contributed observed registrations. The CPU graph’s sync caller is in layer 5; the historical EP 321 witness concerns a layer 4 gradient. Neither establishes the real device trigger. See [the backward verification](../test_report_2026-12-08_qwen_autograd_bucket.md).

Ticket 10: EP 321 returns the 21 local rows of expert 15 and 19 local plus 217 remote rows of expert 10. Both are members of the same grouped FC2 wgrad and expert bucket 0. Two-process CPU Gloo and four actual TE dispatch paths verified the byte identities. The last native ready parameter, collective completion and cross-stream ordering still need a matching hardware trace. See `test_report_2026-12-08_qwen_fc2_exchange.md` (implementation `b19e2d0`).

The six-step diagnostic and event reader are CPU-verified (`test_report_2026-12-08_qwen_profile_window.md`). The historical EP 321 is synchronous; pinned NCCL source places it on the current stream. The native DDP call dispatches later at coalescing exit. Both backend calls now carry individual host scopes. A real unrelated H800 export had no flagged-record activities or recording IDs and correctly refused the wrong window. A matched Qwen device trace, unambiguous evidence of the DDP handoff and a separate trace-inclusive budget remain open.

The `20261208events1` one-H800 decision covers a four-case CUDA sample. Verify the raw report and capture log against the same UID, and run the reader after equivalent CPU export. A positive only qualifies the collector; missing evidence remains unknown. No matched Qwen observation or eight-rank budget follows.

Ticket 10: the four physical CUDA controls in `20261208events1` passed. The same event object had recording IDs 1, 2 and 3; its actual waits targeted 1 and 3. The native Qwen measurement still requires its own trace-inclusive spending decision, actual distributed prefix/operand identity, consumer and DDP evidence.

Attempt 0 of `20261208qwenwindow1` failed at the rank-zero BF16 model name lookup before the selected backward. CPU repair verified on the native wrapper. No matched device trace, complete eight-rank prefix, or replacement is available under this budget. See the [failure and regression report](../test_report_2026-12-08_qwen_profile_window.md).

The old Dense qualification contains 60 rank-steps but the production reader rejects three stale source hashes. New collection uses marker `20261210clk2`, 4 ranks, PP2, 15 steps and the verified compute-clock implementation. The native operand acquisition itself uses timing off; only a later timed capture can establish a physical launch prefix. No new strict or formal timing result has been accepted. See [the CPU and admission report](../test_report_2026-12-10_dense_overlap_admission.md).

The [original four-H800 worker](../phase_m_dense_overlap_20261210_native_start.json) is Running. A successful native release, all four cloud audit digests and the CPU qualifier are still required before strict planning. No device launch prefix or accuracy result yet.

Dense `exp-1210-024817-726270` stopped at 03:17:29 HKT on December 10 after the storage watcher’s 18 s SSH scan timed out; `rjob_stop.sh` returned 0. Native log: 10/15 iterations. Terminal inventory: 403,663,914,485 bytes, 2,208 files, below the 562 GiB limit. Both RJob and replica were Stopped; container exit code unavailable. Launcher/watcher/follower exits were 1/0/1. No successful native release, CPU qualification or replacement. [Original stop and cloud readback](../phase_m_dense_overlap_20261210_clk2_stop.json).

Expert overlap `exp-1210-034752-795972` / `5c7099d9-2bf6-45b7-8ea3-ae4bdcac7267` began on node 0566, 8 H800, 13 minutes / 273 GiB. All eight worker H800 identities were present. Its timing-off native operands require independent terminal and CPU checks. Dense remains stopped with no replacement. [CPU acceptance](../test_report_2026-12-10_expert_overlap_preparation.md) and [actual placement](../phase_m_20261210_qwen_and_expert_overlap_starts.json).

Expert overlap original `exp-1210-034752-795972` / `5c7099d9-2bf6-45b7-8ea3-ae4bdcac7267` released after 469 container seconds (8 H800, 0566). The 8 raw audit hashes, 8 snapshot paths and sizes, all 120 rank-steps and measured native gradient-buffer layouts passed the independent readback. Actual bucket counts in rank order: [5, 5, 5, 5, 2, 2, 2, 2]; final and maximum sampled storage 44,202 files / 281,124,773,270 bytes. Snapshot contents and ring semantics still require CPU qualification. Timing was disabled. [Terminal and original audit identities](../phase_m_expert_overlap_20261210_native_terminal.json).

Single rank 0 strict remains conditional on the current 0-GPU qualification. Historical/current read footprints agree exactly. The independently checked proposal is 30 min / 64 MiB, with separate admission and executor checks. [Original decision](../phase_m_expert_overlap_20261210_rank0_strict_decision.tar.gz).

Rank 0, step 5, microbatch 7, layer 4: in this native capture the BF16 input and output for the grouped FC2 gradient each identified exactly one of 288 EP exchanges (group [0,1], ordinal 321). Both ranks’ complete receive buffers matched the ordered slices from their two recorded senders byte for byte. Expert 10 had 19 local rows and 217 peer rows (222,175 nonzero peer elements); expert 15 had 21 local rows and zero peer rows. Both parameters belong to expert bucket 0 on [0,2]. This establishes an operand dependency in the captured sample; bucket launch order, last-ready parameter and device wait duration remain unmeasured. [Checks and evidence](../test_report_2026-12-10_expert_overlap_preparation.md).

The original zero-GPU Expert overlap qualifier (`exp-1210-035952-948275`, `2e91edfc-9574-4878-af14-9b6cf5c9578f`) succeeded on node 0039, 04:04:12–04:22:18 HKT, exit 0, zero restarts; all 1,842 pinned sources unchanged. The eight initial model/optimizer/RNG/scheduler states, 120 rank-steps, 960 pipeline operands, 1,866 reductions (2,536 participant records), 120 MoE rank-steps and 40,320 parallel checks passed. The independently read cloud report was 12,850,279 bytes, SHA-256 `bbc088b27ab635572b31e5d32bad868cae55d87770a746efa23a6b4dd2e53b45`, identical to the local production report. The native source, both UIDs, fixed ring and bucket counts [5,5,5,5,2,2,2,2] were verified. This qualifies operands only. [Independent verification](../test_report_2026-12-10_expert_overlap_preparation.md).

Expert overlap rank 0 strict, attempt 0 only: `exp-1210-043043-566542` / `a131f0e7-006d-4aac-a3f0-710a93bce45d` observed Running on `gpu-h800-0271`. Both the registration and the actual submission counted 0 active + 1 requested GPU, no excluded nodes or blockers. The personal creator, H800/codesign, local NFS source, cloud mount, one GPU / 8 CPUs / 128000 MiB and the 30-minute / 64-MiB ceiling matched. Only the 15-step state replay is admitted; `pre_dp_grads` is observational. No timing or rep0 decision follows. [Admission](../phase_m_expert_overlap_20261210_rank0_strict_admission.json).

For Expert overlap rank 0, step 5, microbatch 7, all five inputs to the native diagnostic now bind to the same released eight-rank operands. All four TE dispatch controls reproduced the two BF16 input hashes and 16 fixture gradients; 55 DDP registrations and the six-iteration control passed. In the three inspected originals, none provides the matched Qwen bucket device window. The last native ready parameter, hardware event and downstream consumer remain unknown. [Physical evidence and limits](../test_report_2026-12-10_expert_overlap_preparation.md).

The selected 55-parameter bucket contains all 16 grouped FC2 weight slots from each of layers 4 and 5. At rank 0 / step 5 / microbatch 7, the two group gradients have different, unique input/output matches among 288 EP exchanges: layer 4 needs ordinal 321 (624 peer rows, 8 slots with nonzero peer values); layer 5 needs ordinal 318 (445 peer rows, 9 slots with nonzero peer values). For each exchange, both endpoints matched the original sender slices byte for byte. A single EP321 edge cannot account for both native FC2 operands. This is a lower bound on **value dependencies**, not two measured waits, a critical path, or the hardware launch order. [Measurements](../test_report_2026-12-10_expert_overlap_preparation.md).

Original Expert overlap rank 0 strict `exp-1210-043043-566542` / `a131f0e7-006d-4aac-a3f0-710a93bce45d` passed ordinals 0–14 on H800 node 0271. The required initial fields and all 16 compared fields on every step matched. `pre_dp_grads` is observational and was excluded. Verified 720 MoE layer/microbatch records, 5,040 parallel boundaries (4,320 all-to-all, 720 all-gather) and 120 pipeline receives against the same CPU qualification. Container 332 s / exit 0 / zero restarts; 4 files, 24,315,038 bytes. All 1,881 source pins unchanged, owner freeze released. This proves state at one of eight ranks; no device ordering, step prediction or formal timing follows. [Terminal proof](../phase_m_allocation_measurement_expert_replicas_overlap_d10qov3_rank0_strict_verified.json).

Selected Expert overlap strict ranks 5, 1, 2 and 3, each with one plan, one single-H800 attempt, 8 CPU, 128000 MiB, 30 minutes from first observed Running and 64 MiB. The four spending ceilings sum to 120 GPU-min, 960 CPU-core-min and 256 MiB. Defer ranks 4, 6 and 7 until the first two-bucket overlap replay (rank 5) is independently verified and its time and storage are compared to those ceilings. [Decision and per-rank plans](../phase_m_expert_overlap_20261210_remaining_strict_decision.json).

For layer 5, all 16 original BF16 FC2 gradient slices independently reconstruct the recorded grouped gradient supplied by EP 318. Slot 3 uses 198 peer rows and zero local rows; slot 4 uses 115 local rows and zero peer rows; slot 8 uses 5 local and 193 peer rows. The two-layer probes separately select 318/319 and 321/322. No native device order or elapsed time was measured. [Layer-five inputs](../phase_m_expert_overlap_20261210_window_inputs/layer5.json).

Verified actual Expert overlap strict admission and node isolation for 5. rank 5 [evidence](../phase_m_expert_overlap_20261210_rank5_strict_admission.json).

Verified actual Expert overlap strict admission and node isolation for 1. rank 1 [evidence](../phase_m_expert_overlap_20261210_rank1_strict_admission.json).

Verified actual Expert overlap strict terminal release, state and cloud outputs for 5. rank 5 [evidence](../phase_m_expert_overlap_20261210_rank5_strict_cloud.json).

Verified actual Expert overlap strict admission and node isolation for 2, 3. rank 2 [evidence](../phase_m_expert_overlap_20261210_rank2_strict_admission.json); rank 3 [evidence](../phase_m_expert_overlap_20261210_rank3_strict_admission.json).

Verified actual Expert overlap strict terminal release, state and cloud outputs for 1, 2, 3. rank 1 [evidence](../phase_m_expert_overlap_20261210_rank1_strict_cloud.json); rank 2 [evidence](../phase_m_expert_overlap_20261210_rank2_strict_cloud.json); rank 3 [evidence](../phase_m_expert_overlap_20261210_rank3_strict_cloud.json).

Kept the single-target eight-H800 EP318 proposal unregistered. Two real FC2 inputs, EP318 and EP321, belong to the same native bucket and backward. A single shared-window capture can distinguish their local device ordering without paying for two prefixes. Offline tests must distinguish shared events from separate recordings. No new device result or allocation. [Reviewed decision](../qwen_bucket_profile_20261210ep318_decision.json).

CPU checks passed for a shared backward: 318/319 and 321/322, two real Gloo exchanges using the retained native operands, 55 DDP registrations and one reduction. Both TE gradient stores were active together; four immediate/deferred and grouped/split combinations produced 16 correct fixture gradients per layer. Native operand comparisons cover 16 layer-five slots and the two selected layer-four slots. One PID and SQLite window with a common DDP recording counted it once. Removing only the earlier layer’s wait left that layer unknown, while the other stayed observed. Neither result is H800 timing. [Evidence](../phase_m_expert_overlap_20261210_dual_window_cpu.json).

Verified actual Expert overlap strict admission and node isolation for 4. rank 4 [evidence](../phase_m_expert_overlap_20261210_rank4_strict_admission.json).

Verified actual Expert overlap strict terminal release, state and cloud outputs for 4. rank 4 [evidence](../phase_m_expert_overlap_20261210_rank4_strict_cloud.json).

Verified actual Expert overlap strict admission and node isolation for 6. rank 6 [evidence](../phase_m_expert_overlap_20261210_rank6_strict_admission.json).

Ticket 10: commit `f1a52ce` and the CPU outputs support one device observation for two FC2 inputs in the same rank-zero backward. The separate reader closure covers 79 files (20 outside the worker pins), including `late_peer_profile.py`; the worker itself does not import the offline reader. Both original releases, 8 prepared input digests and all 1,731 worker pins were checked under personal SDK reads. The intercepted SDK payload is one node, 8 H800, 64 CPU, 256000 MiB; only rank 0 runs Nsight. Exact CPU `parse_args` passed; an additional unmodified `parse_and_validate_args` reached the CUDA capability query on the CPU host. Full device validation remains open. The decision ceiling is 15 running minutes / 120 GPU-min / 2 GiB, one attempt and no replacement. Wait for strict 4, 6 and 7 admissions, then require new live isolation. No target registration or device measurement is claimed here. [Reviewed decision](../qwen_bucket_profile_20261210ep318321_decision.json); [review and reproducible controls](../qwen_bucket_profile_20261210ep318321_review.tar.gz).

Verified actual Expert overlap strict admission and node isolation for 7. rank 7 [evidence](../phase_m_expert_overlap_20261210_rank7_strict_admission.json).

Verified actual Expert overlap strict terminal release, state and cloud outputs for 6. rank 6 [evidence](../phase_m_expert_overlap_20261210_rank6_strict_cloud.json).

Ticket 10: the active worktrees have no released native off/NVTX reference for Expert overlap. The production readers rejected the missing native reference, the unpriced per-unit contract and the diagnostic strict plan as a formal matrix. Current replay repetitions: 0/24. The CPU-built native timing candidate has the exact qualified training arguments, 5 warmup and 10 measured steps, with three off and three NVTX windows. It expects 48 rank reports, 480 measured rank-steps and 2,520 rank-local bucket records across all 15 steps and six windows; these are expectations, not measurements. The six-step dual-layer observation does not supply the formal reference. This candidate has no budget or worker. [Reader results and exact candidate](../phase_m_expert_overlap_20261210_formal_inputs.json).

Verified actual Expert overlap strict terminal release, state and cloud outputs for 7. rank 7 [evidence](../phase_m_expert_overlap_20261210_rank7_strict_cloud.json).

Ticket 10 — `exp-1210-073852-367871` / `1a44b41f-b377-4243-8486-2f282af5f48c` was observed Running on `gpu-h800-0140.host.platform.shaipower.com`. Fresh accounting: 1+8 GPUs; excluded ['gpu-h800-0235.host.platform.shaipower.com']. One attempt, 15 min / 2 GiB. [Admission](../qwen_bucket_profile_20261210ep318321_admission.json).

Ticket 10 — Original `exp-1210-073852-367871` / `1a44b41f-b377-4243-8486-2f282af5f48c` completed the historical prefix on 8 ranks (48 rank-steps); container 59 s, first-Running watchdog 57.3 s, 487,322 bytes. Layer results: 0.decoder.layers.5.mlp: unknown (cannot assign both FC2 slots to one device GEMM), 0.decoder.layers.4.mlp: unknown (cannot assign both FC2 slots to one device GEMM). Unique measured DDP event pairs: 0. [Verified](../qwen_bucket_profile_20261210ep318321_verified.json); [checks](../qwen_bucket_profile_20261210ep318321_terminal_checks.tar.gz). No last device producer, remote completion, downstream consumer or formal timing inferred.

Expert overlap state PASS for eight independent rank replays: six initial fields per rank and 120 rank-steps × 16 fields = 1,920 successful comparisons. `pre_dp_grads` is observational. Rank 7 took 314 s and retained 24,245,676 B. All eight: 32 cloud originals, 193,839,912 B, 2,610 container GPU-seconds. No elapsed timeline or formal timing follows. [Aggregate](../phase_m_expert_overlap_20261210_all_rank_strict.json); [independent AGY review and aggregation command](../phase_m_expert_overlap_20261210_all_rank_review.tar.gz). The joint device original verified all eight six-step prefixes, but the original pinned reader could not assign the FC2 launches to a single kernel in either layer. Continue with the same SQLite on CPU; hold all new timing units until the native reference is separately priced and usable.

Rank 0, step 5, microbatch 7: the reread of the original SQLite shows 13 recorded kernels per marked FC2 group on streams 173–176, both joined before the single DDP stream 7→51 record/wait 146671/146677 (event 5217, instance 57). One cudaMemsetAsync per group had no matching device activity. No slot mapping, whole-bucket last producer, remote completion or formal elapsed inference. The original verifier remains unchanged. [Derived evidence](../qwen_bucket_profile_20261210ep318321_grouped_order.json). The six-window reference is selected for one attempt only: 8 H800, 55 min / 440 GPU-min / 3,520 CPU-core-min, 8 GiB. The larger observed D1 directory (5,941,617,209 B) plus its largest profile (1,888,713,726 B) rounds up to 8 GiB. Each window must record 420 actual-domain bucket observations with completion source; neither off nor NVTX supplies compute launch offsets. No allocation in this decision. [Decision](../phase_m_expert_overlap_20261210_native_reference_decision.json); [AGY review, source and checks](../phase_m_expert_overlap_20261210_native_reference_controls.tar.gz).

Native reference `exp-1210-081325-497636` / `d9df570e-4738-4073-bcc2-ad4c7a13cfaf` placed on `gpu-h800-0084.host.platform.shaipower.com` with eight distinct H800s. Locked live accounting 0 active + 8 requested; excluded []. Attempt 0 only; 55 min / 8 GiB. The six windows and formal replay remain unverified. [Admission](../phase_m_expert_overlap_20261210_native_reference_admission.json).

Ticket 10 — original `exp-1210-081325-497636` / `d9df570e-4738-4073-bcc2-ad4c7a13cfaf` failed in the native worker validator. Child `repetition0_off` exited 0: eight reports, 120 rank-steps (80 measured), 420 actual-domain observations. All used `finish_grad_sync_return`. The validator compared group finish emission order to the operand audit’s collective launch order. For ranks 0–3 at ordinals 1–14, 56 of the 120 sequences differ; all 120 match in measured launch order. Raw JSON and trace agree on all 420 event identities and fields. Minimum separation from the preceding host call return to the next launch: 0.28 ms. Container 109 s, 1,166,692 B, 18 files; watchdog did not stop it. The corrected publication reader rejects reordered identities or ambiguous launch timestamps. Only the first off child ran, no Nsight profiles; source freeze remains unreleased and the production Q6 consumer rejects it. No replacement or fresh registration. Formal replay 0/24. [Failure evidence](../phase_m_expert_overlap_20261210_native_reference_failed.json); [CPU verification and platform checks](../phase_m_expert_overlap_20261210_native_reference_failure_checks.tar.gz).

Ticket 10 — **hold**. CPU preparation and the conditional sampling review are complete for rank 1 (five buckets) and rank 5 (two). They cover both stages; the other parity has different expert peers. These are four-mode `rep0` diagnostics only. Initial 15 min / 320 MiB proposals are withdrawn. If the six-window reference is independently released and read, use same-rank historical ceilings of 25 min and 40 min respectively and 512 MiB each as prospective stop prices. No new budget or worker. The original native attempt is consumed and both production readers refuse it. A clean copy of `5f78e12` accepts its first off window and binds unchanged capture sources; any new reference would require an explicit exception to the original no-replacement decision, six new windows, fresh fully bound sources, and its own admission. Expert formal timing remains 0/24. [Decision and review dispositions](../phase_m_expert_overlap_20261210_two_layout_timing_decision.json).

Ticket 10: one additional independent six-window native reference, `20261210qovref2`, on clean revision `3a8daefc884d65349270b6c5bfa8184117bed83b`; canonical plan `9bcebdcda0307ec1b5bb9d7fba0872435eb6e22641a12995c4840b70d5e97f79`. One attempt, 8 H800/codesign, 64 CPUs, 256000 MiB, 55 minutes, 440 GPU-min, 3520 CPU-core-min, 8 GiB. Start all six windows anew. Preserve the failed reference and its unreleased receipt; no further replacement. Success requires 48 rank files, 720 rank-steps (480 measured), 2520 actual-domain bucket events, three profiles, successful original UID and both real consumer prerequisites. No rank 1/5 submission or formal replay inferred.

`exp-1210-091924-196267` / `1ea85bef-f681-41c4-a56b-c581c2b82b3d`: worker `gpu-h800-0165.host.platform.shaipower.com`, 8 distinct H800s, personal creator, expected NFS and cloud mounts. Locked accounting: 0 active + 8, excluded []; one reservation, attempt 0. [Admission](../phase_m_expert_overlap_20261210_native_reference_v2_admission.json).

The first closed Expert NVTX profile has exactly one bucket launch marker per event on ranks 1 and 5. Each of 50 rank-1 events in measured ordinals 5–14 matched the original backward parent plus 550 explicitly tagged autograd children sharing the same command UID. The prior reader refused all ten rank-1 timelines. Excluding these children from the parent-command list, as the existing compute reader already does, matched 50/50 rank-1 and 20/20 rank-5 events on the same SQLite. Rank 5's ten timelines and both ranks' explicit-command compute measurements were unchanged. Each end is a host observation at finish_grad_sync return; no device-completion claim. [Checks and paths](../phase_m_expert_overlap_20261210_native_parent_ranges.json). This change belongs to the publication analysis checkout; neither the original producer nor the two frozen replay plans was edited.

`exp-1210-091924-196267` / `1ea85bef-f681-41c4-a56b-c581c2b82b3d` succeeded; worker and launcher exited 0. 48 rank reports, 720 rank-steps (480 measured), [420, 420, 420, 420, 420, 420] actual bucket observations by window; three Nsight profiles. Distributed medians in off then NVTX repetition order: [667.745, 757.92, 691.408, 1216.687, 1281.092, 1223.959] ms. 1985.0 container seconds, 4,511,407,314 retained bytes. Completion sources: {'finish_grad_sync_return': 2520}; compute offsets: 0. Real Q6 native prerequisite, publication matrix prerequisite and the replay checkout reader accepted the original release. [Verification and inventory](../phase_m_expert_overlap_20261210_native_reference_v2_terminal.json). Formal timing remains 0/24; no end-to-end error measured.

AGY accepted the native six-window milestone and the two diagnostic rep0 quartets, after distinguishing receipt acceptance from full profile attribution. The executor checked the release, each same-rank strict and budget, the native parent-reader outputs and the frozen-reader difference. Outside-command GPU interval union medians in the first native profile: rank 1 0.095920 ms; rank 5 0.046142 ms. These are unassigned device intervals, not a residual policy. No change to formal 0/24, the frozen execution source, or the 5%/10% criteria. [Decision and dispositions](../phase_m_expert_overlap_20261210_native_reference_v2_milestone.json); [original review and CPU measurement evidence](../phase_m_expert_overlap_20261210_native_reference_v2_milestone_review.tar.gz).

Each selected rank completed one rep0 quartet (off, on, nvtx, on_nvtx), all 15 ordinals, 14 independently verified command artifacts and two nonempty profiles. rank 1: `exp-1210-100952-036308` / `4be27567-b78f-4cf7-9c47-8e2ae5e3b9d5`, 441 s, 187,895,956 bytes, node `gpu-h800-0157.host.platform.shaipower.com`; rank 5: `exp-1210-101714-903962` / `16e03843-bedf-4acf-88a8-f2ea158a501b`, 481 s, 189,647,464 bytes, node `gpu-h800-0271.host.platform.shaipower.com`. Only these two layouts and this repetition were measured. Formal matrix 0/24. [Terminal identities, measured costs, source bindings and evidence](../phase_m_expert_overlap_20261210_two_layout_quartets.json); [control and verification commands](../phase_m_expert_overlap_20261210_two_layout_quartets_controls.tar.gz).

Both diagnostic quartets were compared with the matching native rank and repetition. For explicit-command GPU phase/total medians, differences above 5%: rank 1: none; rank 5: none. Replay off/on and nvtx/on_nvtx use native off and NVTX controls respectively; single-rank host wall times do not predict the eight-rank step. Residual activities are retained without a compute policy. Formal repetitions 0/24. [Measurements](../phase_m_expert_overlap_20261210_two_layout_comparison.json); [per-ordinal observations and reader sources](../phase_m_expert_overlap_20261210_two_layout_comparison_measurements.tar.gz).

On ranks 1 and 5, the within-run bucket launch order matched native on every measured ordinal in both active modes (40/40 rank-mode steps). The wait was a separate command for every rank-1 event and the trigger itself for every rank-5 event. All 140 replay offsets fell inside their captured parent duration. Rank 5, ordinal 13, had on_nvtx offsets of 112.63 and 148.53 ms within a 148.54 ms parent; unprofiled on recorded 0.68 and 1.41 ms. Do not infer native transport latency or the cause of the long parent. For both profiled replay modes, the complete multiset of outside-command launch-stack and device signatures matched the same native ordinal (rank 1: 790/790; rank 5: 340/340 per mode). This establishes observation identity, not phase ownership. Formal 0/24. [Paired observations](../phase_m_expert_overlap_20261210_paired_observations.json); [per-ordinal evidence and commands](../phase_m_expert_overlap_20261210_paired_observations_evidence.tar.gz).

Independent AGY milestone review completed (Gemini 4 Carbon Medium, 1,800 s allowance, exit 0). Production `event_totals` on the original unprofiled `on` reports returned 585.560 ms on rank 1 and 612.355 ms on rank 5 (ten-step medians). Corresponding `on_nvtx` explicit GPU activity was 61.422 and 60.426 ms. Even in that same profiled execution, elapsed CMD sums were 892.300 and 960.685 ms. These measurements do not identify the cause of the gap or the eight-rank critical path. Assigning only the observed outside-command intervals cannot raise any of the 16 explicit-compute median errors above 4.061%. Preserve the actual 5%/10% contracts. Declined using stage copies for the missing ranks: four have different expert peers, and the supported two-replica functional smoke removes original sub-operations. Formal 0/24. [Decision and evidence](../phase_m_expert_overlap_20261210_two_layout_milestone.json); [reproducible checks](../phase_m_expert_overlap_20261210_two_layout_milestone_review.tar.gz).

Native UID `1ea85bef-f681-41c4-a56b-c581c2b82b3d`: three repetitions × eight ranks × ten measured steps = 240/240 rank-steps with 840 launch markers matched to actual bucket traces and parent commands. Explicit GPU activity was read on 160/240 rank-steps (all of repetitions 0 and 1); no orphan correlations, but all 160 still include outside-command work. The remaining 80 original rep2 rank-steps have verified launch markers only. Their compute is unverified after the full activity reader exceeded the 60 s CPU cap. All recorded ends refer to host finish_grad_sync return. Formal replay 0/24; no eight-rank simulated-step result. [Decision and evidence](../phase_m_expert_overlap_20261210_partial_native_profiles.json); [reproducible checks](../phase_m_expert_overlap_20261210_partial_native_profiles_evidence.tar.gz).

The actual simulator input path refused the two authentic `on` rank traces before step assembly: `Simulation assembly needs exactly every case rank`. Both verified rep0 operational plans independently failed the released-matrix reader: `Replay requires a released-unit matrix`. Of 24 rank/repetition positions, two have diagnostic timing only; 22 have no matching timing observations (six ranks in rep0, eight in each later repetition). All eight stricts are separate operational evidence. The native reference is available; the formal allocation contract independently reports a missing registered rank0/strict elapsed bound. No registered formal units, simulated step, new run or budget. The sample-level CPU work on this diagnostic pair stops here. Future formal planning must identify a measured input/release and an elapsed bound for each required unit; it cannot promote operational receipts or copy rank traces. [Released-input inventory and real refusals](../phase_m_expert_overlap_20261210_formal_input_gap.json).
